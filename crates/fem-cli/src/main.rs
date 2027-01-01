//! `fem`: the command line entry point of the FEM kernel (layer L5, LLD 14).
//!
//! It parses the command line, installs the log subscriber at the path
//! fem-exec gives it (D-061), calls fem-exec, fem-tools or fem-conform and
//! turns the outcome into output and an exit code. It holds no logic of its own.
//!
//! Exit codes (D-092, L-54): 0 success, 1 plan errors (nothing ran), 2 the
//! kernel failed, 3 a module failed or crashed, 4 out of the memory
//! budget, 5 an `[expect]` check did not hold or --deny-warnings had one, 6
//! a method did not converge, 64 wrong usage, 130 interrupted.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

mod conform;
mod console;
mod new;

use clap::{Args, Parser, Subcommand, ValueEnum};
use console::Console;
use fem_exec::{LastWords, PlanOptions, Session};
use fem_schema::ErrorObject;
use fem_tools::{self as tools, ModulesScope};
use serde_json::json;

#[derive(Parser, Debug)]
#[command(
    name = "fem",
    version,
    about = "The FEM kernel: plan and run finite element problems built from modules",
    help_template = TOP_HELP
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
    #[command(flatten)]
    common: CommonArgs,
}

/// `fem --help`: the commands in groups, with a first step for newcomers.
/// The test `top_help_names_every_command` keeps it in step with `Command`.
const TOP_HELP: &str = "\
{about-with-newline}
{usage-heading} {usage}

Start:
  new       Start a problem file, or a module from an SDK template
  keys      The tables of a problem file, or the keys of one table
  explain   What an error or warning code means, and how to fix it
  doctor    Check the installation and say what to fix

Run:
  check     Check a problem file and plan it, without running it
  run       Plan and run a problem file
  report    Print a run's report in readable form
  diagnose  What became of a run, why, and what to do next
  view      Open a run's results (VTKHDF) in ParaView
  replay    Make calls of a run again and compare the results

Modules:
  modules   Installed modules and modules.lock
  conform   Test a module against its interface
  test      Test a module the way its CI does
  bench     Time and memory of a standard example, stage by stage
  services  The services modules may ask for, with versions and providers
  schema    Export the JSON Schemas and interface descriptors (editors, SDKs)
  cache     The artifact cache of a project, in .fem/cache

Other:
  version   Kernel, protocol, PXF, ABI and schema versions
  help      Print this message or the help of the given subcommand(s)

Options:
{options}

New here?
  fem new problem my_beam          a problem file that runs, with TODO marks
  fem check my_beam/problem.toml   find what is wrong with it, without running it
  fem run my_beam/problem.toml     run it; the last line names the run folder
  fem diagnose                     what went wrong in the last run or check
  fem <command> --help             more on any command
";

#[derive(Args, Debug)]
struct CommonArgs {
    /// Console output format: compiler-style text, or JSON lines for
    /// scripts and CI.
    #[arg(long, global = true, help_heading = "Global options", value_enum, default_value_t = LogFormat::Pretty)]
    log: LogFormat,
    /// More console output: the log too (-v info, -vv debug, -vvv trace).
    #[arg(short, long, global = true, help_heading = "Global options", action = clap::ArgAction::Count)]
    verbose: u8,
    /// Less console output (-q errors only, -qq nothing but the result).
    #[arg(short, long, global = true, help_heading = "Global options", action = clap::ArgAction::Count)]
    quiet: u8,
    /// Colors on the console.
    #[arg(long, global = true, help_heading = "Global options", value_enum, default_value_t = ColorWhen::Auto)]
    color: ColorWhen,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum LogFormat {
    Pretty,
    Json,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ColorWhen {
    Auto,
    Always,
    Never,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Plan and run a problem file.
    #[command(after_help = "\
Examples:
  fem run beam/problem.toml
  fem run beam/problem.toml --set time.dt0=\"0.01 s\" --threads 4
  fem run beam/problem.toml --resume        go on from the last checkpoint")]
    Run(RunArgs),
    /// Check a problem file and plan it, without running it.
    ///
    /// A dry run: load, resolve, lower, check and plan, then stop.
    #[command(after_help = "\
Examples:
  fem check beam/problem.toml
  fem check beam/problem.toml --all --deny-warnings")]
    Check(CheckArgs),
    /// Open a run's results (VTKHDF) in ParaView.
    #[command(after_help = "\
Examples:
  fem view
  fem view runs/beam --warp u --scale 100    the deformed shape, 100 times as far")]
    View(ViewArgs),
    /// Installed modules and modules.lock.
    #[command(subcommand)]
    Modules(ModulesCmd),
    /// Start a problem file, or a module from an SDK template.
    ///
    /// `fem new problem DIR` writes a problem file that runs as it is;
    /// `fem new --lang LANG TYPE ID` writes a module: a small working project
    /// with a test.
    #[command(
        after_help = "\
Examples:
  fem new problem beam                       asks what you need
  fem new problem beam --kind static --dim 3 --components 3
  fem new problem heat --from E06_heat       a copy of a standard example
  fem new --lang python linalg mylab.my_solver",
        args_conflicts_with_subcommands = true,
        subcommand_negates_reqs = true,
        arg_required_else_help = true,
        override_usage = "fem new problem [OPTIONS] <DIR>\n       fem new [OPTIONS] --lang <LANG> <TYPE> <ID>"
    )]
    New(NewArgs),
    /// Test a module against its interface.
    #[command(after_help = "\
Examples:
  fem conform ./my_solver
  fem conform mylab.my_solver --level strict --keep
  fem conform --explain conform.element.004")]
    Conform(conform::ConformArgs),
    /// Test a module the way its CI does.
    ///
    /// Runs the conformance tests, or the standard examples with the module
    /// in them.
    Test(conform::TestArgs),
    /// Export the JSON Schemas and interface descriptors (editors, SDKs).
    Schema(SchemaArgs),
    /// Time and memory of a standard example, stage by stage.
    ///
    /// Measures the example as it is and with your modules in it.
    Bench(conform::BenchArgs),
    /// The services modules may ask for, with versions and providers.
    Services {
        /// Only this one, or those whose names begin like this, e.g.
        /// core.vector.
        name: Option<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// The artifact cache of a project, in .fem/cache.
    #[command(subcommand)]
    Cache(CacheCmd),
    /// Print a run's report in readable form.
    Report(RunFolderArg),
    /// What became of a run, why, and what to do next.
    Diagnose(RunFolderArg),
    /// Make calls of a run again and compare the results.
    ///
    /// Replays every call of a run made with --keep-intermediates, or the one
    /// in which a module stopped. Ends with exit code 5 when something else
    /// comes out.
    Replay(ReplayArgs),
    /// What an error or warning code means, and how to fix it.
    #[command(after_help = "\
Examples:
  fem explain                       every code
  fem explain plan.module_missing")]
    Explain(ExplainArgs),
    /// The tables of a problem file, or the keys of one table.
    #[command(after_help = "\
Examples:
  fem keys
  fem keys time
  fem keys geometry                    the keys of the mesher in use
  fem keys geometry --use fem.ref.box_mesher
  fem keys linalg.default --problem beam/problem.toml
  fem keys mesher --set mesher.use=fem.ref.box_mesher@^1

A table filled by a module (its params, or [geometry] of the mesher) shows
the keys of the module the problem file chooses, or lists the modules that
fit. Everything a module has: `fem modules show <ID>`. The problem file is
read as `fem check` reads it, with the files it includes.")]
    Keys {
        /// The table, e.g. time, bc or fields.space (default: list them).
        table: Option<String>,
        /// The problem file whose modules and values to show (default:
        /// ./problem.toml, or the only problem.toml one folder down).
        #[arg(long, value_name = "FILE")]
        problem: Option<PathBuf>,
        /// Override a value of the problem file, as `fem check` does.
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Show the keys of this module, in place of the one the problem file
        /// chooses, e.g. --use fem.ref.box_mesher.
        #[arg(long = "use", value_name = "ID")]
        use_: Option<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Check the installation and say what to fix.
    Doctor(ScopeArgs),
    /// Kernel, protocol, PXF, ABI and schema versions.
    Version,
}

#[derive(Args, Debug)]
struct PlanArgs {
    /// The problem file.
    problem: PathBuf,
    /// Name of the run folder under runs/ (default: a time stamp).
    #[arg(long, value_parser = plain_name)]
    out: Option<String>,
    /// Memory budget, e.g. 32G, 512M or a byte count (default 60% of RAM).
    #[arg(long, value_parser = parse_size)]
    mem: Option<u64>,
    /// Worker threads (default: physical cores minus one).
    #[arg(long)]
    threads: Option<usize>,
    /// Bit-identical results for any thread count.
    #[arg(long)]
    deterministic: bool,
    /// Development mode: run modules that are not pinned or conformance
    /// checked, with a warning.
    #[arg(long)]
    dev: bool,
    /// Override a problem-file value: --set time.dt0="0.1 s".
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR")]
    module_dir: Vec<PathBuf>,
    /// A warning is a failure: one of the plan before anything runs, one of
    /// the run at its end, when the results are written.
    #[arg(long)]
    deny_warnings: bool,
    /// Show every error of the problem file, not just the first 20.
    #[arg(long)]
    all: bool,
    /// Project folder (default: the problem file's folder).
    #[arg(long)]
    project: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct CheckArgs {
    #[command(flatten)]
    plan: PlanArgs,
    /// Print the problem with its `include` files and --set values in it, and
    /// where each of these is from; nothing is checked.
    #[arg(long)]
    expanded: bool,
}

#[derive(Args, Debug)]
struct RunFolderArg {
    /// The run folder, runs/<name> (default: the newest run in ./runs).
    run: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct ViewArgs {
    #[command(flatten)]
    folder: RunFolderArg,
    /// Show the shape moved by this vector field, e.g. a displacement u.
    #[arg(long, value_name = "FIELD")]
    warp: Option<String>,
    /// How many times as far to move it (default 1: as it is).
    #[arg(
        long,
        value_name = "S",
        requires = "warp",
        allow_negative_numbers = true
    )]
    scale: Option<f64>,
}

#[derive(Args, Debug)]
struct ReplayArgs {
    /// The run folder, runs/<name> (default: the newest run in ./runs).
    run: Option<PathBuf>,
    /// Only the calls of this stage, e.g. mesh or solve.
    #[arg(long, value_name = "ID")]
    stage: Option<String>,
    /// Only the call with this number; run.json lists them.
    #[arg(long, value_name = "N")]
    call: Option<u64>,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR")]
    module_dir: Vec<PathBuf>,
    /// Project folder (default: the one the run folder is in).
    #[arg(long)]
    project: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum ModulesCmd {
    /// List installed modules with their lock state.
    List {
        /// Only modules of this type, e.g. mesher, with what they do.
        #[arg(long = "type", value_name = "TYPE")]
        module_type: Option<String>,
        /// The operators of this class that modules provide, e.g. time or
        /// space.nonlocal, in place of the modules.
        #[arg(long, value_name = "CLASS", conflicts_with = "module_type")]
        class: Option<String>,
        /// Only modules that answer this hook, e.g. output.interpolate, with
        /// what they do.
        #[arg(long, value_name = "HOOK", conflicts_with = "class")]
        hook: Option<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// What a module does: its params, geometry keys, ports and an example.
    #[command(after_help = "\
Example:
  fem modules show fem.ref.box_mesher

The tables and keys of the problem file itself: see `fem keys`.")]
    Show {
        /// The module's id, e.g. fem.ref.box_mesher (default: list the
        /// installed modules).
        id: Option<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Check the project's modules against modules.lock.
    ///
    /// Ends with a line such as "4 match, 1 not pinned: x", and with exit code
    /// 1 unless all of them match. Modules that come with the kernel are left
    /// out.
    Verify(ScopeArgs),
    /// Let modules that came with a project run on this computer.
    ///
    /// A project from somebody else brings its own programs along, so its
    /// modules run only once they are tested or accepted here. This notes the
    /// contents they have now in ~/.fem/known-modules.
    #[command(after_help = "\
Example:
  fem modules trust mylab.my_solver")]
    Trust {
        /// The module ids.
        #[arg(required = true)]
        ids: Vec<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Build an installed C++ module again, pin it and test it.
    ///
    /// For after a change of its source: a library that is older than the
    /// source beside it does not run.
    Build {
        /// The module's id.
        id: String,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Pin the installed versions and hashes in modules.lock.
    Lock {
        /// Only these module ids (default: all).
        ids: Vec<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Install a module into the project, pin it and test it.
    ///
    /// Copies the folder into the project's modules/, pins it in modules.lock
    /// and runs the basic conformance tests. A C++ module that comes as source
    /// is built with CMake first.
    #[command(after_help = "\
Examples:
  fem modules add ../my_solver
  fem modules add git+https://github.com/mylab/my_solver@v1.0.0")]
    Add {
        /// The module folder, or a repository: git+https://host/repo@tag.
        path: String,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Move modules to newer versions, pin them and test them.
    ///
    /// A module from git moves to its newest tag, another to the newer version
    /// that is installed. Then they are pinned and the basic conformance tests
    /// run.
    Update {
        /// Only these module ids (default: all of modules.lock).
        ids: Vec<String>,
        /// How far the version may move.
        #[arg(long, value_enum, default_value_t = UpdateLevel::Minor)]
        allow: UpdateLevel,
        /// Say what there is and change nothing.
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Where a module is from, whether it may run, what it runs on, its
    /// services and its own errors.
    Info {
        /// The module's id, e.g. fem.ref.box_mesher.
        id: String,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Sign a module's last conformance result, for others who trust your key.
    ///
    /// Signs the result of the last `fem conform` of the module and puts it
    /// into its folder as attestation.json.
    Attest {
        /// The module: its folder, or the id of an installed one.
        module: String,
        /// The file with your private key.
        #[arg(long, value_name = "FILE")]
        key: PathBuf,
        /// Your name, or that of your lab.
        #[arg(long, value_name = "NAME")]
        signer: String,
        /// Make the key; the file must not be there yet.
        #[arg(long)]
        new_key: bool,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// What changed between two copies of a module.
    Diff {
        /// First folder.
        a: PathBuf,
        /// Second folder.
        b: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum CacheCmd {
    /// Empty it. What was in it is made again when it is needed.
    Clear {
        /// Project folder.
        #[arg(long, default_value = ".")]
        project: PathBuf,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum UpdateLevel {
    /// Only fixes: 1.2.3 to 1.2.4.
    Patch,
    /// Nothing that breaks: 1.2.3 to 1.3.0.
    Minor,
    /// Anything.
    Major,
}

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    plan: PlanArgs,
    /// What the run checks of its own results: basic (default), or strict
    /// for the residuals of all linear solves and for compiled kernels too.
    #[arg(long, value_name = "LEVEL", value_parser = ["off", "basic", "strict"])]
    validate: Option<String>,
    /// Write the inputs and outputs of every module call to objects/ of the
    /// run folder, for `fem replay`.
    #[arg(long)]
    keep_intermediates: bool,
    /// Go on from the last checkpoint of an earlier run: its name under
    /// runs/ or its folder (default: the latest run of this problem that has
    /// one). The results go to a new run folder.
    #[arg(long, value_name = "RUN")]
    resume: Option<Option<PathBuf>>,
}

#[derive(Args, Debug)]
struct ScopeArgs {
    /// Project folder.
    #[arg(long, default_value = ".")]
    project: PathBuf,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR")]
    module_dir: Vec<PathBuf>,
}

#[derive(Args, Debug)]
struct NewArgs {
    #[command(subcommand)]
    what: Option<NewCmd>,
    #[command(flatten)]
    module: Option<NewModuleArgs>,
}

#[derive(Subcommand, Debug)]
enum NewCmd {
    /// A problem file that runs as it is, with TODO marks for your own
    /// problem. Without --kind and --from it asks what you need, in a
    /// terminal.
    #[command(after_help = "\
Examples:
  fem new problem beam                                      asks what you need
  fem new problem beam --kind static --dim 3 --components 3
  fem new problem heat --kind transient
  fem new problem poisson --from E03                        a standard example")]
    Problem(NewProblemArgs),
}

#[derive(Args, Debug)]
struct NewProblemArgs {
    /// The folder to put problem.toml in.
    dir: PathBuf,
    /// A copy of a standard example, e.g. E03 or E06_heat.
    #[arg(long, value_name = "EXAMPLE", conflicts_with_all = ["kind", "dim", "components"])]
    from: Option<String>,
    /// The kind of problem.
    #[arg(long, value_enum)]
    kind: Option<KindArg>,
    /// Dimensions of space: 2 or 3 (default 2).
    #[arg(long)]
    dim: Option<usize>,
    /// Components of the unknown: 1 for a scalar such as a temperature
    /// (default), 2 or 3 for a displacement.
    #[arg(long)]
    components: Option<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum KindArg {
    /// Nothing depends on time.
    Static,
    /// Changes in time: something heats up, or a solid moves.
    Transient,
    /// Eigenvalues, such as natural frequencies.
    Eigen,
    /// Solved by Newton's method.
    Nonlinear,
    /// Two unknowns: velocity and pressure.
    Mixed,
}

#[derive(Args, Debug)]
struct NewModuleArgs {
    /// The language to write it in; the SDK for it must be installed.
    #[arg(long, value_enum)]
    lang: Lang,
    /// The module type, e.g. linalg or time_integrator.
    #[arg(value_name = "TYPE")]
    module_type: String,
    /// The module's id: <publisher>.<name>, e.g. mylab.my_solver.
    id: String,
    /// The folder to make (default: ./<id>). It must not be there yet.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// The template folder, if not the one of the installed SDK.
    #[arg(long, value_name = "DIR")]
    templates: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct ExplainArgs {
    /// The code, e.g. plan.module_missing (default: list them all).
    code: Option<String>,
    #[command(flatten)]
    scope: ScopeArgs,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Lang {
    Python,
    Cpp,
}

#[derive(Args, Debug)]
struct SchemaArgs {
    /// Print one schema to stdout, by path or prefix (e.g. `problem`).
    name: Option<String>,
    /// Write every schema under this folder.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write the schema of problem files with the installed modules in it to
    /// .fem/problem.schema.json in this project folder (default: the current
    /// folder), for completion in editors.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["name", "out"])]
    project: Option<Option<PathBuf>>,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR", requires = "project")]
    module_dir: Vec<PathBuf>,
}

/// The name of a run folder: it is made in runs/ and nowhere else.
fn plain_name(s: &str) -> Result<String, String> {
    let last = s.trim_end_matches('/').rsplit(['/', '\\']).next();
    let last = last.unwrap_or_default();
    if s == last && !["", ".", ".."].contains(&s) {
        return Ok(s.into());
    }
    let runs = s.trim_start_matches("./").strip_prefix("runs/");
    Err(
        match runs.is_some_and(|r| r.trim_end_matches('/') == last) && !last.is_empty() {
            true => format!("write --out {last}, without runs/"),
            false => "give a plain name, such as --out fine: the folder is made in runs/".into(),
        },
    )
}

/// `32G`, `512M`, `64K`, `1T` (powers of 1024) or plain bytes.
fn parse_size(s: &str) -> Result<u64, String> {
    let t = s.trim();
    let (num, mul) = match t.char_indices().find(|(_, c)| c.is_ascii_alphabetic()) {
        Some((i, _)) => {
            let unit = t[i..]
                .trim_end_matches(['b', 'B', 'i'])
                .to_ascii_uppercase();
            let mul: u64 = match unit.as_str() {
                "" => 1,
                "K" => 1 << 10,
                "M" => 1 << 20,
                "G" => 1 << 30,
                "T" => 1 << 40,
                _ => return Err(format!("unknown size unit in {s:?} (use K, M, G or T)")),
            };
            (&t[..i], mul)
        }
        None => (t, 1),
    };
    let n: f64 = num
        .trim()
        .parse()
        .map_err(|_| format!("{s:?} is not a size"))?;
    if !(n.is_finite() && n > 0.0) {
        return Err(format!("{s:?} is not a positive size"));
    }
    Ok((n * mul as f64) as u64)
}

/// Installs the log subscriber (D-061): every event as a JSON line in the
/// run folder's log, and on the console as the -v / -q level asks.
/// The file has the debug level with -v or in dev mode: at about 8 KB a step
/// it would soon be larger than the results.
fn install_log(path: &std::path::Path, con: &Console, dev: bool) {
    use tracing_subscriber::Layer;
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::layer::SubscriberExt;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok();
    use tracing_subscriber::fmt::format::FmtSpan;
    let (file_level, spans) = match con.level {
        2.. => (LevelFilter::TRACE, FmtSpan::CLOSE),
        1 => (LevelFilter::DEBUG, FmtSpan::CLOSE),
        _ if dev => (LevelFilter::DEBUG, FmtSpan::CLOSE),
        // One line for every call of a module is too much too.
        _ => (LevelFilter::INFO, FmtSpan::NONE),
    };
    let file_layer = file.map(|f| {
        tracing_subscriber::fmt::layer()
            .json()
            // The end of a span has the time it took.
            .with_span_events(spans)
            .with_writer(std::sync::Mutex::new(f))
            .with_filter(file_level)
    });
    // At the default level the console shows only the diagnostics and the
    // result (every warning and error reaches them); -v adds the log.
    let console_level = match con.level {
        i8::MIN..=0 => LevelFilter::OFF,
        1 => LevelFilter::INFO,
        2 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    };
    let (pretty, json) = if con.json {
        (
            None,
            Some(
                tracing_subscriber::fmt::layer()
                    .json()
                    .with_writer(std::io::stderr)
                    .with_filter(console_level),
            ),
        )
    } else {
        (
            Some(
                tracing_subscriber::fmt::layer()
                    .compact()
                    .with_ansi(con.color)
                    .with_target(false)
                    .with_writer(std::io::stderr)
                    .with_filter(console_level),
            ),
            None,
        )
    };
    let sub = tracing_subscriber::registry()
        .with(file_layer)
        .with(pretty)
        .with(json);
    let _ = tracing::subscriber::set_global_default(sub);
}

/// Ends the program, and what modules still run with it.
fn quit(code: i32) -> ! {
    fem_host::end_all_modules();
    std::process::exit(code)
}

/// Whether this process was started with a signal turned off, as `nohup`
/// does with the hang-up.
fn ignored(signal: i32) -> bool {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mask = status.lines().find_map(|l| l.strip_prefix("SigIgn:"));
    let mask = mask.and_then(|m| u64::from_str_radix(m.trim(), 16).ok());
    mask.is_some_and(|m| m >> (signal - 1) & 1 == 1)
}

/// Ctrl-C (L-52): the first asks for a graceful stop (finish the step,
/// checkpoint, report), the second for an immediate one (stop after the
/// current call, report what is known); a third ends the process.
///
/// The terminal sends Ctrl-C to the program and not to the modules, which
/// have process groups of their own: whoever ends this process ends them.
fn install_ctrl_c(cancel: Arc<AtomicU8>) {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    let mut all = vec![SIGINT, SIGTERM];
    if !ignored(SIGHUP) {
        all.push(SIGHUP);
    }
    let Ok(mut signals) = signal_hook::iterator::Signals::new(all) else {
        return;
    };
    std::thread::spawn(move || {
        let mut n = 0u8;
        for s in signals.forever() {
            // The terminal is gone, as it would be without this thread.
            if s == SIGHUP {
                quit(129);
            }
            n = n.saturating_add(1);
            match n {
                1 => eprintln!(
                    "\ninterrupt: finishing the current step, then stopping (Ctrl-C again to stop now)"
                ),
                2 => eprintln!("\ninterrupt: stopping the running call"),
                _ => quit(130),
            }
            cancel.store(n.min(2), Ordering::SeqCst);
        }
    });
}

/// `--module-dir` counts from the current folder, wherever the problem file
/// is.
fn from_here(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let whole = |d: &PathBuf| std::path::absolute(d).unwrap_or_else(|_| d.clone());
    dirs.iter().map(whole).collect()
}

fn plan_options(a: &PlanArgs, cancel: Option<Arc<AtomicU8>>) -> PlanOptions {
    let mut o = PlanOptions::new(&a.problem);
    o.overrides = a.set.clone();
    o.project_dir = a.project.clone();
    o.out_name = a.out.clone();
    o.mem = a.mem;
    o.threads = a.threads;
    o.deterministic = a.deterministic;
    o.dev = a.dev;
    o.module_dirs = from_here(&a.module_dir);
    o.deny_warnings = a.deny_warnings;
    o.cancel = cancel;
    if let Some(home) = fem_host::registry::home_dir() {
        let c = home.join(".fem").join("config.toml");
        if c.exists() {
            o.config = Some(c);
        }
    }
    o
}

/// `run_only`: the options of `fem run` that `fem check` does not have.
fn plan(
    con: &Console,
    a: &PlanArgs,
    run_only: Option<&RunArgs>,
    resume: Option<PathBuf>,
    dry: bool,
) -> i32 {
    let cancel = Arc::new(AtomicU8::new(0));
    if !dry {
        install_ctrl_c(cancel.clone());
    }
    let mut opts = plan_options(a, Some(cancel));
    opts.resume = resume;
    if let Some(r) = run_only {
        opts.validate = r.validate.clone();
        opts.keep_intermediates = r.keep_intermediates;
    }
    let opened = match dry {
        true => Session::open_check(opts.clone()),
        false => Session::open(opts.clone()),
    };
    let session = match opened {
        Ok(s) => s,
        Err(out) => {
            fem_exec::keep_failed(&opts, &out, dry);
            console::outcome(con, &out, a.all);
            return out.status.exit_code();
        }
    };
    install_log(&session.log_path(), con, session.problem().settings.dev);
    tracing::info!(problem = %a.problem.display(), dry_run = dry, "fem start");
    let out = match dry {
        true => session.check(),
        false => {
            let (con, all) = (con.clone(), a.all);
            session.run_alone(LastWords(Arc::new(move |out| {
                console::outcome(&con, out, all);
                quit(out.status.exit_code());
            })))
        }
    };
    tracing::info!(status = out.status.name(), "fem end");
    console::outcome(con, &out, a.all);
    out.status.exit_code()
}

/// The folders of attempts, each with the time its run.json was written and
/// what it says: those in `dir`, or, when there are none, those of the
/// folders below it. `checks`: also what `fem check` and files that cannot
/// be read left in `.fem/check`.
fn attempts(dir: &Path, checks: bool) -> Vec<(std::time::SystemTime, PathBuf, serde_json::Value)> {
    let of = |dir: &Path| {
        let mut out = Vec::new();
        for (sub, on) in [("runs", true), (".fem/check", checks)] {
            let l = std::fs::read_dir(dir.join(sub)).into_iter().flatten();
            for p in l.flatten().map(|e| e.path()).filter(|_| on) {
                // A run that was killed has only what it left for this case.
                let names: &[&str] = match checks {
                    true => &["run.json", "running.json"],
                    false => &["run.json"],
                };
                let Some(f) = names.iter().map(|n| p.join(n)).find(|f| f.exists()) else {
                    continue;
                };
                let t = f.metadata().and_then(|m| m.modified());
                let text = std::fs::read_to_string(&f);
                let (Ok(t), Ok(text)) = (t, text) else {
                    continue;
                };
                let r: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
                // A check that passed is no attempt, and `fem check --out`
                // leaves its folder among the runs.
                let passed = r["dry_run"] == true && r["status"] == "planned";
                if !passed && (checks || r["dry_run"] != true) {
                    out.push((t, p.strip_prefix("./").unwrap_or(&p).to_path_buf(), r));
                }
            }
        }
        out
    };
    let mut all = of(dir);
    if all.is_empty() {
        let below = std::fs::read_dir(dir).into_iter().flatten().flatten();
        for p in below.map(|e| e.path()).filter(|p| p.is_dir()) {
            all.extend(of(&p));
        }
    }
    all.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    all
}

/// The names of the last runs in `all`, for a message.
fn last_runs(all: &[(std::time::SystemTime, PathBuf, serde_json::Value)]) -> String {
    let last = all.iter().rev().take(5);
    let last: Vec<String> = last.map(|(_, p, _)| p.display().to_string()).collect();
    match all.len() > last.len() {
        true => format!("{} and {} more", last.join(", "), all.len() - last.len()),
        false => last.join(", "),
    }
}

/// For a command that wants a run folder and got something else: the runs
/// that there are.
fn no_run(given: &Path) -> ErrorObject {
    let m = format!("{} is not the folder of a run", given.display());
    let e = ErrorObject::new(fem_ids::codes::PLAN_NO_RUN, m);
    let dir = if given.is_dir() {
        given
    } else {
        Path::new(".")
    };
    let all = attempts(dir, false);
    e.with_hint(match all.is_empty() {
        true => "give the folder that `fem run` names at its end: runs/<name>".into(),
        false => format!("the runs here, the last one first: {}", last_runs(&all)),
    })
}

/// The run folder `fem diagnose` was given, or that of the last attempt: a
/// run, or a check that failed.
#[allow(clippy::result_large_err)] // the usual error object, once per command
fn last_attempt(given: Option<&PathBuf>) -> Result<PathBuf, ErrorObject> {
    if let Some(r) = given {
        let known = ["run.json", "running.json", "log.jsonl"];
        return match known.iter().any(|f| r.join(f).exists()) {
            true => Ok(r.clone()),
            false => Err(no_run(r)),
        };
    }
    let last = attempts(Path::new("."), true).pop().map(|(_, p, _)| p);
    last.ok_or_else(nothing_ran)
}

fn nothing_ran() -> ErrorObject {
    ErrorObject::new(
        fem_ids::codes::PLAN_NO_RUN,
        "no run folder given, and there is no run in ./runs or in a folder below",
    )
    .with_hint("name the run folder, e.g. runs/<name>, or start in the folder of the problem")
}

/// The run folder a command was given, or the newest one in ./runs: the one
/// whose run.json changed last. Checks do not count.
#[allow(clippy::result_large_err)] // the usual error object, once per command
fn run_folder(given: Option<&PathBuf>) -> Result<PathBuf, ErrorObject> {
    if let Some(r) = given {
        return match r.join("run.json").exists() || r.join("log.jsonl").exists() {
            true => Ok(r.clone()),
            false => Err(no_run(r)),
        };
    }
    let last = attempts(Path::new("."), false).pop().map(|(_, p, _)| p);
    last.ok_or_else(nothing_ran)
}

fn fail(con: &Console, errs: &[ErrorObject]) -> i32 {
    for e in errs {
        con.error(e);
    }
    1
}

/// Prints a line per call; 5 when a call gave something else.
fn replay(con: &Console, a: &ReplayArgs) -> i32 {
    let run = match run_folder(a.run.as_ref()) {
        Ok(r) => r,
        Err(e) => return fail(con, &[e]),
    };
    let opts = tools::ReplayOptions {
        stage: a.stage.clone(),
        call: a.call,
        extra: from_here(&a.module_dir),
        project: a.project.clone(),
    };
    let r = match tools::replay(&run, &opts) {
        Ok(r) => r,
        Err(errs) => return fail(con, &errs),
    };
    let mut o = std::io::stdout().lock();
    for n in r.notes.iter().filter(|_| !con.json) {
        let _ = writeln!(o, "note: {n}");
    }
    let mut code = 0;
    for c in &r.calls {
        use tools::Outcome;
        let (short, lines) = match &c.outcome {
            Outcome::Same => ("same", vec![]),
            Outcome::Rounding(x) => ("same", vec![format!("up to rounding ({x:.0e})")]),
            Outcome::FailsAgain(_) => ("fails", vec!["as in the run".to_string()]),
            Outcome::Differs(l) => {
                code = 5;
                ("DIFFERS", l.clone())
            }
        };
        let k = &c.kept;
        let what = k.operation.as_deref().unwrap_or(&k.method);
        if con.json {
            let line = json!({"call": k.call, "module": k.module, "operation": what, "stage": k.stage, "outcome": short.to_lowercase(), "details": lines});
            let _ = writeln!(o, "{line}");
            continue;
        }
        let _ = write!(o, "{short:<8} call {:<5} {what} of {}", k.call, k.module);
        let _ = match lines.as_slice() {
            [] => writeln!(o),
            [one] => writeln!(o, ": {one}"),
            all => writeln!(o, ":\n           {}", all.join("\n           ")),
        };
        if let Outcome::FailsAgain(e) = &c.outcome {
            con.error(e);
        }
    }
    if !con.json {
        let bad = r.calls.iter();
        let bad = bad.filter(|c| matches!(c.outcome, tools::Outcome::Differs(_)));
        let _ = writeln!(o, "{} of {} calls differ", bad.count(), r.calls.len());
    }
    code
}

fn scope(s: &ScopeArgs) -> ModulesScope {
    ModulesScope {
        project: s.project.clone(),
        extra: from_here(&s.module_dir),
        isolated: false,
    }
}

/// `about`: what each does in place of its hash.
fn print_rows(con: &Console, rows: &[tools::ModuleRow], about: bool) {
    let mut o = std::io::stdout().lock();
    for r in rows {
        if con.json {
            let _ = writeln!(
                o,
                "{}",
                json!({"module": r.label, "type": r.module_type, "origin": r.origin, "path": r.root, "hash": r.hash, "lock": r.lock, "built": r.built, "description": r.description})
            );
        } else if about {
            let _ = writeln!(o, "{:<28} {}", r.label, r.description);
        } else {
            let _ = writeln!(
                o,
                "{:<28} {:<16} {:<8} {}  {}",
                r.label, r.module_type, r.origin, r.hash, r.lock
            );
        }
    }
    if rows.is_empty() && !con.json {
        let _ = writeln!(o, "no modules installed");
    }
}

fn print_operators(con: &Console, rows: &[tools::OperatorRow], class: &str) {
    let mut o = std::io::stdout().lock();
    let wide = |f: fn(&tools::OperatorRow) -> &str| {
        let all = rows.iter().map(|r| f(r).len());
        all.max().unwrap_or(0)
    };
    let (id, of) = (wide(|r| &r.id), wide(|r| &r.class));
    for r in rows {
        let _ = match con.json {
            true => writeln!(
                o,
                "{}",
                json!({"operator": r.id, "class": r.class, "usage": r.usage})
            ),
            false => writeln!(o, "{:id$}  {:of$}  {}", r.id, r.class, r.usage),
        };
    }
    if rows.is_empty() && !con.json {
        let _ = writeln!(
            o,
            "no installed module provides an operator of the class {class}"
        );
    }
}

fn modules(con: &Console, cmd: &ModulesCmd) -> i32 {
    match cmd {
        ModulesCmd::List {
            class: Some(class),
            scope: s,
            ..
        } => match tools::operators_list(&scope(s), class) {
            Ok(rows) => {
                print_operators(con, &rows, class);
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::List {
            module_type,
            class: None,
            hook,
            scope: s,
        } => match tools::modules_list(&scope(s), module_type.as_deref(), hook.as_deref()) {
            Ok(rows) => {
                print_rows(con, &rows, module_type.is_some() || hook.is_some());
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Show { id: None, scope: s } => match tools::modules_list(&scope(s), None, None)
        {
            Ok(rows) => {
                print_rows(con, &rows, false);
                if !con.json {
                    println!("\n`fem modules show <ID>` shows one of them.");
                }
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Show {
            id: Some(id),
            scope: s,
        } => match con.json {
            true => print_json(con, tools::module_json(&scope(s), id)),
            false => print_text(con, tools::module_text(&scope(s), id)),
        },
        ModulesCmd::Verify(s) => match tools::modules_verify(&scope(s)) {
            Ok(v) => verified(con, &v),
            Err(e) => fail(con, &e).max(1),
        },
        ModulesCmd::Trust { ids, scope: s } => match tools::modules_trust(&scope(s), ids) {
            Ok(all) => {
                for l in all {
                    println!("{l} may run on this computer");
                }
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Build { id, scope: s } => {
            match tools::modules_build(&scope(s), id, &|m| con.say(m)) {
                Ok((label, folder)) => {
                    println!("built and pinned {label}");
                    conform::basic(con, s, folder)
                }
                Err(e) => fail(con, &[e]),
            }
        }
        ModulesCmd::Lock { ids, scope: s } => match tools::modules_lock(&scope(s), ids) {
            Ok(p) => {
                for l in p {
                    println!("pinned {l}");
                }
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Add { path, scope: s } => {
            match tools::modules_add(&scope(s), path, &|m| con.say(m)) {
                Ok(l) => {
                    println!("added and pinned {l}");
                    conform::installed(con, s, &l)
                }
                Err(e) => fail(con, &[e]),
            }
        }
        ModulesCmd::Update {
            ids,
            allow,
            dry_run,
            scope: s,
        } => update(con, s, ids, *allow, *dry_run),
        ModulesCmd::Info { id, scope: s } => match con.json {
            true => print_json(con, tools::info_json(&scope(s), id)),
            false => print_text(con, tools::info_text(&scope(s), id)),
        },
        ModulesCmd::Attest {
            module,
            key,
            signer,
            new_key,
            scope: s,
        } => match tools::modules_attest(&scope(s), module, key, signer, *new_key) {
            Ok((path, public)) => {
                println!("wrote {}\npublic key {public}", path.display());
                0
            }
            Err(e) => fail(con, &[e]),
        },
        ModulesCmd::Diff { a, b } => match tools::modules_diff(a, b) {
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => fail(con, &[e]),
        },
    }
}

/// `fem modules verify`: the verdict is the last line.
fn verified(con: &Console, v: &tools::Verified) -> i32 {
    if !v.rows.is_empty() {
        print_rows(con, &v.rows, false);
    }
    if !v.errors.is_empty() {
        fail(con, &v.errors);
    }
    if con.json {
        println!(
            "{}",
            json!({"verified": v.ok(), "verdict": v.verdict(), "not_pinned": v.unpinned()})
        );
    } else {
        for r in v.rows.iter().filter(|r| !r.built.is_empty()) {
            println!(
                "{}: built here, not pinned: {}",
                r.label,
                r.built.join(", ")
            );
        }
        println!("{}", v.verdict());
        if !v.unpinned().is_empty() {
            println!("`fem modules lock` pins what is there now");
        }
    }
    i32::from(!v.ok())
}

/// `fem modules update`; the worst exit code of the tests.
fn update(con: &Console, s: &ScopeArgs, ids: &[String], allow: UpdateLevel, dry: bool) -> i32 {
    let level = match allow {
        UpdateLevel::Patch => fem_host::UpdatePolicy::Patch,
        UpdateLevel::Minor => fem_host::UpdatePolicy::Minor,
        UpdateLevel::Major => fem_host::UpdatePolicy::Major,
    };
    let all = match tools::modules_update(&scope(s), ids, level, dry, &|m| con.say(m)) {
        Ok(a) => a,
        Err(e) => return fail(con, &e),
    };
    let mut code = 0;
    for u in &all {
        if con.json {
            println!(
                "{}",
                json!({"module": u.id, "from": u.from, "to": u.to, "held_back": u.held_back, "needs": u.needs, "dry_run": dry})
            );
        } else {
            let what = match (&u.to, dry) {
                (Some(v), true) => format!("{} -> {v} is there", u.from),
                (Some(v), false) => format!("{} -> {v}", u.from),
                (None, _) if u.held_back.is_some() => format!("{} is the newest allowed", u.from),
                (None, _) => format!("{} is up to date", u.from),
            };
            let more = u.held_back.as_ref().zip(u.needs);
            let more = more.map(|(v, level)| format!(" ({v} needs --allow {level})"));
            println!("{} {what}{}", u.id, more.unwrap_or_default());
        }
        if let (Some(v), false) = (&u.to, dry) {
            code = code.max(conform::installed(con, s, &format!("{}@{v}", u.id)));
        }
    }
    if all.is_empty() && !con.json {
        println!("no modules in modules.lock to update");
    }
    code
}

/// Writes to stdout; a reader that stops early (`| head`) is no error.
fn out(text: &str) {
    let _ = std::io::stdout().lock().write_all(text.as_bytes());
}

fn print_text(con: &Console, r: Result<String, ErrorObject>) -> i32 {
    match r {
        Ok(t) => {
            out(&t);
            0
        }
        Err(e) => fail(con, &[e]),
    }
}

/// `fem view`: starts ParaView with what the writer made.
#[allow(clippy::result_large_err)] // the usual error object, once per command
fn view(con: &Console, a: &ViewArgs) -> i32 {
    let ready = run_folder(a.folder.run.as_ref()).and_then(|r| {
        let files = tools::view_files(&r)?;
        let args: Vec<std::ffi::OsString> = match &a.warp {
            None => files.into_iter().map(Into::into).collect(),
            Some(field) => {
                let script = tools::warp_script(&r, &files, field, a.scale.unwrap_or(1.0))?;
                let mut arg = std::ffi::OsString::from("--script=");
                arg.push(script);
                vec![arg]
            }
        };
        let exe = std::env::var_os("FEM_PARAVIEW").unwrap_or_else(|| "paraview".into());
        let started = std::process::Command::new(&exe).args(&args).spawn();
        started.map_err(|e| {
            ErrorObject::new(
                fem_ids::codes::PLAN_PROBLEM,
                format!("could not start {}: {e}", exe.to_string_lossy()),
            )
            .with_hint("install ParaView or set FEM_PARAVIEW to its program")
        })
    });
    match ready {
        Ok(_) => 0,
        Err(e) => fail(con, &[e]),
    }
}

/// The problem file of a command that got none: `./problem.toml`, or the
/// only one a folder below. Else what was looked for.
fn default_problem() -> Result<PathBuf, String> {
    let name = "problem.toml";
    let here = PathBuf::from(name);
    if here.exists() {
        return Ok(here);
    }
    let folders = std::fs::read_dir(".").into_iter().flatten().flatten();
    let mut below: Vec<PathBuf> = folders
        .map(|e| PathBuf::from(e.file_name()).join(name))
        .filter(|p| p.is_file())
        .collect();
    below.sort();
    match below.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err("there is no ./problem.toml and none in a folder below".into()),
        [a, b, ..] => Err(format!(
            "there is no ./problem.toml, but {} below ({}, {}{})",
            below.len(),
            a.display(),
            b.display(),
            if below.len() > 2 { ", ..." } else { "" }
        )),
    }
}

/// `fem keys`: with the problem file, if there is one, read as `fem check`
/// reads it.
fn keys(
    con: &Console,
    table: Option<&str>,
    problem: Option<&PathBuf>,
    set: &[String],
    use_: Option<&str>,
    s: &ScopeArgs,
) -> i32 {
    if let (Some(u), None) = (use_, table) {
        let m = format!("--use {u} chooses the module of a table, and no table is named");
        let e = ErrorObject::new(fem_ids::codes::PLAN_PROBLEM, m);
        return fail(
            con,
            &[e.with_hint(format!("for example: fem keys mesher --use {u}"))],
        );
    }
    let (file, missing) = match (problem, table) {
        (Some(p), _) => (Some(p.clone()), None),
        // The list of tables is the same for every problem.
        (None, None) => (None, None),
        (None, Some(_)) => match default_problem() {
            Ok(p) => (Some(p), None),
            Err(why) => (None, Some(why)),
        },
    };
    if let Some(p) = file
        .as_ref()
        .filter(|p| problem.is_none() && p.components().count() > 1)
    {
        eprintln!(
            "reading {}, the only problem file below this folder",
            p.display()
        );
    }
    if file.is_none() && table.is_some() && !set.is_empty() {
        let e = ErrorObject::new(
            fem_ids::codes::PLAN_FILE,
            missing.unwrap_or_default() + ", so --set has nothing to change",
        );
        return fail(con, &[e.with_hint("name the file: --problem <FILE>")]);
    }
    let doc = match &file {
        None => None,
        Some(p) => match fem_exec::merged(p, set) {
            Ok(doc) => Some(doc),
            Err(d) => {
                // What the file does not change can still be shown.
                if let (false, Ok(text)) = (con.json, tools::keys(table)) {
                    println!("{text}");
                }
                con.findings(&d);
                return fem_exec::Status::PlanFailed.exit_code();
            }
        },
    };
    let name = file.as_ref().map(|p| p.display().to_string());
    let q = tools::KeysQuery {
        problem: doc.as_ref().zip(name.as_deref()),
        use_,
        missing: missing.as_deref(),
    };
    // The modules of the project the file belongs to, as `fem check` has it.
    let mut scope = scope(s);
    if let (true, Some(p)) = (s.project.as_os_str() == ".", &file) {
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            scope.project = dir.to_path_buf();
        }
    }
    print_text(con, tools::keys_resolved(&scope, table, &q))
}

fn print_json(con: &Console, r: Result<serde_json::Value, ErrorObject>) -> i32 {
    print_text(con, r.map(|v| format!("{v}\n")))
}

fn explain(con: &Console, a: &ExplainArgs) -> i32 {
    let Some(code) = &a.code else {
        for (code, level, meaning) in tools::all_codes() {
            out(&match con.json {
                true => format!(
                    "{}\n",
                    json!({"code": code, "level": level, "meaning": meaning})
                ),
                false => format!("{code:<30} {level:<8} {meaning}\n"),
            });
        }
        return 0;
    };
    match con.json {
        true => print_json(con, tools::explain_json(&scope(&a.scope), code)),
        false => print_text(con, tools::explain(&scope(&a.scope), code)),
    }
}

/// Exit code 1 when something that every problem needs is not there.
fn doctor(con: &Console, s: &ScopeArgs) -> i32 {
    let all = tools::doctor(&scope(s));
    for f in &all {
        if con.json {
            let line =
                json!({"what": f.what, "health": f.health.name(), "found": f.found, "fix": f.fix});
            println!("{line}");
            continue;
        }
        println!("{:<10}{:<12}{}", f.health.name(), f.what, f.found);
        if !f.fix.is_empty() {
            println!("{:<22}fix: {}", "", f.fix);
        }
    }
    let bad = all.iter().any(|f| f.health == tools::Health::Bad);
    if !con.json {
        println!(
            "{}",
            match bad {
                true => "problems cannot run yet: see the lines marked BAD",
                false => {
                    "ready to run problems\n(this looks at the installation, not at a problem file: `fem check <FILE>` does that)"
                }
            }
        );
    }
    i32::from(bad)
}

fn schema(con: &Console, a: &SchemaArgs) -> i32 {
    if let Some(dir) = &a.project {
        let s = ModulesScope {
            project: dir.clone().unwrap_or_else(|| ".".into()),
            extra: from_here(&a.module_dir),
            isolated: false,
        };
        return match tools::write_project_schema(&s) {
            Ok(p) => {
                println!("wrote {}", p.display());
                0
            }
            Err(e) => fail(con, &e),
        };
    }
    if let Some(dir) = &a.out {
        return match tools::write_schemas(dir) {
            Ok(n) => {
                println!("wrote {n} schema files under {}", dir.display());
                0
            }
            Err(e) => fail(con, &[e]),
        };
    }
    let files = tools::schema_files();
    match &a.name {
        None => {
            for (p, _) in &files {
                println!("{p}");
            }
            0
        }
        Some(n) => {
            let hits: Vec<_> = files
                .iter()
                .filter(|(p, _)| p == n || p.starts_with(&format!("{n}/")))
                .collect();
            match hits.as_slice() {
                [(_, text)] => {
                    print!("{text}");
                    0
                }
                [] => fail(
                    con,
                    &[ErrorObject::new(
                        fem_ids::codes::PLAN_PROBLEM,
                        format!("no schema {n:?}; `fem schema` lists them"),
                    )],
                ),
                many => {
                    for (p, _) in many {
                        println!("{p}");
                    }
                    0
                }
            }
        }
    }
}

/// The exit code of a command line that cannot be read (EX_USAGE).
const USAGE: i32 = 64;

/// The project folder a command was given or takes.
fn project_of(cmd: &Command) -> Option<&Path> {
    use ModulesCmd as M;
    let scope = match cmd {
        Command::Run(a) => return a.plan.project.as_deref(),
        Command::Check(a) => return a.plan.project.as_deref(),
        Command::Replay(a) => return a.project.as_deref(),
        Command::Schema(a) => return a.project.as_ref()?.as_deref(),
        Command::Cache(CacheCmd::Clear { project }) => return Some(project),
        Command::Modules(m) => match m {
            M::Verify(scope)
            | M::List { scope, .. }
            | M::Show { scope, .. }
            | M::Trust { scope, .. }
            | M::Build { scope, .. }
            | M::Lock { scope, .. }
            | M::Add { scope, .. }
            | M::Update { scope, .. }
            | M::Info { scope, .. }
            | M::Attest { scope, .. } => scope,
            M::Diff { .. } => return None,
        },
        Command::Conform(a) => &a.scope,
        Command::Test(a) => &a.scope,
        Command::Bench(a) => &a.scope,
        Command::Explain(a) => &a.scope,
        Command::Services { scope, .. } | Command::Keys { scope, .. } => scope,
        Command::Doctor(scope) => scope,
        Command::New(_)
        | Command::View(_)
        | Command::Report(_)
        | Command::Diagnose(_)
        | Command::Version => return None,
    };
    Some(&scope.project)
}

#[allow(clippy::result_large_err)] // the usual error object, once per command
fn main() {
    let cli = Cli::try_parse().unwrap_or_else(|e| {
        let _ = e.print();
        // --help and --version come this way too.
        quit(if e.exit_code() == 0 { 0 } else { USAGE })
    });
    let con = Console::new(&cli.common);
    if let Some(p) = project_of(&cli.cmd).filter(|p| !p.is_dir()) {
        let m = format!("there is no project folder {}", p.display());
        let e = ErrorObject::new(fem_ids::codes::PLAN_FILE, m);
        quit(fail(&con, &[e.with_hint("check the path after --project")]));
    }
    if matches!(cli.cmd, Command::Run(_) | Command::Check(_)) {
        // They catch what goes wrong in the kernel and say it themselves.
        fem_exec::quiet_panics();
    }
    let code = match &cli.cmd {
        Command::Run(a) => {
            // An empty path stands for the latest run.
            let resume = a.resume.as_ref().map(|r| r.clone().unwrap_or_default());
            plan(&con, &a.plan, Some(a), resume, false)
        }
        Command::Check(a) if a.expanded => match fem_exec::expanded(&a.plan.problem, &a.plan.set) {
            Ok(text) => {
                out(&text);
                0
            }
            Err(d) => {
                con.findings(&d);
                1
            }
        },
        Command::Check(a) => plan(&con, &a.plan, None, None, true),
        Command::View(a) => view(&con, a),
        Command::Modules(m) => modules(&con, m),
        Command::New(a) => match (&a.what, &a.module) {
            (Some(NewCmd::Problem(p)), _) => new::problem(&con, p),
            (None, Some(m)) => new::module(&con, m),
            (None, None) => unreachable!("clap asks for one of them"),
        },
        Command::Conform(a) => conform::conform(&con, a),
        Command::Test(a) => conform::test_module(&con, a),
        Command::Schema(a) => schema(&con, a),
        Command::Bench(a) => conform::bench(&con, a),
        Command::Services { name, scope: s } => match con.json {
            true => match tools::services_json(&scope(s), name.as_deref()) {
                Ok(all) => {
                    all.iter().for_each(|s| out(&format!("{s}\n")));
                    0
                }
                Err(e) => fail(&con, &[e]),
            },
            false => print_text(&con, tools::services_text(&scope(s), name.as_deref())),
        },
        Command::Cache(CacheCmd::Clear { project }) => match tools::cache_clear(project) {
            Ok(c) => {
                let mib = c.bytes as f64 / 1048576.0;
                match con.json {
                    true => println!("{}", json!({"files": c.files, "bytes": c.bytes})),
                    false => println!(
                        "{}: {} files, {mib:.1} MiB removed",
                        c.dir.display(),
                        c.files
                    ),
                }
                0
            }
            Err(e) => fail(&con, &[e]),
        },
        Command::Report(a) => match run_folder(a.run.as_ref()).and_then(|r| tools::report_text(&r))
        {
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => fail(&con, &[e]),
        },
        Command::Diagnose(a) => {
            match last_attempt(a.run.as_ref()).and_then(|r| tools::diagnose(&r).map(|d| (d, r))) {
                Ok((d, _)) if con.json => {
                    println!("{}", d.json());
                    0
                }
                Ok((d, r)) => {
                    print!("{}", d.text(&r));
                    0
                }
                Err(e) => fail(&con, &[e]),
            }
        }
        Command::Replay(a) => replay(&con, a),
        Command::Explain(a) => explain(&con, a),
        Command::Keys {
            table,
            problem,
            set,
            use_,
            scope: s,
        } => match con.json {
            true => print_json(&con, tools::keys_json(table.as_deref())),
            false => keys(
                &con,
                table.as_deref(),
                problem.as_ref(),
                set,
                use_.as_deref(),
                s,
            ),
        },
        Command::Doctor(a) => doctor(&con, a),
        Command::Version => {
            for (k, v) in tools::versions() {
                if con.json {
                    println!("{}", json!({k: v}));
                } else {
                    println!("{k:<11}{v}");
                }
            }
            0
        }
    };
    quit(code);
}

#[cfg(test)]
mod tests {
    use super::parse_size;

    #[test]
    fn sizes() {
        assert_eq!(parse_size("512"), Ok(512));
        assert_eq!(parse_size("64K"), Ok(64 << 10));
        assert_eq!(parse_size("32G"), Ok(32 << 30));
        assert_eq!(parse_size("1.5GiB"), Ok(3 << 29));
        assert!(parse_size("3X").is_err());
        assert!(parse_size("-1").is_err());
    }

    /// `TOP_HELP` lists the commands by hand, in groups: each command must be
    /// in it once, and nothing else.
    #[test]
    fn top_help_names_every_command() {
        use super::{Cli, TOP_HELP};
        use clap::CommandFactory;
        let listed: Vec<&str> = TOP_HELP
            .lines()
            .filter(|l| l.starts_with("  ") && !l.starts_with("  fem "))
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        let mut want: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|c| c.get_name().to_string())
            .collect();
        want.push("help".into());
        for name in &want {
            let n = listed.iter().filter(|l| **l == name.as_str()).count();
            assert_eq!(n, 1, "`{name}` is listed {n} times in TOP_HELP");
        }
        for l in &listed {
            assert!(
                want.iter().any(|w| w == l),
                "TOP_HELP lists `{l}`, which is no command"
            );
        }
    }
}
