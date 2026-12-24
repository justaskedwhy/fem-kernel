//! `fem`: the command line entry point of the FEM kernel (layer L5, LLD 14).
//!
//! It parses the command line, installs the log subscriber at the path
//! fem-exec gives it (D-061), calls fem-exec, fem-tools or fem-conform and
//! turns the outcome into output and an exit code. It holds no logic of its own.
//!
//! Exit codes (D-092, L-54): 0 success, 1 plan errors (nothing ran), 2 the
//! kernel failed, 3 a module failed or crashed, 4 out of the memory
//! budget, 5 an `[expect]` check did not hold, 130 interrupted.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

mod conform;

use clap::{Args, Parser, Subcommand, ValueEnum};
use fem_exec::{Outcome, PlanOptions, Session, Status};
use fem_schema::ErrorObject;
use fem_tools::scaffold::{Language, NewModule, new_module};
use fem_tools::{self as tools, ModulesScope};
use serde_json::{Value, json};

#[derive(Parser, Debug)]
#[command(
    name = "fem",
    version,
    about = "The FEM kernel: plan and run finite element problems built from modules"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args, Debug)]
struct CommonArgs {
    /// Console output format: compiler-style text, or JSON lines for
    /// scripts and CI.
    #[arg(long, global = true, value_enum, default_value_t = LogFormat::Pretty)]
    log: LogFormat,
    /// More console output: the log too (-v info, -vv debug, -vvv trace).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    /// Less console output (-q errors only, -qq nothing but the result).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    quiet: u8,
    /// Colors on the console.
    #[arg(long, global = true, value_enum, default_value_t = ColorWhen::Auto)]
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
    Run(RunArgs),
    /// Dry run: load, resolve, lower, check and plan, then stop (D-091).
    Check(PlanArgs),
    /// Open a run's VTKHDF output in ParaView (D-084).
    View(RunFolderArg),
    /// Installed modules and modules.lock (D-016, D-087, D-105).
    #[command(subcommand)]
    Modules(ModulesCmd),
    /// Start a module: a small working project with a test, from the
    /// templates of an SDK.
    New(NewArgs),
    /// Test a module against its interface (D-050, D-116).
    Conform(conform::ConformArgs),
    /// Test a module the way its CI does: the conformance tests, or the
    /// standard examples with the module in them (D-050, D-104).
    Test(conform::TestArgs),
    /// Export the JSON Schemas and interface descriptors (editors, SDKs).
    Schema(SchemaArgs),
    /// Print a run's report in readable form.
    Report(RunFolderArg),
    /// Kernel, protocol, PXF, ABI and schema versions.
    Version,
}

#[derive(Args, Debug)]
struct PlanArgs {
    /// The problem file.
    problem: PathBuf,
    /// Name of the run folder under runs/ (default: a time stamp).
    #[arg(long)]
    out: Option<String>,
    /// Memory budget, e.g. 32G, 512M or a byte count (default 60% of RAM).
    #[arg(long, value_parser = parse_size)]
    mem: Option<u64>,
    /// Worker threads (default: physical cores minus one).
    #[arg(long)]
    threads: Option<usize>,
    /// Bit-identical results for any thread count (D-054).
    #[arg(long)]
    deterministic: bool,
    /// Development mode: run modules that are not pinned or conformance
    /// checked, with a warning.
    #[arg(long)]
    dev: bool,
    /// Override a problem-file value: --set time.dt0="0.1 s" (D-104).
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR")]
    module_dir: Vec<PathBuf>,
    /// Plan warnings fail the plan (D-106).
    #[arg(long)]
    deny_warnings: bool,
    /// Project folder (default: the problem file's folder).
    #[arg(long)]
    project: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct RunFolderArg {
    /// The run folder (runs/<name>).
    run: PathBuf,
}

#[derive(Subcommand, Debug)]
enum ModulesCmd {
    /// List installed modules with their lock state.
    List(ScopeArgs),
    /// Check installed modules against modules.lock.
    Verify(ScopeArgs),
    /// Pin the installed versions and hashes in modules.lock.
    Lock {
        /// Only these module ids (default: all).
        ids: Vec<String>,
        #[command(flatten)]
        scope: ScopeArgs,
    },
    /// Copy a module folder into the project's modules/, pin it and run the
    /// basic conformance tests.
    Add {
        /// The module folder, or a repository: git+https://host/repo@tag.
        path: String,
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

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    plan: PlanArgs,
    /// Go on from the last checkpoint of an earlier run: its name under
    /// runs/ or its folder (default: the latest run of this problem that has
    /// one). The results go to a new run folder.
    #[arg(long, value_name = "RUN")]
    resume: Option<Option<PathBuf>>,
}

#[derive(Args, Debug)]
struct ScopeArgs {
    /// Project folder (default: the current folder).
    #[arg(long, default_value = ".")]
    project: PathBuf,
    /// Extra folder to search for modules first.
    #[arg(long = "module-dir", value_name = "DIR")]
    module_dir: Vec<PathBuf>,
}

#[derive(Args, Debug)]
struct NewArgs {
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

/// What the console shows.
struct Console {
    json: bool,
    level: i8,
    color: bool,
}

impl Console {
    fn new(c: &CommonArgs) -> Console {
        let color = match c.color {
            ColorWhen::Always => true,
            ColorWhen::Never => false,
            ColorWhen::Auto => {
                std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
            }
        };
        Console {
            json: c.log == LogFormat::Json,
            level: c.verbose as i8 - c.quiet as i8,
            color,
        }
    }

    /// Prints a JSON line (json mode) or text to stderr.
    fn diag(&self, text: &str, line: Value) {
        if self.level <= -2 {
            return;
        }
        if self.json {
            eprintln!("{line}");
        } else if !text.is_empty() {
            eprint!("{text}");
            if !text.ends_with('\n') {
                eprintln!();
            }
        }
    }

    fn error(&self, e: &ErrorObject) {
        let mut text = format!("error[{}]: {}\n", e.code.as_str(), e.message);
        // The code of the first of the errors that led to this one.
        let mut first = e;
        while let Some(c) = &first.cause {
            first = c;
        }
        let cause = e.cause.is_some().then(|| first.code.as_str());
        if let Some(h) = &e.hint {
            text.push_str(&format!("  help: {h}\n"));
        }
        self.diag(
            &text,
            json!({"severity": "error", "code": e.code.as_str(), "message": e.message, "help": e.hint, "cause": cause}),
        );
    }
}

/// Installs the log subscriber (D-061): every event as a JSON line in the
/// run folder's log, and on the console as the -v / -q level asks.
fn install_log(path: &std::path::Path, con: &Console) {
    use tracing_subscriber::Layer;
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::layer::SubscriberExt;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok();
    let file_level = if con.level >= 2 {
        LevelFilter::TRACE
    } else {
        LevelFilter::DEBUG
    };
    let file_layer = file.map(|f| {
        tracing_subscriber::fmt::layer()
            .json()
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

/// Ctrl-C (L-52): the first asks for a graceful stop (finish the step,
/// checkpoint, report), the second for an immediate one (stop after the
/// current call, report what is known); a third ends the process.
fn install_ctrl_c(cancel: Arc<AtomicU8>) {
    use signal_hook::consts::{SIGINT, SIGTERM};
    let Ok(mut signals) = signal_hook::iterator::Signals::new([SIGINT, SIGTERM]) else {
        return;
    };
    std::thread::spawn(move || {
        let mut n = 0u8;
        for _ in signals.forever() {
            n = n.saturating_add(1);
            match n {
                1 => eprintln!(
                    "\ninterrupt: finishing the current step, then stopping (Ctrl-C again to stop now)"
                ),
                2 => eprintln!("\ninterrupt: stopping the running call"),
                _ => std::process::exit(130),
            }
            cancel.store(n.min(2), Ordering::SeqCst);
        }
    });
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
    o.module_dirs = a.module_dir.clone();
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

fn print_outcome(con: &Console, out: &Outcome) {
    if con.json {
        for l in out.diags.json_lines() {
            con.diag("", l);
        }
        for e in &out.errors {
            con.error(e);
        }
    } else {
        let mut text = String::new();
        if !out.diags.list.0.is_empty() {
            text.push_str(&out.diags.render());
        }
        con.diag(&text, Value::Null);
        for e in &out.errors {
            con.error(e);
        }
    }
    let dir = out
        .run_dir
        .as_ref()
        .map(|d| d.display().to_string())
        .unwrap_or_default();
    let summary = match out.status {
        Status::Planned => format!("plan ok: {dir}"),
        Status::Ok => format!(
            "run ok: {} steps, {} outputs: {dir}",
            out.steps,
            out.outputs.len()
        ),
        s => format!("{}: {dir}", s.name()),
    };
    if con.json {
        println!(
            "{}",
            json!({"status": out.status.name(), "exit_code": out.status.exit_code(), "run_dir": dir, "steps": out.steps, "outputs": out.outputs.len(), "validated": out.unverified.is_empty(), "expect": out.expect.iter().map(|r| r.to_json()).collect::<Vec<_>>()})
        );
    } else if con.level > -2 {
        for r in &out.expect {
            println!("expect {r}");
        }
        if !out.unverified.is_empty() {
            println!(
                "unverified results (dev mode), from: {}",
                out.unverified.join(", ")
            );
        }
        // Last, for scripts: the run folder ends it.
        println!("{summary}");
    }
}

fn plan(con: &Console, a: &PlanArgs, resume: Option<PathBuf>, dry: bool) -> i32 {
    let cancel = Arc::new(AtomicU8::new(0));
    if !dry {
        install_ctrl_c(cancel.clone());
    }
    let mut opts = plan_options(a, Some(cancel));
    opts.resume = resume;
    let session = match Session::open(opts) {
        Ok(s) => s,
        Err(out) => {
            print_outcome(con, &out);
            return out.status.exit_code();
        }
    };
    install_log(&session.log_path(), con);
    tracing::info!(problem = %a.problem.display(), dry_run = dry, "fem start");
    let out = if dry { session.check() } else { session.run() };
    tracing::info!(status = out.status.name(), "fem end");
    print_outcome(con, &out);
    out.status.exit_code()
}

fn fail(con: &Console, errs: &[ErrorObject]) -> i32 {
    for e in errs {
        con.error(e);
    }
    1
}

fn scope(s: &ScopeArgs) -> ModulesScope {
    ModulesScope {
        project: s.project.clone(),
        extra: s.module_dir.clone(),
        isolated: false,
    }
}

fn print_rows(con: &Console, rows: &[tools::ModuleRow]) {
    let mut o = std::io::stdout().lock();
    for r in rows {
        if con.json {
            let _ = writeln!(
                o,
                "{}",
                json!({"module": r.label, "type": r.module_type, "origin": r.origin, "path": r.root, "hash": r.hash, "lock": r.lock})
            );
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

fn modules(con: &Console, cmd: &ModulesCmd) -> i32 {
    match cmd {
        ModulesCmd::List(s) => match tools::modules_list(&scope(s)) {
            Ok(rows) => {
                print_rows(con, &rows);
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Verify(s) => match tools::modules_verify(&scope(s)) {
            Ok(rows) => {
                print_rows(con, &rows);
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Lock { ids, scope: s } => match tools::modules_lock(&scope(s), ids) {
            Ok(p) => {
                for l in p {
                    println!("pinned {l}");
                }
                0
            }
            Err(e) => fail(con, &e),
        },
        ModulesCmd::Add { path, scope: s } => match tools::modules_add(&scope(s), path) {
            Ok(l) => {
                println!("added and pinned {l}");
                conform::installed(con, s, &l)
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

fn schema(con: &Console, a: &SchemaArgs) -> i32 {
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

fn main() {
    let cli = Cli::parse();
    let con = Console::new(&cli.common);
    let code = match &cli.cmd {
        Command::Run(a) => {
            // An empty path stands for the latest run.
            let resume = a.resume.as_ref().map(|r| r.clone().unwrap_or_default());
            plan(&con, &a.plan, resume, false)
        }
        Command::Check(a) => plan(&con, a, None, true),
        Command::View(a) => match tools::view_files(&a.run) {
            Ok(files) => {
                let exe = std::env::var_os("FEM_PARAVIEW").unwrap_or_else(|| "paraview".into());
                match std::process::Command::new(&exe).args(&files).spawn() {
                    Ok(_) => 0,
                    Err(e) => {
                        con.error(
                            &ErrorObject::new(
                                fem_ids::codes::PLAN_PROBLEM,
                                format!("could not start {}: {e}", exe.to_string_lossy()),
                            )
                            .with_hint("install ParaView or set FEM_PARAVIEW to its program"),
                        );
                        1
                    }
                }
            }
            Err(e) => fail(&con, &[e]),
        },
        Command::Modules(m) => modules(&con, m),
        Command::New(a) => {
            let new = NewModule {
                language: match a.lang {
                    Lang::Python => Language::Python,
                    Lang::Cpp => Language::Cpp,
                },
                module_type: a.module_type.clone(),
                id: a.id.clone(),
                out: a.out.clone(),
                templates: a.templates.clone(),
            };
            match new_module(&new) {
                Ok(dir) => {
                    println!("made {}; its README.md says how to go on", dir.display());
                    0
                }
                Err(e) => fail(&con, &[e]),
            }
        }
        Command::Conform(a) => conform::conform(&con, a),
        Command::Test(a) => conform::test_module(&con, a),
        Command::Schema(a) => schema(&con, a),
        Command::Report(a) => match tools::report_text(&a.run) {
            Ok(t) => {
                print!("{t}");
                0
            }
            Err(e) => fail(&con, &[e]),
        },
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
    std::process::exit(code);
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
}
