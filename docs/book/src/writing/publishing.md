# Publishing a module

A module is a folder, so a git repository is all it takes:

1. Pass `fem conform . --level strict` and look at `fem test --examples .`.
2. Set `version` in `fem-module.toml`. Versions follow [semver](https://semver.org): others
   ask for `^1.2` and trust that 1.3 still works for them.
3. Give it a licence: `license` in the manifest is an SPDX name such as `Apache-2.0`.
4. Commit, tag and push: `git tag v1.2.0 && git push --tags`.

A C++ module can come as source: when a file that `[[entry.driver]]` names is missing and there is
a `CMakeLists.txt`, `fem modules add` builds and installs it with CMake. It needs the
[C++ SDK](../start/install.md#the-c-sdk) on that machine, and runs the build script of the
module. A compiled module without source must bring libraries for each platform;
`[[entry.driver]]` can list several.

## Using one

In the project folder:

```sh
fem modules add git+https://example.org/mylab/my_solver@v1.2.0
```

copies the module to `modules/`, runs the basic tests and writes to `modules.lock`: the
version, the commit, a hash of every file and the result of the tests. Commit that file, and
everybody who runs the project uses the same modules, or hears that they do not.

What `fem modules add` builds is not part of the hash, because two compilers do not give the
same bytes: the lock of a module with source is the same on every machine. The hashes of the
built files are kept next to them, in `.fem/build.json` of the module's folder, and a built file
that somebody changes no longer matches the lock. Only the files that the manifest names and the
shared libraries beside them can be left out like this, and `fem modules verify` lists them as
"built here, not pinned". When the project has `modules/` without the built files,
`fem modules add` with the same source builds them again.

After a change of the source, the library that is there is the old one. Such a module does not run
(`host.build_stale`) until `fem modules build <id>` has built it again; that pins and tests it too.

Python keeps what it compiles in `~/.fem/pycache` and not in the module's folder, where the hash
would leave it out. A `library` in the manifest has to lie in the module's folder.

| Command | |
|---|---|
| `fem modules list` | what is installed, and whether it matches the lock |
| `fem modules verify` | fails when something changed or is not pinned |
| `fem modules lock` | pins what is there now |
| `fem modules trust <id>` | lets a module that came with a project run on this computer |
| `fem modules build <id>` | builds a C++ module again after a change of its source |
| `fem modules diff <a> <b>` | what differs between two copies |

### A project from somebody else

A module from somebody else is a program that runs with your rights. The tests check that it
works, not that it means well. So a project with modules in it is a program too, and `fem check` starts
its modules as much as `fem run` does.

Its `modules.lock` says that the modules passed the tests, but whoever made the project wrote that
file. Your computer has its own list, `~/.fem/known-modules`, with the hash of every content that was tested or
accepted on it. When a project brings a module that is not there, `fem check` and `fem run` stop:

```text
error[host.not_trusted]: this project brings 1 module that has not run here: mylab.my_solver
```

Look where the module is from and what is in its folder, then accept it:

```sh
fem modules trust mylab.my_solver
```

`fem conform` and `fem modules add` put a module on the list when it passes, and so does a
[signed result](#a-signed-test-result) that you trust. The kernel's own modules are never asked about, nor is
a module that you run with `--dev`. When a file of the module changes, it is another content and
the question comes again. A script that sets up a computer, such as a CI job, calls
`fem modules trust` or `fem conform` after the checkout.

### One version, one content

The same file remembers which content a version had when it was first added. `fem modules add`
refuses other files under the same id and version (`registry.version_reused`): raise the version when
you publish a change. While you work on a module, do not add it after every change. Run it from
its own folder with `fem run problem.toml --module-dir ../my_solver --dev`. `fem modules add` with
`--module-dir` naming that folder adds it whatever the version.

## A signed test result

Whoever adds a module runs its basic tests. When they trust you, they can take over your result, the
strict one too:

```sh
fem conform . --level strict
fem modules attest . --key ~/mylab.key --signer "My lab" --new-key
```

The first call with `--new-key` makes the key and prints the public one; keep the file to yourself. The
signature goes into `attestation.json` in the module's folder, for exactly the files that are there now,
so sign last. The others write your public key to a file in their home folder,
`~/.fem/trusted-signers.toml`:

```toml
[signers]
"My lab" = "<the public key>"
```

From then on `fem modules add` takes your result over and notes in `modules.lock` who signed it. A
signature that does not fit the files is an error; one by somebody unknown changes nothing, and the
tests run as always.

## Names

The part before the dot is the publisher, for example your group. `fem.` and `ext.` are
reserved.
