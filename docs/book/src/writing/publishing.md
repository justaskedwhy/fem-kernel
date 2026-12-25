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
that somebody changes no longer matches the lock. When the project has `modules/` without the
built files, `fem modules add` with the same source builds them again.

| Command | |
|---|---|
| `fem modules list` | what is installed, and whether it matches the lock |
| `fem modules verify` | fails when something changed |
| `fem modules lock` | pins what is there now |
| `fem modules diff <a> <b>` | what differs between two copies |

A module from somebody else is a program that runs with your rights. The tests check that it
works, not that it means well.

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
