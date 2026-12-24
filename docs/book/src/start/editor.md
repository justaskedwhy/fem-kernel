# Completion in your editor

An editor can complete the keys of a problem file, show what they mean and underline mistakes
while you type. It needs a schema, which the kernel writes:

```sh
fem schema --project
```

writes `.fem/problem.schema.json` for the current folder. It knows the problem file and also the
params and geometries of every module that is installed, so run it again after
`fem modules add`. `fem new problem` has done it for you.

The first line of the problem file tells the editor where the schema is:

```toml
#:schema ./.fem/problem.schema.json
schema = "fem.problem/1.0"
```

The path counts from the problem file.

| Editor | |
|---|---|
| VS Code | install the extension [Even Better TOML](https://marketplace.visualstudio.com/items?itemName=tamasfe.even-better-toml); it reads the line by itself |
| Neovim, Helix, Emacs, ... | set up [taplo](https://taplo.tamasfe.dev) as the language server for TOML: `taplo lsp stdio` |

Now `Ctrl-Space` under `[time]` lists its keys, after `use = ` the installed modules, and inside
`params = { }` the params of the modules that fit there. Hovering over a key shows its text.

A file with an `include` looks incomplete to the editor, because it reads that one file: leave
out the `#:schema` line there. `fem check` puts the files together first.

The editor sees shapes and names only. `fem check` finds the rest: units, tags of the mesh,
fields and equations that do not fit together.

For a module, the schema of its manifest helps in the same way:

```sh
fem schema manifest > .fem-manifest.schema.json
```

with `#:schema ./.fem-manifest.schema.json` at the top of `fem-module.toml`.
