# Building from source

You need the .NET SDK pinned in `global.json`.

    dotnet build -c Release
    dotnet test --solution OneNlp.slnx -c Release --no-build

Build output goes to `artifacts/` in the repository (ignored by git). Set `ONENLP_ARTIFACTS` to a directory to put it elsewhere; each checkout gets its own folder under it. Machine-specific MSBuild overrides can go in an ignored `Directory.Build.local.props`. Weights are not in git: the model projects embed them from a directory named by an environment variable (for example `ONENLP_ENGLISH_WEIGHTS`) and check each file against a committed hash; see each project's `PROVENANCE.md`.

The NativeAOT smoke app is `tests/OneNlp.AotSmoke`; publish it with `dotnet publish tests/OneNlp.AotSmoke -c Release -r <rid>` (it needs a native C linker: on Linux clang by default, or gcc with `-p:CppCompilerAndLinker=gcc`, and the zlib development package). Run the samples with `dotnet run --project samples/OneNlp.Samples -- all <path to a tokenizer.json>`.

## Layout

- `src/`: the packages (`OneNlp`, `OneNlp.Neural`, one project per model package).
- `recipes/`: the training recipes; each is a small console project over the public `Train` API, with its data manifest, provenance and results.
- `samples/`: the code shown in the docs.
- `tests/`, `bench/`, `fuzz/`: tests, the AOT smoke app, benchmarks and fuzz targets.
- `tools/`: scripts for data, oracles and evaluation ([tools/README.md](../tools/README.md)).
- `docs/`: behaviour written down.

