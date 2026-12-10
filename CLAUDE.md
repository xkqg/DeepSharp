# Project rules — see CONTRIBUTING.md

- All contributor rules live in [**CONTRIBUTING.md**](CONTRIBUTING.md): a failing test before the code, zero warnings, the coverage gate, class naming, the version being handed out rather than invented, the documentation sweep, the commit style. Read it before any commit.
- Design decisions and what is deliberately absent: [**ARCHITECTURE.md**](ARCHITECTURE.md). Read it before changing a shape of the code rather than a line of it.

## Memory

- `.mcp.json` makes `memory_recall` available over the shared fleet canon store and the `c--Ait-DeepSharp` project store.
- Begin a new strand with the auto-loaded local `MEMORY.md`; use recall to locate relevant project history or a general engineering rule not in that index.
- Read the recalled file, then verify against current source and repository documents.
- DeepSharp = public OSS, not a fleet deployment target: no `FLEET-CORE` stamp, no fleet rules copied into its project memory.
- Library-specific facts → the DeepSharp store; shared behaviour/canon → `~/.claude/projects/_fleet/memory/`.

## PDD — the design language here

- **Pipeline-driven design**: the sequence from raw data to a validated model is declared in advance as one replayable artefact.
- **Anything that learns from the data is fitted on the training split alone and replayed unchanged** on validation, on test and on live data. Reasoning + the failure it prevents: `ARCHITECTURE.md`.
- A step that recomputes a learned parameter outside the pipeline = a defect, even when every test passes.

## The rule that decides what gets built here

- **Anything you can take from outside is something you do not have to write or maintain.** Default for the boring, well-solved things: a DataFrame, a file format, a compression scheme, a test runner, a maths primitive. Writing one here buys nothing and costs forever.
- libtorch is on that list as much as anything else: TorchSharp is maintained by others; rewriting what it already does well = the most expensive way to learn nothing.
- Built here = the part nobody else provides: the C# shape of a model, the path data takes into it, the loop that trains it, the picture at the end.
- The one rule about a dependency is **where it lands**: anything heavy gets its own package, so a project that does not want it never carries it.
- The core stays light enough to travel inside an application; a model is written against the seam and cannot tell which engine is underneath.

## What this repository is not

- **Not a binding.** TorchSharp and TensorFlow.NET hand you the Python API in C# syntax. This is a library written for C# that sits on top of such an engine and provides what an engine does not: the model's shape, the data path, the training loop and the charts.
- **Not a home for hand-written GPU code.** A GPU is reached through an engine that already does, through the seam. No CUDA is written here; the GPU training host stays a separate repository.
- **Nothing is carried over from that host.** Its tuning, shortcuts and workload tricks stay where they were measured (one machine, one model family, one kind of data — moved here they would be cargo).
  - A published binding such as TorchSharp is different: a dependency anyone can read, version and replace = a fair backend behind the seam.
  - The distinction is not GPU versus CPU; it is a shared library versus somebody else's tuning.
- **Not a place to copy MatPlotLibNet into.** The charting library = a dependency of the optional drawing package, never a base. Its machinery (the gate, the contract tests, the release discipline) = a template, not a reference.

## Running it

```
dotnet build DeepSharp.slnx -c Release          # ends at zero warnings, or it fails
dotnet run --project Tst/DeepSharp/DeepSharp.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Verso.Notebooks/DeepSharp.Verso.Notebooks.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Verso.Api/DeepSharp.Verso.Api.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Verso.Serve/DeepSharp.Verso.Serve.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Backends.TorchSharp/DeepSharp.Backends.TorchSharp.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Learners.MLNet/DeepSharp.Learners.MLNet.Tests.csproj -c Release -f net10.0
dotnet run --project Tst/DeepSharp.Export.Onnx/DeepSharp.Export.Onnx.Tests.csproj -c Release -f net10.0
./tools/coverage/run.ps1 -Check                  # every suite, 90/90 per class, as CI runs it
dotnet pack DeepSharp.slnx -c Release -o nupkgs  # every package, as the release makes them
bash tools/serve/check.sh nupkgs                 # deepsharp-serve from its package, started as CI starts it
bash tools/verso/check.sh nupkgs                 # the notebook installed by Verso's own installer, and run, as CI does
bash tools/torch/check.sh nupkgs                 # an application on the libtorch engine's package, with and without libtorch
bash tools/ml/check.sh nupkgs                    # the ML.NET learner's two packages: one trains and writes, the other only reads
bash tools/live/check.sh nupkgs                  # the Binance landing: lands from a stand-in venue on this machine, then the pipeline it wrote is read without the package
```

- Seven suites; what each brings:
  - The notebook's: runs in the host an application of your own uses.
  - `DeepSharp.Verso.Api`: the host's own, beside it.
  - The server's: starts DeepSharp's server for real.
  - These three run on Verso's engine, which needs another version of the C# compiler than the core suite's schema validator.
  - The libtorch engine's: brings the processor's libtorch, or a graphics card's when built with `-p:Libtorch=cuda`.
  - The ML.NET learner's: brings that library and the native side it comes with.
  - The ONNX writer's: answers every graph it writes through ONNX Runtime, so brings that runtime's native side.
  - The core's suite never carries a native library.
- Every package and every suite is built for .NET 8 and .NET 10 → `dotnet run` needs `-f net8.0` or `-f net10.0`; without it, it refuses to start.
- The gate measures on .NET 10 and runs every suite on .NET 8 as well.
- Each test project is an executable — xunit v3 runs in-process, so `dotnet test` is not how a suite is run here.
- Run one: `-- -class <full name>` or `-- -method <full name>` — single dash; the runner refuses `--class` as an unknown option.
- `pipeline.schema.json` and `VERBS.md` are written by the steps themselves, never edited by hand. When what a verb takes or writes changes, write them again and commit what changed with the change:

```
DEEPSHARP_REGEN_GOLDEN=1 dotnet run --project Tst/DeepSharp/DeepSharp.Tests.csproj -c Release -f net10.0 -- -class DeepSharp.Tests.Pipelines.ProjectionTests
```

## Completion contract

- Standing GO → global `~/.claude/CLAUDE.md` §3 (council first, then execute the final non-escalated Chair PLAN completely, no duplicate approval). Extra stop here: a release action.
- While implementing: run the changed suite/class.
- Before completion: the applicable documented build, `./tools/coverage/run.ps1 -Check`, and the package-consumer checks (`tools/*/check.sh`) for each changed consumer surface.
- A package/public/pipeline change proves the affected binary consumer, schema/golden generation, README/wiki example, and API compatibility where applicable.
- Docs: README/ARCHITECTURE/CHANGELOG/VERBS/docs/wiki/examples as applicable; manifests/rijloop + completion evidence → workspace `C:\Ait\CLAUDE.md` § Completion contract.
- Commit locally after gate; push/tag/release stays maintainer-gated.
- The tests that compile the README's code and the wiki's read the wiki from a clone beside this repository, as `../DeepSharp.wiki`.
- The browser suite (`DeepSharp.Verso.Serve.Tests`) holds thousands of the machine's ephemeral ports at its peak → keep the suites started side by side few; a red from many at once is the machine before it is the code.

## Build-wide facts that bite

- `Directory.Build.props` = the one place for `<Version>` (owner-assigned; never edit it, a test refuses a second one), C# 14, nullable, `TreatWarningsAsErrors` and `GenerateDocumentationFile` (an undocumented public member fails the build).
- `dotnet pack` compares each package's public surface with the last release (`PackageValidationBaselineVersion`; the `PublishedBefore` list names which packages have a baseline).
  - A break that is meant → a suppression file beside the project + the changelog's upgrading notes.
  - A package new in a release joins `PublishedBefore` in the next release.
- A package that brings a verb must also be referenced by the notebook project and the core suite's project (hand-written lists, held to each other by tests) — a verb package missing from one is a red test, not a runtime surprise.
- `DeepSharp` (tensors) and `DeepSharp.Pipelines` never reference each other.
  - A package that needs both references both, held to its own closed list a test reads — `DeepSharp.Learners.Networks`, `DeepSharp.Charts` and `DeepSharp.Learners.MLNet` so far.
  - A test reads the two tensor/pipeline assemblies' own references, so a direct reference between them still fails.
- First step of any work: move every package reference to the newest version on nuget.org, then build and run the gate.
  - `MatPlotLibNet*` always, no exception (owner's own library).
  - Includes TorchSharp with its `libtorch-*` and `TorchSharp-cuda-*` packages (they move together) and CudaSharp, wherever used.
  - Only a deliberate pin with its reason named stays back (Verso.Abstractions' range).
  - The versions that ship are the newest at delivery: look them up again just before the release is made; the changelog section of the DeepSharp version being delivered names them.
- No Python under `Src`, in a shipped file, or referenced by a package (`PythonInTheTestsOnlyTests`); fixture scripts live in the `Fixtures` folder of the suite that reads their output and are run by hand.

## Where things are

- `ARCHITECTURE.md` opens with the layout, folder by folder.
- The structure = four seams, one interface each; a package implements exactly one of them:

| seam | the question it answers |
|---|---|
| `ITensorBackend` | where the arithmetic runs (`CpuBackend` in the core, `DeepSharp.Backends.TorchSharp`) |
| `IRowSource` | where the rows come from (the core's comma-separated reader, Parquet, Excel, JSON, DataFrame) |
| a learner (`INamesTheLearner`) | what learns from prepared data (`DeepSharp.Learners.Networks`, `DeepSharp.Learners.ML` with ML.NET's trainer in `.MLNet`) |
| `IImporter` | what a model trained elsewhere looks like here (`DeepSharp.Import.PyTorch`, `.Keras`, `.Onnx`) |

- The notebook packages, the charts, the indicators, the Binance landing and the ONNX writer implement none of the four, each for a reason `ARCHITECTURE.md` gives.
- A package is named for the role it plays, never for the vendor it brings.
- Two shape rules held by tests rather than by review:
  - An extension method is a member of an `extension(T value) { … }` block, never a `this` parameter.
  - A method or constructor takes four parameters at most (`ParameterListTests`).

## No request to Binance from here, ever

- `DeepSharp.Pipelines.Binance` fetches from Binance, and the address a build runs on shares one request budget with whatever else runs there.
- So no test, no check and no program in a document that a suite runs sends a request to it:
  - `NoVenue` sends every address but this machine's to a dead proxy.
  - The live check lands from a stand-in venue on this machine.
  - A test holds the documents a suite runs to never naming the landing.
- Reasons: [CONTRIBUTING.md](CONTRIBUTING.md). One request by hand, never a loop, is all a change may spend to see Binance's real answer.
