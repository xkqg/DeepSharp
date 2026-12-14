# Changelog

What changed in each release, and what it means for you. The heading of a section is the version it shipped
as. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0]

.NET 8 is dropped: every package, every suite and every tool is built for .NET 10 alone, and every dependency is moved to
its newest release. The flock team's eighth letter is answered in the same release.

### Upgrading from 0.19.0

- **Every package is built for .NET 10 alone.** MatPlotLibNet, which the charts and the indicators build on, is built for
  .NET 10 alone, and a package that still named .NET 8 could no longer be restored. An application on .NET 8 stays on
  0.19.0.
- **Verso's browser editor, `verso serve`, cannot load this release yet.** Verso.Cli 1.2.3, the newest, carries one build,
  `tools/net8.0/any`, which asks for .NET 8 (measured); an editor on .NET 8 fails to load a package built for .NET 10
  ("System.Runtime, Version=10.0.0.0" not found, measured on an earlier release). Verso's VS Code extension, which takes
  the newest .NET installed, can, and so can `deepsharp-serve`, DeepSharp's own server on Verso's engine. The browser
  editor loads it once Verso ships a host for .NET 10.
- **`dotnet run` on a suite no longer needs `-f`**, there being one framework; `-f net10.0` is still accepted.
- **An engine of your own may be handed to several runs at once.** `ITensorBackend` now says so: an operation changes
  nothing but the tensor it makes, so each run on a shared engine comes to the very bits it comes to alone. An engine that
  keeps a buffer of its own between operations needs one per thread. Both engines DeepSharp ships are held to it by a test.
- **A loss of your own weighs rows once it takes its means through a `Reduction`.** `Loss` gains a second
  `Computed(outputs, answers, Reduction)`, which every loss DeepSharp ships now overrides, and the old
  `Computed(outputs, answers, ITensorBackend)` is no longer abstract. A loss that overrides only the old one keeps working on
  rows of no weight, and refuses rows that have one (`NotSupportedException`) rather than count them alike; take each mean
  with `reduction.Mean` instead of the backend's to weigh them. `loss.Of(outputs, null, backend)` now needs `(Tensor)null`,
  there being an overload that takes the rows.
- **A pipeline file is written as version 18**, which 0.19.0 refuses by its number. A file written before is read as it
  always was.
- **A network file whose run watched a measure is written as version 10**, which 0.19.0 refuses by its number; every other
  network file is written as it was.
- **What a study calls back may be called from another thread.** A study still trains one deal at a time unless
  `Parallelism` says more, and then a trial's score, its judge, its objectives, its pruner and the function that trains a
  model of your own are called on the thread that trains the deal, several at once: keep them to what they are handed, or
  make them safe to call side by side. `OnTrial` and the deal stopper are still called on the study's own thread, in the
  order the trials are tried. A sampler of your own is taken to read the trials before it (`ISampler.ReadsFinishedTrials`,
  true unless it says otherwise), so its trials are tried one after another, each deal of one of them beside the others.
- **A parameter visitor of your own refuses a list of numbers by name.** `IStepParameterVisitor<TResult>` gains
  `Visit(NumbersParameter)`, the kind a history's curve and shares are; a visitor written before it inherits a refusal that
  names the key (`NotSupportedException`) until it visits it.
- **A history whose order is a number that is not a number is refused, naming the row**, as a split in blocks of time and
  an order already were; it was read as coming before every other row.

### Added

- **A correction after the model.** `.Correct("Farm", shrink: 3, distance: 7, "Date")` — the verb `correct` — moves each
  answer a model gives by the errors it made on the earlier rows of the same farm, read from rows it did not learn from: the
  mean of those errors pulled towards no correction by a weight of three rows, or their median (`Summary =
  CorrectionSummary.Median`). It fits nothing. An earlier row is read when it lies at least seven days before, its answer not
  being known sooner. On a part of the run a row reads the earlier rows of that part, which are never training rows; across
  folds, each validation row answered by the member that held it out; served, the earlier rows handed in with their answers.
  A training row, and a farm whose earlier rows are all training rows, keep the model's answer. The report measures the
  corrected answers, and an interval is worked out from the corrected answers on the calibration rows, still the only thing
  learned there. The farm and the date are read as the rows were read, so the correction stands where they still are and
  they may be dropped below it. Choosing the weight on validation is a study whose candidate pipelines each declare one.
  A pipeline without the stage answers, measures and serves exactly as before.

- **An ensemble across folds.** `TrainedEnsemble.AcrossFolds(fold => pipeline, 5, step)` trains one declared network on every
  fold of a pipeline, each behind the fold's own fit, and keeps them as one ensemble: cross-validation whose networks answer
  together instead of being thrown away once measured. Every fold sets the same test rows aside, so the ensemble is measured
  there as any ensemble is. Its validation rows are measured out of fold: each is answered by the one member that held it out,
  never by one that learned it. A report that measures the training rows, which no row is every member's, is refused by name,
  and so are folds that hold a row out another fold did not learn from. `study.TrainEnsemble(candidate, folds, answer)` does
  the same for a study's own models, the member at a place trained on the fold at that place. It costs a training for every
  fold: search with one network, then bag the winner across the folds.

- **Members stopped together.** `new EnsembleOptions { StoppedTogether = true, Parallelism = 3 }` trains an ensemble's members
  side by side, epoch by epoch, judges them together once every one has stepped the epoch, and stops them together as the first
  member's stopping says. A watched measure is taken as the ensemble is measured: behind one pipeline, of the members' combined
  answer on the validation rows they share; across folds, out of fold. A validation loss is the mean of the members' own. Each
  member still learns from its own rows alone, the same to the last bit however many step at once, and is never judged on a row
  it learned from. `JointFit` does the same for compiled networks of your own, each a `JointMember` with its own rows and run;
  `EpochJudge.Judged(members)` is what a judge makes of them together.

- **A weight for each row, declared once.** `schema.Weight("Birds")` says a column is how much each row counts — how many
  birds a row of a flock stands for. It is never a feature and nothing learns from it: it is handed over beside the answers
  (`Batch.Weights`), counted in every loss a network trains by and in the validation loss that picks its epoch, in the
  trees ML.NET grows, and in every measure of the report, its baseline included (the training rows' weighted average). A row
  of weight two counts as two rows of one. A served row is never asked for it. A row whose weight is a gap, not
  a finite number or below nought is refused by its number where the rows are handed over, and so is a part none of whose
  rows counts. `TrainingData.Weights` takes them for rows of your own; `loss.Of(outputs, rows, backend)` weighs a batch.
  The conformal interval and what a step fits on the training rows still take every row alike.
  Rows of doubles become one tensor of floats through `rows.Floats(width)` (`RowsOfNumbersExtensions`), the one
  conversion every learner hands a network its rows through.

- **A split at random by group.** `SplitAtRandom(train, validation, "delivery")`, and with a fold
  `SplitAtRandom(train, fold, "delivery")`, deal every row of one group into one part and one slice, so a model is measured
  on groups it never learned from; a test seed takes a group through `new SplitAtRandomStep(shares, seed, testSeed) { Group =
  "delivery" }`. Beside a declared id an id and a group that share a row are dealt as one, so a flock delivered on two days
  takes both days with it; a group named like the id deals exactly as the id does. The fit writes how many groups were dealt
  (`groups`) and the share of the rows the largest holds (`groups.largest`). A gap in the group is refused, naming the row. A
  stratified split takes no group. Keeping the held-out blocks of a blocked split together needs no key: four weekly blocks
  dealt as one are the blocks of 28 days, row for row, so a longer `days` asks for it.

- **A study trains its deals side by side.** `Parallelism = 4` on a `Study` or a `Study<TModel>` trains four deals at once,
  each on a thread of its own, and comes to the very trials, numbers, best and refusal it comes to one deal at a time,
  whichever deal ends first: the deals are taken back in the order they are tried. Where nothing reads the trials before
  one (no pruner, no deal stopper, and a sampler such as `RandomSampler` whose `ReadsFinishedTrials` is false), the next
  trials train beside it too. A deal a pruner or the deal stopper would not have reached may still train, and is passed
  over; a deal whose rows are refused may train before it is refused, in its turn. A study gone on from its earlier trials numbers its new ones as it always did.

- **Successive halving and Hyperband stop a study's trials.** `Pruner = new SuccessiveHalvingPruner(minResource: 1,
  reduction: 3, rate: 0).Prunes` stops a trial at each rung, here after 1, 3, 9 … epochs of a deal, unless its loss there is
  among the best third of the losses the trials before it reported at that rung, those stopped there counted too;
  `DealStopper = pruner.Stops` does the same with deals for rungs and the score so far. `new HyperbandPruner(minResource: 1,
  maxResource: 27, reduction: 3).Prunes` runs several such halvings side by side, each trial in the bracket its number
  falls in. A test holds every decision to Optuna 5.0.0's own; Optuna sends a trial to its bracket by a hash of the study's
  name, which a study here does not have, so here the trial's number decides. A pruner now hears which trial it is judging
  (`Progress.Trial`).

- **A study that learns where to look.** `Sampler = new ForestSampler(seed: 11)` tries, after its first ten trials (`Startup`),
  each of which is random search's own, the candidate that a forest of ten regression trees grown on the trials so far expects
  to improve most on the best score — SMAC's search, written here. A whole number, a word and a setting drawn only under
  another's choice are each one cut of a tree. The same seed and the same finished trials give the same candidate to the bit,
  so a study gone on from its earlier trials is the study that never stopped; it reads the trials before each, so a study
  tries its trials one after another, and a study judged by `Objectives` is refused by name. On a bowl of three numbers its
  best after 40 trials averaged half of random search's over twenty seeds; after 15 it was no better. `NormalDistribution`
  holds the standard normal's probability below a number, its density and the error function the light engine's `Erf`
  reads.

- **Early stopping watches the number you choose.** `EarlyStopping.Watching` takes an `EpochJudge` — Keras's `monitor` and
  `mode`: the validation loss unless said (`ValidationLossJudge`, the run as it always was, to the bit), a measure a report
  takes of the validation rows in the answer's own units (`new MetricJudge(Metric.Auc, prepared)`), or a judge of your own
  (`Name`, `Direction`, `Judged`). A number that is better higher stops at its largest, and `MinDelta` is counted in it.
  The judge is asked with the network holding what the epoch is judged by — the average of its weights, where the run judges
  by it — and only chooses an epoch: nothing the network learns changes. Each epoch says what it was judged by
  (`Epoch.Watched`, its validation loss unless the run watched another), and `History.EpochHeld` the epoch whose weights the
  network ended holding. A declared network says it with `StoppingAfter(10, Metric.Auc)`, written as `watch` on its
  stopping. A study's pruner and score, and a comparison's score, read the watched number; a study, which takes lower as
  better, refuses a network that watches a measure better higher beside its pruner or its own score. A checkpoint goes on
  only under the judge it was taken under, and is refused naming both otherwise.

- **A history reads the rows near a row, weighs them by a curve, and says more of them than their mean.** On `history` and
  `history.known` alike, `new HistoryReach(0, 0) { Near = new HistoryNear("age", 2) { Curve = [1, 0.5] }, Summaries =
  [HistorySummary.Median, HistorySummary.Count], Least = 3 }` reads, of a farm's earlier flocks, those within two days of the
  row's age, one two days apart counting a half, and writes their median and their count, a column each
  (`weight_history_farm.median`, `.count`; a quantile by its share, `.q90`). The summaries are the mean (the default, pulled
  towards the training rows' mean by `shrink`, which beside any other summary is refused by name), the median, the spread
  between the quartiles, quantiles at the `Shares` said, and the count; fewer rows than `Least` read a gap, but for their
  count. A row with no value in the near column reads no earlier row, and no row reads it. A value held as a histogram, `Bins = new HistoryBins(["w1", "w2", "w3"], [1.5, 2.5, 3.5])`, the value's column first
  and a centre each, is read inside the step, and a bin that is an answer made from rows ahead is refused as the value is.
  A row costs one walk over the rows of its key. A file that says none of it is read and written as it was and reads the very
  bits it read; the new keys (`near`, `width`, `curve`, `summaries`, `shares`, `least`, `values`, `centres`) are written
  only when said, and `IReadsEarlierValues` names every column a step reads the earlier rows of.

- **`CpuBackend.Light()`, `DeclaredSeeds.Run` and `RowIdentity.Number`.** The light engine a run takes when none is named, the
  number a person reads for a row (where it was read, counted from one), and the seed a declaration takes when
  it names none (`20260929`), are each said once; nothing a file or a run does changes.

### Fixed

- **The libtorch engine no longer hands libtorch a number it does not hold**, the cause of a `toFloat` error when several
  networks train at once, as in TorchSharp issue #1583. TorchSharp passes a number (the one an addition scales by, the
  nought a comparison reads, the value a fill writes) as an object the collector may finalize on any thread while libtorch
  still reads it. The engine now makes each such number once and keeps it, or holds it until the call is done, and a test
  reads the engine's compiled code to hold it so. Whether this was the error the flock team saw is not shown: no soak has
  made that error here, before the change or after. The softplus on libtorch is now worked out as on the light engine; about
  one value in eighteen comes out a little otherwise, within the float tolerance every engine is held to.
- **The notebook server answers a refused request alike over HTTP and over its socket.** A new notebook named after one
  that is open is refused with 422, as the socket refuses it, where HTTP answered 409; 409 stays for a cell that went away
  and for a file that is already there.
- **`read.images` refuses two channels where the step is declared.** Its `channels` is one of 1, 3 or 4, and the schema
  now says so; two passed the declaration and failed only when the images were read.
- **An indicator no row describes is refused** with `ArgumentOutOfRangeException`, where a number cast to `Indicator`
  was read as the volume-weighted average price.
- **A tree is measured on a part a report names twice once**, as a network is, where it was refused with "two sets of
  predictions" for that part.

### Changed

- **A study and an ensemble hold rows by their declared id.** Where the rows carry an `id`, two candidates of a study, or
  two members of an ensemble, hold the same rows when they deal the same ids with the same answers as read — even when one
  reads a column the other does not, or shapes a feature another way. Before, a row was the whole record it was read from,
  so a candidate with a column of its own measured on "other rows" and was refused. Without an id, the whole record is still
  the row, and the refusal of a split that ranks by it now says to declare the id (`byId`). A file of predictions and a
  known history keep the row's own key, unchanged.
  Members of an ensemble that read other records are paired row by row by their id, so an id that stands twice in a part
  with the same answers is refused there by name: which of its rows is which cannot be told.
- **Every package reference is at the newest release on nuget.org** (id, old, new). Corvus.Json.Validator 5.7.9 -> 5.8.14;
  Microsoft.Data.Sqlite 10.0.16 -> 11.0.1; Microsoft.Extensions.DependencyInjection, its Abstractions and
  Microsoft.Extensions.Hosting 10.0.16 -> 11.0.1; Microsoft.Extensions.TimeProvider.Testing 10.0.x -> 11.1.0;
  System.Numerics.Tensors 10.0.16 -> 11.0.1; Microsoft.SourceLink.GitHub 10.0.404 -> 11.0.101; NAudio.Core 2.4.0 -> 3.3.0
  (`ReadSounds` reads through the span overload of its `Read`); Microsoft.Playwright 1.65.1 -> 1.66.0. Already the newest:
  TorchSharp, TorchSharp-cuda-* 0.107.0 with libtorch-cpu-* 2.10.0, Microsoft.ML and FastTree 6.0.0, Microsoft.ML.OnnxRuntime
  1.32.0, Parquet.Net 6.1.0, PureHDF 2.2.0, ExcelDataReader 3.9.0, Polly.Core 8.9.1, StbImageSharp 2.30.16, OnnxSharp 0.3.2,
  Onnxify.Safetensors 0.3.11, Verso 1.2.3; MatPlotLibNet and MatPlotLibNet.DataFrame (1.32.0), xunit.v3 (4.0.4) and
  Microsoft.CodeAnalysis.CSharp (5.12.0) float to the newest. Verso.Abstractions keeps its range, `[1.1.0, 2.0.0)`, because
  raising its floor decides who can still load the notebook package.
- **A chart drawn twice writes other ids into its SVG each time.** MatPlotLibNet hashes the ids of every figure with a
  salt of its own, so several charts share one page without one taking another's clip or title. For the same bytes on every
  run, fix the salt: `RcParams.Default.Set(RcParamKeys.SvgHashSalt, "any text")`, matplotlib's `svg.hashsalt`.
- **A chart with nothing to draw says so in one form**: "There is no … to draw.", naming what is missing.
- **`StepCellType.Holds(cell)` and `StepCellType.NewBlock(source)`** say whether a cell is a step block and make a new
  one, for a host of your own as for DeepSharp's.
- **A step package of your own registers through `StepContribution<TStep>`**: one line, `public sealed class
  MySteps : StepContribution<MyStep>;`, in place of a class that calls the catalog itself. `IStepContribution` stays.
- **A whole-number parameter can name the only values it takes**, `WholeNumberParameter.OneOf`, and the schema and the
  verb reference list them.
- **Optional text and optional columns share one parameter base, `StringParameter`**: left out, either is the empty
  text, neither written nor required. `TextParameter` and `ColumnParameter` keep their constructors and members.
- **Package validation compares against 0.19.0.** Dropping the .NET 8 build is the one meant break, written once, in the
  suppression file every package shares.

## [0.19.0]

The seventh letter of the flock team: a split in blocks of time with an embargo, a split of your own, `history.known` under
any split, a study whose deals are of different kinds and whose candidates each choose their own pipeline, and an ensemble
of whole models, each with a pipeline of its own.

### Upgrading from 0.18.0

- **The pipeline file is at version 17**, for `split.blocked`. Everything written before reads as it did; 0.18.0 refuses a
  file of version 17 whole, naming the version.
- **`PipelineBuilder.Add` refuses a split.** Write `.Split(step)` where `.Add(step)` stood.
- **An ensemble's file can be of a second version**, for members with pipelines of their own; one behind one pipeline is
  written as before. `TrainedEnsemble.Version` is now 2. A blend written as a number rather than `average` or `vote` is
  refused; DeepSharp never wrote one.
- **A vote on answers that are amounts is refused where the ensemble is made**, not only when it is measured. Average them
  instead.
- **`TrainedEnsemble.Prepared`, `ModelEnsemble.Prepared`, `Leaning`, `Curve` and `MakeUp` are refused when the members
  have pipelines of their own**, naming where each member's is (`Members[i].Prepared`, `MembersPrepared[i]`).
- **`IDividesInTime` takes its `Column` from the new `IDividesByAColumn`**; code that reads it compiles unchanged.
  `KnownHistoryStep` no longer implements `IReadsRowOrder`. `TransposedConvolution.Settling` is obsolete in favour of
  `Settle`.

### Added

- **A split in blocks of time, with an embargo.** `SplitBlocked("date", train, validation, new BlockedDeal(Days: 7,
  EmbargoDays: 14))` deals whole blocks of days at random — seed, test seed and fold as for a split at random — and leaves
  every training row within the embargo of a measured row out of the training, counted in the fit as `rows.gap`. See
  [Splitting the rows](https://github.com/xkqg/DeepSharp/wiki/Splitting-the-rows).
- **A split of your own.** `PipelineBuilder.Split(split)` takes any step that divides the rows, through the door the
  library's own splits use, and holds it to what every split keeps: one part a row, none undivided, a record and its copies
  together. See [Writing a step of your own](https://github.com/xkqg/DeepSharp/wiki/Writing-a-step-of-your-own).
- **A study of your own models takes a pipeline for each candidate and deal.** `Study<TModel>.Run((candidate, deal) => …)`
  hands your trainer the rows that candidate's own pipeline prepared, every candidate held to the same validation and test
  rows of a deal. Both kinds of study now run one loop.
- **A study's deals can be of different kinds.** `Kinds = [new DealKind("random", 5, 0.5), new DealKind("time", 1, 0.5)]`
  weighs each kind's mean in the score and keeps its own numbers in `KindScores` and `KindSpreads`. Each kind is held to
  its own test rows, so a kind's test number is honest within that kind. Without it every study scores as it did. See
  [Searching for a network](https://github.com/xkqg/DeepSharp/wiki/Searching-for-a-network).
- **An ensemble of whole models, each with its own pipeline.** `TrainedEnsemble.Of` takes networks trained behind
  different pipelines, and `study.TrainEnsemble(candidates, candidate => rows, answer)` your own. A row is served through
  every member's pipeline and back through its own way back before the answers meet; the ensemble is measured and
  calibrated only on rows no member learned from.
- **`PipelineDeclaration.Try(steps)`** hands back the declaration or every fault the steps have, without throwing.
- **For importers of your own:** `network.Load(entries, alreadyFound)`, `description.LoweredFor(each, where)`, and
  `OutputActivation`'s `Word()`, `Applied`, `Closes` and `OwnedBy`, which the Keras, ONNX and PyTorch readers now use too.
- **`AdamFamily`**, the base `Adam`, `AdamW`, `Nadam` and `RAdam` share, and **`ToolbarButton`**, the base of the notebook's
  toolbar buttons. Nothing changes for code that uses either, and no file changes by a byte.

### Fixed

- A `RAdam` with no weight decay can be read back from its own file.
- An answer under an `order.by` is explained by its own row, not another's, and `TrainedMLModel.Predict` hands its answers
  back in the order the rows were handed in.
- `Top` of a study with `Objectives` hands back its best trials first, as `Best` chose them.
- A study refuses earlier trials judged on another number of deals instead of weighing them against its own.
- A study of your own models no longer requires every feature between minus one and one.
- A notebook whose first blocks leave out a split a later report needs names the step that stops it instead of throwing.
- An ensemble of your own models refuses rows with other features than its members learned from, as the rest already did.
- A missing order is refused once, not twice, and a pipeline naming another learner is refused in the same words by
  `Train()` and `TrainWithML()`.

### Changed

- **`history.known` stands below any split.** A training row reads the training rows alone, as before; every other row
  reads every earlier known row of its key, whatever part it is in, assuming an earlier outcome is known by the time a
  later row is asked for. A pipeline fitted by 0.18.0 is read and served as it was.
- **The 0.18.0 notes said `history` is refused under `split.atRandom` and `split.stratified`; it never was.**
- **Refusals say the same thing in the same words.** A setting that must be a finite number says "is a finite number above
  nothing" or "of at least nothing", the least rate of a `TrainingPlateau` no longer lets infinity through, and every file of
  a trained model, and a part too early for what it holds, is refused in one wording. No file written changes by a byte.
- **Built on MatPlotLibNet 1.30.0**, Microsoft.ML and Microsoft.ML.FastTree 6.0.0 and Polly.Core 8.9.1; the notebook grid's
  shade for a category the training rows never held is now `#7A4964`, as MatPlotLibNet now rounds a darkened colour. Every
  other reference is at its newest but for the pins that name their reason in the project: the .NET 10 line of
  System.Numerics.Tensors and Microsoft.Extensions, whose 11 releases are no longer built for .NET 8, Verso.Abstractions's
  range, NAudio.Core 2.4.0 and Corvus.Json.Validator 5.7.9.

## [0.18.0]

The sixth letter of the flock team, answered in three: a `Study` candidate and a `TrainedEnsemble`-sibling member may now
be trained by a function of the caller's own rather than a network step declared to this library; a history may now read
a key's own rows already answered since the pipeline was fitted, validation and test rows included; and a conformal
margin, and a correlation matrix, may both be worked out on a plain table of numbers, outside any pipeline. Answering the
second of those closed two leaks the look found on the way, neither asked for in the letter: a value carried forward
across a part it had no business crossing, and a history able to read a value that had not happened yet.

### Upgrading from 0.17.0

- **The pipeline file is at version 16.** Everything written before still reads and means what it meant; `history.known`
  is new. 0.18.0 refuses a file of the sixteenth whole, naming the version.
- **Two pipelines that loaded before are now refused, naming why.** `fill.missing` with `With.Previous`, and `history` (or
  the new `history.known`), each read a column's earlier rows by the order they stand in rather than by the part a row
  belongs to. Declared under `split.atRandom`, `split.stratified`, or a `split.byTime` ordered by a column other than the
  one the split itself divides by, a training row could read a value from a validation or a test row that merely
  happened to come first in that order — the leak `settle.gaps`' training-only rule exists to close, run the other way.
  Both are now refused at the step that reads ahead of its part, naming the split it needs above it. A pipeline that
  already orders by the time split's own column, or that never crossed a part in practice, reads and runs unchanged; one
  that did cross a part answers differently once rebuilt, because the value it used to read is no longer the one it
  reads now. `history` is further refused wherever its value is a column `target.ahead` already made: that column holds
  a value from later than the row it stands on, and reading it back in carried that later value through every earlier
  row that held it.
- **`Trial.Declared` is now `LearnNetworkStep?`, not `LearnNetworkStep`.** A `Study` of networks still always has one; it
  is null only on a trial of the new `Study<TModel>`. Third-party code that reads `Trial.Declared` or `Trial.Members` —
  an `ISampler`, a `DealStopper`, an `OnTrial` handler — compiles unchanged, but sees null where it never could before if
  it is ever handed a trial from a `Study<TModel>`; with nullable warnings as errors, reading it without a check is now a
  build error (CS8602) rather than a guaranteed non-null read.

### Added

- **A `Study` candidate, and a `TrainedEnsemble`-sibling member, trained by a function of the caller's.**
  `Study<TModel>(space, train)` tries a function the caller writes, handed one `TrainingDeal` — the candidate, the
  pipeline's rows prepared for that deal, where to report progress, and when to stop — and returning the `Trained<TModel>`
  it made: the number the trial is judged by, and the model. The sampler, the deals, a pruner heard once a step at a
  time through `TrainingDeal.Heard`, a deal stopper, `OnTrial`, and resuming from an earlier run's trials all work the
  same way a `Study` of networks already does; only what trains, and the model trained, is the caller's, so `Score`,
  `Judge` and `Objectives` mean nothing here and are not offered. `ModelEnsemble<TModel>`, built only by
  `Study<TModel>.TrainEnsemble`, answers the way `TrainedEnsemble` does — several members blended in the answer's own
  units, measured and given an interval through the same four methods — but every member is trained on the one fit it
  is handed, so no digest has to tie members trained apart. See
  [Searching for a network](https://github.com/xkqg/DeepSharp/wiki/Searching-for-a-network).

- **A history may read a key's rows already answered since the pipeline was fitted.** `history.known` keeps the same
  training floor `history` already does — the training rows of a key, by order, fitted once and replayed unchanged, so a
  flock served alone never loses its history — and reads, above that floor, every row of the same key in the table it is
  applied to that stands strictly after the floor's last place and strictly before the row being computed, its value
  present rather than a gap. A training row is never counted twice for standing in both. It stands only below a split in
  time, ordered by the very column the split divides by, for the same reason the two leaks above are now refused; its
  value may not be a column an output already made from rows ahead, for the same reason. See
  [Filling and scaling](https://github.com/xkqg/DeepSharp/wiki/Filling-and-scaling).

- **A conformal margin from the caller's own errors, outside any pipeline.** `ConformalInterval.FromErrors(errors, alpha)`
  is the same rank-order rule `Conformal.Of` already applies to a pipeline's own calibration errors — the
  ⌈(n+1)(1−α)⌉-th smallest absolute error — reachable directly on a plain list, so a caller may work out a margin for a
  group it defines itself, from a number it derives rather than a pipeline's answer. See
  [Measuring and drawing](https://github.com/xkqg/DeepSharp/wiki/Measuring-and-drawing).

- **`CorrelationMatrix.From` is public.** The same Pearson's and Spearman's coefficients the `Correlate` step already
  works out over a pipeline's training rows, now reachable on a plain table of columns and rows, before any pipeline
  exists. See [Measuring and drawing](https://github.com/xkqg/DeepSharp/wiki/Measuring-and-drawing).

### Fixed

- **`fill.missing` with `With.Previous` could carry a value across a part.** It filled a gap from the row before it in
  declared order, whatever part either row belonged to; under `split.atRandom` or `split.stratified`, the row before a
  training row's gap could be a validation or a test row. Refused now unless it stands below a `split.byTime` ordered by
  the split's own column, which keeps every part a contiguous run.
- **`history` could read a value from later than the row it stood on.** Its value column could be one `target.ahead`
  already made, which holds a value from a row later than the one it is written beside; reading that back in as the
  column whose earlier rows are read carried the later value through every earlier row that held it. Refused now by
  name.

### Changed

- **The charts, the data-frame reader and the indicators are built on MatPlotLibNet 1.29.0**, and every package reference
  is taken at its newest version when the release is made, but for a handful of pins that name their reason in the
  project — Verso.Abstractions's range and NAudio.Core 2.4.0 among them, and now `Corvus.Json.Validator` pinned to 5.7.9:
  5.8.0 dropped its own `net8.0` build, so the schema it compiles at test time no longer compiles against that runtime.

## [0.17.0]

A 2025–2026 look at PyTorch, TensorFlow and the wider training ecosystem, next to what DeepSharp already had: three more
optimizers, a gated feed-forward block, one network trained on what another left unexplained, a tabular network that
answers as an ensemble of itself, and a study that weighs a trial by more than one number.

### Added

- **Three more optimizers.** `Lion`, `RAdam` and `Adan`, beside the five already here. PyTorch itself ships `RAdam`,
  rectifying the step once enough trial has gone into trusting the variance, and left plain before it; `Lion` and `Adan`
  are each run as their own reference implementation does — lucidrains's `lion-pytorch` and sail-sg's `Adan` — since
  PyTorch ships neither. Each saves and reads back its own tensors under PyTorch's own names, and a part that says none
  of its options is written exactly as it always would be. See [Networks](https://github.com/xkqg/DeepSharp/wiki/Networks).

- **A gated feed-forward block.** `EncoderShape.Gate`, one of `ReGlu`, `GeGlu` or `SwiGlu`, splits the encoder block's
  feed-forward hidden layer into a gate and a value, the gate weighing the value after its own bend — the shape the
  newer transformer recipes write, which PyTorch's own `TransformerEncoderLayer` has no form of. Nothing new was needed
  to weigh one by the other: a `Product` join, multiplying what two steps made the way a `Sum` already adds what several
  made, is the gate and the value multiplied, and the gate's own bend is a `Dense` and whichever activation its name
  calls for — `Relu`, `Gelu`, or the already-standing `Silu` for `SwiGlu` — reused rather than invented again under the
  gate's own name. The gate and the value it weighs are found under this library's own names, `linear1_gate` and
  `linear1_value`, beside the names PyTorch does give the rest of the block's state. See
  [Networks](https://github.com/xkqg/DeepSharp/wiki/Networks).

- **Training one network on what another already answered.** `BoostedNetwork`, a basis trained first and a correction
  trained after it, on the basis's own frozen answer subtracted from the truth — never the truth itself — and only on
  the training rows, replayed unchanged everywhere after. The two answer together by their raw numbers summed once,
  before either comes back into the answer's own units, since the mean of two ways back is not the way back of their
  mean. `BoostedExtensions.TrainBoosted` takes a basis and a correction the way `TrainedEnsemble` takes its members, a
  pair of trainings decided in code rather than a new verb a pipeline declares. A basis or a correction whose loss bends
  its raw answer — anything but the identity, `Quantile` among them — is refused by name, naming which one and its
  activation: a sum of two raw answers means something only when both are the same thing summed. Kept as the one file
  this library writes a boosted pair as — the basis, the correction, the digest the correction was fitted against, and
  the one pipeline both were trained behind — refusing a correction fitted against another basis, or either network
  trained behind another fit of the pipeline beside it. See
  [Networks](https://github.com/xkqg/DeepSharp/wiki/Networks).

- **A tabular network that answers as an ensemble of itself.** `BatchEnsemble`, one set of weights answering as several:
  every row of a batch is multiplied, before the shared layers that follow it, by a different one of several learned
  adapters, each starting at a random sign, so the shared stack runs once and answers as that many virtual members — Wen,
  Tran and Ba's design, the one adapter TabM-mini keeps of it. `VariantHeads` closes the variants again at the end, as
  many separate, un-shared projections as there are variants, each answering only its own share of the rows; while a
  pass trains, the mean of the variants' own losses is taken rather than the loss of their mean, as TabM-mini's own
  training does, and while it only answers, each variant's raw output is brought through the loss's activation first
  and the mean of those taken, in the answer's own units — as a deep ensemble's members are averaged. A `BatchNorm`, an
  attention, the sine positions, or a recurrent layer opened over a `BatchEnsemble` not yet closed by `VariantHeads` is
  refused by name, naming where it opened: each would mix statistics, or read the variants as a series, across virtual
  members that must stay apart until the heads end them; a layer or an RMS normalisation is not refused, since neither
  reads across a batch's rows. Written as ONNX's own broadcasting `Mul` and a batched `MatMul`, and the variants reduced
  to their mean, after the loss's activation, by the one node every network answering through `OnnxExport` ends at. See
  [Networks](https://github.com/xkqg/DeepSharp/wiki/Networks).

- **A study judged by more than one number.** `Study.Objectives` gives a trial a vector instead of the one number a
  `Study.Score` or a `Study.Judge` gives — `ValidationLoss()` beside a network's own size, say — where no one trade-off
  alone chooses the winner. The vector is ordered the lexicographic way a `Score` or a `Judge` already was, the first
  value that differs deciding it, so the one rule serves an ordinary trial and an objectives trial alike.
  `EnsembleExtensions.ParetoFront()` keeps every finished trial none of the others betters on every objective and is
  strictly better on at least one, rather than the single best an ordinary study keeps. Resuming a study with earlier
  trials verifies a resumed best's objective vector the same bit-for-bit way an ordinary study's resumed best is
  verified. `Objectives` is refused beside a `Score`, a `Judge`, a `Pruner` or a `DealStopper`, each of which stops or
  orders a trial by a number `Objectives` does not give. See
  [Searching for a network](https://github.com/xkqg/DeepSharp/wiki/Searching-for-a-network).

## [0.16.0]

The fifth letter of the flock team, answered in three: a split or a shuffle may rank by a declared id instead of the whole
record, a study may stop a trial between deals, judged by the same number it is judged by at the end, and a trainer from
ML.NET may now be fitted and asked to predict without a pipeline, the way a network already could.

### Upgrading from 0.15.0

- **The pipeline file is at version 15.** Everything written before still reads and means what it meant; `split.atRandom`,
  `split.stratified` and `shuffle` gain an optional `byId` key, left out exactly where it always was, so a file that says
  nothing new writes what it wrote before, but for its number. 0.15.0 refuses a file of the fifteenth whole, naming the
  version.
- **A tree or a forest from ML.NET answering one of two classes now predicts a true probability, not ML.NET's raw
  score.** Anything read from `TrainedMLModel.Predict` for such a model — a saved threshold, a chart, a comparison
  against another learner's class answer — moves to match; a `fastForest` model is fitted a little differently
  underneath (a calibrator alongside it), so its saved archive's bytes differ from a file written before, though its
  `MLModelFile` format does not.

### Added

- **A split at random, a stratified split and a shuffle may rank by a declared id.** The three ordinarily rank each row by a
  digest of every column, so a feature column added or dropped can move a row to another part though nothing about the row
  itself changed. `schema.Id("flock", ColumnKind.Integer)` turns this off for the step below it: it then ranks by the id
  alone — a digest of the seed and the id, the whole record only breaking a tie — and every row that shares an id lands
  together. An id is a group, not a promise of one row; a gap in it is refused the same way a gap is already refused where
  the rows are handed over. The builder writes the key on its own, whenever the schema above the step names an id; nothing
  is asked of a pipeline written by hand beyond the key itself. See [Splitting the rows](https://github.com/xkqg/DeepSharp/wiki/Splitting-the-rows).

- **A study may stop a trial between deals.** `Study.DealStopper` hears the trial's own judged number — a `Judge`, a
  `Score`, or the default validation loss, whichever judges it — after each deal but the last, and may end the trial there.
  Unlike `Pruner`, which hears a single network's own validation loss mid-training and is refused beside a `Judge` for
  exactly that reason, a deal stopper hears the same number the trial is judged by, so it may stand beside a `Judge`, a
  `Score`, or a `Pruner` alike. A trial it stops keeps the real score of every deal that did finish, and is never the
  study's best. See [Searching for a network](https://github.com/xkqg/DeepSharp/wiki/Searching-for-a-network).

- **A trainer from ML.NET may be fitted on rows handed over directly, with no pipeline behind them.**
  `TrainingData.TrainWithML(trainer => trainer.FastTree(), seed)` fits and predicts the same way
  `CompiledNetwork.Fit`/`Predict` already let a network be used by hand: a `FittedMLModel` answers only what it was
  fitted on, keeps no pipeline, and is not saved as a file — the pipeline-backed `Pipeline.TrainWithML()` stays the door
  that measures a model, gives it an interval, and keeps it behind the pipeline that prepared its rows. `DeepSharp.Learners.MLNet`
  references the tensor core for `TrainingData`, the same way the charts already reference both the tensor core and the
  pipeline. See [ML.NET learner](https://github.com/xkqg/DeepSharp/wiki/ML.NET-learner).

### Fixed

- **A tree or a forest from ML.NET answering one of two classes answered a raw score, not a probability.** `Predict`
  read ML.NET's `Score` column, which is a margin with no fixed range, as though it already were the nought-to-one
  chance the rest of the library assumes wherever a class answer is measured or compared. A tree (`fastTree`) happened
  to already carry a calibrated `Probability` column ML.NET's own catalog adds and this library never read; a forest
  (`fastForest`) carries none, so it is now fitted alongside a calibrator of its own, on the training rows alone. Every
  class answer a trainer from ML.NET gives, through either door, is now a probability between nought and one.

## [0.15.0]

The engine's own arithmetic, and two rows that were built, measured and not kept. An engine on libtorch can keep its work in half the width with the numbers a network learns in full width beside it, a loss can be scaled so that small gradients survive, a sum of gradients is added up wide, and layers can have their workings thrown away and worked out again to fit a larger batch. The other two rows of the roadmap's last three — one run spread over more than one graphics card, and a trained model kept in whole numbers of eight bits — were built and held to a rule written down before the first run, and neither met it; the numbers are below. The sections below say what each brought, what it refuses and why, and what changes for you.

### Upgrading from 0.14.0

- **The pipeline file is at version 14.** Everything written before still reads and means what it meant, and a pipeline that says nothing new writes what it wrote before, but for its number; 0.14.0 refuses a file of the fourteenth whole, naming the version. A file of the fourteenth can say a `lossScale` and a `recompute` on a network.

- **A training part is at version 9 when it says something 0.14.0 could not.** It is written as the oldest version that says what it holds: a checkpoint of a run at full width that scaled no loss and skipped no step is written exactly as 0.14.0 wrote it, and one that names the width its engine kept its work in, records a loss scale, or counts a skipped step is the ninth, which 0.14.0 refuses by its number. `NetworkDocument.Version` is 9. A network's own part is unchanged.

- **A checkpoint of a run on libtorch names the width its engine kept its work in**, beside the engine's name, version and device — `'torch' 2.10.0.0 on cuda:0 at bfloat16` — and a run goes on from it only on an engine made the same way. An engine at full width names itself byte for byte as 0.14.0 did, so a checkpoint 0.14.0 took under libtorch goes on under a full-width engine of 0.15.0. As at every release, the light engine records DeepSharp's own version and a run is held to the engine its checkpoint was taken on, down to its version, so a run that is to go on across a release must be taken again from its start.

- **`Epoch` gains `Skipped`**, the number of steps the epoch did not take because their gradients were not numbers: nought for every run that scales no loss, and written to a checkpoint only where it is not.

- **Two capabilities an engine may have, and no member of the seam.** `IWidens` (a gradient that is a share of a sum is added up at full width) and `INamesItsPrecision` (the width an engine keeps its work in) are interfaces beside `IMultipliesInBlocks`: an engine written before them compiles and answers as it did.

### Added

- **An engine on libtorch can keep its work in half the width.** `TorchBackend.OnCpu(Precision)` and `TorchBackend.OnGpu(index, Precision)`, with `Precision.BFloat16` (sixteen bits with a single number's exponent, so no scale is needed) and `Precision.Half` (IEEE half precision, which a loss scale exists for). By one table and nothing else, a product and everything that follows one — the row a layer adds, the rectified, the sigmoid — is read, made and kept in the narrow width; what is added to or multiplied by a full-width tensor, and everything that must not lose its digits — the exponent, the logarithm, a root, a share of a whole, a mean, a total — is worked out and made at full width. The numbers a network learns stay at full width, taken in at the narrow one where a product reads them, so the step of an optimizer moves a full-width copy. A value read back is the float that holds the narrow value exactly, and the engine never sets libtorch's flags for products at a lower width than the one asked for. `Half` on a processor is refused, naming what it costs: a processor's libtorch has no hardware for it unless it has AVX512-FP16 or AVX-NE-CONVERT, and takes about six hundred times as long for a product as at full width.

- **A sum of gradients is kept wider than the batches that made it.** A weight that two steps of a network read has a gradient that is the sum of two shares; on an engine that keeps its work in half the width each share is widened to full width before they are added, and a window of batches is added at full width. `IWidens` is how an engine says it can; an engine that cannot is asked for nothing new.

- **A loss can be scaled.** `new FitOptions(seed) { LossScale = LossScale.Dynamic() }` is PyTorch's `GradScaler`: every gradient is worked back from a seed that is a power of two, so scaling and scaling down again costs not a digit; a step whose gradients are not numbers is skipped — nothing moves, nothing remembers it but the scale and the epoch's `Skipped` — and the scale halved; after 2000 clean steps in a row it doubles (PyTorch's 2^16, 2, 2000 and 0.5, and `LossScale.Fixed(scale)` for a scale that stays). A run that scales is the run that does not, to the bit, wherever nothing overflows; a gradient that is still not a number at a scale of one stops the run, naming the scale. The scale and where it had got to are in a checkpoint, and a run going on from it under another scale, or none, is refused. In a declaration it is `.LossScale(65536)`, the scale a dynamic scale begins at.

- **Layers can have their workings thrown away and worked out again.** `FitOptions.Recompute = Recompute.Everything` or `Recompute.Layers("encoder", "2")`: after a layer's forward pass what it held is not held while the rest of the pass goes on, and when the way back reaches the layer it is run once more, from the same draws — a dropout drops what it dropped, a normalisation moves its running statistics once and not twice, attention and an LSTM are run again as they were run — and the run is the run that does not recompute, to the bit. It is no part of what a checkpoint records. In a declaration it is `.Recompute()`, every layer.

### Improved

- **A gradient through a product no longer makes a turned copy on the libtorch engine.** The gradient of a weight is the activations turned on their side times the gradient above them, and the gradient of a layer's input is the gradient above times the weight turned; an engine that has the product over blocks and no turned product of its own now multiplies the matrix as a single block laid on its side. A copy of a matrix that is not in single precision is a slow thing to make — 0.3 to 1 ms for the activations of a layer 2048 wide, against 0.09 at single precision — and a step of a width kept in sixteen bits ran slower than full width because of it. Measured in turns, the median of 11 runs against the same engine at full width (41 at the first, whose runs ranged from 8.5 to 15.2 ms), 2048 wide, three layers and eight, batches of 2048 and 4096: `BFloat16` 1.08, 0.94, 0.77 and 0.55 of full width's time, `Half` 1.08, 0.90, 0.80 and 0.59. The light engine already had a turned product and takes the way it took.

- **The sum of the rows of a gradient copies nothing.** The gradient of a bias is the sum of the rows of the gradient above it, and on an engine that keeps its work in sixteen bits the sum read its values as singles first: a copy of the whole gradient, twice its size, held for as long as the gradient lived — eight layers 2048 wide at `BFloat16` ran out of memory at 51200 rows on it. It now accumulates in single precision from the values as they are held.

- **A failed allocation on the card is asked for again after a collection.** What libtorch holds is let go of by the .NET collector, which runs when it is told of enough managed memory to run for and not when the card is full, so how large a batch a step fitted depended on when the collector happened to run: a change that made fewer storages moved the largest batch of eight layers 2048 wide at `BFloat16` from 37888 rows to 22528 while full width stayed at 21504. The engine now asks again, once, after a collection, with each operation in a scope of its own so that what a failed try made is let go of first. The largest batch of that stack that fits at full width went from 21504 rows to 41984.

### Measured, and what it was held to

Each of the following was held to a rule written down before the first run, and where a rule left open how its cells combine or which layers it was measured on, that was written down before the run that needed it. The card is an RTX 5070 Ti, libtorch 2.10.0; a stack of dense layers is 2048 wide with a rectifier after each, mean squared error and Adam; every cell is a process of its own.

- **Half the width fits about twice the batch and is no slower where the work is large.** The largest batch of a stack eight layers deep that fits in the card's 16 GiB: 41984 rows at full width, 80896 at `BFloat16` and 80896 at `Half` (1.93 times each). The validation loss of the passengers' network after 30 epochs from three seeds, against the same engine at full width, was within two in a hundred: +0.19 per cent at `BFloat16`, −1.20 at `Half` and −0.27 at `Half` with the loss scale. `BFloat16` with a loss scale gave the same numbers to the digit as without one and skipped no step, which is why it asks for none. A step of three layers costs about what it does at full width, and of eight layers about three quarters to a half of it: the median of 11 runs taken in turn (41 at the first cell, whose runs ranged from 8.5 to 15.2 ms), batches of 2048 and 4096, three layers and eight, against full width: `BFloat16` 1.08, 0.94, 0.77 and 0.55; `Half` 1.08, 0.90, 0.80 and 0.59.

- **Working layers out again pays most for layers whose workings are larger than what they make.** Four encoder blocks of 128 channels, 128 steps, 4 heads and a feed-forward layer of 512: 384 series fit the card kept and 1344 with the layers worked out again (3.5 times); at 384 series the peak memory the driver reported fell from 15470 to 7572 MiB (0.49), and at half that batch, where nothing needs it, a step took 1.35 times as long. A stack of dense layers fits 41984 rows kept and 48128 worked out again (1.15 times), at a step 1.2 to 1.3 times as long. The rule asked for a larger batch, a peak of at most 0.6 and a step of at most 1.4 times; it was first measured on the dense stack the other measures use, and was measured again on the layers the feature exists for, which was written down before the second run.

### Refused, with the measured reason

- **One run spread over more than one graphics card was built, measured and not kept.** The batch was split by rows over the cards, each share worked forward and back on its own card, the gradients added on the first with each weighted by the rows it came from, and one step taken there; a layer that draws drew its rows of the draws of the whole batch, so the run was the run on one card to within the rounding of adding the shares another way. Against one card taking two batches to a step (`StepEvery` 2, the same effective batch), by a rule that wanted at most 0.8 of its time at a batch of 4096 rows and at most 1.0 at a batch of 256, two cards took 1.45, 1.64, 1.43 and 1.26 times as long (widths 512 and 2048, three layers and eight) with the first card's work issued last, so that the copy of its numbers was not queued behind its own kernels, and 1.80, 1.59, 1.54 and 1.21 times as long with a thread to each card. The copy between the cards is not what costs — 16 MiB took 0.84 ms, 18.6 GB/s — the host is: a share of 4096 rows 2048 wide takes it about 7 ms to upload and issue, and it does that for one card after the other while the cards wait. `StepEvery`, which gives the same effective batch on one card, is the faster way here.

- **A trained model kept in whole numbers of eight bits was built, measured and not kept.** Each column of a dense layer's weights, and of a convolution's of one group, was held as numbers from minus 127 to 127 and a scale of its own; each row a layer was handed was held to eight bits by a scale worked out from the row itself; the terms were added as whole numbers and the total scaled back. One managed kernel did it for every engine, so every engine gave the same bits (a contract held on the light engine, the native one, and libtorch on the processor and on the card). The rule wanted the memory of the slots at most 0.3 of the float network's, the time of answering 32 and 1024 rows at most the float network's on the light engine, and, against the float network's answers on every part the report measures, at most one in a hundred of the decisions flipped and the largest difference at most 0.02 of a chance or one hundredth of how far the answers range. The passengers' network (two layers of 64) held at 0.294 of the memory and 0.91 of the time, no decision flipped and the largest difference 0.009. The bike-sharing network (two layers of 128, 24 shares a day) held at 0.272 of the memory and 0.80 of the time, but its largest difference was 4.6, 4.1 and 3.7 bikes — 1.19, 2.10 and 1.28 per cent of how far that hour's rentals range — on the training, validation and test days. The error is the rounding of the weights: with the rows left in floats it was 0.87, 1.23 and 1.11 per cent. A layer narrower than a vector's width (9 by 32) took 2.7 times as long as the float product.

- **A looser contract for a narrow width.** A width's error belongs to the width and not to an operation, so the engines are held to the light engine by the one tolerance they always were, operation by operation, at full width; a run at a narrow width is judged against the same engine at full width, by a bound written down before the run.

## [0.14.0]

Where the light engine can be made faster without a bit of any answer changing, and a network that is not a straight line. A step of a network may take what an earlier step made, so a residual block, a block that reads everything made before it, two inputs and a U can be written, read and saved; a layer can read a series a step at a time (an LSTM and a GRU) and look across its steps (attention, many-headed, with the positions of the steps and one encoder block); and a trained network can be written as an ONNX graph, in its own package, and answered through by ONNX Runtime as the network answers. The sections below say what each brought, what it refuses and why, and what changes for you.

### Upgrading from 0.13.0

- **The pipeline file is at version 13.** Everything written before still reads and means what it meant, and a pipeline that says nothing new writes what it wrote before, but for its number; 0.13.0 refuses a file of the thirteenth whole, naming the version. A file of the thirteenth can say a `trainingPlateau` schedule, a `window` on a history, a name and the steps a layer takes, the layers `add`, `concatenate`, `columns`, `lstm`, `gru`, `unpadded`, `multiHeadAttention`, `attention` and `sinePositions`, and a `keepSteps` on a token embedding.

- **A network's part is at version 8.** It is written as the oldest version that says what it holds: a stack whose steps are all unnamed and each take the step before is written exactly as 0.13.0 wrote it, and a part that names a step, takes another than the one before, or holds a layer new in this release is the eighth, which 0.13.0 refuses by its number. A training part names the eighth only when its schedule is a `trainingPlateau`, or a warm-up that hands over to one.

- **A dense layer works on the last axis of what it is handed.** Over a series, an image or a volume it is the same layer applied to the channels of every place, as Keras's and PyTorch's are; it used to refuse anything but a row. A description that only held together because a dense layer after a convolution was an error now builds.

- **`input` and `input.mask` are the two names no step can have.** A name was already some text with no dot or comma in it, which is no whole number and not `input`; `input.mask` holds a dot, which no name a person gives can, and is how a step inside a block names the mask of the padding the block was handed.

- **The ONNX operator sets a graph asks for are the oldest that hold its nodes**, per node: a graph of dense layers is operator set 7 and IR version 3, and the first node that asks for a later set raises it. A node that states its axes as an attribute in the older sets states them as an input when the graph's set is one that has them so.

### Added

- **A step of a network may take what an earlier step made.** A stack's steps are layers under a name, each taking the work of the step before it unless it names others, and the last is what the network gives. A `Sum` adds what two steps or more made, a `Concatenation` lays them side by side along the last axis, and `Columns` takes some of a row's columns as a step of its own, which is how a network of two inputs reads each from the one row it is handed. In code the words are `Named`, `Takes`, `Add`, `Concatenate`, `Columns` and `Block`; in a pipeline's file a layer carries a `name` and a `takes`, a list of names separated by commas. Nothing is taken from a step that has not run, nothing is made that nothing uses, and a layer is run once. All three joins are made of the products and sums every engine already has, so no engine learned anything for them, and a residual block, a dense block, two inputs and a U give PyTorch's values and gradients on the light engine, the native one and libtorch.

- **Three readers read a branch.** ONNX: a node that takes the value of an earlier node, an `Add` of two values, a `Concat`, and a `Split` or a `Slice` of a row's columns. Keras: a Functional model, whose layers each take the layers they name, in either file Keras saves, with an `Add`, a `Concatenate` and several inputs handed to the network as the columns of one row. PyTorch: a state dict of modules called as the steps are, found by the names of the steps. A model trained elsewhere arrives as it was.

- **A layer reads a series a step at a time.** `Lstm` and `Gru`, in one direction or both (`bothWays`), of several layers (`layers`), to the last state or at every step (`sequences`), their weights named as PyTorch names them (`weight_ih_l0`, `bias_hh_l0_reverse`) and kept inputs by outputs with the gates in PyTorch's order. A batch of series of unequal lengths is read each as it would be read alone: given a mask as its second take, a padding step leaves the state as it was and makes nothing, and a series read backwards starts from its own end. The gradient runs back through the steps on the tape, and the values and gradients are PyTorch's on every engine. `TokenEmbedding` can keep its steps (`keepSteps`) and `Unpadded` makes the mask of a row of ids, a one where an id is a word and a nought where it is padding; `EveryStep` runs a description over every step of a series.

- **A layer looks across the steps of a series.** `Attention`, scaled dot-product attention over queries, keys and values handed to it apart or over the series itself, and `MultiHeadAttention`, whose slots are PyTorch's (`in_proj_weight`, `in_proj_bias` and the linear layer `out_proj`), with a mask of the steps that take part, a causal mask, and a dropout of the weights drawn from the pass. A step with no key left to look at is made nothing, as PyTorch 2.14.1 makes it (measured: it makes zeros, not not-a-numbers). `SinePositions` adds the sine and cosine positions of *Attention Is All You Need*, and `EncoderBlock(new EncoderShape(heads, feedForward))` is PyTorch's `TransformerEncoderLayer` under the names its state dict gives, norm after or before the sums, ReLU or GELU, with the padding mask as the block's second take. The words are in a pipeline's file as `multiHeadAttention`, `attention` and `sinePositions`.

- **Matrices stacked on their rows can be multiplied block by block, by an engine that has it.** `IMultipliesInBlocks` is a capability an engine may have and not a member of the seam, so an engine written before it compiles and answers as it did: `backend.MatMulInBlocks(left, right, new BlockProduct(count) { TurnLeft, TurnRight })` asks the engine that has it, and for one that has not works the answer out from the products every engine has, the same numbers at the cost of the square of the blocks. The light engine and the libtorch engine have it (libtorch as its batched product), a recorded pass sends a gradient back through it block by block, and an engine that wraps another passes it on or is the engine that has not. Attention is built on it: it was made one series at a time, each series picked out of the batch by a product with a vector, which was measured at a batch of 32 and was 23 to 40 per cent of a step, and at a batch of 128 series of 128 steps and 128 channels over 8 heads one layer's training step allocated 10.8 gigabytes, reached a peak of 9.9 and took 3.4 seconds; it now allocates 2.5 gigabytes, peaks at 3.4 and takes 2.0, the same for each series whatever the batch. At 32 series it took 595 milliseconds on the light engine and 257 on libtorch and takes 503 and 43, with 123 products asked of libtorch where it was 3851.

- **A block may be handed the mask of the padding.** A stack whose steps name `input.mask` is a block that takes the mask as its second take (`Forward(input, mask, pass)`, and `Lower(shape, maskShape, stream)` for the description of one); asked to run without a mask, or handed one it does not use, it refuses by name.

- **The three readers read what the new layers need.** ONNX: `LSTM` and `GRU` nodes started from nought, in one direction or both, to the last states or at every step, with the squeezes, transposes, gathers and reshapes that put what they gave in order, and the `Attention` operator of operator set 23 over three steps or one. Keras: `LSTM`, `GRU`, a `Bidirectional` wrapper and `MultiHeadAttention` called over one series (`use_causal_mask` included), in both files Keras saves; Keras keeps a layer's numbers one group deeper and a GRU's gates in another order, and they are put in the library's. PyTorch: the weights of a recurrent layer and of multi-head attention, turned round, under the names a state dict gives them, and an encoder layer found by its attributes. What a reader will not read is refused at the node, naming it: the lengths of the series handed to a recurrent node, a state the graph works out, peepholes, other activations, a batch-first layout, attention over two series, a mask a graph works out, a softcap.

- **A network can be written as an ONNX graph, in a package of its own.** `DeepSharp.Export.Onnx` writes a stack of steps with `new OnnxExport(shape).ToBytes(network, loss)`: dense layers, normalisations, activations, convolutions, poolings, pads, embeddings, the periodic embedding, the joins, an LSTM and a GRU (one node for each layer, the two directions in the one node, the lengths of the series from the mask), attention decomposed into the nodes of the oldest sets that hold it, and the encoder block; the output activation its loss applies is the graph's last node, and the feature names go into the graph's metadata. Its own seventh suite answers every graph through ONNX Runtime and holds the numbers to the network's. A network written as code, and a layer written as no ONNX node, are refused by name.

- **A learning rate that follows the training loss.** `Plateau(patience, factor, minimum)` in a declaration, and `TrainingPlateau` in code, is PyTorch's `ReduceLROnPlateau` watching the loss the run trained on and never the validation loss; its rates are PyTorch's epoch by epoch (a fixture beside the tests holds them to it), and a warm-up may hand over to it, which PyTorch's own `SequentialLR` refuses. A schedule is asked for the rate after the losses of the epochs so far, and a run that goes on from a checkpoint under another schedule or another rate is refused, naming the epoch whose rate differs.

- **A history can be told how far back to read.** `History(key, value, new HistoryReach(shrink, window), orderBy)` reads the last `window` places of the order — a farm's last three flocks. Rows of one date are one place, so a window never cuts between them; what it holds is added up row by row in an order the same whatever order the rows are handed in; a window that holds nothing reads the mean of every training row, and a window needs no weight beside it.

- **A study prepares a pipeline for every candidate, and judges a model of several networks.** A pipeline handed for each candidate and deal is prepared for every trial, and each preparation is held to the rows the first was judged and measured on: the same validation rows on a deal for every candidate, and the same rows to be measured on throughout, since scores are chosen between only where they were measured alike. A candidate may declare several networks, each trained behind a pipeline of its own and judged by one number a `Judge` of the caller's gives for the networks a deal trained; the trial keeps every network's declaration and the result every network it trained.

- **A host can say how many threads one large product may be spread over.** `CpuBackend { Threads = n }` spreads a product of 2^24 multiply-adds or more over stretches of its rows, one thread to a stretch; a row is added up by one thread, so every product has the very bits it has on one. The default starts no thread.

### Improved

- **The light engine's product is worked a vector's width of columns at a time.** The answers have the very bits 0.13.0 gave, which a copy of 0.13.0's arithmetic and a digest of what it made hold it to; of a result that is no number only that is held, since which of two not-a-numbers an addition keeps is the processor's to say. Measured on one machine, a layer of 70 by 128 took 316 and now 47 microseconds, a product of 2^24 multiply-adds 17.3 and now 2.6 milliseconds, a layer of 256 4.7 and now 0.66, and a run of 640 flocks through 128 and 70 bands 23.8 and now 10.7 milliseconds an epoch. A weight's gradient is multiplied from the activations as they lie, so the turned copy is never made.

- **A step of Adam or AdamW is one pass.** What was about twenty operations of the engine and as many tensors for every parameter is one pass over the numbers that makes the bits those operations make — the same roundings in the same order, nothing fused — under AMSGrad and a coupled decay too; an engine that cannot is asked for the twenty as before. A table of 623 rows allocates 39 per cent fewer bytes an epoch and 640 flocks over 70 bands 54 per cent fewer.

- **A log-softmax row's largest is found by the vector instructions**, and again one value at a time where it is a nought of either sign or no number, since which of two is kept is the instruction's to say. Measured, 6 to 7 per cent on rows of 70 columns or more, the same bits.

- **A candidate is held to its space by value.** A learning rate of 99 for a range that stops at a tenth, a layer of two and a half units and a word the space never offered are refused before a network learns from them, naming the dimension; a sampler's answer used to be taken as it came.

### Fixed

- **A warm-up that handed over to a schedule that says more was written as less.** A `LinearWarmup` handing over to a schedule of the eighth version wrote a training part of the seventh; it now writes the later one.

- **A graph that asked for a later operator set than one of its nodes was written for was an invalid model.** A global pooling that drops its axes and a recurrent layer's last state stated their axes as an attribute, which operator sets 13 and 18 moved to an input, so a graph with a GELU beside them (operator set 20) would not load. The graph now states them as its own set does.

### Changed

- **A twenty-second package.** `DeepSharp.Export.Onnx` joins the twenty-one: `dotnet pack DeepSharp.slnx` makes all twenty-two, and the suite that answers its graphs through ONNX Runtime is the seventh.

### Refused, with the measured reason

- **A table model that reads a row a column at a time was built, measured and not kept.** Each column of a row turned into a token of its own — the column's value times a vector the layer learns, plus one — read by two encoder layers, averaged and put through a linear layer, with PyTorch's table model as the reference, was trained on five seeds against ML.NET's boosted trees on the same rows, by a rule written down before the first run: kept if it beat the trees by more than the spread of its seeds on either dataset. On the passengers (accuracy on the validation rows) it reached 0.8256 against the trees' 0.7744 with a spread of 0.0752; on the bike-sharing days (mean absolute error in bikes) 691.8 against 696.8 with a spread of 138.4. Neither is more than the spread, so the layer, its contract and its harness are removed.

- **A slice or a join on the seam.** A seam member for cutting a row out of a matrix, or for joining some, was held back on a number: the built LSTM spends 15 to 22 per cent of a step (light engine) and 22 to 37 per cent (libtorch) in the products that pick and place a step, against 97 and 81 per cent when it is written as code with a split and a join. That is not the half that would pay for breaking every outside engine. A product over a batch, which attention did need, is a capability an engine may have and not a member (see Added).

- **A validation plateau, and a schedule that sees the validation loss.** A rate that listens to the loss a model is chosen on lets the rows it is chosen on shape its weights; the plateau built watches the training loss.

- **A tree of Parzen estimators.** `ISampler` is the plug a cleverer search is written against, and one is not written here: a sampler that learns from its trials is a search of its own.

- **A vectorised exponential in the log-softmax, and a product with its right side turned.** Both change the last bit of some answers, which the release does not allow; the largest of a row is found by the vector instructions because it makes the same bits.

- **A mask of the padding that is not a step.** A recurrent or attention layer takes the mask of the padding as a step it is given (`Unpadded` from the same ids the embedding reads), and a mask a graph works out, a length for each series handed to a node, or a batch of numbers of unequal lengths is refused by name: the tokens already carry their padding.

- **Keras attention the layer cannot hold.** Over two series (a query and a value apart), with a mask handed in, with no bias, gated, over a window or over other axes than the steps, with a value dimension other than its key dimension, or with heads that each ask in more channels than the step is split into — `num_heads` times `key_dim` other than the step's width, which Keras's own text-classification example has — is refused: the first are refused at the layer by name, the last at the layer's projection by the shape the file holds (8x48 where the layer keeps 8x24), since a head here asks and answers in the step's width over the heads.

- **A fully masked row that is not a number.** PyTorch 2.14.1 makes zeros of an attention step with no key to look at, as ONNX's errata have it, and so does the layer, in every engine and in the graph it is written as.

- **A once-seen libtorch error with no repro.** The `toFloat` error seen once on a parallel training could not be made again: 750,659,072 additions of an implicit scalar on five threads under a gen-0 collection every millisecond made none, and 1,309 trainings in parallel in a minute made none. Nothing in the engine was changed on a theory; both soaks are kept as explicit tests, to be read and not gated.

- **Rows handed to a history at serve time.** They are not read: nothing is learned from the rows served, so a history served alone reads the last places of its training rows, the reference the model was fitted on.

## [0.13.0]

What a model is worth, and more ways to train it: data that is not a table, several networks answering as one, an interval and a reason with every answer, and a rate of its own for a part of a network. The sections below say what each brought.

### Upgrading from 0.12.0

- **The pipeline file is at version 12.** Everything written before still reads and means what it meant, and a pipeline that says nothing new writes what it wrote before, but for its number; the steps `read.texts`, `read.images`, `read.sounds` and `tokenize` are of the twelfth, and so is a column of kind `media`; 0.12.0 refuses a file of the twelfth whole, naming the version.

- **A network's part is at version 7.** It is written as the oldest version that says what it holds, per layer and per number, so a network that says neither a share of the rate nor a low-rank pair is written exactly as 0.12.0 wrote it, and 0.12.0 refuses a part of the seventh whole, naming the version, rather than stumbling over a key it does not know.

- **A network's file, a tree's file and the text of predictions name the second version when they hold an interval, and are otherwise written exactly as before.** 0.12.0 refuses a file of the second whole, naming the version, rather than reading past a key it does not know. A split that sets no rows aside writes no `calibration` key and no `rows.calibration`, so every pipeline written before is the same text.

- **A rule word after the word that gives a share of the rate no longer wipes it, and the other way round.** `Ruled` puts a penalty and a bound as it always did, and keeps what an earlier word put beside them: a hold, a share of the rate.

### Added

- **A part of a network can move at a rate of its own.** A parameter's rules say a share of the run's rate its numbers move at (`SlotRules.RateShare`), and the optimizer moves it by the rate the schedule gives the epoch times that share, on every optimizer; what an optimizer remembers of a parameter is worked out from its gradients alone, so a share changes how far a step goes and never what is remembered. It is said where every other rule of a parameter is said: `layer.ScaleRate(…)` in code, `.RateShare(…)` in a description in Keras's words and in a declaration, and `rateShare` on a declared dense layer or normalisation. A share is above nothing; to move nothing, hold the numbers still. A checkpoint records the shares and a run gone on under other ones is refused, naming each. Held to PyTorch's parameter groups, step by step, for Sgd, Adam, AdamW, RMSprop and Nadam, on the light engine and the native one.

- **A dense layer can keep a low-rank pair beside its held kernel.** A `LowRank` of a rank and an alpha, given where the layer begins, makes `lora_a` and `lora_b` next to the kernel, which is held: the layer answers with the kernel's product plus the pair's, scaled by alpha over the rank, and only the pair and the bias learn. The second matrix starts at nothing, so the first step's answer is the kernel's own. This is Keras's `enable_lora`, and the answers and a step of training are held to Keras's on every engine. A declared dense layer takes `rank` and `alpha`, and the chain has `.LowRank(rank, alpha)`.

- **A Keras model with a low-rank pair is read in both files Keras saves it to.** The archive Keras 3 saves holds the kernel merged with the pair's product and neither matrix, so the layer read from it holds that kernel and begins a pair of its own, whose second matrix is nothing; the HDF5 file Keras saved before holds the kernel, the bias and both matrices as they are, and they are placed by their names, since that file lists a layer's trainable numbers before the held kernel. Both answer as Keras answers and are trained further with the kernel held. An embedding made of low-rank factors is still refused by name.

- **A small table is measured on every slice of it, and a series on every place the cut can stand.** `Fold(k, i)` makes the i-th of k slices of the rows that are neither test nor predict the validation rows, a repeated record staying in one slice, and the test rows are the same on every fold; `SplitAtRandom` and `SplitStratified` take it, and the file says it with `folds` and `fold`. `Origin(k, i)` moves the cut between training and validation forward in a series — the training rows are the first i + 1 blocks of k + 1, validation is the next, and what follows is fitted on by nothing — and a gap keeps the last moments of the two apart as it does for one cut; the file says `origins` and `origin`. The fold or the origin says what validation is, so a validation share beside either is no use to it and only adds to the rows that are cut. Every fold is a pipeline of its own with a fit of its own, and a study takes its deals from them: each candidate is judged by the mean of its validation loss over the folds.

- **What the folds measured is laid beside itself.** `MeasuresAcross.Of(folds)` gives, for every measure of every part, the value of each fold, their mean, their sample standard deviation and the mean of the baselines; it refuses fewer than two folds and folds measured by different reports, and gives no verdict on how wide a spread may be. It belongs to the pipeline, so a network and a tree measured on the same folds are laid beside one another by the same report. `AcrossFolds()` in the charts package draws each measure as a panel: the mean of each part with its spread as a bar, beside the baseline.

- **Several networks, one answer.** `prepared.TrainEnsemble(members)` trains declared networks — the best few of a study, `result.Top(3)`, or one declaration under several seeds, `step with { Seed = 2 }` — behind the one fit of a pipeline, and `TrainedEnsemble` answers as one: the rows are replayed and named once, each member answers them, and the answers meet only once each has come back into the answer's own units, since the mean of exponentials is not the exponential of the mean. Numbers are averaged; classes are averaged as chances or counted as votes (`Blend.Average`, `Blend.Vote`), a tie going to the higher mean chance, and votes of an amount are refused. The pipeline's report measures the ensemble beside each member on the very same rows (`EnsembleMeasures`), `BarsWithMembers()` draws them, and the test rows choose nothing: how many members, and which, are chosen on the validation rows. The same declaration under the same seed twice is refused, naming both; networks trained behind another fit are refused as members. What the ensemble said together is no one text, so its measures do not cross as predictions text; each member's do.

- **An ensemble has a file of its own.** `TrainedEnsemble.ToJson()` and `FromJson` keep its version, its blend, every member's network and the one pipeline they were trained behind; the single network's reader and the ensemble's each refuse the other's file by name, and a file whose members were trained behind another fit than its pipeline is refused. A text holds about 40 million parameters (five trained members of 5.3 million parameters were measured at 25.6 characters a parameter, written in 0.7 seconds and read in 1.1, allocating 36 bytes a parameter); an ensemble past that is refused by name before anything is written. 0.12.0 refuses the file whole.

- **Rows set aside to calibrate an interval on, and the interval itself.** `Calibrate(0.2)` before a split sets a fifth of the rows aside as a part of its own, `Part.Calibration`: nothing is fitted on them and nothing is chosen by them, so the errors a model makes there are the errors it will make on rows it has not seen; a split by chance deals them by the test seed, so they are the same on every deal. `trained.WithInterval(0.1)` — the level is required — works out, by split conformal prediction, the margin all but a tenth of those errors stay under, in the answer's own units: the ⌈(n+1)(1−α)⌉-th smallest. A network, an ensemble (the margin of its combined answer) and a tree each take it; every answer then comes with a `Lower` and an `Upper`, and the report measures `Metric.Coverage` and `Metric.Width` of it on the test rows beside the training rows' average given the same margin. Too few rows for the level are refused naming how many there are and how many it takes; answers that are classes are refused, since a class has a chance and no width; training further gives a new network, which has no interval. It holds for rows exchangeable with the calibration rows, on average over rows and not for any one of them; a series whose later rows differ from its earlier ones breaks it, and this does not claim otherwise.

- **Why a model answers as it does.** Three questions, asked of the columns the rows were read with and not of the numbers a column was made into, so a category is one value and a log is undone: `Leaning` — how far the answers move when a column's values are shuffled among the rows, column by column, with the spread over the shuffles; `Curve` — what the answers do as one column moves through its range, from the smallest to the largest of the rows handed in for a number and through every value the training rows held for a category; `MakeUp` — what each column adds to one row's answer, by sampled Shapley values after Štrumbelj and Kononenko, which add up to the answer less the background exactly. The model is perturbed and replayed through its pipeline, so nothing is fitted and nothing is learned, and the seed and the number of draws are the caller's to name — neither has a default. A network, an ensemble and a tree are asked by the same arithmetic (a tree now serves rows that have arrived, `TrainedMLModel.Predict(rows)`), and `Leaning()`, `Curve()` and `Parts()` in the charts package draw the three. The first is a model's reliance on a column, worked out of the answers themselves: it needs no answer to compare with, where scikit-learn's permutation importance measures a rise in error and so gives no number for rows whose answers are yet to come.

- **Pictures, recordings and texts as rows.** A column can hold an array of numbers of one shape a row, kept whole: `schema.Media("image")` declares it, and a reader writes each cell as a kind, a shape and a payload (`u8[28x28x1]:…`, built with `MediaCell.Pixels`, `Samples`, `Floats` or `Ids`). Every array of a column has the shape of the first — one that has another is refused, naming its row, and nothing is resized — and a row is known by what its array holds, not by where its file lay. What is handed to a learner is the arrays flattened into `name.0`, `name.1` and so on, with the shape of one example beside them, so a convolution reads an image whole and a dense layer reads it as a row, and the size is never stated twice. Sixty thousand pictures of twenty-eight by twenty-eight peak at about 0.7 GB in the process, measured.

- **Three readers that make them.** `.ReadTexts(path)`, in the core, `.ReadImages(path, new ImageShape(width, height, channels))` in the new `DeepSharp.Pipelines.Images` and `.ReadSounds(path, new SoundShape(rate, length, channels))` in the new `DeepSharp.Pipelines.Sound` read a folder to a class: a file a row, in the order of its path, the folder it stands in as `label` and a column of nought and one for each class, so `Labels` hands the answer over. A picture or a recording of another size, length, channel count or rate is refused, naming the file and both shapes, and never resized, cut, mixed or resampled. The pictures are decoded by StbImageSharp 2.30.16 and the recordings by NAudio.Core 2.4.0, the managed part alone, and neither brings a native library. The notebook leaves all three out, with the reason, since every view of a block would read every file again: read them in a C# cell and hand the rows over.

- **A variation of the training rows only.** `RandomFlip`, `RandomCrop` and `GaussianNoise`, in a network written as code and in one declared in a pipeline, vary each batch while the network trains and nothing while it answers. Each draws from a seed of its own at the layer's place, the epoch and the step, so the run's seed moves none of it, a resumed run draws what it would have drawn, and the rows the pipeline hands over — and so every report — are never varied. A variation stands first.

- **Text cut into ids.** `.Tokenize(column, length, vocabulary)` learns the words of the training rows alone — a run of letters and digits, in lower case, the most frequent first up to the size said — and writes every row as that many whole numbers: nought for padding, one for a word the training rows never held, the words from two. A longer text is cut at the length. The ids are handed over as they are and never scaled, and a new layer, `TokenEmbedding(vocabulary, width)`, looks each up in vectors it learns and averages them, leaving the padding out, so a long text and a short one are on one scale. It is in the declared network as `tokenEmbedding`, and the libtorch engine answers it as the core does.

- **A tree reads pictures too.** A pipeline of pictures trained with an ML.NET trainer hands the trainer the pixels flattened, as any other row of numbers.

### Fixed

- **A trained ML.NET model asked for its file twice wrote two different files.** ML.NET stamps the entries of its archive with the time it saves them, in steps of two seconds, and the archive was saved again at every call, so the bytes a digest bound could differ from the bytes written next. The archive is saved once for a trained model, and the model `WithInterval` returns shares it.

### Changed

- **The charts, the data-frame reader and the indicators are built on MatPlotLibNet 1.18.2**, and every package reference is taken at its newest version when the release is made, but for two pins that name their reason in the project: Verso.Abstractions's range, and NAudio.Core 2.4.0, the newest that runs on .NET 8 — its 3.x is built for .NET 9 and later.

## [0.12.0]

A model watched after it ships. The likeness of the parts measured how far training, validation and test lie apart, once,
while every row was there; a pipeline read from its file keeps what its steps learned and not the rows they learned it from,
so the rows a served model met had nothing to be measured against, and a model whose world had moved on went on answering as
if it had not. A pipeline can now keep its training rows, counted, and a window of served rows is measured against them by the
same two distances and the same rule as the likeness of the parts, flagged above a bound the person sets, beside the rows each
distance was worked out from and the moments the window spans. Nothing is learned from the served rows, so the reference stays
the one the model was fitted on.

### Upgrading from 0.11.0

- **The pipeline file is at version 11.** Everything written before still reads and means what it meant, and a pipeline that
  says nothing new writes what it wrote before, but for its number; 0.11.0 refuses a file of the eleventh whole, naming the
  version. `watch.reference` is what a file of the eleventh can say that an older one could not.

- **A model trained behind a 0.11.0 pipeline serves as it did, and is watched once both are made again.** Its pipeline keeps
  no training rows, so a window has nothing to be measured against; fitting the pipeline again with the watch makes another
  fit — the counts are part of it — and a network is held to the fit it was trained behind, so the network is trained again
  behind the new one.

- **What a fit sees can be a list.** `FittedStepValues.Saw(name, words)` and `Saw(name, numbers)` write a list of words or a
  run of numbers as seen, beside the count `Saw(name, count)` always wrote: written down for a person, or for a window measured
  later, and never read by a replay, which a test holds every step that ships to.

### Added

- **A pipeline keeps the training rows a served model is measured against.** `watch.reference` (`.Watch(warnAbove,
  columns…)`), below the split, counts the training rows of every column it watches — each value of a column of numbers once
  with how many rows hold it, each word with its count, a moment as the days it stands from 1970, and the rows that hold none
  — and writes the counts into the fit as what it saw. Its replay changes nothing and reads nothing, so a pipeline that
  declares it serves rows exactly as one that does not. Left unnamed, it watches every column but the id, the answer and the
  columns the rows are ordered or divided in time by, which every window holds otherwise than the training rows by
  construction. Its bound has no default and is its own, since a pipeline may declare no likeness to borrow one from.

- **A window of served rows is measured against them.** `prepared.Watched(window)` replays the rows with what the training
  rows taught every step above the watch, stops there — so a category is still a word, and one the training rows never held is
  measured rather than refused by an encoder below — and gives a `WindowLikeness`: for every watched column the distance its
  kind takes, the two-sample Kolmogorov–Smirnov distance for numbers and moments and the total variation for words, whether it
  is above the bound, and how many rows of the window and of the training rows held a value and how many held none; and for
  the window, how many rows it held and the first and the last moment in the first column its rows are ordered or divided in
  time by. A column of which the window or the training rows hold no value has no distance and no flag. A pipeline read from
  its file measures a window exactly as the run that wrote it, and a window of exactly the test rows is as far from the
  training rows as the likeness of the parts says the test part is.

- **The windows are drawn one beside another.** `windows.Distances()` in `DeepSharp.Charts` draws every watched column's
  distance window by window as a line, under the bound, the windows at their first moment when every one has one and numbered
  from one otherwise; a window without a distance for a column leaves its line open there. Windows measured by another watch
  are refused rather than drawn as one.

- **What a watch costs, measured.** A hundred thousand training rows of fifty columns — forty of numbers written with every
  digit, so that every value is its own, the most a column can keep, and ten of twenty words each — watched whole, on one
  Windows machine on .NET 10: the fit takes 5.8 seconds where the same pipeline without the watch takes 4.1; the file is 173 MB
  and is written in a second; reading it back takes 1.4 seconds and the text a network carries of it 1.8; a window of a
  thousand rows is measured in 0.3 seconds; and a server that reads the file and the text beside it holds 2.4 GB, at most
  4.3 GB while it reads. The same columns kept to two places make a file of 12 MB, read back in 0.3 seconds, measured in 0.07
  and served in at most 352 MB. Naming the columns watched is how the file is kept small.

- **Every release shows what it brought in code.** The wiki's Examples page has a section to each release, the newest first,
  what is new and what was improved, each with a line on what it buys and a block written against the library as it is now;
  the start page's row for a release leads to it, and a test compiles every block. A call renamed since has no block.

- **The repository carries the roadmap.** `ROADMAP.md` is the table of the wiki's roadmap, what is done and what comes next in
  order, held to the wiki's by a test; every row's section stays on the wiki.

### Changed

- **The likeness of the parts is worked out from counts.** `evidence.likeness` counts each part's values once and measures the
  counts, by the same code the watch uses, and gives to the bit what it gave before: the counted forms of both distances are
  held to the one-by-one ones over four thousand random cases, ties among them.

- **A pipeline's text holds the pipeline once.** `PipelineText` kept the text twice — as written and without its version, for
  the digest two fits are compared by — and keeps the second's digest now, so a network's file read back holds half what it held
  of its pipeline. On Windows, where the JSON writer ends its lines otherwise, writing a text this large also leaves about a
  gigabyte in .NET's shared buffers once, which every text after reuses.

### What was decided, and why

Each of these was settled before the watch was built; the first is the one thing the code refuses.

- **A window measured against a pipeline that keeps no training rows** is refused: "This pipeline keeps none of the rows it was
  fitted on, so the rows it is served have nothing to be measured against." A file holds no rows unless a step keeps them, and
  the refusal names the step to declare. A pipeline that keeps them at two places is refused too, since a window is measured
  against one.
- **A summary of the training rows** — a sketch of their quantiles, a histogram — is not kept: a summary changes the distance,
  and the watch promises the one the likeness of the parts measures.
- **A series of windows held by the library** is not built: the library holds nothing between calls, and the caller groups the
  rows by the question it asks — a day, an hour, a farm — which the library cannot know.
- **A least window** is not set: a window of a few rows is flagged as the likeness of the parts flags a small part, above the
  bound, and every column says how many rows its distance was worked out from beside it. A least size would be a second rule
  for when a distance counts, and a number the person never set.
- **The share of gaps** has no flag of its own: the two distances are what is measured, and the gaps of the window and of the
  training rows are reported beside them as counts.
- **For words the distance is the total variation**, half the sum of how far each word's share moved, where Deequ, NannyML,
  SageMaker and TensorFlow Data Validation take the largest move of any one word: the likeness of the parts measures words so,
  a window is measured by the same rule, and the two agree when one word moves.
- **A cap on how many words a column keeps** is not built: it would be a second rule for which columns are watched, and the
  person names them.
- **`evidence.likeness` keeps its default columns**, the ones the rows are ordered and divided by among them, though the watch
  leaves those out: a verb never changes its meaning in place.
- **A file is stamped with the version of the library that wrote it**, the eleventh for every file 0.12.0 writes, never with
  the oldest version its steps would need: a writer that looked through the steps to choose its number would be a second rule
  for what a file is.
- **No p-value is given**: the usual test answers whether two sets of rows could come from one distribution, and over a
  hundred thousand training rows it says no to windows a few hundredths apart, which nobody would act on; the bound is on how
  far apart is too far, and the distance says that.

## [0.11.0]

The third letter of the flock team, and the words a model is written in. The team that weighs flocks asked for a number
written down as how far it fills a few bins, for the periodic embedding of a number, for a report of how alike the parts of a
split are, for a search over networks that can stop a hopeless trial, choose a setting only when another is chosen and go on
from trials it ran before, and for a running statistic of each key that a single new flock is served with as the training rows
were. Each is here, fitted on the training rows alone where it learns anything, and replayed unchanged. Beside them stand the
words a model is written in that the frameworks have and this library did not: the smooth activations a transformer is made of,
the leaky, parametric and self-normalising ones, softmax as a layer, the normalisations over groups of channels, over one
example's channels and by the root mean square, a category as a small vector, the losses of absolute errors, of outliers, of
quantiles, of a rare class, of margins, of counts and of softened labels, and the measures F1, the area under the curve, the
error as a share of the answer and the Brier score with its reliability curve. Each word's numbers are held to the framework
that has it, forward and backward on every engine, and each is read from the Keras, ONNX and PyTorch files that say it — ONNX's
in the operators its newer sets have and in the several operators PyTorch's exporters spell it in for older ones.

### Upgrading from 0.10.0

- **The pipeline file is at version 10.** Everything written before still reads and means what it meant; 0.10.0 refuses a file of
  the tenth whole, naming the version. The new steps (`encode.piecewise`, `history`, `evidence.likeness`), the new words of a
  declared network and the new measures of a report are what a file of the tenth can say that an older one could not.

- **The tensor seam has two more operations, `Sin` and `Erf`.** An engine written outside the library implements both before it
  builds against this release, as it implemented `FirstLargest` for 0.9.0: the sine is what the periodic embedding turns a number
  round with — a cosine is the sine a quarter turn on — and the error function is what the exact GELU is written in, which no
  operation the seam had composes. The light engine works the error function out itself, since .NET has none; the libtorch engine
  asks libtorch. The packages that hold an engine move to 0.11.0 together with the core.

- **`IEvidenceVisitor<TResult>` has a fourth member, `Visit(PartLikeness)`.** A visitor written outside the library adds it. The
  likeness of the parts is the fourth kind of evidence, beside a profile, a correlation and a model's measures.

- **A run can judge its epochs by the average of its weights.** `FitOptions.JudgedByAverage`, `judgedByAverage` on
  `learn.network` and `.JudgedByAverage()` on a chain judge each epoch by the average `Average` keeps rather than by the weights as
  they stand, so early stopping that restores the best epoch restores the best average: the two questions 0.10.0 refused to
  answer at once become one. Without it a run is judged as before, and the refusal of `Average` beside `RestoreBest` stays, with
  its reason, since the best weights and the average are then two answers. A checkpoint of a run judged so is written as the sixth
  version of its training part, which 0.10.0 refuses by its number, and a run is held to the judging its checkpoint was taken
  under: going on under the other is refused, naming both. Running statistics are averaged by nothing: the references disagree
  about whether an average of weights should carry them, and a normalisation answers from the statistics its training rows left.

- **A search can stop a trial that is not going anywhere, choose a setting only when another is chosen, and go on from trials it
  ran before.** `Study.Pruner` is handed the `Progress` of each deal as it ends — the deal, the scores so far and the trials
  before — and stops the trial when it says so; `MedianPruner(startup, warmUp)` is Optuna's rule, stopping a trial whose score so
  far is worse than the median of the trials before at the same deal, after so many trials and so many deals. A trial stopped so
  says `Pruned`, is never the best, and keeps what it heard in `Heard`. A dimension's `OnlyWhen` names the choice of another
  dimension it is drawn under, so a rate of momentum is drawn only for the optimizer that has one; the space refuses a dimension
  that names one declared after it. `Study.Run(pipelineFor, earlier)` goes on from the trials handed to it — their numbering, their
  candidates and the space they were drawn from held to this study's, each refused by name otherwise — and retrains the best of
  them on every deal, refusing a result whose scores differ from those it was handed. A pruner is refused beside a `Score` of the
  caller's own, since a pruner judges the scores the study takes and a score of one's own can mean anything. The tree-structured
  Parzen estimator is not written here: a sampler written outside the library goes behind `ISampler`, whose contract now says that
  a dimension not drawn under the choices drawn has no setting at all.

- **A number can be written down as how far it fills a few bins.** `encode.piecewise` (`.PiecewiseLinear(column, bins)`) learns
  the edges of so many bins from the quantiles of the training rows, edges that fall together counted once, and writes each value
  as a column per bin: one where the value lies beyond the bin, nought before it, and the share of the bin in between —
  Gorishniy et al.'s piecewise linear encoding. A value beyond the training rows' ends is let through, held at them or refused, as
  the step says, and a column that never changes is refused. Edges taken from the answer — their target-aware form — are not
  built: they read the answer to place a feature's edges, which is a second rule for the same edges and one that the rows a model
  is measured on would have to replay without their answers.

- **A running statistic of each key is written beside every row.** `history` (`.History(key, value, shrink, orderBy…)`) writes
  the mean of a column over the training rows of the row's key that come strictly before it on the order the ordering columns
  give — a moment, then a whole number, say — pulled towards the mean of every training row by as many rows' weight as `shrink`
  says; a key the training rows never held has that mean. A served row is answered from the training rows alone, so a single new
  flock gets the history its key had, which a window over the rows handed in with it could not give: one flock handed alone has no
  rows before it, which was the team's very complaint. A row whose ordering columns have a gap is refused, naming the row.

- **The parts of a split can be compared.** `evidence.likeness` (`.Likeness(warnAbove, columns…)`) sets out, column by column,
  how far apart training, validation and test are — the two-sample Kolmogorov–Smirnov distance for numbers, ties taken whole as
  scipy takes them, and the total variation for words — beside the rows each was worked out from, and flags every distance above
  a bound that has no default. It reads the features of every part, never the answer, warns and never refuses; the notebook draws
  it as a table.

- **A layer, a loss and an output say more words.** The activations `Gelu` (exact, or the hyperbolic tangent's approximation),
  `Silu`, `Mish`, `LeakyRelu`, `PRelu` (one share, or one for each channel, starting at a quarter), `Elu`, `Selu` and `Softmax`
  as a layer; the normalisations `GroupNorm`, `InstanceNorm` and `RmsNorm`; the periodic embedding `Periodic`; and `Embedding`.
  Each is a kind a network's file names, and each is held to PyTorch's numbers — forward, the gradient of the example and of every
  number it learns, and the slope at nought too — on every engine. The losses
  `MeanAbsoluteError`, `Huber`, `Quantile`, `Focal`, `Hinge` and `Poisson`, and a `Smoothing` on `CrossEntropy` and
  `BinaryCrossEntropy`, are held to PyTorch's values and gradients likewise. `OutputActivation` gains `Exp`, through which a
  Poisson loss on logarithms gives its rates, and `Margin`, by which a hinge's outputs are read as classes at nought. `Loss.Applies`
  is public and says a softmax before a loss that applies the softmax itself, as it said a sigmoid before a binary cross-entropy:
  a stack that ends in one is refused where it is compiled, and a description that ends in one leaves it out; the sigmoid's
  sentences are as they were.

- **A softened loss raises a network's part to the sixth version.** A cross-entropy or a binary cross-entropy that softens its
  labels writes `smoothing` into the network's part, which is then the sixth version, refused by 0.10.0 by its number rather than
  by a key it does not know; a loss of the settings it always had writes what it always wrote. A new kind of layer or loss is
  written as the second version, as new kinds have been: an older library refuses it by its name.

- **A declared network says the new words in both vocabularies, each filling in its own library's numbers.** `learn.network`
  takes `gelu`, `silu`, `mish`, `leakyRelu`, `prelu`, `elu`, `selu`, `softmax`, `rmsNorm`, `periodic` and `embedding`, and the
  losses `meanAbsoluteError`, `huber`, `quantile`, `focal`, `hinge` and `poisson`, with `smoothing` on the two cross-entropies,
  which is left out where there is none. `.WithTorch(…)` and `.WithTensorflow(…)` write each library's own number where a caller
  leaves one unsaid: a leaky slope of a hundredth or three tenths, one share for a parametric rectifier or one for each feature, a
  root-mean-square epsilon of a single-precision step or a millionth, a focal loss's alpha of a quarter or none, and a count
  loss on logarithms or on rates. The periodic embedding's `sigma` has no default in either: the right spread depends on the data,
  its authors searched it for every dataset, and a number nobody chose would be a choice made for the person. The words that work
  on an image — a normalisation over groups of channels or over one example's channels, which measure each over the places an
  image holds, where a row has one — are not words of a declared network, whose rows a pipeline hands over flat.

- **An embedding reads the block a category was written down as.** `PreparedData.CategoryBlock(column)` names the columns an
  encoder wrote a column of words down as, in the order of its categories, the column kept for an unseen one and the gap marker
  among them, so exactly one of them holds a one in every row; `embedding` on `learn.network` (`.Embedding(column, width)`) turns
  that block into a vector it learns for each, the unseen category and the gap each with their own. The block times the vectors
  is the row a framework's embedding looks up by the category's place — the same numbers, by a product the seam already had — so
  nothing changes in what a pipeline hands a network or serves. Embeddings read the rows as the pipeline hands them, so they stand
  before any other layer.

- **A report measures F1, the area under the curve, the error as a share of the answer, and the Brier score.** `f1`, `auc`,
  `mape` and `brier` are scikit-learn's, held to it to twelve places: F1 and AUC label by label and averaged, the Brier score of
  one answer's chances or of the chances across labels of which a row holds one. Drawn, the Brier score stands beside the
  reliability curve of the chances, the rows dealt into ten bins of as many rows each.

- **The readers read the new words.** From Keras: the activations gelu, silu and swish, mish, leaky_relu, elu, selu and softmax
  wherever they stand; the layers LeakyReLU, PReLU, ELU, Softmax, GroupNormalization — of a group for every channel, an instance
  normalisation — RMSNormalization and, as the first layer over one category's place, Embedding; and the losses mean absolute
  error, Huber, Poisson, hinge and binary focal cross-entropy, and the label smoothing of the cross-entropies. From ONNX: Gelu,
  LeakyRelu, PRelu, Elu, Selu, Mish, InstanceNormalization, GroupNormalization as operator set 21 has it — a scale and a shift
  for each channel, where the sets 18 to 20 that also have it keep them for each group — RMSNormalization and a softmax between layers; and the spellings PyTorch's two exporters write for an older set — the GELU as Div, Erf, Add and two
  Muls, or as its hyperbolic tangent's chain, the SiLU as a Sigmoid and a Mul, the mish as a Softplus, a Tanh and a Mul, a group
  normalisation as a Reshape, an InstanceNormalization and a Reshape back, and a root-mean-square normalisation as Pow,
  ReduceMean, Add, Sqrt, Reciprocal and two Muls — each recognised only where every number in it is the word's own and nothing
  outside it takes a value it makes, and each held to a graph an exporter made. From PyTorch: a parametric rectifier's shares and
  an embedding's vectors.

- **What is refused, and why.** Each of these was looked at and is refused by name, where something says it:
  - Keras's `LayerNormalization` with `rms_scaling` works its scale out from the variance of the values rather than the root of the
    mean of their squares, as Keras itself now warns as it deprecates it: a normalisation by the root mean square is read as Keras's
    `RMSNormalization`.
  - PyTorch's `SmoothL1Loss` is the Huber loss over its beta, so it is not a second word: `huber` with its delta at that beta
    learns the same network, its loss beta times as large.
  - ONNX's `GroupNormalization` of operator sets 18 to 20 scales and shifts each group, and a group normalisation here scales and
    shifts each channel, as ONNX's does from set 21.
  - A spelling of several ONNX operators that is not one an exporter writes, or whose numbers are not the word's own, is no word:
    its nodes are read, or refused, one at a time.
  - An ONNX embedding is a `Gather` over a batch of whole numbers, and a network here takes single-precision numbers: the
    vectors go in through the PyTorch or the Keras reader, or by hand, over the category's ones and noughts.
  - The periodic embedding is no layer of PyTorch, Keras or ONNX, so no reader reads it: its numbers go in by hand.
  - Keras's embedding is read as the first layer over one place per example; one that masks the place nought, or whose vectors are
    low-rank factors, is refused, and so is a Keras PReLU with a share for every value of an image, where it goes in.
  - The focal loss is of labels of nought or one, as torchvision's is, and a softened label is refused: the power it weighs a
    label by is worked out from the logarithm of the chance the label is given, which for a label of nought or one is minus a
    softplus and never infinite, and for any other is not. A Keras focal loss that softens its labels is refused for the same
    reason. The hinge takes labels of nought or one and reads them as minus one and one, as Keras turns such labels; a label of
    minus one, which Keras also takes, is refused, since a label here is nought or one wherever it is written.
  - The mean absolute percentage error of a part that holds an answer of nought is refused, naming the row: scikit-learn divides by
    the smallest number above nought instead, which makes that row's error as large as a number gets and the measure say nothing
    else.
  - The area under the curve of a part in which every row holds a class, or none does, is refused: there is no curve to sweep, and
    scikit-learn says the area is not defined there and gives no number.
  - The Brier score of labels of which a row holds any number is refused: scikit-learn, handed them, takes each row for one class
    of many, warns that the chances do not add up to one, and still gives a number, which measures nothing these labels mean.
  - The expected calibration error is not a measure: binned, it misjudges most the models that are best calibrated (Roelofs et
    al.; Nixon et al.), and the Brier score, a proper scoring rule, bins nothing.
  - A leaky slope below nought is refused, as Keras refuses it, and so is an exponential unit's alpha below nought, which would
    bend the values below nothing upwards.
  - The quantile loss is in neither PyTorch's nor Keras's core, so a network read from either is told it by its caller, as an ONNX
    or a PyTorch network is told every loss.
  - From the flock team's letter: the tree-structured Parzen estimator is not written here, by the same rule that keeps every other
    sampler behind `ISampler`; a periodic embedding's spread, a history's shrink, a likeness's bound and a pruner's start and
    warm-up have no defaults, since each depends on the data; the cosine is the sine a quarter turn on rather than an operation of
    its own; and a run that is cancelled gives nothing back, whatever it had trained.

- **Verso 1.2.3 runs a notebook's post-processors in every host, and the guard says so.** Verso's serve, its command-line
  converter and its editor all ask the notebook's post-processors now, so a notebook of blocks saved as Jupyter from any of them is
  refused by the same guard; Jupyter keeps a block's kind only for Verso, and every other program shows each block as a raw cell.
  The guard's messages and its documentation say this rather than naming the hosts that once skipped it.

- **The notebook, the schema and the verb reference follow.** `VERBS.md` and `pipeline.schema.json` hold the new steps, words and
  measures, and the properties panel and the form edit every one of them.

### Fixed

- **A file written whole is moved into place again when Windows refuses the move for a moment.** `WriteWhole`,
  `WriteWholeAsync` and `WriteWholeOnceAsync` moved a file into place once, and a refusal at that moment was the answer.
  Windows refuses a move, with "access denied" or a sharing violation, for as long as something looks at the file — a virus
  scanner, an indexer, a synchronisation client — and then lets go, and no process need be holding it that anyone can name.
  Measured on the columns a notebook saves beside itself, with several notebooks working at once in one process, about one
  save in four hundred and seventy was refused so, and a person met it as "The saved columns could not be written beside the
  notebook". The move is now made again for up to three seconds, with pauses that grow from a millisecond to fifty. A folder
  where the file is meant to go, a file marked read-only, a file that is already there and a missing folder are refused at
  once as before, and what is still refused after the three seconds is the same exception as before. Over the same flow none
  of 137,094 saves was refused, where 271 of 126,921 had been.

## [0.10.0]

Everything the parts can be told. A layer here took what it needed and little else — a dense layer always had a bias, its
numbers always started the same way, every layer learned, and a padding added noughts or one value and nothing more — and the
optimizer and the run around it took a rate and a few switches. A source that said more was refused at the setting that said
it. This release builds what those refusals named: a layer without a bias, a normalisation without its scale or its shift, a
say in how a layer's numbers start, a padding that takes its places from the example, a penalty and a bound on a layer's
numbers, a layer held still while the rest learns, the options PyTorch's optimizers have, and a run that clips each gradient
value, steps once every several batches and keeps an average of its weights. Each is held to the same proof as the rest — its
numbers matched, step by step, to the framework that has it, on every engine — and each is read from the Keras, ONNX and
PyTorch files that say it. A part that says none of them is written as it always was.

### Upgrading from 0.9.0

- **The pipeline file is at version 9, and a network's parts are at version 5 where they say something new.** Everything written
  before still reads and means what it meant. The new settings of a declared network — those of a dense layer, a
  normalisation, an optimizer and the step — are optional, mean what the file meant by not having them, and are not written
  when they hold that meaning, so a pipeline that says none of them writes what it wrote before, but for its number. 0.9.0
  refuses a file of the ninth whole, naming the version, as it refuses any newer file. In a network's own file a part is
  written as the oldest version that says what it holds, so a layer without a bias, a padding that fills from the example, a
  number that carries a penalty, a bound or a hold, an optimizer with one of the new options and a run that uses one of the new
  options are the fifth version, which 0.9.0 refuses by its number; every other part is as it was. The repository holds files
  the published 0.9.0 packages wrote, and a test reads, writes again and serves every one of them.

- **A bias, a scale and a shift can be absent, so the properties that hold them can be null.** `Dense.Bias`
  and `Convolution.Bias`, which the transposed and depthwise convolutions have too, and the `Weight` and `Bias` of
  `BatchNorm` and `LayerNorm`, are `Parameter?` now; the constructors that take tensors take `Tensor? bias`. A layer made as it always was has all of them, so
  code that reads one gets the same answer, and the compiler's nullability warning is the only thing that can say otherwise —
  the build records no difference from 0.9.0. A layer without them lists no slot for them, so a slot's path is what it was
  wherever the slot exists, and nothing is renamed.

- **A layer begins with a `Beginning`, which takes the seat the draws had.** `new Beginning(draws)` starts a layer exactly as
  the draws alone always did, and the constructors and words that take draws stay beside the new ones. A `Beginning` can also
  say how the weights start (`Weights`), how the bias starts (`Bias`) and that there is no bias (`WithoutBias`). Nine initialisers
  are public: `KaimingUniform` and `FanInUniform`, which PyTorch starts a layer with and which are still what a layer starts
  with, `GlorotUniform` and `Zeros`, which are Keras's, and `Ones`, `Constant`, `Normal`, `TruncatedNormal` and `Orthogonal`.
  The weights are drawn before the bias whatever starts them, so a layer that changes how its bias starts starts its weights
  where they started, and a test holds the numbers every layer starts at to what 0.9.0 gave. A normal start's default spread is
  five hundredths, as its documentation now says; it said a fiftieth, which no number ever followed.

- **A layer, a normalisation and a padding say what they leave out and what they fill with.** `Dense(units, new Beginning {
  WithoutBias = true })` and the same for the convolutions; `BatchNorm(new Affine { WithoutScale = true })` and the same for
  `LayerNorm`; `Pad1D(sides, Filling.Mirror)`, `Pad2D` and `Pad3D` with `Filling.Repeat` or `Filling.Wrap`. A mirror pads by at
  most the length less one and a wrap by at most the length, as PyTorch's `reflect` and `circular` do; a padding beyond that is
  refused by name when the layer is shown an example, and a value beside a filling other than the constant is refused. A
  declared dense layer takes `bias`, `weights` and `biasStart`, a declared normalisation `scale` and `shift`, and a chain says
  `.Dense(units, bias: false)`, `.BatchNorm(scale: false)`. `bias` false beside a `biasStart` is refused where the step is made. The forms 0.9.0 had, `.Dense(units)`, `.BatchNorm(momentum, epsilon)` and `.LayerNorm(epsilon)`, are still there and mean what they meant.

- **A parameter can carry a penalty, a bound and a hold, and the loss a run reports includes the penalty.** `Parameter.Rules` is
  a `SlotRules`: an `L1`, an `L2` (Keras's regularizers, with no half), a `MaxNorm` (Keras's, for each unit, applied after every
  step) and `Held`. A penalty is added to the loss in training and in validation alike, over the numbers that learn, so a run
  with a penalty reports a larger loss than the same run without one, and early stopping compares losses that include it. A
  held parameter is moved by nothing, is out of the loss's gradient, and has no memory in the optimizer; a normalisation all
  of whose numbers are held reads its running statistics in a training pass. `layer.Hold()` and `layer.Release()` hold
  everything a layer keeps; `Ruled(weights, bias)` and `Held()` say it in a description's words; `l1`, `l2`, `maxNorm` and
  `learns` say it in a declared dense layer and `learns` in a declared normalisation, and `.L1(…)`, `.L2(…)`, `.MaxNorm(…)` and
  `.Held()` say it in a chain. A bound on a transposed convolution's kernel is refused by name, since its kernel is not laid
  out by each unit it makes. A checkpoint records which layers were held, and a run that goes on under another set is refused,
  naming the layer.

- **Optimizers take the options PyTorch's have.** `Sgd` takes `WeightDecay`, `Dampening` and `Nesterov`; `Adam` takes
  `WeightDecay` and `AmsGrad`; `AdamW` takes `AmsGrad`; `RmsProp` takes `WeightDecay` and `Centered`; `Nadam` takes
  `WeightDecay`. Each does nothing unless asked, as in PyTorch, and each was matched to torch step by step on every engine. The
  weight decay is added to the gradient once, in the one place every optimizer's step passes through, and AdamW keeps its own
  decoupled decay. Options that do not go together — Nesterov's momentum without a momentum, or beside dampening — are refused
  by name where the optimizer is made, whichever door it came through. A network declared in Keras's words is refused the
  options Keras's optimizers do not have or run otherwise, naming `.WithTorch(…)`. `Optimizer.Validate()` is public.

- **A checkpoint refuses a tensor its optimizer does not keep, as it already refused one it lacks.** The memory of an optimizer
  that holds a tensor under a name the optimizer does not use was ignored; it is refused now, naming the tensor, so a
  checkpoint of one optimizer cannot be gone on from under another.

- **A run can clip each gradient value, step once every several batches and keep an average of its weights.** `FitOptions.ClipValue`
  brings each gradient value to a bound before the norm is clipped; `StepEvery` takes a step from the mean of the gradients of
  that many batches, and a window never goes across the end of an epoch; `Average` keeps an exponential moving average of the
  weights and leaves the network holding it when the run has finished, and is refused beside restoring the best epoch's weights.
  The reason is that an epoch is judged by the weights as they stand, not by their average: the best epoch's weights and the
  average are then two different answers to which weights the run ends holding, and a run that asked for both would have to
  drop one of them without saying so. Early stopping that does not restore goes with an average, and stops the run when the
  weights as they stand no longer improve. Their keys on `learn.network` are `clipValue`, `stepEvery` and `average`, and the chain has `.ClipValue(…)`, `.StepEvery(…)`
  and `.Average(…)`. A gradient that holds a value that is not a finite number is refused by name rather than clipped. No member
  was added to the tensor seam for any of this: the larger, the smaller and a value held between two bounds are made of
  operations an engine already had, and an engine written outside the library has nothing new to write.

- **A checkpoint records the new options, and one taken by 0.9.0 is read and serves.** It records the clip of each value, the
  window of batches and the average beside the seed, the batch size, the early stopping, the clip and the engine, and a run that
  goes on under another is refused, naming each difference. The averages are written beside the optimizer's memory and a run
  goes on from them to the bit. As at every release, the light engine records DeepSharp's own version and a run is held to the
  engine its checkpoint was taken on, down to its version, so a run that is to go on across a release must be taken again from
  its start.

- **The readers of other frameworks' files read what they used to refuse.** From Keras: a Dense, a convolution or a separable
  convolution with `use_bias` false, a normalisation with `scale` or `center` false, L1, L2 and L1L2 regularizers, MaxNorm
  constraints over the axes a unit's numbers lie along, and `trainable` false. From ONNX: a `Gemm` that names no `C`, a `MatMul`
  no `Add` comes after, a `Conv`, a `ConvTranspose` and a `LayerNormalization` without a bias, and a `Pad` in `reflect`, `edge`
  or `wrap` mode. From PyTorch: layers that keep no bias, which needed nothing new. What Keras can say that nothing here does is
  refused by name: any other regularizer or constraint, a MaxNorm over other axes, a bound on a transposed convolution, and an
  activity regularizer. A separable convolution's first stage no longer has a bias of noughts, since Keras adds its one bias
  after both stages: a network read from such a file has one slot fewer, so a checkpoint taken from the older reading of it is
  refused by name at the slot the network no longer has.

- **The refusals that said what this release builds are gone, and the texts that named them read differently.** The Keras
  reader no longer refuses a layer without a bias or a normalisation without its scale or shift, the ONNX reader no longer
  refuses a layer without its bias or a pad that mirrors or repeats. A mode of `Pad` that ONNX does not have is refused naming the four it does.

- **The notebook, the schema and the verb reference follow.** `VERBS.md` and `pipeline.schema.json` hold the new settings, the
  properties panel and the form edit every one of them, and the networks sample's third model leaves out a bias, carries a
  penalty and clips each gradient value.

### Fixed

- **A notebook host no longer fails when a turn adds or takes away cells while it works out what is unsaved.** Verso counts
  the cells once, at the start of its comparison, and goes by that count to its end, so a cell that came or went in between
  made it fail, with an index outside its arrays, an empty place in the list or a list changed under its walk. It is rare —
  measured, it took a turn that adds and takes away a cell as fast as it can to make it fail within three seconds, and two
  runs in a hundred and fifty of a whole suite six at a time showed it — but when it did, a person met it as a stray error in
  the output of some cell. The comparison is now read again, up to sixty-four times, before a failure of it is taken for one.
  The guard that 0.6.0 took away, because it could not fire, had been measured against writers of a cell's outputs only; this
  is the writer it never met.

- **A version of a notebook that cannot be made fails whoever asked for it.** Whoever had asked for the next version was left
  waiting for an answer that nothing would give when it could not be made. They are now told what failed, and whoever asks
  after it is told the version after.

- **A failure that nobody awaits is no longer handed on to another cell.** When a notebook said something outside any turn and
  the version it published failed, the task that did it was dropped, and the failure was handed on later, by the finalizer, to
  whatever else was running: in a process that runs C# cells, as an "unhandled exception in background work" in the output of
  a cell that had nothing to do with it. That task is watched now.


## [0.9.0]

Everything a window can be. A convolution here covered neighbouring places, one stride on every axis and the places
that fit whole, and a source that said anything else was refused at the setting that said it. This release builds
what those refusals named: a stride of its own for each axis, a dilated window, channels in groups, a depthwise and a
separable convolution, a transposed convolution, a border that differs from side to side, a layer that only pads, a
pooling that rounds the number of places up, and a pooling to a size other than one place. Each is held to the same
proof as the rest — its values and its gradient matched to the framework that has it, on every engine — and each is
read from the Keras, ONNX and PyTorch files that say it.

### Upgrading from 0.8.0

- **The release before this one shipped no package, so its notes are part of this move too.** 0.8.1 was built and is in this
  changelog, and it was never published: everything under its heading — the pipeline file at version 8, the optimizers and the
  things that came with them, the one operation added to the tensor seam — is new to anyone coming from 0.8.0, and this release
  carries all of it. Read that section as well as this one.

- **A window says its stride for each axis, so `Window.Stride` is a pair of numbers where it was one.** `new Window(3, 3) { Stride = 2 }`
  still means two down and two across, because one number becomes the pair, so a window written as it always was compiles as it
  did and walks the places it did. Code that reads the stride back as a whole number reads `Stride.Down` and `Stride.Across`
  instead; an engine written outside the library stops compiling rather than quietly walking the wrong places, which is the
  signal it is meant to be, and the build records it as an accepted difference from 0.8.0 (`CompatibilitySuppressions.xml`). A
  volume's window takes a `Steps3D`, and the places at each end of an axis — the library's own until now — are public as
  `Window.Border`, a `Margins?`.

- **A window can say four things it could not, and says none of them when it does not.** A stride of its own for each axis; cells
  a number of places apart, which is `Dilation`; the places at the end that do not fit whole counted in rather than left out,
  which is `RoundsUp`; and a border that differs from side to side, which is `Border` — a `Sides` of before and after for each
  axis. A window that says none of them prints the words it always printed and is written to a file as it always was: its size,
  its stride and its padding.

- **A network's file is at version 4, and every part of it still says the oldest version that holds what it holds.** A layer whose
  window says one of those four things is written as the fourth version, which 0.8.0 refuses by its number rather than by the key
  it would not know; every other layer, and the network around them, is still the second, which 0.8.0 reads. The repository holds
  files the published 0.8.0 packages wrote, including two networks of convolutions, and a test reads, writes again and serves every
  one of them.

- **Nothing is added to the tensor seam.** Every layer this release adds is made of operations an engine already had: the unfolding
  into patches and the fold back out of them, a matrix product, a gather, the step at the first largest value of a row. An engine
  written outside the library has nothing new to write for this release — the retyped stride above is the one thing it meets.

- **A convolution holds a `Channels`: how many it reads, how many it makes, and in how many groups.** `InChannels`, `OutChannels`
  and the constructors that take the two numbers mean what they meant, which is one group. A convolution of groups is written
  `Conv1D(filters, window, groups)`, `Conv2D(...)` or `Conv3D(...)` in a description, and `DepthwiseConv1D`, `DepthwiseConv2D` and
  `DepthwiseConv3D` make a group of every channel and so many channels of each. The kernel it holds is as small as its groups —
  the places of its window times the channels of one group, by the channels it makes — on purpose: a kernel of the full size with
  noughts off the diagonal receives gradient in those noughts, and a convolution trained that way stops being grouped.

- **Three families of layer are new.** `Conv1DTranspose`, `Conv2DTranspose` and `Conv3DTranspose` give back the places an ordinary
  convolution takes away, and keep as many places at the end as `outputPadding` asks for. `Pad1D`, `Pad2D` and `Pad3D` add places
  at each end of each axis — of nothing, or of a value where one is given — and do nothing else. `AdaptiveAvgPool1D` to
  `AdaptiveAvgPool3D` and `AdaptiveMaxPool1D` to `AdaptiveMaxPool3D` pool to a size rather than by a window, each place taking the
  stretch of the example that belongs to it, which is what a network does when it has to end in a fixed number of places whatever
  it was handed. A transposed convolution makes the example a worked-out border would be read from, so it states its border at each
  end and refuses a window that asks for 'same' or 'causal'.

- **A pooling can round the number of places up, and the average that counts its padding counts only the border.** `RoundsUp` on
  its window adds the place at the end that does not fit whole, as long as that place starts inside the example. An average pooling
  that counts its padding divides by the cells inside the image and its border, never by the cells beyond it, which is the divisor
  PyTorch gives for the same window.

- **The readers of other frameworks' files read what they used to refuse.** From Keras: `Conv1DTranspose`, `Conv2DTranspose` and
  `Conv3DTranspose`, `DepthwiseConv1D` and `DepthwiseConv2D`, `SeparableConv1D` and `SeparableConv2D`, `ZeroPadding1D`,
  `ZeroPadding2D` and `ZeroPadding3D`, and a convolution's `groups`; a separable convolution is two layers here, and since Keras
  adds its one bias after both of them, the first is given a bias of noughts. A transposed convolution padded as 'same' has no
  border in the file to read — Keras states none — so the border is worked out from the sizes Keras itself makes. From ONNX:
  `ConvTranspose`, `Pad` and its value, `dilations`, `group`, a stride for each axis, `ceil_mode`, and a border stated at each end,
  which is tried as 'same' first because that is what an exporter means by it. From PyTorch: grouped and depthwise convolutions,
  the three transposed convolutions and the adaptive poolings — and the rows a flatten makes of a series any of those made are
  turned from PyTorch's order as a convolution's are, where before only a plain convolution's were. The Keras refusal that names
  every kind it reads is longer by those eight names.

- **Two refusals read a little differently, and one rule about a kernel's shape moved inside the library.** A graph whose
  `Pad` holds its places as something the graph works out is refused in one sentence rather than two run together. A
  convolution's kernel shape is a value the family it belongs to states, where it was a member the half-built layer asked
  for; every constructor of every convolution keeps the arguments it had, and nothing a program of yours calls changes.

- **What the numbers here are measured against is said out loud, and held to.** PyTorch, Keras and TensorFlow are what the
  arithmetic is matched to and what writes the files the readers read; a script of them stands beside the tests it serves
  and runs by hand, and what every build reads is what it left behind. Nothing that ships holds such a script or starts
  one — no package references Python and no build installs it — and a test fails the moment that stops being true.
  `ARCHITECTURE.md` says why the libtorch engine cannot take that place, and `CONTRIBUTING.md` says where such a script
  lives.

## [0.8.1]

Optimizing: the numbers a network is trained with, searched for and measured by. A network's numbers are found by training,
and the choices around that — which optimizer, how fast, how far a step may go, how the rate changes, which numbers to try
and how a result is told from the luck of a split — are the part nobody can work out in advance. This release gives those
choices a name in the code and in the pipeline's file, answers that are a distribution an order to be judged along, and
makes the pipeline's side honest about the things it used to leave to the caller: two files as one source, an id that
travels with its rows, a correlation worked out once.

### Upgrading from 0.8.0

- **The pipeline file is at version 8, and everything written before it still reads.** Three verbs are new — `read.join`,
  `target.numbers` and `feature.cycle` — and so are optional keys on verbs that existed: `ordered` and `remainder` on
  `target.distribution`, `testSeed` on `split.atRandom`, `id` on a column of the schema, `coefficient` on
  `evidence.correlation`, `rankAbove` on `evidence.profile`, and `schedule` and `clip` on `learn.network`. Each is optional,
  means what the file meant by not having it, and is not written when it holds that meaning, so a pipeline that says none of
  them writes what it wrote before, but for its number. 0.8.0 refuses a file of the eighth whole, naming the version, as it
  refuses any newer file. The repository holds files the published 0.8.0 packages wrote, and a test reads, writes again and
  serves every one of them.

- **The network's file has the number it had, except for one part.** A part is written as the oldest version that says what
  it holds. The training part of a checkpoint whose gradients were clipped says the norm they were clipped to and is the
  third version, which 0.8.0 refuses by its number; a network, and a checkpoint of a run that clipped nothing, are still the
  second, which 0.8.0 reads. A new loss or optimizer is a name, and a library that does not know the name refuses it by
  name.

- **A checkpoint taken by 0.8.0 is read and serves, and a run cannot go on from it.** The light engine records DeepSharp's
  own version, and a run is held to the engine its checkpoint was taken on, down to its version; this has been so at every
  release, and a run that is to go on across a release must be taken again from its start.

- **A weekday or a season written as a number is refused where it is declared.** `TimePartsAsNumbers` of `DayOfWeek` or
  `Season` was accepted, written to a file and read back, and failed when the pipeline ran, parsing the word `sunday` as a
  number. It is refused when the step is made, and when a file that holds one is read, naming `Cyclical` and categories,
  which are the right doors; a file written by 0.8.0 that held one never ran.

- **A pair of columns with no correlation is no longer shown as nought.** A column that never changes has no coefficient with
  any other. The notebook's table used to write 0.000 for it and the heatmap drew a colour; the table now writes `n/a`, the
  heatmap leaves the cell without a colour, and a sentence under either names the column.

- **`Optimizer` can be derived from outside the assembly.** Its memory of a parameter's slots is public (`SlotMemory`) and a
  subclass writes and recalls its own with `MemoryOf` and `Recall`, which are protected now where they were internal. No
  optimizer could be written outside before, so nothing that compiled stops compiling; the build records the two changed
  members as accepted differences from 0.8.0 (`CompatibilitySuppressions.xml`), and they go when this release becomes the
  baseline.

- **`ITensorBackend` has one more member, `FirstLargest`.** An engine written outside the library must write it; the light engine,
  the tests' native-memory engine and the libtorch engine are the three that ship, and each has it. It returns a matrix the shape
  of its argument with a one at the first largest value of each row and noughts elsewhere, a value that is not a number counting
  as the largest — the step a max pooling's value and its gradient are made of, flat either side of where it steps like
  `Positive`. The build records the added member as an accepted difference from 0.8.0 (`CompatibilitySuppressions.xml`), and the
  entry goes when this release becomes the baseline. Nothing else about the seam changes, and a program that only calls it
  is untouched.

- **A window has a third way to pad, and a network's file may say it.** `PaddingMode.Causal` pads a window's size less one places
  before the series and none after it, so a place never sees what follows its own. A convolution's `padding` in a network's file
  is now a whole number, `same` or `causal`; the refusal of any other word says so. `Conv2D` now derives from `Convolution`,
  which holds the kernel, the bias and the arithmetic the three convolutions share; `Weight`, `Bias`, `InChannels` and
  `OutChannels` are the same members, reached through the base.

- **The readers of other frameworks' files refuse and read a little differently.** What no network here is built of is no longer
  "pooling": a pooling is read, and a refusal names the kinds it does read — the Keras reader's list is longer, and an
  unknown layer's message prints it. The PyTorch reader read a flatten handed two axes as neither a row nor an image and refused
  it; it now reads two axes as steps and channels, but only where the layer that walks axes nearest before the flatten walks
  one axis, so two axes a reshape made — rows laid out as steps by features, which PyTorch flattens as they stand — are still
  refused. The words of three of its refusals changed to name series and volumes beside images.

- **A metric that is no metric is no longer measured as recall.** A number cast to `Metric` that is none of its members used
  to be measured by the arm that served the class measures; it now throws.

- **A call with a literal `null` for the engines of `PreparedData.Train` is ambiguous** between the declared network's door
  and the new one that takes a step: type the null (`(Engines?)null`), or leave the argument out.

### Added

- **AdamW, RMSprop and Nadam.** `AdamW` decays the numbers apart from the gradient, PyTorch's decoupled form; `RmsProp` has
  PyTorch's alpha and momentum; `Nadam` has its momentum decay. Each is matched to PyTorch 2.14.1 step by step on every
  engine, remembers its slots under PyTorch's names so a checkpoint carries them, is registered in the catalog by name and
  has doors on a declared network: `AdamW`, `RmsProp`, `Nadam`. RMSprop and Nadam are declared in PyTorch's words only,
  because Keras's differ in arithmetic and a declaration must name an optimizer this library runs. L2 weight decay,
  Nesterov momentum and AMSGrad are still not built.

- **Gradient clipping by norm, a warm-up, and an initialiser on a layer.** `FitOptions.GradientClip` clips the gradients of a
  step by their norm together, PyTorch's `clip_grad_norm_`; gradients below the limit pass untouched to the last bit. A
  checkpoint records the clip and a run gone on under another is refused. `LinearWarmup` raises the rate in a straight line
  from a share of itself to the whole over so many epochs and may hand over to another schedule. `Sequential.Dense(units,
  initialiser)` starts a layer's numbers another way. A declared network may say `schedule` and `clip`, with doors
  `StepDecay`, `ExponentialDecay`, `CosineDecay`, `WarmUp` and `ClipGradients`.

- **A run can be watched and stopped.** `FitOptions.OnEpoch` is handed each epoch as it ends and `FitOptions.Cancellation`
  stops the run before its next batch or its next look at the validation rows; `pipeline.Train(engines, onEpoch, token)`
  and the same on prepared rows pass them on. A cancelled run throws `OperationCanceledException` and returns nothing. A run
  that neither stops is the run without them, to the last bit.

- **An optimizer of your own.** Derive from `Optimizer`, register it with a `NetworkCatalog`, and its slots go through a
  checkpoint file and on from it bit for bit. The words a declared `learn.network` is written in stay the shipped ones.

- **Convolutions along a series and through a volume.** `Conv1D` and `Conv3D` stand beside `Conv2D`, each with a window of its own —
  `Window1D(length)` and `Window3D(depth, height, width)` — that moves one stride on every axis and pads by a number of places on
  every side, as TensorFlow's 'same' does, or, along a series, as Keras's 'causal' does. A series is laid out step by channel
  and a volume plane by row by column by channel; the kernel is one matrix for every axis, Keras's flattened, and starts as
  PyTorch's does. Along a series the engine unfolds an image one row tall; through a volume it unfolds twice, so no engine
  unfolds in three dimensions. Every value and every gradient of a loss through them was matched to PyTorch 2.14.1 on every
  engine, in `Sequential` as `Conv1D(filters, window)` and `Conv3D(filters, window)`, and in a network's file as `conv1d` and
  `conv3d`.

- **Poolings.** `MaxPool1D`, `MaxPool2D` and `MaxPool3D`, and `AvgPool1D`, `AvgPool2D` and `AvgPool3D`, make one value of what a
  window covers for each channel on its own. The largest is the first of values that tie, and its gradient goes to that value
  alone, as PyTorch's max pooling sends it; a window over a border sees the values of the example only, so the largest is never
  a nought the border supplies. An average leaves the border out of its count, as TensorFlow's and ONNX's do, unless
  `CountsPadding` is set, which is PyTorch's `count_include_pad`. `Sequential` takes a window or a size —
  `MaxPool2D(2)` walks runs that do not overlap, as Keras's pooling does by default.

- **Global poolings and the dropout of whole channels.** `GlobalMaxPool1D/2D/3D` and `GlobalAvgPool1D/2D/3D` make one value of
  every channel of an example, a row of channels for a dense layer to take, or — with `KeepsAxes` — the axes kept as axes of
  one place, as Keras's `keepdims` and ONNX's global pools do. `SpatialDropout1D/2D/3D` leave whole channels out while a network
  trains, in every place of an example at once, and scale what they keep as dropout does.

- **The three readers read them.** `DeepSharp.Import.Keras` reads `Conv1D` and `Conv3D` beside `Conv2D`, `MaxPooling`,
  `AveragePooling`, `GlobalMaxPooling` and `GlobalAveragePooling` over one, two and three axes, and `SpatialDropout1D/2D/3D`:
  a pooling that says no stride strides by its pool size as Keras's does, `keepdims` is `KeepsAxes`, and `Conv1D` may pad as
  'causal'. `DeepSharp.Import.Onnx` reads `Conv` along one, two and three axes, `MaxPool`, `AveragePool`,
  `GlobalAveragePool` and `GlobalMaxPool`, and the `ReduceMean` or `ReduceMax` over every place of each channel — with the
  `Unsqueeze` and `Squeeze` round a series — that PyTorch's default exporter writes an adaptive pooling to one place as;
  `SAME_LOWER` is read where it gives the border 'same' gives. `DeepSharp.Import.PyTorch` reads the state of `Conv1d`,
  `Conv2d` and `Conv3d` and the layers around them from safetensors and `.pt` files, turning the rows a flatten makes of a
  series, an image or a volume from PyTorch's channel-by-channel order; PyTorch's padded `AvgPool` counts its border, so the
  layer here is `CountsPadding = true`. Every network over a series, images and volumes was held to what the real framework
  answered, within a hundred-thousandth. Refused by name, at the node or the layer that says it: a window that overhangs the end
  of an axis (`ceil_mode`), a dilated window, a stride of its own for each axis, channels in groups, a max pooling's
  `storage_order` and its second output when the graph uses it.

- **A distribution in an order.** `target.distribution` may say `ordered`. The measures `emd`, `kl` and `rps` compare shares
  — each row divided by its own total, so counts are compared as shares — and are refused where the report is written for
  any output that is not a distribution, `emd` and `rps` for one that is not ordered. `emd` is the earth mover's distance in
  bands, pinned to scipy; `rps` the ranked probability score, pinned to xskillscore; `kl` the Kullback–Leibler divergence in
  nats with no epsilon added, infinite where the prediction holds nothing the answer holds, and drawn so. The loss
  `earthMoversDistance` trains on the same distance, with a door `EarthMoversDistance()`, and is refused before anything is
  trained when the output is not ordered. `MetricFamily` and `Metric.Family()` say which kind of answer a measure is for.

- **What a flock that arrived short leaves.** `remainder` on `target.distribution`, with a column that says how many there
  were, makes one more answer after the bands: what is left of the whole. The bands hold counts where the output stands, the
  shares sum to one and come back as birds that add up to the planned flock; more birds than planned is refused naming the
  row. The loss and the measures that follow the order compare the bands alone.

- **`target.numbers`,** an answer of two or more free numbers, with the builder door `Numbers`. The rule that an answer
  names at least two columns is now the column parameter's, written once.

- **`read.join`,** one source that reads two comma-separated files and gives each row of the left one beside the row of the
  right one its key names: `ReadJoin(left, right, on, unmatched)`. The key is the exact text of the columns, trimmed;
  the join is many to one; `unmatched` is `Refuse` or `Drop` and has no default, a dropped row is counted as
  `rows.unmatched`; a column both files have beside the keys is refused. Rows served later arrive already joined. The
  notebook reads a source of several files through the new `IReadsFiles`, and keeps its views by a fingerprint of all of
  them.

- **An `id` column.** `schema.Id("Flock", kind)` marks the column a team keeps beside its rows. It is never a feature and is
  not encoded, and a profile or a warm-up that is not told its columns leaves it out; it reaches the end as `Batch.Ids` and `ServedBatch.Ids`, and
  a trained network's `Predictions.Ids` carries it beside the answers.

- **`feature.cycle`,** a place on a circle of a length you declare — `Cycle("age", 7)`, or `Cycle(cycle => cycle.Every(7).Of("age"))` — and the periods `DayOfYear` and
  `Season` for `feature.cyclical`; `IPlacesOnACircle` is what the rule against putting a moment on a circle twice reads.

- **`testSeed` on `split.atRandom`,** and `SplitAtRandom(train, validation, seed, testSeed)`: the test rows and the rows kept
  to predict on are dealt by it alone and are the same whatever the seed deals the rest with. Equal to the seed it deals
  exactly as no test seed does.

- **`Study` and `Comparison`.** A study tries candidates drawn from a `SearchSpace` — `NumberRange`, `LogRange`,
  `WholeRange`, `Choices` — through an `ISampler` (`RandomSampler` ships), over one or several deals of the rows, chooses by
  the validation loss and keeps the networks of the winner, whose report is the only one of the test rows anything can read;
  it can be watched with `OnTrial` and stopped by a token. `Comparison` trains one network behind two pipelines on each of
  many deals and reports the differences with their mean, spread and standard error.
  `PreparedData.Train(step, engines, token)` trains a network a step declares on rows prepared once.

- **A correlation worked out once.** `CorrelationInput.Correlate()` gives a `CorrelationMatrix` with Pearson's and
  Spearman's coefficients, the pairs with none not a number; `evidence.correlation` may say which it shows; the profile may
  flag columns whose Spearman coefficient is above a `rankAbove` that is never defaulted; `CorrelationMatrix.Heatmap()`
  draws one.

- **Two pages in the wiki:** [Writing a step of your own](https://github.com/xkqg/DeepSharp/wiki/Writing-a-step-of-your-own),
  with the leak a step that learns from the answer can make, and
  [Searching for a network](https://github.com/xkqg/DeepSharp/wiki/Searching-for-a-network).

### Changed

- **The correlation is the pipeline's, not the drawing library's.** The chart, the notebook's table and the profile read one
  set of numbers. The class the charts package carried to draw on the whole of the scale from minus one to one is gone, and
  the drawing library's own centred normalizer does the same; it was never public.

- **The wiki says what the library does.** A pipeline has one output, which may name several columns, and the achieved
  shares of a split — whole moments are kept together — are read from the fit; the measures of shares follow scipy's
  definitions and not scikit-learn's.

### Fixed

- **The wait the venue's budget asks for no longer counts as a try.** When an address had used more than half of what a
  minute allows, the landing waited for the next minute, and that wait ran inside the ten seconds a try may take: each ten
  seconds of it timed out and used up one of the five tries. The time a try may take now begins when its request is sent.

## [0.8.0]

A live source, landed: the candles an exchange answers with, fetched once over a closed window and kept as a file that
the pipeline then reads like any other. A source that answers differently every time it is asked cannot be read while a
model trains — the pipeline would train on other numbers tomorrow and still claim to be the same pipeline — so it is
fetched once, with a record of what was asked and what came back, and what the pipeline names is the file.

### Upgrading from 0.7.1

- **The pipeline file stays at version 7, and no verb was added.** What a saved pipeline names of a landing is an ordinary
  `read.csv` step with the landing's relative path, so no file written by 0.7.1 reads differently, no pipeline file or
  saved-columns file this version writes differs from what 0.7.1 writes, and a program that only serves a trained model
  reads a pipeline that was fitted behind a landing with `DeepSharp.Pipelines` alone: it carries no HTTP, no retry and
  nothing of Binance. A version 8 would have closed a door behind every file written before it, to make room for a step
  that no replay ever opens.

- **One package is new, and nothing published before changes what it offers.** `DeepSharp.Pipelines.Binance` is the
  nineteenth package. `DeepSharp.Pipelines` gains four members on `byte[]` — see Added — and nothing else of any package
  published before this version changes its public surface, which the build checks against 0.7.1. The new package has
  no earlier release to be held to, so the next one is held to this.

- **A landing asks Binance, so the first run of one is the first time this library reaches the network.** Nothing else
  here does, and nothing in the tests does: the suites that run documents send every address but this machine's to a
  proxy nothing listens at, and a program in a document that a suite runs may not name the landing. A landing goes slowly
  and stops when it is told to — see Added — because the budget it spends is the address's, shared with every other
  program on it.

- **The notebook's files are written by one routine instead of three copies of it.** The saved columns, a notebook a host
  saves and a notebook a host creates were each written under a name of their own and moved into place, each by code of
  its own. They go through the core's `WriteWhole`, `WriteWholeAsync` and `WriteWholeOnceAsync` now, which write the same
  bytes: the one difference a person can see is that the name a saved-columns file is written under for a moment is
  hidden, as the other two always were, and the bytes are on the disk before the move makes them the file.
  `DeepSharp.Verso.Api` now reaches the core for this, which every application that hosts a notebook already carries
  through the notebook's package, so what an application brings is the same.

### Added

- **`DeepSharp.Pipelines.Binance`, a live source.** `new BinanceCandles("BTCEUR", "1d", from, to)` names the candles of
  a market over a window, and `await candles.LandAsync(SourceFolder.Of("data"))` lands them: it asks Binance, writes the
  candles as a file and a record of the asking beside it, and gives the name of the file, which the pipeline reads with
  `.ReadCsv` like any other. `await pipeline.ReadBinanceAsync(candles)` does both in one line — it lands the window where
  it is not landed yet and adds the ordinary `.ReadCsv` of the landing. `Through`, `On` and `At` choose how a window is
  sent — the handler its requests go through, the clock every wait runs on and the address — and never what it names.
  `BinanceException` carries what Binance said, its status and its own code.

- **The window is a closed one, and it is refused rather than rounded.** It runs from `from` up to, not including, `to`,
  and each end must be where a candle of that length opens — midnight for a day, a Monday for a week, the first of a
  month, and for three days every third day counted from the first of January 1970 — because Binance moves a start that is
  not, and a rounded window would stop naming what it holds. All sixteen lengths Binance documents are taken. A window
  that would take more than two thousand pages of a thousand candles is refused where it is written, and one that ends
  where Binance has not closed its last candle at least a minute ago, by Binance's own clock, is refused before anything
  is spent.

- **The landing is the window.** The file is named by it — `BTCEUR-1d-20240101T000000Z-20250101T000000Z.csv`, the month
  spelled `1mo` so that it never collides with a minute — and holds the ten columns `timestamp`, `open`, `high`, `low`,
  `close`, `volume`, `quoteVolume`, `trades`, `takerBuyVolume` and `takerBuyQuoteVolume`, each price and volume exactly as
  Binance wrote it, `timestamp` as ISO 8601 in universal time to the second. A candle Binance does not have is counted in
  the record and left out; nothing is made up. The bytes are fixed — UTF-8 with no mark, line feeds, the invariant
  culture — and a test compares them, because pipelines are declared against them.

- **The record says what was asked and what came back.** Beside the file, `….manifest.json`, of version 1: the venue, the
  host and the terms of Binance's public data, the symbol, interval and window, when it was asked by the clock the
  landing was handed and what Binance's own clock said, and for each page the moment it was asked from, its rows, the
  SHA-256 of its body and the `Date` and `x-mbx-uuid` it came with; then the rows, the gaps, the first and last candle,
  the file's name and the fingerprint of its bytes. It says nothing of being complete: the file's move into place is
  what completes a landing, and the record is written after it.

- **What stands decides what is done, and nothing that stands is replaced.** Nothing stands: the window is landed. The file
  and its record both stand: the bytes are held to the fingerprint the record names and reused, and Binance is not asked.
  A record without its file, a file that is not its record's, a record of a newer version, one that cannot be read and one
  of another window are refused, touching nothing, since a pipeline may already have been fitted behind the first
  landing. A file without its record, as when a program stopped between the two writes, is landed again, and the record is
  written only if Binance said the same. Of two landings of one window at once, one stands and the other finds the same
  bytes or is refused: within a process on every system, and between processes where the system refuses a move onto a
  taken place in one step, as Windows does — on Linux and macOS .NET looks at the place and then renames, and a landing
  replaced all the same is caught by its record's fingerprint and refused by the next landing. Nothing is written until the
  whole window has been read, so a landing that is cancelled or stopped leaves nothing behind.

- **A landing is a guest.** Binance counts what an address spends by the minute, whoever spends it. No two requests are
  closer than half a second, every try included; the weight used is read from every answer, and the landing waits for the
  next minute once that is half of what the minute allows. A busy answer or a fault of Binance's is tried again, five tries
  to a unit of work, behind a wait that doubles — as long as Binance asks when it asks, up to two minutes, and a longer ask
  is a stop — and a try that does not answer in ten seconds is given up. A firewall, a ban or a region Binance does not
  answer from stops the landing at once, naming how long when Binance says. Binance's own words for a refusal are carried
  in the exception and the request is not asked again.

- **A project that serves the model never carries any of it.** The retries are Polly's, `Polly.Core` 8.8.0, and they and the
  HTTP are in `DeepSharp.Pipelines.Binance` alone; none of Polly's types is named by anything the package publishes.
  A check, `tools/live/check.sh`, builds an application against the packages just made and runs it twice — once landing a
  window from a stand-in venue on the machine, once reading the pipeline that landing wrote with `DeepSharp.Pipelines`
  alone, where neither the package nor Polly is loaded — and CI and the publish workflow run it before any package leaves.

- **In the core, `byte[].Fingerprint()` and three ways to write a file whole.** `Fingerprint` is the SHA-256 of the bytes in
  lower-case hexadecimal — the one spelling of "the same bytes" the library has, now used by the notebook's cache and by the
  landing. `WriteWhole`, `WriteWholeAsync` and `WriteWholeOnceAsync` write a file under a name of its own, to the disk, and
  move it into place, so whoever looks finds nothing, the old file or the whole of the new one; the last never replaces what
  stands and treats the same bytes standing as the same file, the writers of one place within a process taking turns at it.

- **A page for live sources in the wiki,** [Live sources](https://github.com/xkqg/DeepSharp/wiki/Live-sources), and the
  roadmap shows the row as done.

### Fixed

- **The wiki's Architecture page lists every package.** It had no row for `DeepSharp.Learners.ML` and
  `DeepSharp.Learners.MLNet`; a test now holds the layout of this repository's `ARCHITECTURE.md` and of that page to every
  project in `Src`, and the README's table to every package.

### Known in 0.8.0, fixed in 0.8.1

- **The wait the venue's budget asks for counted as a try.** When an address had used more than half of what a minute allows,
  the landing waited for the next minute, and that wait ran inside the ten seconds a try may take: each ten seconds of it
  timed out and used up one of the five tries. The landing still got through when nothing else went wrong, but a single
  refusal after the wait ended it with Binance asked once and a message saying it had not answered. The packages published
  as 0.8.0 have this; from 0.8.1 the time a try may take begins when its request is sent, so the wait uses up no try.

## [0.7.1]

A course to fill in: every step of a prepared pipeline in the order the steps belong, each present and waiting for what
only a person knows, so a pipeline written from nothing starts from the steps rather than from a reader who has to
remember which verb comes where.

### Upgrading from 0.7.0

- **The pipeline file stays at version 7.** A course is a third kind of file under the number a pipeline's file and the
  saved columns already share, so no file written by 0.7.0 reads differently and no pipeline file or saved-columns file
  this version writes differs from what 0.7.0 writes. Only a course file is new, and this version alone reads it. Raising
  the number would have made every earlier reader refuse every file the new version writes — the columns a notebook keeps
  beside itself included — to make room for a file no course touches.

- **A pipeline block added in a notebook that DeepSharp's own host opens no longer starts empty.** In an application that
  hosts the notebook through `DeepSharp.Verso.Api`, and in `deepsharp-serve`, the add button now writes the step of the
  course that belongs where the block is added — the next step after the blocks above, so long as the blocks below do not
  already stand past it — and starts empty where none belongs. Verso's own editors still add an empty block, because
  Verso never asks a cell type what a cell starts with. A cell of any other kind starts empty everywhere, as it did.

- **A new notebook's first block waits for its file.** `DeepSharp.Verso.Api` and `deepsharp-serve` used to start a new
  notebook with the step that reads a CSV file at an example path, `data.csv`, which read as a file somebody chose. It is
  now the course's first step with its path waiting, as every other block of a course is; a notebook made before keeps
  its block as it was.

- **No package published before this version changes what it offers**; this version only adds to the public surface of
  `DeepSharp.Pipelines`, `DeepSharp.Verso.Notebooks` and `DeepSharp.Verso.Api`. The packages are now compared with 0.7.0
  rather than 0.6.1 when they are packed, and the two that were new in 0.7.0, `DeepSharp.Learners.ML` and
  `DeepSharp.Learners.MLNet`, are held to it as well.

### Added

- **`PipelineCourse`, the steps of a prepared pipeline as a value.** `PipelineCourse.Table` is the course for rows that do
  not depend on one another — read, declare, settle the gaps, add the features, scale from bounds you know, split, name
  the answer, drop what is not needed, fill and scale what is learned, report, and name the network — and
  `PipelineCourse.SeriesInTime` the one for rows that follow each other in time; `PipelineCourse.Named` lists both. `Say`
  returns the course with more said of a step, `Waiting` names every step that still waits and what it waits for, and
  `Pdd.From(course, catalog)` starts a pipeline from a course filled in all the way, refusing one that is not with every
  fault at its step. `Without` leaves the steps of some verbs out and `Also` adds one more step of a verb, since a scale is
  written once a column.

- **A course holds a verb and what has been said of it, never a half-made step.** A step cannot be half made: the reader
  refuses one that lacks a key, and a key left as nothing is refused in the same words, so what a course carries is what
  `StepCatalog.Make` already takes. A step that still waits is judged by its keys — whether its verb takes them — and once
  nothing it waits for is missing it is judged by the verb, in the verb's own words, so a course written half way reads
  back as the course it was and the rules every declaration keeps hold for its steps together.

- **What waits is what only you know.** A column, the columns, a new column, a file, the columns a schema declares and a
  bound start as nothing, since an example of one is not a default — a column called `column` reads as well as any other
  name, so a step that kept it would pass for one somebody chose. A name a step may leave out stays out, which is how the
  step decides it itself, and everything that only settles how — a seed, a share, a word from a set, a number that is not a
  bound of your column — starts as its verb starts it. The step a block starts as, and the keys it leaves to the person,
  are written from the same parameters as the template and the validator rather than beside them, and a course says both
  of itself: `CourseStep.Skeleton` and `CourseStep.Waiting`.

- **Two courses, because the rules say one cannot teach both.** A series is read in its order, so it is put in order
  first and never shuffled, and it is divided along the clock rather than at random; and the answer that reads ahead
  refuses a split without a gap at least as wide as how far it reads, so the course says `gap` where the table's leaves it
  out. The order within each is written once, by the course, and held by tests: filled in for the passenger list and for
  the price series, each breaks no rule, and the few neighbours the rules do fix are said by a test beside their reason.

- **A course as a file of its own.** `course.ToJson()` and `PipelineCourse.FromJson(text, catalog)`, through the door the
  pipeline's file and the saved columns are read through: a catalog, every fault at its line and column, a file written by
  a newer DeepSharp refused whole, and a file of another kind refused by name.

- **Two buttons in the notebook, one for each course.** **Course for a table** and **Course for a series** write every
  step the notebook does not hold yet, each as a block that is its verb's skeleton with `null` where only you can say, in
  one turn. A block that waits does not read, so it names the key it waits for and takes no part in the pipeline above it;
  the blocks below it are not judged, so no rule is shown broken on a block nobody has touched. A course goes on from where
  the blocks stand: it never writes over or moves a block, puts its steps after the last block that is a step, takes a
  Parquet file for the step that reads a comma-separated one and a split along the clock for the one at random, lets a
  block that drops columns stand wherever it stands, and is offered to no notebook whose steps stand in another order or
  that holds the course whole. A shuffle is not the order of a series, so it does not steer a notebook to the series'
  course.

- **A pipeline block added in DeepSharp's own host starts as the step that belongs there.** See the upgrading notes.

- **The pipelines sample starts one pipeline from the table's course** and runs it over the passenger list, and a page of
  the wiki, Starting from a course, has both courses step by step, why each step stands where it does, and the code.

### Changed

- **The tutorial, the reference, the sample notebook and both sample programs teach the order of the course.** The README's
  chain already named the answer right below the split, dropped what no model reads, then scaled, reported and named the
  network. The ten pages of the tutorial, the reference page, the sample notebook and the two sample programs named the
  answer after the fill and the scale, some dropped after the scale, and the notebook put its network before its report.
  That breaks no rule for a class and does for a return made from a column the scale has changed, where the pipeline
  refuses the pair, so a reader who learned one order could meet a refusal in the other. Every one of them now teaches the
  course's order, and the tutorial's steps six to nine stand as the course's do: the answer, filling and scaling,
  measuring, the network. The sample notebook's report block is the one before its last, and draws the measures as it did.

- **The tutorial's pipelines are run, not only compiled.** A test runs the pipeline on each page over the published data,
  and a second reads every chain of the README, the wiki and the samples, and the order of the tutorial's pages, against the
  courses. The first found a page whose block asked a model for a column of dates and stopped there; it drops the date
  below the split now, before what learns, and says why.

- **The verb reference heads its column "an example".** `VERBS.md` showed each key's template value under "a new block
  starts with"; a block of a course starts as the verb's skeleton, with what only you know waiting, so the column now says
  what it is: an example of the value.

## [0.7.0]

A trainer from ML.NET, behind the same seam a network stands behind, so a tree and a network are measured by one report
on the same rows — which is the only reason the two can honestly be compared.

### Upgrading from 0.6.1 (v0.6.2, no package)

- **A file this version writes names version 7, and every DeepSharp before it refuses that file whole**, whether or not
  it names the new verb. A file written by 0.2 through 0.6.2 keeps reading exactly as it did, and a model trained behind
  an older pipeline keeps loading and serving: its file carries that pipeline's text as it was written and is bound to
  that text, so the version the text names never changes.

- **0.6.2 was built but never released**, so this release follows 0.6.1 on nuget.org. Its own notes stand below: a gap
  settled above the split is in this version too.

- **The published schema is served from this repository's main branch**, so between this commit and the release an
  editor is told that version 7 and `learn.ml` are valid while every installed reader still refuses them.

### Added

- **`learn.ml`, and `.WithML(…)` beside `.WithTorch(…)` and `.WithTensorflow(…)`.** The chain says which trainer its
  rows are prepared for — `.WithML(trainer => trainer.FastTree())` — and `pipeline.TrainWithML()` runs the pipeline for
  what that trainer needs and trains it. A tree takes numbers of any size, so the run leaves the scalings out and writes
  down which it left out, and the report then measures a tree and a network on the same rows.

- **Two packages, because the library they bring may not travel.** `DeepSharp.Learners.ML` declares the trainer and
  reads and writes the model it produces, and carries no ML.NET at all — a notebook, a server or an application that
  only reads a model never brings it. `DeepSharp.Learners.MLNet` carries Microsoft.ML and does the training. A check of
  the packages measures exactly that: one application trains and writes a model file, another reads it back carrying
  nothing of ML.NET.

- **Boosted trees and a forest, and no other trainer.** A declaration promises that running it again gives the same
  model, and a tree keeps that promise from the seed the declaration carries. Measured on this library's own rows, the
  stochastic trainers do not: one of them gave five different models in five runs, and pinning it to one thread makes it
  repeat on one machine while the last bits still move when the processor takes another instruction path. A trainer that
  cannot be replayed is refused by name rather than offered with a warning.

- **A model and its pipeline as one file**, as a network's is: the pipeline's text exactly as it was written, the model
  bound to it, and a model read beside another fit of those steps refused. It also names the version of ML.NET that
  wrote the model and the processor it was written on, because the model inside it is that library's own archive — so a
  reader that cannot open it can say which package and which version would.

- **A learner is a stage of its own in a notebook**, so a block that names one offers the others: swapping a network for
  a tree is the gesture the comparison is made of.

- **`scale.given`, scaling from bounds you give, above the split.** Every other scaling reads its numbers from the
  training rows — a mean, a spread, a smallest and a largest — so it stands below the split. This one is told them: a
  fare runs from nothing to the most anybody paid, an hour from nought to twenty-three. That is knowledge about the
  column rather than about the rows, so it stands where the features are worked out and a feature after it is already on
  the scale a model takes. It writes nothing into the fitted half, and the way back is exact without anything written
  down: `.ScaleGiven("fare", 0, 512)`, or one line for many columns.

- **`shuffle`, before the rows are divided.** A file written in an order that means something — every survivor first,
  every month in turn — gives parts that are not alike, and shuffling first is what gives each the same mixture. The
  order is drawn from a seed the way the splits draw theirs, by a digest of what each row says, so the same rows give
  the same order on every machine. Without it the rows keep the order they were read in, exactly as before; and it is
  never written beside `.OrderBy`, since a series in time must stay in its order. The training loop's own shuffle,
  afresh every epoch, is a different question and was already there.

### Changed

- **The pipeline file is at version 7.** Only the new verb is new in it: no verb that shipped before means anything else
  than it did, and the committed schema and verb reference are projected from the steps as they always were.

- **Two sentences about what binds a model to its pipeline were wrong and are corrected.** A model's file carries its
  pipeline's text as written and is bound to that text; the digest that leaves the version out is the one two pipelines
  are compared by, fit for fit.

## [0.6.2]

Where a gap is settled before the features are worked out. A column derived from one with a gap is itself a gap, and
what fills a gap is learned from the training rows, so the fill stands below the split and cannot reach back into a
feature worked out above it. Settling is the other half of the same work: a nought, a number you choose, or a refusal —
none of them a value any row decided — so it stands where the features are, and a feature worked out after it is worked
out from settled columns. It learns nothing, so it writes nothing into the fitted half of the file.

### Upgrading from 0.6.1

- **A file this version writes names version 6, and every DeepSharp before it refuses that file whole** — whether or not
  it uses the new verb, because the version is stamped by whoever writes. A model trained on 0.6.2 cannot be served by
  0.6.1. Every file written by 0.2 through 0.6.1 keeps reading exactly as it did, and a trained model keeps matching its
  pipeline, because a model's file carries that pipeline's text exactly as it was written and is bound to that text: the
  version the text names never changes, so neither does the digest taken over it. Two pipelines are compared fit for fit
  by a different digest, and that is the one that leaves the version out.

- **The published schema is served from this repository's main branch**, so between this commit and the release an
  editor on 0.6.1 is told that version 6 and `settle.gaps` are valid while the installed reader still refuses them.

### Added

- **`settle.gaps`, and `.SettleGaps` beside `.DropGaps`.** One column at a time, or one line for many:
  `.SettleGaps(gaps => gaps.Zero("age").Constant(-1, "fare"))`. The kinds are the ones no row decides — `Zero`,
  `Constant`, `Refuse` — and the ways a fill learns from the training rows are not among them: a mean or a median comes
  from the rows, and carrying the value before a gap forward reads them in their order, so both stay below the split
  where `.FillMissing` offers them. The step writes no entry into the fitted half, because it learned nothing; a replay
  does what the run did by doing it again.

- **The column that says where the gaps were is named and written in one place.** Three verbs write it — filling a gap,
  settling one, and encoding a column whose cell was empty — and each said the name for itself until the third made it a
  sentence written three times. The name a reader sees does not change.

- **A gap the profile finds names both verbs and where each stands**, in the one sentence it already said.

- **A column already settled is not filled again, and says so at the line.** Settling leaves no gap for a fill to find,
  so a `.FillMissing` of the same column can do nothing: the declaration refuses it, naming the settling's step number,
  the column, and the two ways out. The same holds for settling one column twice.

- **A second marking adds to the first instead of replacing it.** The column that says where the gaps were is the only
  record that a value was ever absent — filling destroys the difference on purpose — so a verb marking a column another
  verb already marked keeps what was there. Without it, a column settled above the split and filled below it ended up
  saying no row had ever been empty.

- **What a fit decided is read back as the choice it was.** `FittedStepValues.Choice(name)` answers the whole number the
  fit wrote under a name, or nothing when it wrote none, so a replay asking what was decided never compares fractions to
  learn something that was never a fraction. A value a hair wide of nought or one, which a hand-edited file can hold,
  reads as the nearest.

### Changed

- **The pipeline file is at version 6.** Only the new verb is new in it: no verb that shipped before means anything else
  than it did, and the committed schema and verb reference are projected from the steps as they always were.

## [0.6.1]

Where one line does one thing to many columns. Every verb whose first word is a column — the scalings, the gaps, the
reshapings, the moments on a circle, the clipped extremes and the pieces of a moment — gains a line that names a kind
and lists the columns it holds for, and a pipeline says once, above the split, where its features land. What reaches
the declaration is one step a column, exactly as writing the verb once a column does, so the file, a notebook's blocks
and every fit are what they were: the line is a door a person writes through, never a new shape in the artefact.

### Upgrading from 0.6

- **A scaling that names no kind now lands its rows between minus one and one.** The chain and the step's own
  constructor said standard where the value a new block starts with said midrange, so the same omission meant two
  different things depending on which door it came through; it is written down once now, as
  `NormaliseStep.DefaultScale`, and every door reads it. No pipeline file changes meaning: a file always writes the
  scale it was given, and one that leaves the key out is refused rather than defaulted. What changes is what new code
  means — `.Normalise("age", "fare")` and `scale => scale.Columns("age")` now land their rows between minus one and
  one, which is what a network takes. A caller who wants the old behaviour names it: `.Normalise("age",
  Scale.Standard)`. The one case no source diff shows is a caller who recompiles nothing and swaps the assembly: a
  default is settled where the caller was compiled, so their omitted scale stays standard until they build again.

- **`.Normalise(string, Scale, OutOfRange)` no longer defaults its scale.** `.Normalise("age")` now reaches the
  overload that takes the columns and lands them where the pipeline says its features land; naming a scale is
  unchanged. Nothing else about the signature moved.

### Added

- **One line does one thing to many columns, and the kind is the method.**
  `.Normalise(scale => scale.MidRange("age", "fare").Robust("volume"))` names a kind per group of columns, and
  `.FillMissing(fill => fill.Median("age").Mean("trades"))`, `.FillNaN`, `.Reshape`, `.Cyclical`, `.ClipOutliers`,
  `.TimeParts` and `.TimePartsAsNumbers` take the same shape. What reaches the declaration is one step a column, as
  writing the verb once a column does, so the file, a notebook's blocks and every fit are unchanged — the line is a
  door. What happens outside a learned range is said on the kind that can hold a value in one, and the kinds that land
  their rows in no range have no method that offers the choice. A line that names no column is refused where it
  stands. `Encode`, `Target` and `Ahead` keep the one-column door, each for a reason a test holds them to.

- **Where the features land is said once: `.DefaultFeatures(Form)`.** Written above the split, where it holds for
  every column alike: `Form.Signed` is between minus one and one, `Form.Unit` between nothing and one, and a column
  that names its own kind keeps it. It decides what a scaling that names no kind is written as and how a moment on a
  circle is written, and nothing of it reaches the file — each column is written as the kind that lands it there, so a
  pipeline that says the range and one that names the kinds are the same text.

### Changed

- **A row divided by its own size is worked out around the largest value in it.** The length of a row squares its
  values, and a small enough value squares to nothing while a large one squares to infinity: a row of 1e-160 came back
  with its length out by a relative 5.6e-6, and a row of 1e200 came back as noughts. The sizes are scaled by the
  largest value in the row first, as every library that measures a length does, so what the step declares of the
  columns it writes — between minus one and one — holds for every row there is. A row of ordinary numbers comes back
  exactly as it did.

- **A gap in a column a feature was worked out from is refused with the column it came from.** The features are added
  above the split and the fills stand below it, so a sum of two columns one of which has a gap is itself a gap, and
  filling what it was made from afterwards does not reach back into it. The handover now names the columns the feature
  was worked out from and says to settle those rows above the step that works it out, rather than saying only that a
  gap is a gap.

- **A fit says what it learned, what it decided and what it saw.** `FittedStepValues` gains `Saw` and `Decided` beside
  `Learned`: a value a replay reads is learned, a choice made from the training rows that a replay reads is decided —
  whether a column with that many gaps is filled at all — and a count nothing replays is seen. The file is unchanged
  to the byte, because it holds one object of names and values and marks none of them, so every pipeline published
  before keeps loading; what the words buy is a rule that can be tested rather than hoped for, and the tests now hold
  every fit to it: nothing a replay reads was only counted.

- **An extension method is a member of an `extension(T value)` block.** Every one in the library — 115 of them, across
  every package — is written that way now rather than with a `this` parameter, so the call site reads as a sentence
  and the thing a method is about is its receiver. Nothing about the surface changes: the methods keep their names,
  their arguments and their order, and package validation against 0.5.0 sees no difference.

- **The notebook's file, the engine's questions and the host's duties stand apart.** `NotebookHost` keeps what makes
  it a host — one notebook, one turn at a time, one publisher — and is read a duty at a time across
  `NotebookHost.Editing`, `.Running`, `.Panels`, `.Publishing` and `.Opening`. What its file last held and the writing
  of it are `NotebookFile`; the twenty questions that are about the engine rather than about an open notebook are
  asked of the engine, the notebook's scaffold, a cell or a serializer. One type, one published surface, nothing moved
  that an application can see.

- **One predicate where there were three.** Two of the host's names for "whether two of the engine's names name the
  same thing" and the comparison that asked whether a kernel is the C# one were three copies of one line; there is one
  now, asked of the name.

- **The text a pipeline file is read from is its own thing.** `SurveyedText` holds the text, where each of its parts
  stands and every fault at its line and column, and `TextPieces` reads a larger file a piece of its UTF-8 at a time;
  `PipelineDocument` keeps the pipeline's own vocabulary and holds one of them. The sibling shape in the
  deep-learning core, `NetworkText`, was already this, so the second implementation named what the first had found.
  The refusal that says a key is written twice now shows that key the way every other refusal shows a file's text.

- **`Transforms.cs` is `Scaling.cs` and `Encoding.cs`.** It held two families that share no type, under a name that
  named neither, so a reader after a scaling opens the file named for scaling. No type, name or signature changed.

- **A form's field name is asked of the parameter it belongs to.** The sixteen ways a notebook's properties panel names
  and reads its fields took a parameter's key and what the field was about as two strings side by side, which a caller
  can hand over the wrong way round; the parameter is the receiver now, so it cannot. Every way of writing a field is
  held to having a way of reading it back, found by reflection, so one added without its reader says so at once.

- **The verbs write their own schema and reference, and a model's predictions write themselves.**
  `StepCatalog.JsonSchema()` and `.VerbReference()` now ask the descriptions rather than handing them to a writer, and
  what a model predicted says `ToJson()` and reads `FromJson(…)` as every other saved thing in the library does.

### Removed

- **A guard that could not fire.** Reading what is unsaved compared the notebook with its file inside a `try` that
  answered a fallback when the comparison was caught by a run writing what a cell shows. Measured at 8.2 million
  comparisons against three kinds of writer — the same output written again, the list cleared and refilled, one added
  and taken away — it never once threw: Verso reads those outputs whole rather than as they come. The guard is gone,
  and a test now holds that measurement, so a version of Verso that read them as they came would say so here rather
  than silently telling a person there was nothing to save.

## [0.6.0]

Where the model moves into the pipeline. Pipeline-driven design is the whole course from raw data to a validated
model, declared in advance and replayed — and until now the last step of that course was written by hand after the
declaration ended. A pipeline now names the network it is prepared for, in the words TensorFlow and Keras use or the
words PyTorch uses, and running it trains exactly that network: the layers, what moves them, what judges them, when
the run stops and the engine it runs on are all in the file, so the file says what was trained behind these steps and
training it again from the file gives the same network, number for number.

### Upgrading from 0.5

- **The pipeline file is at its fifth version.** A file DeepSharp writes now names version 5, and an older DeepSharp
  refuses it whole rather than reading a word it does not know. Every file 0.5.0 wrote is read as it always was, and a
  network's file is still held to the pipeline it carries by the digest of its text, which leaves the version out — so
  a model trained behind a 0.4.0 or 0.5.0 pipeline loads and serves unchanged.

- **A catalog that reads a file naming a learner needs the package that brings the verb.** `learn.network` is brought
  by `DeepSharp.Learners.Networks`, as `read.parquet` is brought by `DeepSharp.Pipelines.Parquet`: call
  `StepCatalog.BuiltIn().WithNetworks()`, or let a host find it through `IStepContribution`. A catalog that was never
  taught it says which package brings it, rather than that the verb is misspelled. The notebook's own catalog knows
  it.

- **`IStepParameterVisitor<T>` has a fifteenth member.** A form, a schema or a reference page of your own that
  implements the interface gains `Visit(PartsParameter)`, the kind that holds the parts of a model. Nothing else about
  the interface changed, and no other kind moved.

### Added

- **A pipeline names the network it prepares its rows for: `.WithTorch(…)` and `.WithTensorflow(…)`.** Below the
  output, the chain says which network these rows train — `.Dense(16).Relu().Dense(1).Adam(0.01).BinaryCrossEntropy()
  .Run(seed, epochs).StoppingAfter(patience: 10)` — and the whole thing is one declaration. Both doors write the same
  step and lower onto the same model; where a caller leaves a number unsaid, each door writes the number its own
  library leaves there, so the file says which run was asked for rather than which library asked for it. The words
  TensorFlow and Keras use run on libtorch and on the light engine alike: a vocabulary is a way of speaking, never an
  engine.

- **`pipeline.Train()` trains what the declaration names.** It runs the pipeline for the learner it names — leaving
  out the steps that learner does without, as `RunFor` always has — trains the network, measures it as the pipeline's
  report declares, and hands back the same `TrainedNetwork` a network written as code gives. `prepared.Train()` does
  it for a run already in hand. A pipeline that names no learner says so rather than guessing one.

- **The engine is named in the declaration, and the application says what that name stands for.** A step names an
  engine — `light` unless said — and `new Engines().Use("torch", TorchBackend.OnCpu())` hands that name an engine
  before the run. So one declared model runs on the light engine on a machine with nothing installed and on libtorch
  where libtorch is there, without a word of the file changing; a name nothing was given is refused by name, with what
  to do.

- **`learn.network`, the verb a pipeline file writes it as.** Its layers are written as a list of named parts, each
  with the settings that name takes, in the same words a saved network uses — `dense` with its `units`, `adam` with
  its `rate`, `binaryCrossEntropy` — so a declaration and the network it trains speak one language. Every setting a
  name takes is written down: a file that leaves one out is refused where it is read, rather than filled in behind the
  writer's back.

- **A declaration may name the learner it is written for: `INamesTheLearner`.** A step that implements it changes no
  column and runs nothing — the package that brings the verb trains once the pipeline has run — and says one thing the
  pipeline itself uses: what that learner needs of the features it is handed. A declaration has at most one, below the
  output it learns to answer, and `PipelineDeclaration.Learner` is where every part that needs it asks.

- **`PartsParameter`, the kind of parameter that holds the parts of a model.** A step says which names a part may give
  and what each takes, and the file, the JSON schema, the reference page and a notebook's form all describe those
  parts through the kinds every other parameter is described through. It is the first parameter whose value is not one
  value, and it is written as a list, or as itself where a step takes one.

- **The notebook holds a learner block.** Its catalog knows `learn.network`, its form draws a part's name and the
  settings that name takes, and typing a part offers the names there are. The sample notebook now declares the network
  the passenger list trains, and its C# cell trains that one with `Train()` rather than writing a network of its own.

### Changed

- **The networks sample declares the passenger list's network in the chain.** Its other two walked networks — a price
  five days on, a day's bikes hour by hour — are still written as code, so both doors stand side by side in one
  sample.

## [0.5.0]

Where it runs on libtorch and reads what others trained, and where every gap 0.4.0 left between a trained network and a
person using it is closed. A network trains, is measured and serves on the engine you hand it — the light one, or
libtorch on the processor or a graphics card — and a model saved by PyTorch, Keras or an ONNX exporter is read into the
same network. A pipeline reads Parquet files, Excel workbooks and JSON files, and is run for the learner that learns
from it, saying which steps that learner does without. The notebook's report block draws what the cell that trains a
model hands back, and a sample notebook ships.

### Upgrading from 0.4

- **`CheckpointFile.Read` holds a checkpoint's network to the pipeline the file carries, as `TrainedNetwork.FromJson`
  always has.** A checkpoint whose pipeline was taken out or replaced by hand went on whenever the pipeline handed over
  was the one its network was trained behind; it is now refused with a `NetworkFileException` at its pipeline. So is a
  checkpoint whose pipeline names a version of the pipeline file below the third, which no network's file ever carried,
  or above the one this DeepSharp reads. A checkpoint `CheckpointFile.Write` wrote is read as before.

- **`CheckpointFile.Read` reads the whole file before it holds it to the pipeline handed over.** A checkpoint whose own
  training part is wrong, handed a pipeline that names other answers than its network was trained for, is refused with
  the `NetworkFileException` that names the file's fault, where 0.4 refused it with the `ArgumentException` that names
  the pipeline. A file that is right is held to the pipeline as before.

- **An engine handed to a run is asked for the report's measures too.** The engine in `FitOptions.Backend` was asked for
  the run's training passes and its looks at the validation rows; it is now also asked to evaluate each part the report
  names, once the last epoch is over, a chunk of the part's rows at a time. An engine of your own whose arithmetic
  differs from the light one's can move the measures in their last digits from what 0.4 reported for the same run.

- **The report and a trained network serving rows ask an engine of your own a chunk of rows at a time, never all of
  them in one pass.** The report's chunks are the run's own `FitOptions.BatchSize`; a served row's are thirty-two,
  Keras's own default for a model's `predict`. Answering twenty sine rows with a report of two parts made an engine that
  counts what it is asked twelve operations under the run's default batch size, as before; under a batch size of three
  the same report makes it thirty-six, and a hundred rows served at once, which made an engine one pass regardless of
  how many rows they were, now make it four. No answer moves: on the light engine a chunked answer comes to the bit what
  one whole pass over the same rows makes, and every engine's own contract now holds that within the tolerance it is
  already held to against the light one.

- **A network's file is written with the second version of its network's part, which 0.4 refuses as newer.** The part
  now records which features held one value on every training row, and a reader that does not know the record names the
  newer version rather than a key it cannot read; a checkpoint's training part names the same version. A file 0.4.0
  wrote is read as before and records nothing of it: its `TrainedOn.Unvaried`, and the `Unfamiliar` of what it predicts,
  are null — not recorded, which is not the same as nothing unfamiliar — until the network is trained again, or goes on
  from its checkpoint, under this DeepSharp. `TrainedOn`, `Predictions`, `PartPredictions` and `PartMeasures` each gain
  a member, which the first three, being records, compare as well when asked whether two are equal.

- **A run goes on from a checkpoint only under the batch size and the early stopping it was taken under.** A checkpoint
  records them beside its seed, kept in memory or written to its file, and `Fit` refuses a run whose options differ from
  what its `ResumeFrom` records with an `ArgumentException` that names each difference, both values of it, before
  anything is put back. Such a run went on without a word, as another run than the one the checkpoint was taken of: hand
  it the batch size and the early stopping the first run had. The epochs are not among them, since going on to more of
  them is what a resume is for. A checkpoint 0.4.0 wrote records neither, and goes on under whatever it is handed, as it
  did; the checkpoints of the run that goes on record what that run was handed.

- **A run goes on from a checkpoint only on the engine it was taken on.** A checkpoint records the engine its run was
  on — its name, and, for an engine that names them, the version of what works its arithmetic out and the device it
  works it out on — and `Fit` refuses a run handed another engine than its `ResumeFrom` records with an
  `ArgumentException` that names both, before anything is put back. The light engine names DeepSharp's own version, so
  a checkpoint a run on it took is refused by the light engine of another release of DeepSharp; the libtorch engine
  names the libtorch it runs on and its device, so a checkpoint taken on libtorch is refused on another libtorch, and
  one taken on the processor on a graphics card. Hand the run that goes on the engine the first run had. A checkpoint
  0.4.0 wrote names no engine, and goes on on any, as it did; the checkpoints of the run that goes on name the engine
  that run was handed.

- **`Needs.Numbers` is the need of a learner that takes every step as declared; a tree states `Needs.NoScale`.** The
  description of `Numbers` named two needs at once, and its half about scale is now `NoScale`. `Numbers` and `OneScale`
  keep their values, 0 and 1, and a batch handed over for `Numbers` holds what it held. For a tree whose scales should be
  left out, run the pipeline with `RunFor(Needs.NoScale)` and hand the batch over with `NoScale`.

- **Test a need by what it says.** `Needs` gains `NoScale` (2) and `Categories` (3). A `switch` that named only two
  members now meets values it did not name. `NeedsOneScale()`, `DoesWithoutScaling()` and `TakesCategories()` say what
  each member means. A value no member names is refused with `ArgumentOutOfRangeException`; 0.4 handed such a batch over
  as for `Numbers`.

- **A pipeline file, and the file of saved columns beside a notebook, name version 4, which 0.4 refuses as newer.** A run
  that leaves no step out writes nothing but the new number, so its fit is the fit 0.4.0 wrote, and networks and
  checkpoints from 0.4.0 go on behind it. Every file 0.4.0 wrote is read as before. A file of an earlier version that
  names `skipped` is refused at that key.

- **The report reads only the keys and the answers of the rows it measures.** It used to go through `Batch(part)`, which
  refused words or gaps among the features although the report measures none of them.

- **Eight members 0.4.0 published with five or six parameters have a shorter form, and the long one is obsolete.** No
  method or constructor in a DeepSharp package takes more than four parameters now, and a test reads every package to
  keep it so. The long forms still compile and do what they did, with a warning that names the form to call instead; a
  build that treats warnings as errors stops at each until it is moved:
  - `new PreparedData(declaration, table, parts, fitted, evidence)` → `new PreparedData(declaration, table, parts, fitted)
    { Evidence = evidence }`.
  - `schema.Column(name, kind, optional, format, missing)` → `schema.Column(new ColumnDeclaration(name, kind, optional)
    { Format = format, Missing = missing })`: the column is its declaration.
  - `pipeline.AddIndicator(name, indicator, columns, period)` → `pipeline.Add(new AddIndicatorStep(name, indicator, columns,
    period))`: the step says all of it.
  - `new ColumnParameter(key, description, example, accepts, optional: true)` → `new ColumnParameter(key, description,
    accepts)`, a column the step can do without, which starts a new block with none; a column the step needs is
    `new ColumnParameter(key, description, example, accepts)`.
  - `new ColumnsParameter(key, description, example, accepts, optional, repeatable)` → `new ColumnsParameter(key,
    description, example, accepts) { Optional = optional, Repeatable = repeatable }`.
  - `new NumberParameter(key, description, example, above, atLeast)` → `new NumberParameter(key, description, example)
    { Above = above, AtLeast = atLeast }`.
  - `new WholeNumberParameter(key, description, example, atLeast, leftOut)` → `new WholeNumberParameter(key, description,
    example) { AtLeast = atLeast, LeftOut = leftOut }`.
  - `new FillStrategyParameter(key, description, example, allowed, what)` → `new FillStrategyParameter(key, description,
    example, allowed) { What = what }`, which a new form must say.

- **An application that references `DeepSharp.Verso.Notebooks`, or `DeepSharp.Verso.Api`, takes the three readers with
  it**, and with them Parquet.Net 6.1.0, ExcelDataReader 3.9.0 and the libraries they bring. An application that pins
  another version of either decides which one it runs, as with any package it shares.

- **A Jupyter or Markdown file Verso's converter made of a notebook of blocks is refused when it is opened**, as a file
  of another format holding steps as code cells already was; 0.4 opened it with every block turned into text that runs
  nothing.

- **`FitOptions.Backend` is never null: options hold the light engine unless they name another.** It read null when no
  engine was named, and the loop and the report each made a light engine of their own. The options now say which engine
  a run takes, the light one from the start, and null handed to them leaves them holding it. Code that read null as "the
  light engine" reads that engine.

- **A part of a pipeline read from its file is refused, saying the pipeline holds no rows.** Its file keeps what the
  steps learned, not the rows, and `Batch` on it said that the answer's column never reached the end of the pipeline —
  or, for a pipeline that names no answer, handed over a part of no rows without a word — and `Fit` behind it said "This
  pipeline predicts 'survived', and no column of that name reached the end of it", which sent a person looking for a
  column that was there. Both now say that the pipeline holds no rows and how to have them — run its declaration over
  them, `new Pipeline(declaration, rows, folder).Run()`, and train behind that run — as the report's measuring already
  said; serving rows through it is unchanged.

- **A fit whose encoder writes one column per category refuses a category that would take a column of the encoder's
  own.** Keeping a place for a category the training rows never held, the encoder names that place's column after the
  encoded one and `other`, and the column that marks a gap after it and `was_missing`. A category called `other` shared
  its column with the kept place, and one called `was_missing` with the mark, and their rows lost their category without
  a word: a training row holding `other` came out as a row with no category. Such a fit is now refused, naming `unseen: refuse`
  and `as: ordinal`, which write no such column. A pipeline file fitted before this replays as it was written.

- **Working back from a loss asks the engine only for the way back to what was asked for.** `RecordingBackend.GradientsOf`
  worked out a share for every tensor the pass read, the rows of a batch among them, though nobody asks how the rows
  moved the loss: a convolution's way back folded a gradient onto its images, and a dense layer's took a product for its
  rows. A share is now worked out only for a tensor asked for, or one the pass made from such a tensor — as libtorch
  records an operation only when one of the tensors it reads wants a gradient. Every gradient asked for is the same, to
  the bit. An engine of your own that counts what it is asked sees fewer operations: a Titanic training step's way back
  asks for 19 where it asked for 22, a convolution step's for 25 where it asked for 33, and no fold among them. On the
  light engine the Titanic step takes 19.5 µs where it took 27, and the convolution step 11.9 ms where it took 15.2 on
  .NET 10 and 11.8 where it took 14.2 on .NET 8.

- **A stack that ends in the sigmoid its loss applies itself is refused where it is compiled.** `network.Compile(optimizer,
  new BinaryCrossEntropy())` on a stack whose last layer is a `Sigmoid` — a stack within it read down to its own last
  layer — throws an `ArgumentException` that names the layer. Leave that layer out: the loss takes the logits and applies
  the sigmoid itself, so the predictions still come out as chances. A network written as code is compiled as it is
  written, since nothing here reads its forward pass. A file that holds such a pair, as 0.4.0 wrote it, is read, served and
  gone on from as it was written.

- **A description in Keras's words that ends in `.Sigmoid()` before `BinaryCrossEntropy` builds its network without
  it.** Compiling the description lifts the last sigmoid into the loss, so the network ends at the layer before it and its
  file holds no sigmoid; before any other loss the sigmoid stays. `Lower(shape, stream)` still keeps every word, so a
  description lowered by hand to be compiled with such a loss is written without its last `.Sigmoid()`. A description of
  nothing but that sigmoid is refused at `Compile`.

### Added

- **A trained network serves on the engine you hand it.** `trained.Predict(rows, engine)` works its answers out on that
  engine, for that call alone, and `trained.Predict(rows)` goes on serving on a light engine of its own. The engine is
  the caller's and nothing keeps it: the network holds none and its file names none, so a network trained on one engine
  is read back from its file and served on another, and a trained network's file is the same whichever engine did its
  arithmetic; only a checkpoint names the engine its run was on.

- **An engine of your own keeps a tensor's values where it keeps them.** `TensorStorage` is where a tensor's values live
  — how many it holds, and `CopyTo`, which copies them into memory you own. An engine that keeps its values somewhere of
  its own, memory it allocated outside .NET or a graphics card, derives one and hands back what it makes as
  `Tensor.On(shape, storage)` — a name of its own, so every call that makes a tensor from values compiles as it did;
  `tensor.Storage` says where a tensor's values live, so an engine knows its own when a tensor comes back to it and
  takes any other in. `tensor.Values` copies the values of a tensor on such a storage into
  this machine's memory the first time they are read, once — whoever reads them first, while any reading at the same
  moment waits for that copy — and keeps the copy, so reading them again copies nothing; it is never a view of the
  engine's own memory. Nothing is added to `ITensorBackend`, and a tensor made here holds its values as it did, at
  sixteen bytes more: 1.8 KB more of what a Titanic training step on the light engine allocates, in the same time.

- **What the seam refuses is public, and every engine says it first.** `TensorOperandExtensions` holds each check an
  operation of `ITensorBackend` makes of the tensors it is handed, in the words the light engine refuses them with —
  `left.RequireSameShape(right, "Add")`, `left.RequireMatrixProduct(right)`, `matrix.RequireRow(row)`,
  `values.RequireValues()` for a mean, `patches.RequirePatchesOf(images, window)` and the rest. The light engine calls
  them, and an engine of your own that calls them before its arithmetic refuses what the light one refuses, with the
  same exception, in the same words, naming the same argument — a column added to one value, or the mean of nothing, is
  refused there as it is on the light engine, rather than stretched to fit or answered with something that is not a
  number.

- **What every engine is held to is written once, and measured.** The tests of the seam, the layers, the losses, the
  optimizers, the loop and the network's file take the engine they run on, and run on the light engine and on one whose
  every value lives in memory allocated outside .NET and whose totals are single precision, as libtorch's are. An
  engine's totals lie within three roundings of the size of their terms of the light engine's — three times 2⁻²⁴ times
  the sum of the terms' sizes — and a value worked out value by value within PyTorch's float tolerance, a relative
  1.3e−6 and an absolute 1e−5. One Titanic training step is held the same way: on that engine its gradients came within
  1.07 roundings and its parameters after Adam within 1.5e−8. The promise is per step, not per run: the networks
  sample's Titanic run kept the same epoch on both engines and ended with weights 0.08 apart. What stays alive of an
  engine's memory is what something holds — the network's slots, what the optimizer remembers, the best epoch's slots
  and the checkpoints you keep, each with the best epoch's slots as they stood when it was taken: at the tenth and the
  fiftieth epoch of a Titanic run keeping every fifth checkpoint, exactly those were alive.

- **A network runs on libtorch, on the processor or a graphics card, without a line of it changing.**
  `DeepSharp.Backends.TorchSharp` is an engine on libtorch through TorchSharp 0.107.0: `TorchBackend.OnCpu()` or
  `TorchBackend.OnGpu(0)`, handed to a run as `new FitOptions(seed) { Backend = engine }` — which trains the network,
  judges it by its validation rows and takes its report's measures on it — and to a trained network as it serves,
  `trained.Predict(rows, engine)`. The network holds no engine and its file names none, so one trained on libtorch is read
  back and served on the light engine, and one trained on the light engine is served on libtorch. Every engine contract
  holds on it: on the processor a product came to 2.24 roundings of its terms' size at most, and every contract held on
  an RTX 5070 Ti as well. The networks sample's Titanic run went the same way on it as on the light engine — forty-six
  epochs, the thirty-sixth kept, 0.815 of the test passengers right — its weights 0.08 apart at the end, the promise being
  per step, not per run. What the engine makes stays in libtorch's memory, taken out of any dispose scope of TorchSharp's
  the moment it exists, so a scope of yours around a run ends without touching the network's slots or a checkpoint you
  keep; it is let go of once nothing holds it, the collector told how many bytes each tensor holds, so five hundred
  dropped tensors of four megabytes were at most eleven alive at once. The package brings TorchSharp alone; your
  application brings libtorch — `libtorch-cpu-win-x64`, `-linux-x64` or `-osx-arm64` 2.10.0 for the processor,
  `TorchSharp-cpu` for all three, or `TorchSharp-cuda-windows` or `TorchSharp-cuda-linux` for an NVIDIA card — and
  making the engine where there is none says which to add. It never sets libtorch's threads, which stay yours, nor draws
  from libtorch's generator; two hundred Titanic steps came to the same bits at 1, 4, 16 and 32 threads. Measured side by
  side on one machine, a Titanic training step took nearly nine times as long on libtorch as on the light engine, which
  stays the faster at that size; a convolution's step took under a third of the light engine's time on one thread, and
  under a fifth on sixteen. On an RTX 5070 Ti the sample's run ended 2.4e−7 from the light engine's weights; a Titanic
  step there took thirty times the light engine's time and a small convolution's about what libtorch's sixteen threads
  take on the processor, while a convolution over eight times the images with four times the filters took under a fifth of
  libtorch's time on the processor and a sixty-ninth of the light engine's. Two thousand convolution steps left the
  card's memory where the first thirty had.

- **An engine names its version and the device it works on: `INamesItsVersionAndDevice`.** An engine that implements
  it, beside `ITensorBackend`, which it extends, says `Version` — the version of what works its arithmetic out — and
  `Device` — where it works it out — and a checkpoint of a run on it records both with its name. `CpuBackend` names
  DeepSharp's own version and `cpu`; `TorchBackend` names the libtorch it runs on as TorchSharp states it, 2.10.0.0 for
  TorchSharp 0.107.0, and `cpu`, or `cuda:0` for the first graphics card. An engine of your own that does not implement
  it is recorded by its name alone, and held to that.

- **A served row that moves a feature every training row held at one value is named, and the report counts such rows.**
  A network learns nothing about a feature its training rows never varied: on the wiki's Titanic network `pclass_other`,
  `pclass_was_missing`, `sex_other` and `sex_was_missing` are nought on all 623 training rows, and the first layer's
  weights for them are still the random start's after training. A passenger written 'Male', of a fourth class or of no
  sex given was answered from that start, by the seed rather than by anything learned — across six seeds the same
  passenger was given 0.257 to 0.495 as 'Male' and 0.290 to 0.509 with no sex, against 0.162 to 0.186 as 'male', while
  test accuracy stayed between 0.785 and 0.815 — and nothing said so. `TrainedOn.Unvaried` now records each such feature
  with its value, and the network's file keeps it; `trained.Predict(rows).Unfamiliar` names, for each served row, the
  features it moves away from that value — `sex_other`, `pclass_other`, `sex_was_missing` — and an empty list for a row
  that moves none; and each part the report measures counts its rows that do, as `PartMeasures.UnfamiliarRows` beside
  its `Rows`. A learner of your own says the same of its rows through `PartPredictions.Unfamiliar`. The answer itself is
  unchanged: a pipeline that should answer no category its training rows never held declares
  `EncodeCategories(unseen: Unseen.Refuse)`.

- **A notebook's report block draws the measures of a model a C# cell trained.** `Measures.PredictionsToJson()` writes
  what a report's measures were taken from as text — the fit the predictions were made behind, and for each part the key
  of each row, what was predicted for it in the units the answers were handed over in, and what the model said it learned
  nothing about — and `PreparedData.MeasureAgain(text)` measures that text again, by the report, on another run of the
  same pipeline, and only beside the very fit the predictions were made behind: held to it as a network's file is held to
  its pipeline, predictions made behind other steps or other learned numbers — a feature or the answer scaled another way,
  another split — are refused, as are those of another output, named by its answers, and of other rows, known by their
  keys. In a notebook, the cell that trains hands them back with
  `Variables.Set("deepsharp.predictions", trained.Measures!.PredictionsToJson())`, and "Show the data here" at the
  `evidence.report` block measures them on the notebook's own run of its blocks and draws them under the grid, as the
  report says they are shown; a hand-back from before a block was edited is refused there, saying to run the cell that
  trains again, and with nothing handed back the block names its measures and says where they come from. Shown again, or
  paged, it measures nothing again while the blocks, the file and the predictions stay as they were, and the toolbar's run
  ending at the report fits the pipeline once for the fit it hands over and the measures it draws.

- **`PipelineText`, in `DeepSharp.Pipelines`.** A pipeline's text as the one writer writes it, and the rule two pipelines
  are held to one fit by, public beside the pipeline: `Text`, its `Version`, the `Digest` a network records, the
  `FitDigest` two pipelines are compared by — the digest of the text with its version left out — `IsTheFitOf`, and
  `IsComparable`, the versions of the pipeline file two texts may be compared across, from `FirstComparable`, the one the
  first network's files carry, to the one this library writes. A network's file, a checkpoint and predictions handed back
  are all held to a fit by it.

- **The report, rendered once.** `measures.Report()`, in `DeepSharp.Charts`, is the measures as their report says they
  are shown — the numbers, the charts or both — as one value whose `ToHtml()` gives the HTML. Verso shows such a value as
  HTML, so a C# cell that ends with `trained.Measures!.Report()` shows the report, and the report block draws the same
  rendering. A cell that ends with a chart, such as `trained.History!.LossCurve()`, shows the picture, as Verso shows the
  text of any SVG.

- **A pipeline is run for the learner that learns from it, leaving out the steps that learner does without and saying
  which.** `Needs` states each thing a learner can need of its features. Besides `Numbers`, every feature a number on the
  scale its steps declare, and `OneScale`, a learner indifferent to scale states `NoScale`, and one that takes categories
  itself, as a boosted tree that splits on them does, states `Categories`. `pipeline.RunFor(needs)` runs the declaration
  for that learner. A step that only scales a feature is left out for a learner indifferent to scale. Each encoder hands
  its categories over as themselves: the place of each in the list the training rows held, the place after the last for
  one they never held, and minus one for a gap. It learns the same list it learns for every learner. A step an answer's
  way back runs through, a step whose column a step below reads, and a scale that refuses what it was not fitted on are
  always taken. A step of your own that some learners do without says so by `IMeetsANeed`: `NeededBy(needs)`, whether a
  learner of that need takes it as declared, and `Instead`, what a run for the others takes in its place, or nothing.
  `PreparedData.Skipped` lists the steps a run left out. Its file writes them under `skipped`, so a replay
  leaves out the same steps. On the wiki's Titanic pipeline, a run for `Categories` leaves out `encode.categories` and the
  four `normalise` steps. A passenger is handed over as nine numbers: age 29, fare 8.4583, class as place 2 of 3, sex as
  place 1 of 2. The network's run hands over fourteen. Both runs share the split, the filled age and the categories
  learned, so the report measures both learners on the same 623, 133 and 135 rows. `Batch.Categories` and
  `ServedBatch.Categories` name each feature handed over as a place, with the categories the training rows held.
  Predictions handed back as text from such a learner are measured again on a run of every step. `Run()` takes every
  step, as before.

- **A learner is handed only a run it can take.** `Batch` and `Served` refuse a run that left out a step the learner
  needs, naming each step. A network is refused a run made for `NoScale` or `Categories`. A run of every step goes to
  every learner.

- **Parquet files, read.** `DeepSharp.Pipelines.Parquet` adds `.ReadParquet(path)` to the chain and `read.parquet` to
  the pipeline's file, a file the pipeline reads and replays as it does a comma-separated one, from the pipeline's
  folder when its path is relative. A Parquet file types its columns, so it says what each holds, as a database does,
  and the proposal of kinds takes what it says. Its values reach the pipeline by the one rule the database door already
  handed a value over in — a number in its shortest exact form, a moment or a day as ISO 8601 writes it — now public
  as `TypedValueExtensions.AsCell` and `AsColumnKind` for a reader of your own; a column of lists, of groups of fields
  or of raw bytes is refused by name. The passenger list written as a Parquet file with the cells its comma-separated
  file holds gives the same keys, the same split and the same batches.

- **Excel workbooks, read.** `DeepSharp.Pipelines.Excel` adds `.ReadExcel(path)` and `.ReadExcel(path, sheet)` to the
  chain and `read.excel` to the pipeline's file, for `.xlsx`, `.xls` and `.xlsb`: the first sheet unless one is named,
  its first row naming the columns, a sheet it does not have refused with the names of those it has. A cell is read as
  the sheet types it, never as the text a culture shows it as — a date as a moment — an empty cell is empty text, as
  the same sheet saved as comma-separated text holds it, and a formula's error is spelled as Excel spells it there. The
  library it reads with asks .NET for a Windows code page before it opens any workbook, `.xlsx` too, so the package
  offers .NET's own code pages, once for the whole program, and every encoding the program had stays as it was. A step
  of your own can take words it does not need, as the sheet is: `new TextParameter(key, description, example,
  optional: true)`. The passenger list saved by Excel as `.xlsx` and as `.xls` gives the same keys, the same split and
  the same batches as its comma-separated file.

- **JSON files, read.** `DeepSharp.Pipelines.Json` adds `.ReadJson(path)` to the chain and `read.json` to the pipeline's
  file, for an array of records, one object a row, as an API hands them back; .NET reads JSON itself, so the package
  brings nothing else. A value is read as the file writes it — `22.0` stays `22.0` — the columns are the keys in the
  order they first appear, a key a record leaves out and a null are both gaps, and a value that is itself an object or a
  list is refused by name, with its record. The passenger list written as JSON gives the same keys, the same split and
  the same batches as its comma-separated file.

- **Taking a preset over lists the columns every reader's file has.** A chain that takes saved decisions over at a
  Parquet file, a workbook or a JSON file names the file's columns the decisions never showed, as it did for rows
  handed in and for a comma-separated file; a source step of your own says its columns by `INamesItsColumns`, and one
  that does not is asked nothing, as before.

- **A notebook reads a Parquet file, an Excel workbook and a JSON file.** A notebook's first block can be `read.parquet`,
  `read.excel` or `read.json`, as a pipeline file's can: `DeepSharp.Verso.Notebooks` brings the three readers with it, as
  it brings the indicators and the charts, in every place it runs. The data at a block, the list of the columns, the
  grid's boxes, the form, the take-over, the run, the export and the report work over them as over a comma-separated
  file, and the passenger list in each of the four formats shows the same rows under the same keys in the same parts.
  The notebook parses the rows from the very bytes it fingerprints, whichever file it reads, so an export keeps a fit
  only while the file holds the bytes it was learned from, and a Parquet file's list says what the file states each
  column holds. `IReadsAFile` is how a reader of a file does that: `step.Open(bytes, file)` reads the rows from bytes
  already in hand, and `bytes.AsText()` reads them as a file is read as text; a Parquet file's columns are named from
  its schema, without reading a row. The readers add about 1.8 MB of managed code to an install of the notebook, 1.5 MB
  of it Parquet.Net and the compression libraries it reads with. A C# cell that reads the pipeline the blocks hand over
  brings the same packages and teaches its catalog their verbs:
  `StepCatalog.BuiltIn().WithIndicators().WithParquet().WithExcel().WithJson()`.

- **One evaluation for every door, in the core: `network.Predict(features, loss, engine)`.** What a network answers for
  rows is one evaluation pass on the engine handed in, through the loss's output activation. A compiled network's
  `Predict`, the report's measures and a trained network serving rows all answer through it — the last two a chunk of
  rows at a time — so no door writes the evaluation its own way.

- **Numbers trained somewhere else go into a network by the path of each slot, and `IImporter` is the seam that reads
  them.** `network.Load(entries)` puts a tensor into each slot its path names — `1.weight`, `1.running_mean` — as
  PyTorch's `load_state_dict` does with `strict=True`: every slot of the network once, none it does not have, each of
  its slot's shape and holding finite numbers. It puts in all of them or none: whatever is wrong — a slot left out, a
  path the network has no slot at, a path handed twice, another shape, a value that is not a finite number — is refused
  at once with a `SlotLoadException`, whose `Faults` name each by where its file holds it, the slot and what is wrong,
  and the network keeps what it held. From outside the library a batch normalisation's scale and shift could be set only
  by writing a network's own file and reading it back; now any reader puts them in.
  `IImporter` is what a reader of another framework's files implements: `importer.Read(stream)` hands back a
  `SavedNetwork`, as reading a network's own file does, whether the importer is handed the network the numbers belong to
  or builds it from the file's own description. A network's own file is held to the same rule, and refuses in the same
  words.

- **Models Keras saved, read: `DeepSharp.Import.Keras`.** `new KerasFile().Read(stream)` reads the `.keras` archive Keras
  3 saves a model to, or the HDF5 file, `.h5`, it saved one to before, and hands back a `SavedNetwork` — the network the
  file describes, every slot holding Keras's numbers, and the loss the model was compiled with — as any importer does.
  Each layer is built as Keras's words build it here: a batch normalisation keeping Keras's epsilon and the complement of
  its momentum, a window padded as TensorFlow's 'same', the activation a Keras layer carries a layer of its own after it,
  and a last sigmoid or softmax the loss applies itself lifted into that loss. A layer's numbers are found by the name the
  file gives them, since Keras files them under the layer's class rather than its name. The networks sample's Titanic
  network, trained in Keras 3 on the pipeline's training rows and saved both ways, answers the 135 test passengers within
  five roundings of a single-precision number of Keras's chances, and the two passengers the sample serves within two; a
  network of every kind the reader builds answers within six. What no network here is built of is refused at the layer
  that says it, every such layer at once — a stride of its own for each axis, a dilated window, channels in groups,
  pooling, any other kind of layer or activation, a layer without a bias, a model of another kind than a Sequential, in
  another precision, or saved without its loss — and numbers that do not fit its layers are refused by `network.Load` at
  their datasets' paths. The package brings PureHDF 2.2.0 (MIT), a managed HDF5 reader, and nothing else; the models the
  tests read are kept with them, with the scripts that made them.

- **Networks exported to ONNX, read: `DeepSharp.Import.Onnx`.** `new OnnxFile(loss).Read(stream)` reads the graph
  PyTorch's `torch.onnx.export` writes — by its default exporter or by the TorchScript one before it — the graph Keras
  writes with `model.export(format="onnx")`, and the graph tf2onnx converts a TensorFlow SavedModel into, and hands back a
  `SavedNetwork`: the network the graph is, every slot holding its numbers, and the loss handed in, since a graph names
  none. The graph is lowered onto the layers it is — a Gemm, or a MatMul and the Add of its bias, a dense layer; a Conv; a
  BatchNormalization with its momentum and epsilon; a LayerNormalization; a Flatten or a Reshape that flattens each
  example; a Relu, a Tanh or a Sigmoid — a Cast into single-precision numbers is nothing, and a last Sigmoid or Softmax the
  loss applies itself is lifted into that loss. The numbers are turned as each node declares them: a weight matrix Gemm
  says is written outputs by inputs turned round, a kernel written channels first laid out as the slot keeps it, and the
  numbers along an image flattened channel by channel, as ONNX flattens one, turned into this library's order, place by
  place. Images go in, and come out, with their channels last: a graph that takes them channels last, as tf2onnx's does,
  declares so with the Transpose that moves them after the batch for its convolutions, and the one moving them back before
  its flatten is nothing here; a convolution's pads written out one side at a time are read as TensorFlow's 'same' when
  they are the border 'same' gives the image reaching it. Numbers of half precision or bfloat16 are widened exactly,
  numbers of double precision rounded to the nearest single one, and those PyTorch's default exporter keeps in a file
  beside the graph are read from beside the graph's own file. Measured: the Titanic network PyTorch trained on the
  pipeline's training rows answers the README's passenger within one rounding of a single-precision number of PyTorch's
  chance, and all 135 test passengers within five, from either PyTorch exporter's file; the Titanic network Keras trained,
  exported by Keras or converted by tf2onnx 1.17.0 from TensorFlow 2.21.0's SavedModel, answers the 135 within five of
  Keras's chances and puts the numbers Keras saved into the slots its `.keras` archive does, bit for bit; a network of
  convolutions, batch normalisations and a flatten gives each image PyTorch's output within 4.5e−8, and one of 'same' and
  strided convolutions and a flatten tf2onnx converted from a SavedModel of a fixed batch gives each TensorFlow's within
  2.4e−7. What no network here is built of is refused at its node, every one at once: a branch — a node taking another
  value than the one the node before it made, or two — pooling, a stride of its own for each axis, a dilated window,
  channels in groups, a Cast into another type, a Transpose other than those two, any other operator — among them the Mul
  tf2onnx writes a batch normalisation as, and the Shape, Gather, Slice and Concat it works a flatten's target out with for
  a SavedModel of batches of any length. Numbers that do not fit are refused by `network.Load` at the initializer that
  holds each. The package brings OnnxSharp 0.3.2 (MIT), the messages of ONNX's own format for .NET, and the
  Google.Protobuf 3.29.3 (BSD-3-Clause) it reads them with; the graphs the tests read are kept with them, with the scripts
  that exported them.

- **A sample notebook, `Samples/titanic.verso`.** It reads the Titanic passenger list from the samples' data beside it,
  block by block — the columns declared, the split, the gaps filled, the categories encoded, the scales, the answer and
  the report — and its C# cell trains a network on the pipeline the blocks hand over and hands the predictions back, for
  the report block to draw. `deepsharp-serve Samples/titanic.verso`, from the repository's folder, opens it, and a test
  runs it as a person does.

- **Make blocks of the steps: a button that makes blocks again of the steps another format kept as text.** A notebook
  saved as Jupyter comes back with its blocks as raw cells, one saved as Markdown with them fenced into a cell of text,
  and a Jupyter file another program wrote may hold them as code. Verso's browser editor opens such a file without
  asking the guard that refuses it, and saving it there writes those cells into a `.verso` file as they are. The
  notebook's toolbar now has a button, on wherever a cell holds such a step, that puts a block in each step's place —
  the text around them staying text, every other cell as it was — so the notebook runs again, before it is saved or
  after. It is the same button in every editor the notebook runs in, it runs nothing, and the guard and the button
  read a cell by the one rule.

- **A window pads as TensorFlow's 'same' does.** `new Window(3, 3) { Stride = 2, PaddingMode = PaddingMode.Same }`
  works its border out from each image as TensorFlow's and Keras's `padding='same'` does: along each axis as many places
  as the stride fits into the image, the rows or columns those need beyond it split in two, the odd one after. No border
  stated for every side gives that: through a window of three at a stride of two over 28 by 28, TensorFlow pads none before
  and one after, and a stated border of one gives the same fourteen by fourteen places with values up to 4.56 away;
  through a window of two, a stated border gives 27 rows or 29 where 'same' keeps 28. The convolution comes within 1.2e−7
  of TensorFlow's rule on the light engine. `window.BordersOver(rows, columns)` says the border on each side, as a `Borders`
  of `Top`, `Bottom`, `Left` and `Right` — the one rule every engine's unfolding and folding reads, so an engine of your
  own honours 'same' by starting its first patch where it says, and the tests' native engine, written outside the
  library, does. A network's file writes such a window's padding as the word `"same"`, as Keras writes it. What a window
  covers otherwise is one stride down and across alike, a patch of neighbouring places and every channel at once: a file
  that says a stride for each axis, a dilation or groups of channels is refused at that setting, and a pooling layer at its
  kind.

- **Keras's words take Keras's settings for the normalisations.** `.BatchNorm(momentum, epsilon)` takes Keras's momentum
  — the share of the running statistics a training batch leaves as they were, 0.99 in Keras — and the layer keeps its
  complement, PyTorch's meaning of the word, with Keras's epsilon; `.LayerNorm(epsilon)` takes Keras's epsilon.
  `.BatchNorm()` and `.LayerNorm()` stay PyTorch's: a momentum of a tenth and an epsilon of a hundred-thousandth. A network
  Keras 3 described and ran — windows padded as 'same' at strides of two and one, a batch normalisation of momentum 0.9 and
  epsilon 0.001, a layer normalisation of epsilon 0.001 and a last sigmoid — written here in Keras's words, holding Keras's
  numbers in Keras's own order, answers as Keras did within 1.8e−7 on every logit and 9e−8 on every chance, on the light
  engine and on the tests' native one; with PyTorch's epsilons its chances lay up to 0.0099 away. The fixture is kept with
  the tests, with the script that made it. Trained here, such a batch normalisation still counts each batch's variance
  over one row fewer, as PyTorch does, where Keras counts it over every row: after one batch of 96 places its running mean
  came within 1.9e−9 of Keras's and its running variance lay up to 8.4e−4 above it.

- **A network PyTorch trained runs here: `DeepSharp.Import.PyTorch` reads a safetensors file into the same network.**
  `new SafetensorsFile(network, loss).Read(stream)` puts every tensor of a file PyTorch saved a network's state in into
  the slot its name names — a `LayerStack` in Keras's words or written by hand, its layers numbered as PyTorch's
  `Sequential` numbers its modules, or a network written as code, its layers named as the PyTorch module named them — and
  hands back the network and its loss as a `SavedNetwork`, to serve, to measure, to train further or to save as a
  network's own file. Each number is turned into the layout its slot keeps, as the layer
  holding the slot says, never as its shape suggests: a linear layer's weights turned round, a convolution's kernel laid out
  channels last, biases and a normalisation's numbers as they are, and the count of batches PyTorch keeps beside a batch
  normalisation left out by its name. The rows a flatten makes of images PyTorch orders channel by channel, so the numbers
  the next linear layer and any normalisation before it keep for them are put in their places here once the reader knows
  what the flatten is handed — an `Example` the network takes, which it runs through as zeros, or `Flattened`, stating it
  by the flatten's path; told neither, it refuses them. Numbers held in 16 bits are widened exactly, those in 64 bits
  rounded to the nearest 32-bit float as PyTorch rounds them, and whole numbers refused. The file is read by
  Onnxify.Safetensors 0.3.11 (MIT), a port of safetensors' own reader: every file that reader refuses — twenty written
  wrongly on purpose, eighteen of them refused — is refused here as a `FormatException`, and so is one whose note names
  another framework's layout than `"format": "pt"`; one with no note, as `safetensors.torch.save_model` writes, is read as
  PyTorch's. Every fault among the tensors — a kind of number that is no float, another shape than PyTorch keeps the slot
  in, a tensor for no slot, a slot no tensor is for, a value that is not finite — is named at once by the tensor's name, in
  one `SlotLoadException`, and the network keeps what it held. A network written as code keeps to itself only the order
  its forward pass runs its layers in, so wherever rows made of images could reach one of its linear layers or
  normalisations, what that layer reads is taken only as `Flattened` states it by the layer's path, and refused
  otherwise; a layer of a kind the reader does not know has none of its numbers read. The Titanic network PyTorch trained
  answers a man of 22 in third class within one rounding of PyTorch's chance and all 135 test passengers within five,
  written in Keras's words or as code; one with a batch normalisation within ten; convolutions flattened into a linear
  layer within 3e−8, as a stack and as code, where reading the flattened rows unturned lands 0.043 away. The files and
  what PyTorch answered are kept with the tests, with the scripts that made them.

- **…and the file `torch.save(model.state_dict(), file)` writes: `new TorchSaveFile(network, loss).Read(stream)`.** The
  `.pt` or `.pth` archive torch.save has written since PyTorch 1.6 goes into the same network, every number into the same
  slot, in the same layout and to the same bit as `SafetensorsFile` puts the same numbers there — the Titanic network in
  32-bit floats, 16-bit floats, bfloat16 and 64-bit floats, the network with a batch normalisation, the convolutions
  flattened into a linear layer, the parameters saved on their own, tensors saved as views of longer storages, and a file
  written as a big-endian machine writes it; and forty layers in a row, whose pickle is long enough to number its memo
  past 255, to the bit PyTorch holds them. Both readers are a `PyTorchFile` now, and share
  its `Example` and `Flattened`. The pickle torch.save writes the state into is a program, so no pickle library reads it:
  an interpreter written here carries out only the instructions PyTorch's own weights-only reader,
  `torch.load(weights_only=True)`, carries out, and builds nothing a file names but what a state dictionary is made of — an
  `OrderedDict`, a tensor rebuilt by `torch._utils._rebuild_tensor_v2` or `_rebuild_parameter`, and the storages of a kind
  of number. Every other name — `os.system`, `builtins.eval`, `subprocess.Popen`, a type of .NET's — is refused where the
  file names it, at its byte, before anything is looked up, built or run, and nothing in the package finds a type or a
  member by a name. Of 49 files written wrongly or with hostile intent on purpose, each handed to PyTorch's own reader
  first, every one it refuses is refused here too; of those it reads, six are refused here by name: a pickle of
  `torch.Size`, of bytes or of a `Counter`, none of which is a state dictionary; the format before PyTorch 1.6; a
  checkpoint that keeps the state under a key of its own; and a tensor saved as a negated view. What a file can make the
  reader do is bounded by the file and the network: a view that repeats its storage's numbers is refused, a dict is keyed
  by nothing deeper than a tuple of plain values, and a tensor's numbers are gathered only for a slot that takes them — a
  hundred views of a megabyte storage for no slot cost 4.6 MB to refuse, where gathering them took 109 MB. The records a
  file's archive holds together hold no more bytes than the file itself, as torch.save, storing each as it is, writes
  them: an archive of one megabyte inflating to a gigabyte is refused with 2 MB taken, before a byte of it is inflated, and
  a record whose bytes are other than its headers and its check say is refused. The archive is taken for one only when it
  begins as a zip archive does, as PyTorch tells one — bytes before it, or the format before 1.6 in front of it, are
  refused — and a name it holds twice, in the same case of its letters or another, is refused rather than read as either.
  A dict's keys are hashed as no file can aim at: eighty thousand keys chosen to share the runtime's own hash take a
  tenth of a second, where they took a minute and a half. Text is decoded as PyTorch decodes it, half of a surrogate pair
  standing alone included. A file longer than one array holds, 2,147,483,591 bytes, is refused by name — before a byte of
  it is read when its stream can say its length. Every name a file holds is shown in a refusal as `Quoted()` shows it.
  Razorvine.Pickle, the reader first chosen for these files, was measured and set aside: it learns PyTorch's names only
  in a dictionary every reader in the process shares, and it builds something for every name a file holds before
  anything could refuse it.

- **A file's text is shown in a message as words and nothing else: `text.Quoted()`.** Each character that would break
  the message's line, hide what follows it or turn it round — a control or format character, such as a bidirectional
  override, a line or paragraph separator, half of a surrogate pair standing alone — is written as a backslash and its
  code, the backslash itself doubled, and past 200 characters the text is cut short and says how long it was. The load of
  a network's slots shows every name a file holds this way, in a fault and in the place it names, and so do the PyTorch
  readers' refusals: a name written with a line break can no longer start a line of its own in a log, and a name of fifty
  million letters makes a refusal of a few hundred characters. The same rule reaches every reader that echoes a file's own
  words in a refusal: a Keras model's class, layer and activation names, a loss's name and how it reduces a batch, and
  what a setting is written as; an ONNX graph's, node's and value's names, an operator, a kernel's or a weight's name, and
  where a tensor's bytes are kept beside the graph; a network file's own key, parameter, feature and remembered-tensor
  names, and a kind's name where a file names one this library does not know; and a pipeline file's key, step verb and
  parameter names, and a value written for one. `DeepSharp.Pipelines` carries no dependency on the deep-learning core, so
  it keeps the same rule as its own internal `FileTextExtensions.Quoted()`, reached the same way.

- **A layer lists the layers it holds: `layer.HeldLayers()`.** Every layer a layer holds, and every one those hold, each as a
  `NamedLayer` with its dotted path from the layer asked — `1.hidden` — in the order `Slots()` walks them, so the layer
  holding any slot is named by the slot's path, in a network written as code as much as in a stack. A stack's own
  `Layers` property stays the list of its layers in the order they run.

- **A checkpoint read from one reading of its file: `NetworkDocument.ReadCheckpoint(json, network, training, catalog)`.**
  It reads the network a file holds under one key and what its run needs to go on under another, from the text read
  once, and hands both back as a `SavedCheckpoint` — its `Network`, as `ReadNetwork` reads it, and its `Run`, as
  `ReadTraining` reads it — refusing either part in the words and at the places those refuse it. `CheckpointFile.Read`
  reads through it, where it read the text twice, once through each of the other two.

- **A model trained somewhere else is trained further behind a pipeline, and kept with it as the one file.** An import
  is a `SavedNetwork` — a network and its loss, which records no fit of a pipeline — so it stands behind one as any
  network does: `saved.Network.Compile(new Adam(0.001), saved.Loss).Fit(prepared, options)` trains it on the rows the
  pipeline prepares, for one epoch or for as many as training it further takes, and the network behind its pipeline is
  written as the one file and read back beside that fit alone. The networks sample's Titanic network Keras trained,
  fitted one epoch further behind the wiki's pipeline, was read back from its file holding the same numbers to the bit
  and giving the passengers the same chances.

### Fixed

- **A notebook of blocks can be saved in VS Code.** Verso names its own format twice — its writer says `verso`, and the
  name its extensions are told when Verso's VS Code host saves a notebook as .verso is `verso-native` — and the guard
  that keeps a notebook of blocks in .verso knew only the first, so in VS Code it refused every save of such a notebook,
  in its own format too. It takes both names as Verso's own; measured in the host Verso's VS Code extension starts, the
  notebook is written as .verso, and saving it as Jupyter or Markdown is still refused.

- **A category the step that encodes categories turns into columns can be left out again.** Its box in the grid and the
  list stood ticked and could not be clicked — the sample notebook's `pclass` and `sex`, and any column ticked in and made
  a category — since the category never reaches the end of the pipeline itself, only the columns made of it do, and a
  column that does not reach the end was taken to be out already. A declared column no step names is now left out in the
  schema with its kind, wherever it goes after, and ticked in again as it was; the last category is not offered, since the
  step would then have none to encode. A profile's answer that leaves such a column out, which changed nothing, now
  leaves it out too.

- **A notebook converted to Jupyter by `verso convert` is refused when it is opened.** Verso's Jupyter writer turns a
  block into a raw cell, and Markdown into text that fences the block's text in, while the guard read code cells alone,
  so the file the converter wrote opened with its blocks as inert text. The guard now reads a raw cell, a code cell and a
  fenced Markdown cell alike, and a test holds it to refusing whatever each of Verso's formats makes of a block. It is
  asked in VS Code, in `deepsharp-serve` and in an application on `DeepSharp.Verso.Api`; the browser editor `verso serve`
  starts asks no extension when it opens or saves a file, so there the converted file opens with its blocks as text,
  and saving it writes a `.verso` file over the notebook it came from. There, **Make blocks of the steps** on the
  toolbar makes them blocks again, before the save or after it. A test reads that editor's code, so a Verso whose
  editor starts asking is noticed.

- **`deepsharp-serve` names every library it carries in its third-party notices.** Its package carries the libraries
  the server runs on — Verso and its engine, the C# compiler, NuGet's client, Markdig, and from this release the readers'
  Parquet.Net, its compression libraries and ExcelDataReader — while its notices named only the three scripts its page
  carries. Each is now named with its version, where it comes from, its copyright and its licence, and a test fails the
  day a library is carried that the notices do not name.

- **0.4.0's notebook drew no report.** Its changelog says the notebook draws a report shown drawn; it did not. An
  `evidence.report` block showed its card and its grid and nothing else — measured in Verso's own loader on .NET 8 and
  .NET 10 — because the notebook trains nothing, and no measures ever reached it: the drawing it had for them was reached
  by its tests alone. The block now draws what the C# cell that trains a model hands back, and says where its measures
  come from while nothing is.

- **The notebook is checked as Verso installs it.** 0.4.0 says an install of the notebook carries the charts and the
  engine with it, and nothing had installed one to see. The test that stood for an install laid out a folder from the
  suite's own build — without `System.Numerics.Tensors`, with `DeepSharp.Verso.Api`, which no install holds — and loaded
  it into a process that hands over any file such a folder lacks. Verso's own installer, run on 0.4.0's package since,
  found that its install did carry both, and loaded. Now, before a package leaves a run of the workflows, the notebook
  package just made is installed by Verso's own installer and loaded by its own loader in a host that holds nothing of
  DeepSharp, on .NET 8 as `verso serve` runs and on the newest runtime as Verso's VS Code extension runs. There the
  sample notebook's report block shows the data, its C# cell trains a network on DeepSharp's packages named by their
  NuGet ids and draws the loss, and the report block then draws the measures handed back. The files Verso lays out are a
  list the notebook's tests hold to what the build resolves for the package, so what it claims and what Verso installs
  cannot part without a test failing; everything the notebook refers to is found in the folder Verso installed it to —
  DeepSharp itself and System.Numerics.Tensors 10 as well, on both runtimes, where nothing had looked for either before —
  and every method of DeepSharp's compiles against what is there. `bash tools/verso/check.sh nupkgs` runs the same after
  a pack.

- **A network's file from 0.4.0 still loads once the pipeline file's version moves.** What a network records of the fit
  it was trained behind — the SHA-256 of its pipeline's own file — was checked against that pipeline written again by the
  DeepSharp reading the file, which writes its own version of the pipeline file into it: the first version after 0.4.0's
  would have made every network's file and checkpoint 0.4.0 wrote "trained behind another fit", with nothing changed but
  that number. The record is now checked against the pipeline's text as the file carries it, laid out as a pipeline's
  file is, so a file another writer indented otherwise, put on one line, gave other line endings or escaped otherwise
  loads too, and a network read from its file writes that text back as it was. A checkpoint goes on behind its fit run
  again under a later version: both pipelines pass through that one writer, the version each names left out. The wiki's
  Titanic network and a checkpoint of it, written by the published 0.4.0, are kept with the tests: they serve the
  passenger at a logit of −1.7700741 and go on to the eight epochs 0.4.0 went on to.

- **The report measures a network on the engine its run was handed.** With `new FitOptions(seed) { Backend = engine }`
  the engine trained the network and judged it by the validation rows, and the report's measures were still worked out
  on a light engine made for them: handed an engine that counts what it is asked, a run of twenty sine rows made as many
  operations on it with a report of two parts as without one. The report is part of the run, and its measures are now
  taken on the run's engine — the twelve operations of its two evaluation passes reach it — by the same evaluation pass
  `Predict` serves with.

- **`Scale.MidRange` with `OutOfRange.Refuse` no longer refuses the pipeline's own training extremes.** Its centre is
  the middle of the training range and its spread half that range's width, two numbers built by different sums from the
  same two training extremes, so the training maximum mapped back a shade past one rather than onto it — measured on a
  published price series, 1.0000000000000004 — and a refusal read that as a value outside the range the fit had just
  been given. A value within the rounding that arithmetic carries, of an end the training rows reached, now lands
  exactly on that end; min-max and max-abs were checked the same way and already landed there exactly, because each
  builds its centre from one training extreme alone rather than an average of both. A refusal also now names the row
  by where it stood in the file, as every other refusal already does, rather than by its place among rows a split may
  have put in another order.

- **An encoder refusing a category the training rows never held names the row where the file has it.** It named the
  row by its place among the rows it was handed, which after a split is another number than the line a person looks
  up; it now names the row as it was read, as the handover and every other refusal do.

- **A checkpoint records the batch size and the early stopping its run went under, and a run going on under others is
  refused.** It recorded the seed alone, and a run went on from it bit for bit only when handed the same batch size and
  early stopping, which nothing held it to: the batch size decides which rows each step takes, and a dropout's draws are
  counted by the step, while the early stopping decides where the run ends and which weights it ends holding. On the
  networks sample's Titanic run — seed 20260929, early stopping of patience 10 that restores the best, 46 epochs keeping
  the 36th — its checkpoint after the 20th epoch went on in batches of 16 to 35 epochs keeping the 25th, with a
  patience of 3 to 31 epochs, with a patience of 30 through all 100, and without early stopping to the network of the
  100th epoch rather than the best, each accepted without a word; only another seed was refused. The file's training
  part now holds `batchSize` and `earlyStopping` — its `patience`, `minDelta` and `restoreBest`, or null for a run that
  had none — and a refusal names every difference at once, the seed's among them.

- **A checkpoint records the engine its run was on, and a run going on on another is refused.** A checkpoint named no
  engine, and a run went on from it on any engine it was handed without a word, as another run: the networks sample's
  Titanic run on the light engine, gone on from its file on libtorch or on the tests' native engine after its 1st, 5th,
  10th or 20th epoch alike, kept the same epoch and ended with weights up to 3.0e−7 from those of the run the checkpoint
  was taken of, which the light engine goes on to the bit — under the same seed, with nothing to tell the two runs
  apart. The file's training part now holds `engine` — its `name`, and its `version` and `device` where the engine
  names them — and a refusal names both engines, with every other difference at once.

- **A served row refused for a column it lacks is told what its rows offer.** The refusal listed the answers the
  pipeline awaits among the columns the rows offered — `survived` for the Titanic passengers, the twenty-four hours for
  a day of bikes — though nobody handed them in; it lists the columns handed in.

- **What `ServedBatch.Keys` says of a served row's key.** It said that the answers a row awaits count as gaps in its
  key. A row handed in with its answer is keyed by the cell it carries, so the same passenger handed in with and without
  `survived` has two keys, and is served alike under both.

- **A network's file and a checkpoint end every line with a line feed, on every system.** The network's part was
  written with the line endings of the machine it ran on — a carriage return before every line feed on Windows — beside
  the pipeline's part, written with line feeds everywhere. Every such file is read as it stands, and one written again
  comes out with line feeds throughout.

- **0.4.0's changelog says that what a network is handed lies between minus one and one; it is declared to land
  there.** A scale fitted on the training rows lands them between minus one and one, and the handover refuses a network
  any feature not declared to land there. A row that arrives later and lies beyond what the training rows held passes
  outside, unless its scale is declared to clip it or refuse it: on the Apple prices, four closes and one volume of the
  152 days after the training rows do.

- **The README says where its example's file comes from.** It read `btceur-1d.csv`, which ships nowhere, without a word
  about it; it now says that it is a file of your own and names the columns it holds, and a test holds those to the
  columns the example declares.

- **The wiki's code compiles as it stands, and a test holds it to that.** Every C# block on its pages is compiled
  against the packages as built, and fails on a warning, an obsolete form among them; a notebook's cell is run in
  Verso's own engine. The Networks page's network written as code trained and could not be saved: it now says the name
  its file knows it by and how it is built again, and the page names the catalog it is read back with. The pages use the
  forms that take four parameters at most.

- **A network in Keras's words that ends in `.Sigmoid()` before `BinaryCrossEntropy` answers through one sigmoid.** The
  loss takes the logits and applies the sigmoid itself, and 0.4.0's words kept the sigmoid layer too, so every prediction
  went through it twice and the training read the sigmoid's outputs as logits: logits of −20, −1, 1 and 20 came out
  0.5000, 0.5668, 0.6750 and 0.7311, every one a half or more, so every measure that counts classes counted every row as a
  one. The words now leave that sigmoid to the loss, and the same logits come out 0.0000, 0.2689, 0.7311 and 1.0000.

- **Reading a network's file takes a twelfth of the memory it took, a checkpoint's a third, in under half the time.** To
  place a fault at its line and column, the reader kept where every number of every slot stood in the file, and counted
  every line: a network of four million parameters — one dense layer of 2000 by 2000, a file of 95.6 MB — took 430 bytes
  a parameter to read. Where a number stands is now worked out only when a fault is placed there, and the lines are
  counted only then; and a tensor's numbers are read from the text where they stand, rather than parsed with the rest of
  it into a document that keeps a row for each, taken from .NET's pool of arrays at the size of the whole text. The same
  read takes 36 bytes a parameter: the file's own text once more, as UTF-8, and the numbers. The one file of a network of
  four million parameters behind the Titanic pipeline took 501 bytes a parameter: its top and the pipeline it carries
  were each read from a copy of the whole file as well, each counting its every line. Both are now read a piece of the
  file at a time, keeping only the pipeline's own bytes, and the one file takes 36 bytes a parameter. A checkpoint of the
  same network under Adam, whose file holds three numbers a parameter, took 372 bytes a parameter to read, and 432 with
  the best epoch's slots besides, since its network and its run were each read from the whole text; read once, it takes
  96 and 128. Every fault is placed where it was, and every file reads as it did.

- **The largest network the one file holds is the same on every system: about 45 million parameters.** The file is one
  text, .NET makes no text longer than 1,073,741,791 characters, and a network's numbers take between 23.6 and 24
  characters a parameter; a network of 45 million parameters is refused with the `OutOfMemoryException` .NET refuses so
  long a text with. On Windows the writer ended every line with a carriage return and the text was made before they were
  taken out, a character longer for every line, so a network of 43.7 million parameters could not be written there,
  though its file fits; the carriage returns are now left out before the text is made, and that network is written and
  read back on Windows too. A checkpoint holds, beside every parameter, what Adam remembers of it, and the best epoch's
  number when its run keeps it — 76 and 104 characters a parameter — so it holds a network of about 14 million
  parameters, or about 10 million: one of ten million keeping the best epoch's was written and read back, and one of 10.6
  million refused.

- **The build proves what a person runs, not only what every suite built.** `dotnet pack` now checks each of the sixteen
  packages' public surface against the one nuget.org already carries, for the nine 0.4.0 already shipped there, so a
  change nobody meant to make fails the build instead of somebody's upgrade — measured with a property taken from public
  to internal: the pack refuses it, naming the member and both builds. The seven packages new this release take the same
  check with nothing to compare against yet. An application referencing `DeepSharp.Backends.TorchSharp` from the package just made,
  and none of this repository's source, is started from it twice, the way `deepsharp-serve` and the notebook already are:
  brought no libtorch, it is refused, naming every package that brings one; brought the processor's, it fits a step of
  the networks sample's Titanic pipeline on it. And the engine's own suite, proven so far only on the platform it was
  built on, now runs on Windows in CI as well as on Linux, on both frameworks it ships for, so the native interop under
  it is not left untried on one of the two platforms a person runs it on.

## [0.4.0]

Where it learns. Layers, losses, optimizers and learning-rate schedules; a training loop that stops once the validation
rows no longer improve, with checkpoints a run goes on from bit for bit; a network described in Keras's words or written
as code, trained on the rows a pipeline prepares and kept with that pipeline as one file; the pipeline's report measuring
it in the answer's own units, and the charts drawing it. Beneath them, a gradient worked out automatically for the
arithmetic a network does, and data that says what it holds as it is read: each column is proposed a kind — a date, a
category, a number — from what every cell says, a person accepts or changes it, and what should not be there is named
with the step that deals with it. What a network is handed lies between minus one and one.

### Upgrading from 0.3

- **A backend implements the new operations.** `ITensorBackend` gains `Subtract`, `MatMul`, `Transpose`,
  `AddRow`, `SumRows`, `Mean`, `Scale` and `Fill`, and the operations the layers, the losses and the convolution are
  written in — `Relu`, `Positive`, `Tanh`, `Sigmoid`, `Exp`, `Log`, `Sqrt`, `Softplus`, `Divide`, `LogSoftmax`,
  `Reshape`, `Unfold` and `Fold` — so a backend written against 0.3 has to implement them before it compiles again.

- **A visitor of evidence visits measures too.** `IEvidenceVisitor<TResult>` gains `Visit(Measures)`, so a visitor
  written outside the library implements it before it compiles again.

- **A batch says which part it came from and which row each is.** `Batch` gains `Part` and `Keys`, set by
  `Batch(part)` and nothing otherwise, so a batch made by hand is no longer equal to one the pipeline handed over.
  `INamesTheAnswer` gains `AnswersCanBeClasses` and `Ones`, each with a default, so an output from another package
  compiles as it is.

- **The notebook package brings the charts.** `DeepSharp.Verso.Notebooks` draws through `DeepSharp.Charts`, which
  brings `DeepSharp` with it, so an install of the notebook carries both; the correlation it draws is the picture it
  drew.

- **Cells that cannot be read are refused all at once, at the schema.** Run through a pipeline, they come as a
  `DeclarationException` with a fault at the schema's step, where a `FormatException` named only the first cell;
  `SchemaBinding.Bind` on its own still throws a `FormatException`, now naming every column at once.

- **A timestamp column reads its moments as ISO 8601 writes them, or as its format says.** A column that names no
  format reads `2015-02-18`, `2015-02-18 09:30` and `2015-02-18T09:30:15`, with a fraction of a second, a zone or an
  offset or without; any other writing is refused at the schema, with its row, its column and the cell. It was read
  by a reading that filled in whatever the text left out, so `7.25` became the twenty-fifth of July of whichever year
  it ran in, `12:30` that time on the day it ran, and `02/03/2015` the third of February on every machine. A column
  written another way says how: `schema.Column("when", ColumnKind.Timestamp, format: "dd/MM/yyyy")`, or
  `"format": "dd/MM/yyyy"` on the column in the file.

- **Files are written against version 3.** A file this version writes names version 3, which 0.3 refuses as newer
  than itself; every file 0.3 wrote is read as it was.

- **An alert names its columns and how it is answered.** `ProfileAlert` holds `Columns` — the one it was found in,
  and for a column that repeats another or restates the answer, that other — and an `Answer`: a step for the column,
  the column left out, or a value the schema says stands for a gap, in place of a verb. `Column` is still the one it
  was found in. A column that never changes is answered by leaving it out, where `drop.columns` was named.

- **A scale does what is said of a value outside its range, or is refused where it is written.** Standard,
  robust and power land their rows in no range, so they only pass: `clip` and `refuse` with them are refused, where
  they did nothing. A quantile scale ranks a value among the training rows, so it holds one beyond them at the edge
  or refuses it: `pass` with it is refused, where it held the value at the edge whatever was said — write `clip` for
  what it did. A new `normalise` block starts with `midrange`.

- **A column ticked in takes the kind its cells propose.** From the notebook's list or its grid, a column the schema
  does not name is taken in as the file saved beside the notebook declares it, else as its cells propose, else as
  text — one rule for both boxes — where the grid took every one in as text.

- **A step that writes a column says where its values land.** `ColumnState.With(name, kind)` writes the column
  landing nowhere said, so a step from another package that lands a column in a range says so with
  `With(name, kind, lands)`, and one that makes a family with `WithFamily(start, lands)`; until it does, a learner
  that takes every feature on one scale refuses its columns.

- **A file read through the data frame keeps its own text.** `ReadCsvFrame` reads every column as text, as the file
  writes it, where the frame guessed each column's kind from its first ten rows and handed back its own spelling of
  what it read: `133.1285` for `133.1284878`, in 3,661 of the price series' 4,554 numbers. Its rows are now the rows
  `ReadCsv` makes of the same file, known by the same keys, so a pipeline fitted through it before divides its rows
  otherwise when it is fitted again.

### Added

- **Layers.** `Dense`, `Relu`, `Tanh`, `Sigmoid`, `Dropout`, `BatchNorm`, `LayerNorm`, `Conv2D` over a `Window`,
  `Flatten` and `Reshape`, each starting as PyTorch's starts — weights uniform by their fan-in, biases within one over
  its square root — and each matched against PyTorch on the walked rows, forward and back. A layer is code: its numbers
  are slots with dotted paths, `0.weight` and `2.running_mean`, a `Parameter` that an optimizer moves or a
  `RunningStatistic` that only a training pass moves, and a `Pass` says whether it trains or evaluates, so no layer
  carries a mode. `LayerStack` names its layers by their place, and a network written as code names its own.

- **Losses that say what a network's numbers mean.** `MeanSquaredError`, `CrossEntropy` over shares through a softmax,
  and `BinaryCrossEntropy` over chances through a sigmoid, each taking the raw numbers — binary cross-entropy is exact at
  a logit of nought, where one built from rectified values sent back nought or minus one — and each refusing, by name,
  a row whose answers it could not have meant.

- **Optimizers and learning-rate schedules.** `Sgd`, with momentum, and `Adam`, as PyTorch writes them, matched step by
  step; `ConstantRate`, `StepDecay`, `ExponentialDecay` and `CosineDecay`, worked out from the epoch and asked once an
  epoch.

- **A training loop.** `network.Compile(optimizer, loss, schedule)` and `Fit(train, validation, new FitOptions(seed))`:
  Keras's defaults — one epoch, batches of thirty-two — the rows shuffled afresh every epoch, the validation rows judged
  once an epoch and never trained on, `EarlyStopping` as Keras's to the letter, restoring every slot of the best epoch
  when asked, and `Checkpoints` every epoch or only the best, from which a run goes on bit for bit. A loss that is not a
  finite number is refused with the batch and the epoch it came from. `History` holds every epoch's losses and rate,
  the seed, the best epoch and why the run stopped.

- **Every draw counted from one seed.** `RandomStream` keeps nothing but its seed and counts every draw from it — what
  a layer starts at, an epoch's order, what a dropout leaves out — so a run resumed at an epoch draws what it would
  have, and a layer added moves no other's start.

- **A network in Keras's words.** `new Sequential().Dense(16).Relu().Dense(1)` is read once and lowered onto the stack
  a network written as code would be, every width worked out from the rows — `Lower(shape, stream)` by hand, or at the
  first fit of `Compile`, from the rows' shape and the run's seed — so the two give the same network bit for bit and the
  same file. `Input(shape)` states an example's shape, so every word is checked where it is compiled.

- **A network written down.** `NetworkDocument` writes a network as the kinds it is made of, the numbers it learned
  and its loss, and reads it back through a `NetworkCatalog` to the last bit; a checkpoint adds what the run needs to
  go on. A kind nobody registered, a setting or a slot that is missing, extra or wrong, and a value that is not a finite
  number are refused at their line and column, all at once. A network written as code is registered with
  `Register<T>()` and read back by its name.

- **A network trained behind a pipeline.** `DeepSharp.Learners.Networks`: `compiled.Fit(prepared, options)` trains on
  the training rows the pipeline hands over, judged by its validation rows, never showing it the test rows, and gives
  a `TrainedNetwork` — its history, its measures, and `Predict(rows)`, whose `Predictions` come back in the answer's own
  units with where each row was handed in. `ToJson()` writes the network and its pipeline as one file, which
  `TrainedNetwork.FromJson` reads back only beside the very fit the network was trained behind; `CheckpointFile` writes
  and reads a checkpoint as the same file.

- **A report of what a trained model is measured by.** `evidence.report`, or `.Report(report => report.Measure(...)
  .On(...).As(...))` on the chain: RMSE, MAE, R², accuracy, precision, recall and the confusion matrix, on the
  training, validation and test parts, shown as numbers, drawn or both. `PreparedData.Measure` measures a model's
  predictions in the answer's own units, each beside predicting the training rows' average, by scikit-learn's
  definitions, and only for predictions of the part's own rows in the part's order. New in the file's third version.

- **Charts.** `DeepSharp.Charts` draws, as the text of an SVG, a run's loss curve and learning rate, a report's
  measures as bars beside the average, each confusion matrix as a heatmap of counts, what was predicted against what
  was there, what was left over, and a correlation as a heatmap. The notebook draws a report shown drawn with it.

- **A pipeline read from inside a larger file.** `PreparedData.FromJson(json, catalog, property)` reads the pipeline
  under one of the file's keys, every fault at its line in that file.

- **The word a file writes a choice as.** `Word()` names a part, a measure or any other choice as a pipeline's file
  writes it, by the one rule its reader and writer use.

- **Two years of bike sharing, and a networks sample.** `Samples/data/bikes.csv`: a row a day, its weather and season,
  and how its rentals spread over its twenty-four hours (Fanaee-T and Gama, CC BY 4.0). `Samples/DeepSharp.Sample.Networks`
  trains a network on each of the three datasets, through both doors, measures, saves, reads back and serves each.
  `Samples/DeepSharp.Sample.Pipelines` now asks the passenger list what each of its columns holds before anything is
  declared and has a profile say what should not be there and how each is answered, prints its numbers the same on every
  machine, and runs on .NET 8 as well; a test runs each sample as it stands.

- **The operations a backward pass needs.** A matrix product, its transpose, a row added to every row of a matrix
  — the way a bias reaches every example of a batch — and the rows summed, a subtraction, a mean that is one value
  with no axes, as a loss is, a scale by one value, and a tensor filled with one value. `Add` still takes two tensors
  of one shape. .NET's vector primitives hold no matrix product, so the one that ships is written here, and every
  total is kept in double precision: ten million tenths average to a tenth, where a single-precision total gave
  0.1087937. And the operations the layers, the losses and a convolution are written in, each with its rule for the
  way back: rectified and stepped values, tanh, the sigmoid, exp, log, a square root, softplus, a division, a row's
  log-shares, a reshape, and an image's windows unfolded into rows and folded back, channels last. Softplus is worked
  out in double and exact at both ends — .NET's `LogP1` gave nought for the softplus of −40, which is 4.2e−18 — and a
  row's log-shares are shifted by its largest value, so logits of a thousand are as good as logits of one. A `Window`
  says how a convolution walks: its height and width, its stride and its border.

- **Gradients, worked out automatically.** `RecordingBackend` wraps any backend for one pass and writes down each
  operation as it runs it; `GradientsOf(loss, parameters)` then works back from a loss of one value to how much each
  tensor moved it, each gradient of its tensor's own shape. A tensor read twice gets the sum of both readings, and one
  the pass never read is refused rather than given a gradient of nothing. The way back runs on the wrapped backend's
  own operations, and every operation's rule is checked against the loss nudged a little either way.

- **A timestamp column says how its moments are written.** `format` on a declared timestamp column, as .NET writes a
  date format, from the chain, in the file and in the notebook's form, where a taken timestamp column has a field for
  it; left empty, the moments are read as ISO 8601 writes them. A column with a format also reads the round-trip form a
  database or a typed data frame hands its moments over in. A take-over lists a change of format like any other change
  to a column, and a file holds a format only where one is said. `WithFormat(column, format)` on a declaration hands
  back its steps with the format said, as the other column operations do, and `WithColumnFormat` on the schema.

- **The notebook's list shows what each column's cells propose.** Beside a column the schema and the saved file leave
  to its cells, the list says what they propose — `category, proposed, 3 values`, with a category offered beside whole
  numbers and the format moments are written in — and its box takes the column in so. A profile's alert whose answer
  is a change to the columns carries a box that gives it: leaving the column out, or saying on the schema that a value
  stands for a gap.

- **A learner that takes every feature on one scale says so where they are handed over.** `Batch(part,
  Needs.OneScale)` and `Served(rows, Needs.OneScale)` refuse every feature not declared to land between minus one and
  one, all at once. Where each column lands is followed down the steps with the columns — a scale's range, a moment's
  form on its circle, an encoder's noughts and ones, true or false, a row divided by its size — as
  `KnownColumn.Lands` and `ColumnState.LandsOf`, so the check reads the declaration and holds a pipeline loaded from
  its file as it held the one that was fitted.

- **A quantile bound at nothing is the training extremes.** `outliers.clip` with `bounds: quantile` takes `at: 0`, the
  smallest and largest value the training rows hold, so `refuse` stops the run at a later row beyond anything the fit
  saw; by spread or by the middle half, nothing is still refused. `NumberParameter` takes a least value, `atLeast`.

- **Features between minus one and one.** `Scale.MidRange` centres a column on the middle of its training range
  and divides it by half its width, so the training rows land between minus one and one, as a network takes them —
  scikit-learn's `MinMaxScaler` with a feature range of minus one to one — and comes back the way every linear scale
  does. On the price series the second day's close of 128.720001 becomes 0.7993437, and four closes of the 152
  days after training land outside, which `clip` holds at the edge and `refuse` refuses. `Lands()` says where each
  scale lands the training rows, and a quantile scale can now refuse a value beyond them.

- **What should not be there, found by the profile.** A column that goes with the answer value for value hands a
  model the answer, and one that goes with a column before it says again what that column says — each named with its
  values and how many training rows hold them, and answered by leaving it out; a column of words no two rows share, or
  a running number, only names its row; and a number far from every other, held by more than one row and written as
  files write that nothing is known — 0, −1, a run of nines — is answered by the schema saying it stands for a gap.
  `AlertAnswer.AppliedTo` gives an answer that changes the columns, and a view carries the pipeline's `Answers` and the
  columns its rows are `OrderedBy`. An extreme raises no alert: clipping or refusing one is a step you declare.

- **A value that stands for a gap, said on the column.** `missing` on a declared column — `0`, where a file writes 0
  for a fare nobody knows — makes every cell holding it the gap it is, before the kind reads it, so a fill counts it
  and marks it. It is compared as the column's kind reads it when it reads as that kind, so `0` and `0.0` are one
  value, and as it is written otherwise, so a column of numbers can say that `?` is a gap. From the chain
  (`schema.Column("fare", ColumnKind.Number, missing: "0")`), in the file, and in the notebook's form, where every
  taken column has a field for it; a take-over lists a change of it, and `WithMissing(column, value)` on a declaration
  and `WithColumnMissing` on the schema say it. The row is still known by what the file wrote.

- **Each column's kind, proposed from every cell.** `KindProposal.Of(source)`, or `ProposedKinds()` on the chain
  before the schema, reads every cell of every row with the schema's own reading and proposes a kind for each column —
  true or false in any spelling, whole numbers, numbers, moments as ISO 8601 writes them or by the one usual format
  that reads them all, a category for few words, and text — with how many cells hold a value, how many are gaps and how
  many different values there are. Whole numbers few enough to be groups are offered as a category beside what is
  proposed, and moments whose order of day and month the cells cannot settle are offered with every format that reads
  them, never proposed as one. It is a value to decide from: nothing takes it in, and the schema is still written by a
  person.

- **A source can say what its columns hold.** `IStatesKinds`, beside `IRowSource`: a query read by `ReadDbAsync`
  states each column's kind as the database types it, and the proposal takes that over what the cells look like, so a
  code the database holds as words stays words however it is written.

### Fixed

- **A column the training rows hold one value of is centred, not blown up.** The standard and power scales took the
  rounding of their own arithmetic for a spread: two hundred of 0.1 came out with a spread of 6.9e-17, so every training
  row became −1 and a later 0.2 became 1441151880758557.8. A spread no larger than that rounding is now nothing, for every
  scale, as scikit-learn decides a feature is constant. A pipeline already fitted on such a column keeps the spread it
  learned until it is fitted again.

- **The power scale keeps the shaping its training values are most normal under.** Its search added a twentieth at a
  time and reached nought and two as 1.2e-15 and 2.000000000000002, so what it measured there was not the shaping it
  kept: on seventy small values either side of nought it kept 2, where scipy's `yeojohnson_normmax` puts the best at
  0.71, and now keeps 0.7. Fitted again, a pipeline may keep another shaping than it did.

- **Opening a notebook in `deepsharp-serve` runs nothing its file carries.** An output a cell showed when it last ran is
  kept in the notebook's file, and the page placed its HTML as it was written, as Verso's editor does: a handler on an
  element in it ran as the page itself, which holds the notebook's socket and can run its cells. Every piece of HTML the
  page places — what a cell shows, what a layout draws, a button's icon — now passes DOMPurify first, carried in the page
  like Mermaid and KaTeX, and what would run is taken out. A widget, which runs code on purpose in a frame of its own,
  takes its look only from the page that made it.

- **Two different rows are never counted as one repeated row.** The profile joined each row's cells into one string,
  so two rows whose cells held the characters it joined with could come out alike; a row is now known there by the same
  digest a row key is made by, each cell with its length.

- **A kind is read from its word alone.** A control that carried `1`, or two kinds joined by a comma, was read as a
  kind in the notebook, where a file refuses both.

- **A gap is answered by a step the rules keep for its column.** The profile named `fill.missing` for a gap in words,
  in true and false, or in moments, which no fill takes: a gap among words is answered by the encoder, which makes it
  no category and marks it, and among true and false or moments by `drop.gaps`.

- **The pipeline file's JSON Schema refuses what the reader refuses of a column.** An editor checking a file against
  it passed a `was` on a column that is not a category, and a category that says it was a category; the reader
  refuses both, and so does the schema now, as it refuses a `format` on a column that holds no moments.

## [0.3.0]

A pipeline you can look at: every step written as a block of a notebook, and the data at any block shown on
request. Underneath it, the pipeline became strict where it was only polite. Every way of writing one keeps
the same rules, a row is known by what it says rather than where it stands, and a file says everything that is
wrong with it at once, each at its line and column. A model can be asked for more than one answer — the shares
of a whole, labels, a value some rows on — and its predictions come back in their own units; and the columns a
pipeline decides about can be changed from the notebook, saved beside it and taken over again. An application of
your own can host the notebook, too, and DeepSharp's own server shows it in a browser with nothing else installed.

### Upgrading from 0.2

- **A file is read with a catalog.** `PipelineDeclaration.FromJson(json)` and `PreparedData.FromJson(json)`
  are gone; write `FromJson(json, StepCatalog.BuiltIn())`, and add `.WithIndicators()` when the file holds
  indicators. Without a catalog a file could only ever hold this package's own verbs, and it was read as if
  nothing else existed.

- **The file names its version, and what was fitted names the steps it was fitted behind.** A pipeline is
  written as `{"version": 2, "declaration": [...], "fitted": [...]}`. Every fitted entry carries a key made
  from its own step and every step above it, so a fit is never used under steps that changed after it was
  learned: a fit spliced under another declaration used to serve a price of 135.7 where 0.9048 was meant. A
  file from 0.2 names no version and is read as the first one. Its declaration still loads, except where a
  verb's meaning has changed since — the three splits and `drop.warmup` — and those are refused by name
  rather than run the new way. Write them again. The fitted half of a 0.2 file is refused: fit again. A verb
  that is new in this release needs `"version": 2` in the file that names it.

- **The columns are declared directly after the source.** `Declare` comes straight after `ReadCsv` or `Read`,
  and every other step stands below it. A step written above the schema used to fail a whole run later, as a
  column nobody could find.

- **`DeclareStep.Columns` is every column the schema names; `DeclareStep.Taking` is the ones that take part.** A
  schema can now name a column and exclude it, so the two can differ. Code that reads `Columns` to learn which
  columns a pipeline carries should read `Taking`. A schema written with 0.2 excludes nothing, and there the two
  are the same.

- **The rules hold wherever a step comes from.** A pipeline has one source, one schema, one split, one order
  and one output. Every step does something the run acts on. Rows are dropped and put in order before the
  split, never after it. A column is read only where it exists, and only by a step that can work on its kind.
  The chain, the extension point, a hand-written file and a notebook all meet these rules in the same place,
  and a refusal names every fault at once: `DeclarationException.Faults`, each with its step.

- **A split divides the rows by what they say.** Each row is ranked by a digest of its own contents and the
  seed rather than by its place in the file. So the same rows land in the same parts whatever order they
  arrive in, and every copy of a repeated row lands where its first copy does. The parts hold as many rows as
  before, but not the same ones, so what is learned from the training rows moves a little: on the Titanic
  data the median age a fill learns goes from 28 to 29. A split in time keeps every row of one moment on the
  same side of the line.

- **The order of the rows is declared before anything reads it.** An indicator, `DropWarmUp` and a fill that
  carries the previous value forward all read the rows in their order, and nothing said that order was time.
  `OrderBy("Date")` above them says it; without it they are refused. The same prices listed newest first
  gave a five-day average of 98.352 where the right one is 99.74.

- **A list of columns names each column once.** `NormaliseRow` refuses a column written twice, in C# and in
  a file, a 0.2 file included; 0.2 accepted it and counted the column twice in the row's size. The same holds
  for every new verb that takes a list. An indicator is the exception: its roles may name one price in more
  than one place.

- **A step reads what it is given and nothing else.** A key a step does not take is refused, naming the keys
  it does take; it used to be read past and then vanish when the step was written back. A whole number has
  to be whole: a seed of 3.5 was truncated, and is now refused.

- **What learns refuses what is not a number.** A fit that meets a not-a-number or an infinity among the
  training values refuses it and names `fill.nan`, instead of learning a centre from it. `fill.nan` now
  catches infinities as well, and `Batch` refuses both. A cell that overflows, such as `1e999`, is refused
  where it is read.

- **`EncodeCategories()` is one step**, `encode.categories`, with one list of categories per column, rather
  than one `encode` step per column.

- **What a fill counts is counted on the training rows.** The number of gaps a fill records is taken from
  the rows it learns from, like everything else it learns: 133 in the Titanic ages, not the 177 in the file.

- **For somebody writing a step of their own.** `IAssignsParts` and `ILearnsFromData` are merged into
  `ISplitStep` and `IFittedStep`: saying a step splits or learns is now the same as doing it. A step
  implements exactly one of the capabilities the run acts on — opening rows, declaring columns, ordering,
  adding, dropping rows or columns, splitting, learning, producing evidence. `IPipelineStep<TSelf>` asks for
  a `Purpose` and its `Parameters`, and the step is written, checked and described from those, so a key is
  typed in one place. The `StepCatalog.Register` that took a name and a function is gone: a verb arrives with
  its description or not at all. `IOpensRows.Open` is handed the `SourceFolder` a relative path is read from.
  What a model is asked to predict is a step that implements `INamesTheAnswer`, and one that makes its answer
  from the rows implements `IMakesTheAnswer`. A step that drops rows is shown a served row without the answers
  it awaits: those are gaps in every served row, and no reason to drop one.

### Added

- **`DeepSharp.Verso.Notebooks` — a pipeline written as a notebook.** An extension for
  [Verso](https://www.versonotebooks.com/) in which every block is one step, written as the step's own
  JSON, and the blocks in the order they stand are the pipeline. A block is edited as text, with the verbs,
  keys and columns offered as you type, or field by field in Verso's properties panel; both write the same
  text. In the schema's form a column set "not taken" stays named, excluded with its kind. Each block shows
  what its step is and does, or every fault at its line. "Show the data here" runs the
  pipeline down to that block and shows the rows there: fifty at a time, each column coloured over the
  training rows, with every row knowing the part the split below will put it in. On the grid every column has
  a box for whether it is in and, when the schema takes it, one for whether it is a category: unticking and
  ticking again write the steps that do it and take them back, a column's kind kept. A column that is not in is
  black, its values left off the page, and a category is one colour, darker for a value the training rows never
  held. "Choose the columns", on the
  schema's block, lists every column of the source with its first values and a box that takes it in or leaves it
  out, marking new the columns the saved file never showed; each row's kind select commits the kind a keyboard walk
  ends on, as one pick from the state the list was drawn in, so a category walked away from and back to remembers
  the kind it was. Above the rows a select picks the kind of output, and each row's output box puts its column into
  that output or takes it out, with a box of its own that takes the output away; the output's own values — rows
  ahead, a return, how many ones, what the shares are shares of — are selects offering only the values the rules keep.
  The list ticks one column or a range: two ticks take in seventy columns, or make them the answer, in one change
  with one kind picked for the range. What the blocks decide about
  their columns is saved beside the notebook, as `<notebook>.columns.json`, after every change they accept and
  every run of the whole pipeline. An output block is a stage of
  its own, and its form swaps it for any other kind of output. A profile block names, for
  every problem it finds, the step that answers it, and a correlation block is drawn as a heatmap over the
  complete training rows. The toolbar runs the whole pipeline, fitting every step on the training rows, and
  exports it as the same pipeline file the chain writes. Its "Take over the saved columns" lists, at the schema's
  block, every column whose decision taking the saved ones over would change — whether the source may lack it too, and
  what becomes of the columns the schema does not name — with every saved drop the blocks cannot make and why, and
  changes nothing until the list's own box is ticked. Every change to a notebook takes its turn — a gesture on the
  grid or a list, a change in the form, the toolbar's run, export and take-over — so a host that hands them over side
  by side still changes the blocks one at a time, and a change still on its way to a block the change before it
  rewrote is not made. A block added, taken away or moved, a cell turned into another kind, or text typed into a
  block — none of which Verso's editors tell a part of — is caught up with at the next gesture: a grid the blocks no
  longer make is cleared — before it is forgotten, so one a stop leaves on the screen is cleared by the next catch-up —
  and the pipeline handed to C# cells is taken back unless they still make it, while a cell turned into another kind
  keeps what it shows. An application that changes cells itself tells the notebook at once,
  with `StepCellType.BlocksChangedAsync`, and tells it of a stop with `StepCellType.StoppedAsync`, which gives the
  notebook back at once and ends once every write let through before the stop has landed; from then on what the
  stopped run asks for writes nothing, and a change whose run was stopped before it began does nothing at all. What a
  block's run writes — its card, a grid and what it measured, the list of the columns, the columns saved beside the
  notebook, what is handed to C# cells — is written whole or not at all, so a stop, Verso's own editors' Stop among
  them, never splits one. C# cells in the same notebook are handed the pipeline as text, under `deepsharp.pipeline`,
  with the notebook's folder under `deepsharp.folder`. Saving the
  notebook keeps the steps and leaves out what the blocks show, the data included. It is saved as `.verso`, the one
  format that keeps a block a block: saving it as Jupyter or Markdown, which keep a cell's text and lose its kind, is
  refused, and so is opening a file of another format whose code cells are steps. It is
  installed from Verso's Extensions panel and runs in Verso's VS Code extension, in the browser editor
  `verso serve` opens, and inside an application that takes Verso's engine as a dependency, DeepSharp's own server
  among them.

- **`DeepSharp.Verso.Api` — the notebook in an application of your own.** It opens a notebook the way Verso's own
  editors open one — through the serializer for its format, past the guards that run after reading, with the cells
  that are only ever shown rendered drawn — and registers the notebook's parts itself, so a program published as a
  single file, with nothing beside it for Verso to find, still has them. One file is one notebook, however many views
  show it: the same path twice, or two spellings of one path, hand back the same host, and a notebook that cannot be
  opened leaves nothing open behind it. An extension a notebook asks for is refused rather than fetched. Nothing the
  engine falls back on — a kernel, a layout, a theme — is written into a notebook, as Verso's browser editor writes
  none: a file that names none is saved naming none, and a layout the engine lacks is shown in the notebook's own and
  kept by its name. What the layouts arranged, such as the dashboard's tiles, and what the parts keep as settings are
  handed back at open and taken back at every save. Its cells, and what they show, are handed over as plain values.
  Typing a cell's text, running a cell and a click on a control a block drew take their turn one at a time, in the
  order they came; typing or running a cell a change before it rewrote is refused, while a click from its card still
  reaches the part, which knows the block it became, and what a part answers a click with is what the cell shows next.
  A cell is added after another or at the end, of any kind the engine has — code in a language it runs, Markdown, a
  pipeline block and the rest, each saying whether a person writes its text and whether it is shown rendered once it
  has run — and starts empty; a kind named with no language takes the one Verso's editors give it. It is taken away,
  moved past the neighbour it passes, or turned into another kind in one step, keeping its text. Each goes through the
  port the notebook's layout guards, so a layout that does not allow it refuses it, typing included, and every version
  says which layout the notebook is shown in, what it allows and whether it has a properties panel: the dashboard and
  the presentation have none, and there a cell's panel and its fields are refused. As a cell's text is typed, its
  kernel offers what may come next and says what a word means, as Verso's editors ask it: a block's verbs, keys and
  columns, C#'s members. A new notebook is made as one block that reads a CSV file, naming C# as its kernel and when it
  was made, as a `.verso` file written whole before it appears, and never over a file that is there already. Typing
  into a block tells the notebook at once, so what was worked out from the block as it was is taken back. A run exists
  from the moment it is asked, numbered, and a stop names the run it means. A run that never ends is stopped by a
  fresh kernel — of what ran at the stop, found as the engine finds it: the kernel of the cell's type, else of its
  language, else the notebook's default, and none for a cell that only draws, which takes no C# turn either; for code a
  button runs in no cell, its language, else the default. A stop while nothing runs, between two cells, starts none. A
  stop is one step: unless the run already ended by itself, it takes the run's end, marks the run, tells the notebook —
  what the run left behind writes nothing more, no grid and no pipeline handed to C# cells, and the notebook takes its
  next change at once — and only then takes what runs as the kernel to start afresh, which happens once everything let
  through before the stop has landed; so whether a kernel starts afresh never depends on when a thread happens to run.
  C# runs take their turn across the whole process, so none prints
  into another; a C# run waiting for its turn is told on every version, and a stop ends the wait, so it never runs.
  Every version carries the toolbar: every button the engine has, each asked at that version whether it can be
  pressed — a button on a cell's toolbar for each cell, as Verso's editors ask it, so a page draws a cell's buttons
  where they can be pressed — and a button whose part cannot say is not pressable, and says why. A press is one run,
  and stopped, the cell under way is left behind and no cell the button would still run begins; a file a button hands
  over goes to whoever pressed it, unless the press was stopped, and nothing is written beside the notebook. A cell's
  properties panel is a section
  from every part that has one for it, and a changed field is made by that part. The panel, what a kernel offers and
  what a word means are read beside the notebook's turn, so they answer while a run is under way and through a stop's
  fresh kernel; one that a start afresh overlapped says nothing, even when the kernel failed as it was put away, since the
  kernel it asked is gone. A look — a button asked whether it can be pressed, a panel asked to draw its section — is refused every
  verb, so what is only looked at does nothing to the notebook. A change — a click on a control a cell drew, a changed
  field — runs DeepSharp's blocks as its own; anything else it asks to run is a run of its own, told and stopped as
  any run is, and once that run is stopped nothing else the change asks is done, and what it would answer or hand over
  is dropped. The layouts and the themes the engine
  has are listed, and each is switched by its id in the notebook's turn and saved as the notebook's choice
  (`SwitchLayoutAsync`, `SwitchThemeAsync`). What a person does to what a layout drew — a tile moved, resized or run —
  goes to the layout's own part as a change (`InteractAsync`): a move runs nothing and waits for no C# run, a tile's
  run is a run told and stopped as any, and a file the part hands over goes to whoever acted. The title is changed as
  Verso's editors change it (`RetitleAsync`): a change every view is told, unsaved until saved, and the name of what
  the notebook is exported as. A notebook is saved the way Verso's editors save it — what a block shows left out, when
  it was last saved stamped in, written whole before it takes the file's place — and saved under another name it is
  that file from then on, what DeepSharp names after it following; a name another open notebook holds is refused.
  Every view of a notebook is told what changed: the notebook as it stands when the view begins, then each change after
  it, numbered — the cells that came or changed as they now stand, and every id in order when cells came, went or
  moved, whatever made the change, a clear and a form included, of which the engine says nothing. A turn tells every
  view what it does while it does it, and one version is made at a time, so no view loses a change. A cell carries
  what Verso's editors draw it with: how it is shown, how many times it ran, how its last run ended and how long it
  took; what it shows carries a failure's name and where it happened, and whether a text came on standard output or
  standard error. What a C# cell displays while it runs reaches a view before the run ends, and every version says
  which run is under way, from its start — the cell that runs or waits, none between a button's cells, since when, and
  the number a stop names. Every version says, too, what the engine runs that no run owns — a block a change runs, and
  what a stop left behind — each until the engine says it ended; whether the notebook differs from its file, worked
  out at open too, so a save is told as a version; what became of its kernels — how many times one was started afresh,
  by a stop or by Verso's Restart Kernel, whether one is being started now, and why the last start failed; the theme
  the notebook chose; what the layout draws of its own — the dashboard's tiles, the presentation's column — as HTML
  with a slot for each cell it shows, or why it could not; and what the notebook says of itself: its title, its
  default kernel, when it was made and last saved, and the version of its format. A view that reads slowly holds one
  change, the latest look at each cell, and never holds the notebook up; it takes the change waiting, or waits for the
  next, whenever it is ready for one. A request about a cell that is gone says from which version on. A file that
  repeats a cell's id gives each repeat an id of its own, as Jupyter's own reader does. Given a grace, a notebook
  closes by itself once no view has shown it for that long, nothing runs or waits in it — nothing a stop left behind
  either — and nothing in it differs from the file it was last saved to — what a block shows never counts, as it is
  never saved; one with changes not yet saved stays open until it is saved. An application can close one notebook at
  once: its run under way is stopped, never waited for, a change under way finishes, and whatever still waits its turn
  is refused; a closed notebook tells its views nothing more, and closing them all stops every notebook's run before
  any of them closes.

- **`DeepSharp.Verso.Serve` — DeepSharp's own server.** The tool `deepsharp-serve`, installed with
  `dotnet tool install --global DeepSharp.Verso.Serve` and run beside a notebook or a folder of them, built on
  `DeepSharp.Verso.Api` and needing nothing else installed. The notebook it serves runs code, so it listens on this
  computer alone, answers only a request carrying the token it said when it started — in the address, or in the cookie
  its first page sets — opens a notebook's connection and makes a change only for its own page, since a browser carries
  that cookie for a page from any port of this computer, answers only under a name of this computer, and serves its own
  page and nothing from the folder it runs in. It says where it is once, then nothing; `--port` names the port,
  `--no-browser` opens none, a port already taken stops it before it says anything, and Ctrl+C ends it within moments
  whatever a notebook runs: every run is stopped as a close stops it, and a thread a cell left going does not keep the
  tool alive. It carries a build for .NET 8 and one for .NET 10, and keeps starting on the newer runtime once .NET 8
  is gone.

  A page holds one connection to a notebook, a WebSocket, as Verso's editor holds one for each tab: the notebook as it
  stands first, then each change, numbered. On it the page asks for what a person does — typing, sent as it is typed;
  a run, and a stop naming the run it means, answered at once, past everything asked before it; a click on a block's
  controls; a cell added, taken away, moved or turned into another kind; what a cell's kernel offers and what a word
  means; a toolbar button; a cell's properties, and a field changed, its value handed on in the form Verso's browser
  editor hands it; the layout, the theme and the title; an act on what a layout drew; a save and a close — and each is
  answered to that page alone, never before the change it made. A dropped connection opens again by itself, and the
  notebook is drawn onto what the page shows, so the cell being written keeps its text and its cursor; text typed while
  it is down is kept, marked as not sent yet, and sent once it is back. A notebook the server does not serve is refused
  in words, and a cell another change took away is said to be gone in plain words. A file a button hands over arrives
  as a download in the page that pressed it, under its own name, and nothing is written beside the notebook; in a
  folder, the page makes a new notebook under the bare name of a `.verso` file, never over a file that is there.

  The page draws the notebook as Verso's editor draws it, and carries everything it draws with, so it fetches nothing
  from anywhere: a block's output; a failure with its name and where it happened, and standard error labelled; JSON as
  a tree, CSV as a table, progress as a bar; Mermaid diagrams, and formulas in Markdown, from Mermaid 11.17.2 and KaTeX
  0.18.9 carried inside it, their notices in the package; a widget in a sandboxed frame of its own, shown as the state
  it saved. A browser that has the page is told it is unchanged rather than sent it again. The dashboard and the
  presentation are drawn as the engine arranges them, the dashboard's tiles moved, resized and run where they stand.
  The panels are Verso's: Metadata, where the title is changed; the chosen cell's Properties, where the layout has
  them, each field described under its label; and View, which switches the layout and the theme, the page drawn in the
  notebook's theme once it chose one. A cell is chosen as in Verso's editor, and a cell shown rendered shows its text
  while it is chosen; cells are added, taken away once you say yes, moved and turned into another kind, each only where
  the notebook's layout allows it, and a cell's bar and the export menu hold only the engine's buttons that can be
  pressed there. A cell's text takes Verso's keys — Shift+Enter, Ctrl+Enter, Alt+Enter, Ctrl+Alt+Enter, Tab and Escape
  — lists what its kernel offers as it is typed, on Ctrl+Space and after a dot or a quote, says what the word at the
  cursor means, and, in a code cell, folds to its first lines. Outputs set hidden say so, and outputs cut short keep to
  the cell's lines. The parameters form draws itself, and its controls reach Verso's parameters part as Verso's own
  script sends them. Beside the notebook's name stand its kernel and how many cells it has, a status of what its
  kernels do, and a dot on Save while anything is unsaved. A run is offered only while none is under way, and its Stop
  stands where Run All stood; a run that waits for another notebook's C# run says so, and a cell a change runs, or a run
  a stop left behind, shows running with nothing to stop. The page says things as Verso's editor does: a notice that
  goes after three seconds — "Saved to titanic.verso", "Kernel restarted" — a sentence that stands while what it says
  holds, and an error in a banner with Dismiss; when the connection goes while something is unsaved, it says that is
  lost if the server has stopped. Close goes at once, even while a run is under way, and asks first only when something
  would be lost; a folder's list, shown even when it holds one notebook, makes a new one.

- **What a model is asked to predict comes in kinds.** `Target(column)` names one column, as before.
  `Distribution(columns, scaleBy)`, `target.distribution`, names the columns a whole is divided among — a flock
  weighed in seventy bands of fifty grams — whose shares are at least nought and sum to one on every row; named
  with the column saying how many there were, which is none of the shares, the shares come back as how many fell in
  each band. `Labels(columns, ones)`, `target.labels`, names columns that are each nought or one, with how many ones
  a row holds when that is said, never more than there are labels. `Ahead(column, ahead, as)`, `target.ahead`,
  makes its answer from a column rows later in the declared order: the price five days on, or the return on today's
  price by then. Reading ahead is held to rules of its own: only an output may, below a split in time whose gap is
  at least as wide, the rows ordered by that split's column alone; and a return stands above every step that
  changes the column it is made from.

- **Every answer is handed over.** `Batch.AnswerNames` and `Batch.Answers` hold as many numbers a row as the
  output names, in its order; `Labels` stays the one number a row for an output of one answer. Each answer is
  refused for a gap or a value that is not finite, as a feature is, and each kind of output refuses a row its
  answers could not be: shares that do not sum to one, a label that is neither nought nor one.

- **A split in time can keep a gap.** `SplitByTime(column, train, validation, gap)` and the `gap` of
  `split.byTime` set apart the last moments of every part, before each line and at the end, fitted on by nothing
  and handed to nothing: `Part.Gap`. Without it, the last training rows of an answer read five days ahead learn
  their answers from the rows a model is measured on. The fit writes down how many rows the gap held, and a file
  without a gap is written exactly as before.

- **The way back in your own units, for a part and for served rows.** `BackToOriginal(predictions, part)` puts
  the predictions for a part back, and `BackToOriginal(predictions, served, rows)` the predictions for served
  rows, each row found again by where it was handed in and checked by its key, `ServedBatch.Keys`, so rows
  handed in again in another order are refused rather than answered with another row's numbers. A way back
  that needs the row a number belongs to reads it as it was read: a share of a flock comes back as birds by the
  flock's own size, a return as a price by the day's own price. For somebody writing a step of their own,
  `IUndoesItself` can say which columns it undoes, what a column was made from, and read that row.

- **A column can be left out and brought back as it was.** A declared column can say it is `excluded`: the schema
  still names it, with its kind, but nothing reads it and the source is not asked for it, and a step that reads it
  is refused at that step, in the words "which the schema excludes". Taking it in again is clearing the word, and
  the column comes back with the kind it had. A category can say which kind it `was` before it became one, so it
  can go back to it. Both are written into the file only where they say something, so a schema that uses neither
  is written exactly as before and keeps its key. A schema that excludes every column it names and keeps none of
  the rest is refused, since no column would take part.

- **What can be done to a column is said once.** `Including`, `Excluding` and `WithKind` on a declaration hand back
  the steps a change to one column makes — `Including` takes several in at once too, with one kind: a column taken
  back in as it was, or out of the drop that left it out; a column no step reads excluded in the schema with its
  kind, and any other dropped below the last step that reads it and the step that makes it; a category that
  remembers the kind it came from. Asked for what already is, each hands back the steps it was given.
  `ChoicesFor(columns)` says how each column stands — taking part, excluded, dropped, made by a step and which one,
  kept with the rest, or not declared, and whether the source may lack it — and what can be done to it without
  breaking a rule, and `KindsFor(column, header)` the kinds it can be given, so the answer is never offered to be
  left out and a column a later step scales as a number is never offered to become a category. The schema's own
  `WithColumn`, `WithColumnExcluded` and `WithColumnKind` change one block alone. `WithOutput` places an output, in
  the place of the one standing or at the end, and a return directly after the split; `WithoutOutput` takes it
  away; each row says what its column is to the output — an answer comes back to it, or the way back reads it — and
  `ChoicesFor` names the output it asked about.

- **An output is made under its verb in one place.** `StepCatalog.Make(verb, stated, carrying)` makes a step from
  the verb's template, the values the step it replaces holds under the verb's keys, and the values said, which win;
  it is read as a file's step is, so the verb's own rules hold. The notebook's form swaps one kind of output for
  another through it.

- **What a pipeline decided about its columns can be saved on its own.** `PipelinePreset` holds the schema, the
  columns dropped after the steps that read them, the output, and the source's columns as they were last shown
  — nothing fitted and no rows, so a pipeline written again next month over new rows can take it over.
  `PipelinePreset.Of(declaration, header)` takes it from a pipeline, `ToJson()` writes it, and
  `PipelinePreset.FromJson(text, catalog)` reads it back through the same door as a pipeline file: every fault at
  once at its line and column, and a file from a newer version refused whole. A part it does not hold is not
  written. `preset.TakeOver(pipeline, header)` makes the steps the preset's decisions make of a pipeline and lists,
  before anything is applied, every column whose decision changes — its standing, its kind, the kind a category was,
  whether the source may lack it — the output before and after, the schema's order and what it does with the columns
  it does not name when those change, the source's columns the preset never showed, and every saved drop it cannot
  make because its column no longer reaches the end, with how that column stands; steps that would break a rule are
  refused with every fault. `preset.NewColumns(header)` names the source's columns the decisions never showed.
  `CsvRowSource.HeaderOf(path)` reads a file's header alone. In a chain,
  `.Declare(preset, out declared)` takes the saved schema at the source and `.Output(preset, out taken)` the drops and
  the output where the chain names its answer, each saying what it decides before anything runs.

- **Every package runs on .NET 8 as well as .NET 10.** Verso's browser editor runs on .NET 8 for as long as
  .NET 8 is installed, and a package built for .NET 10 alone does not load there. Each package now carries a
  build for both, a host takes the one for the runtime it is on, and every test runs on both.

- **`OrderBy`, `order.by`** — the rows in the order of one or more columns, smallest first, so a time column
  puts the oldest row first. It refuses a gap in a key, and two rows whose keys are equal: nothing says which
  of them came first.

- **`Drop`, `drop.columns`** — a column taken away, above the split or below it.

- **`DropGaps`, `drop.gaps`** — the rows with a gap in the named columns, dropped before the split. It
  replaces the `With.DropRow` that was once planned as a fill strategy: dropping rows after the split would
  quietly change the shares the split promised.

- **`FillMissing(column, strategy, refuseAbove: 0.5)`** — a point beyond which filling is invention. Above
  that share of gaps in the training rows the column is not filled, and the column that marks where the gaps
  were speaks for it.

- **`Profile` and `Correlation`, `evidence.profile` and `evidence.correlation`** — proof declared with the
  pipeline and produced by every run, measured on the rows the split trains on. A profile gives, per column,
  the rows, gaps and values that are not numbers, the distinct values and, for numbers, the smallest, largest,
  mean and median, and names the step that answers each thing it finds. A correlation says which training
  rows it is drawn from and how many were left out. The results are in `PreparedData.Evidence`, and never in
  the pipeline file: evidence is output, not the pipeline.

- **`Pipeline.ViewAt(steps)`** — the data after any number of steps, with where every row stands: the part
  the split puts it in, dropped before the split reaches it, or undivided when nothing divides it. A range or
  a profile drawn above the split is drawn over the rows the split below will train on, not over all of them.
  `MeasuredCategories(column)` names the categories those rows hold, by the rule an encoder learns them by.

- **Faults at their line and column.** A file that cannot be read throws `PipelineFileException`, whose
  `Faults` hold every problem at once, each with its line and column. A verb nobody has heard of is told the
  nearest one there is; a verb another DeepSharp package brings is told which package to reference. A value
  a step refuses is said in the file's words, without the name of a C# parameter the file never had.

- **A description every door is derived from.** The JSON Schema of the pipeline file
  ([`pipeline.schema.json`](https://github.com/xkqg/DeepSharp/blob/main/pipeline.schema.json)), the
  reference of every verb ([`VERBS.md`](https://github.com/xkqg/DeepSharp/blob/main/VERBS.md)), the
  template a new step starts from and the notebook's form are all generated from the steps' own parameters,
  and tests fail the moment one of them falls behind.

- **`PreparedData.Served(rows)`** — rows that arrived after training, replayed and handed over without an
  answer, each saying which of the handed-in rows it is, since a replay can drop rows and put them in order.

- **`SourceFolder`** — one rule for where a relative path is read from: the folder of the file or notebook
  the pipeline came from, or the working directory for one written in code.

- **`Table.Duplicates(parts)`** — the rows that are there more than once, and how many of them landed in
  different parts.

### Fixed

- **A run and a replay walk the same steps in the same order.** The run lifted every feature above every
  dropped row and the replay dropped nothing, so the same sixty rows came out as fifty-six from one and sixty
  from the other. There is one walk now, in the order the steps were written, and a replay drops and orders
  rows exactly as the run did.

- **The way back is checked on the right rows.** With `DropWarmUp` in the pipeline, the check that a
  prediction leads back to the value that was read compared each row with the one four places further on,
  and refused a pipeline that was fine: 127.83 came back as 133.

- **A row can be served without the answer.** Serving refused a row that lacked the column being predicted,
  so a host had to invent an answer to ask the question.

- **An answer made from another column comes back in the units that column was read in.** A logarithm taken
  into a new column from a scaled fare came back in the scaled units — 0.014 where the fare was 7.25 — and the
  run's check could not tell, because it compared with the answer as read and an answer a step made was never
  read. The way back now goes on through whatever was done to the column the answer was made from, and the
  check compares with that column as it was read.

- **An answer that is a moment in time no longer stops the run.** The check of the way back read it as numbers
  and refused the whole pipeline.

- **Two things 0.2.0 said now hold.** A file naming a verb that is not registered is told whether the verb is
  unknown or belongs to a package that is not installed; 0.2.0 gave one message for both. And a declaration
  holds one split: the builder refused a second one, but the extension point and a file could still carry
  it.

- **`DropWarmUp` refuses a warm-up that covers every row**, instead of leaving none.

## [0.2.1]

### Changed

- **The reader reaches a data frame through MatPlotLibNet.** `DeepSharp.Pipelines.DataFrame` no longer
  asks for `Microsoft.Data.Analysis` itself. It depends on `MatPlotLibNet.DataFrame`, which is built on
  that same frame and carries it along, and which is where the charts and the indicators over a frame
  already live — the door `DeepSharp.Pipelines.Indicators` was already using. Nothing you write changes:
  the frame is the same type it always was, and a package that wants it directly may still say so.

  One thing stays deliberately apart. That package's column reader turns an absent value into a
  not-a-number, which is right for drawing, where a not-a-number means "do not draw this point". In a
  pipeline it would mean "the arithmetic went wrong", and a gap would disappear into a number nobody
  measured. So the reader here keeps its own conversion, with the test that says why.

## [0.2.0]

The data half of the library: everything a set of rows goes through before a model ever sees it, declared
once as a file you can save and replay. The tensors of the first release are untouched.

### Added

- **`DeepSharp.Pipelines` — a pipeline you can write down.** A second package, for the path your data takes
  before a model ever sees it. `Pdd.Create()` starts a pipeline and every verb after it *records* what is to
  be done rather than doing it, so what you wrote can be saved as a file, handed to somebody, and replayed
  later. `ToJson` writes the declaration out and `FromJson` reads it back as the same declaration — a
  property with a test on it, because a promise that both ways reach equally far decays silently otherwise.

- **The split is a line you cannot step over.** `SplitByTime` hands back a different kind of builder, and the
  steps that learn from the data — filling a gap, and everything that follows it — exist only on that one.
  The rule holds wherever a step arrives from: through the chain, through the extension point another
  package uses, or out of a file somebody edited by hand, because it is checked on the declaration itself.
  A step that learns says so in its type, and one that divides the rows says so too. A file naming a step
  nothing has registered is refused rather than read with the step left out, and a message says which verb
  and whether it is unknown or merely not installed.

- **A pipeline you split is finished.** The builder you started with cannot be written to afterwards, so a
  feature cannot arrive on the far side of the line, and two arrangements of the same data are two
  pipelines rather than one declaration containing both.

- **A gap is filled by a name you can check.** `With.Mean`, `With.Median`, `With.Zero`, `With.Previous` and
  `With.Constant(0)` — a word a file did not define is refused rather than carried to whatever a default
  branch would have done with it, and a strategy that takes a number is written with one.

- **It reads real files.** `Declare` names the columns and their kinds and says what becomes of the rest —
  dropped by default, because a column nobody declared is a column nobody checked. An empty cell is a gap
  and stays one; a cell that cannot be read as what it was declared to be is refused with its row, its
  column and its value. True and false are accepted in the spellings files actually use, and numbers and
  dates are read the same way on every machine.

- **Three ways to divide the rows, and none of them a default.** By time, which refuses a row that has no
  time rather than guessing where it belongs; at random with a seed written into the declaration; and
  stratified, which deals each group out separately so a rare answer survives into validation.

- **A row belongs to a `Part`, not to a "split".** You *split* the rows; what each row lands in is a part
  of the data — `Part.Train`, `Part.Validation`, `Part.Test`, `Part.Predict` — which is what `Batch`,
  `CountIn` and `PreparedData.Parts` speak in. The verbs keep the word for the act: `SplitByTime`,
  `SplitAtRandom`, `SplitStratified`.

- **The share you are measured on is never written down.** You say what training takes and what validation
  takes; test is whatever is left. Three numbers that must add to one is a rule that breaks quietly — 0.70,
  0.15 and 0.10 leaves a twentieth of the rows in no split at all and every number afterwards is computed
  over less data than you think — so the third number is not a parameter at all. `80, 10` and `0.80, 0.10`
  say the same thing, and mixing percentages and fractions in one call is refused rather than read.
  `SplitAtRandom(0.80)` is the two-way division, with nothing held for validation.

- **`Predict(10)` holds a part back that takes no part in anything.** Nothing is fitted on it and nothing
  is measured on it, so running a trained network over those rows is the closest thing to running it
  tomorrow; with a split in time they are the newest rows in the file. Training, validation and test are
  then the ninety that remain, and `Batch(Part.Predict)` hands them over like any other part. A pipeline
  that holds rows back and then never splits is refused where it is built.

- **Features, before the split, because they learn nothing.** A column worked out from two others, and a
  moment in time written as a place on a circle so that eleven at night and midnight are neighbours — in
  whichever of three forms you ask for: the plain value, the same value between nothing and one, or two
  columns saying how far up and how far down.

- **Everything that learns, after it.** Filling a gap, encoding a category, and six ways of bringing a
  column onto a comparable scale. Each is fitted on the training rows alone and then replayed unchanged
  over validation, test and anything that arrives later; what each one learned is written into the file
  beside the declaration. What happens to a value outside the learned range is your choice, said out loud —
  a price meets a new high the first week it is in production.

- **A handover, and a way back in.** `Target` names the column being predicted and it is handed over apart
  from the numbers, never among them. `Batch(part)` gives rows of numbers with their names in a fixed
  order, and refuses a column that still holds words, a gap nobody filled, or a target that no longer
  exists. `Replay` runs the same declaration over rows nobody had seen, with the numbers the training rows
  produced and nothing fitted again — which is what serving is — and a saved pipeline can be loaded back
  from its own file to do exactly that.

- **A value that is not a number gets its own verb.** `FillNaN` stops the run by default, because a
  not-a-number is somebody's broken division and carrying it into a model as if it were a measurement is
  the one thing a pipeline should not do quietly. Two more scales complete the set: by rank, which keeps
  the whole shape of the training distribution, and a reshaping towards a bell curve for a column that
  leans heavily one way.

- **`DeepSharp.Pipelines.DataFrame` — one reader for the long tail.** A third package, reading a pipeline's
  rows out of a `Microsoft.Data.Analysis` data frame, and so out of anything that can fill one: a file, a
  database query, rows you already had. `ReadDataFrame`, `ReadCsvFrame` and `ReadDbAsync` all arrive through
  the same door the pipeline already had for rows handed in, which is why the pipeline itself still needs no
  reader beyond its own. An absent value stays absent rather than becoming a not-a-number.

- **`DeepSharp.Pipelines.Indicators` — a fourth package, and not a line of indicator arithmetic.** Moving
  averages, RSI, ATR, ADX, MACD, Bollinger bands, the stochastic and VWAP, borrowed from MatPlotLibNet's
  published package. They stand above the split because they learn nothing, and two things about them are
  measured rather than promised: every one is held to an impulse test — change one row and no earlier row
  may move — and the warm-up arrives as an absence rather than as a number nobody took.

- **With indicators on the data, the row count is the rows minus the longest warm-up.** `DropWarmUp()` cuts
  the rows at the start that no column can speak for yet, before the split, because a row nobody can use
  should never land in one. An indicator of period N does not say "nothing happened" about the first N
  rows, it says "not enough history yet" — and filling that with a number learned from training would
  invent a measurement nobody took. 506 rows with a twenty-period average on them are 487 rows of data.

- **A prediction comes back in the units it was read in.** Scale what a model is asked to predict and its
  predictions come back scaled, so `BackToOriginal` walks the steps that touched the target backwards and
  undoes each — every scaling, and a logarithm, a root or a reciprocal. The run checks it before handing
  anything over: transform, undo, compare against what was read, and stop if it does not lead back. A step
  that threw information away says so rather than returning a number in units nobody can name, and undoing
  a logarithm gives the middle value rather than the average one, which is said where it matters.

- **The variance-stabilising shapes, and the tail.** `Reshape(column, Maths.Log)` — and Log1P, Reciprocal,
  Sqrt, Square, ArcSin, Abs, Sign — above the split, because the logarithm of a number does not depend on
  any other number. `ClipOutliers` holds the extremes to bounds learned from the training rows, by
  quantile, by spread, or by the middle half, and what happens outside them is your choice: held at the
  edge, made a gap, or refused.

- **A moment in time comes apart into the pieces people reason with.** `TimeParts("Date", TimePart.Season,
  TimePart.Quarter)` — and the minute, the hour, the day of the week, the day of the month, the month and
  the year. They arrive as **categories**, because a month is not a quantity: March is not three of
  anything and December is not twelve times January. `TimePartsAsNumbers` is there for the piece where the
  order really is the point, and where time wraps round a circle says it better than either.

- **Which columns are categories is said where the data is declared.** `Category("sex", "embarked")` in the
  schema, and `EncodeCategories()` takes them by name afterwards, so adding one to the schema does not mean
  remembering a second line further down. A category that never became numbers is refused at the handover
  rather than dropped in silence.

- **It fits an application that has a host.** `services.AddDeepSharpPipelines()` registers the pipeline
  factory and the catalog of verbs, so a pipeline is resolved the way everything else in a .NET application
  is. A package that brings verbs of its own registers them as a contribution, and every contribution is
  applied whichever order the registrations happen to be written in. None of it is required: a console
  program that writes `Pdd.Create()` with no container anywhere works exactly the same, and a test holds
  that door open. `Samples/DeepSharp.Sample.Pipelines` shows both.

## [0.1.0]

The first release. It is the foundation the rest of the library is built on: the numbers, their size, and
where the arithmetic happens.

### Added

- **`Shape` — how big a tensor is.** `new Shape(2, 3)` is two rows of three, and it prints as `2x3`. Two
  shapes with the same sizes count as the same shape, so you can compare them and use them as keys. A size
  that cannot exist is refused the moment you write it: a negative length, or sizes so large that the total
  could not be counted. A shape with no sizes at all is a single number — which is what a loss is.

- **`Tensor` — the numbers themselves.** A shape, and the values filling it. A tensor never changes once it
  exists, so handing the same one to two parts of your network is safe. `Tensor.From` takes a copy of what
  you give it, so reusing your own array afterwards cannot alter a tensor you have already passed on.

- **`CpuBackend` — the arithmetic.** Adds and multiplies tensors, using your processor's vector
  instructions through .NET's own maths library. There is nothing native behind it and nothing to install.
  Adding two tensors of different sizes is refused, with a message naming both.

- **`ITensorBackend` — the plug it all goes through.** Every calculation a network does goes through this,
  which is why a model written today can run its heavy work on something else later without being rewritten.
  You create a backend and hand it to what needs it; nothing goes looking for a shared one of its own accord.
