// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Learners.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// A study told to train several deals at once trains the deals of a trial side by side, and, where nothing reads the trials
/// before, its trials too; either way it is the study that trains one deal at a time, to the last bit: the same trials, the same
/// scores, the same trials stopped, the same trial refused, whatever order the deals end in. The order is forced here, the last
/// deal of every wave ending first, so nothing is left to a race.
/// </summary>
public sealed class StudyInParallelTests
{
    private const int Trials = 5;

    private static readonly SearchSpace Space = new([new LogRange("rate", 1e-3, 1e-1), new WholeRange("units", 2, 8)]);

    // Which trial a candidate is: the sampler gives each trial its own rate.
    private static readonly Dictionary<double, int> TrialOfRate =
        Enumerable.Range(0, Trials + 3).ToDictionary(trial => new RandomSampler(11).Suggest(Space, trial, []).Number("rate"));

    private static readonly IReadOnlyList<DealKind> TwoKinds = [new DealKind("random", 2, 0.5), new DealKind("time", 1, 0.5)];

    [Theory]
    [InlineData("none", false)]
    [InlineData("none", true)]
    [InlineData("median pruner", false)]
    [InlineData("median pruner", true)]
    [InlineData("deal stopper", false)]
    [InlineData("deal stopper", true)]
    [InlineData("two kinds", false)]
    [InlineData("two kinds", true)]
    [InlineData("every trial's pipelines", false)]
    [InlineData("every trial's pipelines", true)]
    [InlineData("a trainer refusing trials 1 and 3", false)]
    [InlineData("a trainer refusing trials 1 and 3", true)]
    [InlineData("a pipeline moving trial 0's rows", false)]
    [InlineData("a pipeline moving trial 0's rows", true)]
    public void AStudyInParallel_IsTheStudyOneAtATime_ToTheBit(string scenario, bool byTheCaller)
    {
        var studied = new Scenario(scenario, byTheCaller);
        var oneAtATime = studied.Run(1, gate: null);

        foreach (var parallelism in (int[])[1, 2, 4, 8])
        {
            using var gate = new ReversedArrival(studied.Deals, parallelism, studied.TrialsOverlap);

            Assert.Equal([$"parallelism {parallelism}", .. oneAtATime], [$"parallelism {parallelism}", .. studied.Run(parallelism, gate)]);
        }

        // One at a time, a refusal names the first trial refused, and only the trials before it were heard.
        if (scenario.StartsWith('a'))
        {
            Assert.Equal(["heard trial 0"], oneAtATime.SkipLast(1));
            Assert.Contains("trial 1", oneAtATime[^1], StringComparison.Ordinal);
        }
    }

    [Fact]
    public void ASettingOfAStudy_IsOfferedByBothFacesAlike_WithItsOneGuard()
    {
        string[] settings = [.. typeof(StudySettings).GetProperties().Select(Described)];

        Assert.Subset(typeof(Study).GetProperties().Select(Described).ToHashSet(), settings.ToHashSet());
        Assert.Subset(typeof(Study<double>).GetProperties().Select(Described).ToHashSet(), settings.ToHashSet());
        Assert.Equal(1, new Study(Space, (candidate, network) => network).Parallelism);
        Assert.Equal(4, new Study<double>(Space, deal => new Trained<double>(0, 0)) { Parallelism = 4 }.Parallelism);
        Assert.Throws<ArgumentOutOfRangeException>(() => new Study(Space, (candidate, network) => network) { Parallelism = 0 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new Study<double>(Space, deal => new Trained<double>(0, 0)) { Parallelism = 0 });

        static string Described(System.Reflection.PropertyInfo property) => $"{property.Name}: {property.PropertyType}";
    }

    [Fact]
    public void RandomSearch_ReadsNoTrialBeforeIt_WhileASamplerOfYourOwnIsTakenToReadThem()
    {
        Assert.False(((ISampler)new RandomSampler(11)).ReadsFinishedTrials);
        Assert.True(((ISampler)new EveryTrialAlike()).ReadsFinishedTrials);
    }

    // Which deal rows are: the split at random deals deal d by the seed 100 + d, and the one split in time is the last deal.
    private static int DealOf(PreparedData rows) =>
        rows.Declaration.Steps.OfType<SplitAtRandomStep>().SingleOrDefault() is { } split ? split.Seed - 100 : TwoKinds.Sum(kind => kind.Deals) - 1;

    private static string Text(double value) => value.ToString("R", CultureInfo.InvariantCulture);

    private static string Text(IEnumerable<double> values) => string.Join(" ", values.Select(Text));

    // A study of one scenario, by either face, run at a parallelism and written out as lines: every trial heard, every deal
    // stopper's question, every trial with every number it holds, the best and what it trained; or the refusal.
    private sealed record Scenario(string Name, bool ByTheCaller)
    {
        public int Deals => Name switch
        {
            "deal stopper" or "two kinds" => 3,
            "a trainer refusing trials 1 and 3" or "a pipeline moving trial 0's rows" => 1,
            _ => 2,
        };

        public bool TrialsOverlap => Name is not ("median pruner" or "deal stopper");

        private bool EveryTrial => Name is "every trial's pipelines" or "a pipeline moving trial 0's rows";

        public IReadOnlyList<string> Run(int parallelism, ReversedArrival? gate)
        {
            var lines = new List<string>();

            try
            {
                lines.AddRange(ByTheCaller ? Models(parallelism, gate, lines) : Networks(parallelism, gate, lines));
            }
            catch (Exception refused) when (refused is InvalidOperationException)
            {
                lines.Add($"refused: {refused.Message}");
            }

            return lines;
        }

        private Pipeline PipelineFor(Candidate candidate, int deal) =>
            Name == "two kinds" ? StudyTests.Bikes(TwoKinds, deal)
            : StudyTests.Passengers(deal, validation: Name == "a pipeline moving trial 0's rows" && TrialOfRate[candidate.Number("rate")] == 0 ? 0.25 : 0.15);

        private Func<DealsJudged, bool>? DealStopper(List<string> lines) => Name == "deal stopper"
            ? judged =>
            {
                lines.Add($"stopper {judged.Earlier.Count}: {Text(judged.Scores)}");

                return judged.Earlier.Any(trial => trial.Finished) && judged.Score > judged.Earlier.Where(trial => trial.Finished).Min(trial => trial.Score);
            }
            : null;

        private IEnumerable<string> Networks(int parallelism, ReversedArrival? gate, List<string> lines)
        {
            var median = new MedianPruner(startup: 1, warmUp: 0);

            // The median pruner is refused beside a score of the caller's, so it hears where its deal ends; every other study
            // hears it in its score.
            bool GatedMedian(Progress progress)
            {
                var prunes = median.Prunes(progress);

                if (prunes || progress.SoFar.Count == 3)
                {
                    gate?.Ended(new Place(progress.Earlier.Count, progress.Deal));
                }

                return prunes;
            }

            double GatedScore(TrainedNetwork trained)
            {
                var place = new Place((int)trained.TrainedOn.Seed - 1000, DealOf(trained.Prepared));

                gate?.Ended(place);

                return Refused(place) ?? trained.ValidationLoss();
            }

            var study = Name == "median pruner"
                ? new Study(Space, Network) { Sampler = new RandomSampler(11), Trials = Trials, Deals = Deals, Parallelism = parallelism, OnTrial = Heard(lines), Pruner = GatedMedian }
                : new Study(Space, Network) { Sampler = new RandomSampler(11), Trials = Trials, Kinds = Kinds, Parallelism = parallelism, OnTrial = Heard(lines), DealStopper = DealStopper(lines), Score = GatedScore };
            var result = EveryTrial
                ? study.Run(PipelineFor, TestContext.Current.CancellationToken)
                : study.Run(deal => PipelineFor(null!, deal), TestContext.Current.CancellationToken);

            return Written(result.Trials, result.Best, result.Winner.Select(network => Text(network.History!.Epochs.Select(epoch => epoch.ValidationLoss!.Value))));
        }

        // The network a candidate declares, seeded by its trial, so the network it trained says which trial it is.
        private NetworkDeclaration Network(Candidate candidate, NetworkDeclaration network)
        {
            var drawn = network.Dense(candidate.Whole("units")).Relu().Dense(1).Adam(candidate.Number("rate"));

            return (Name == "two kinds" ? drawn.MeanSquaredError() : drawn.BinaryCrossEntropy()).Run(seed: 1000 + TrialOfRate[candidate.Number("rate")], epochs: 3);
        }

        private IReadOnlyList<DealKind> Kinds => Name == "two kinds" ? TwoKinds : [new DealKind("deals", Deals, 1)];

        private static Action<Trial> Heard(List<string> lines) => trial => lines.Add($"heard trial {trial.Number}");

        // A trainer refusing trials 1 and 3 refuses them by name; nothing, for every other deal.
        private double? Refused(Place place) =>
            Name == "a trainer refusing trials 1 and 3" && place.Trial % 2 == 1 ? throw new InvalidOperationException($"trial {place.Trial} refused") : null;

        private IEnumerable<string> Models(int parallelism, ReversedArrival? gate, List<string> lines)
        {
            var study = new Study<double>(Space, deal =>
            {
                var place = new Place(TrialOfRate[deal.Candidate.Number("rate")], DealOf(deal.Rows));

                try
                {
                    var answer = deal.Rows.Batch(Part.Validation).Labels!.Average() * deal.Candidate.Number("rate");

                    for (var step = 1; step <= 3; step++)
                    {
                        deal.Heard?.Invoke(answer * (1 + (1.0 / step)) * (1 + place.Deal));
                        deal.Cancellation.ThrowIfCancellationRequested();
                    }

                    return new Trained<double>(Refused(place) ?? answer, answer * 2);
                }
                finally
                {
                    gate?.Ended(place);
                }
            })
            {
                Sampler = new RandomSampler(11),
                Trials = Trials,
                Kinds = Kinds,
                Parallelism = parallelism,
                OnTrial = Heard(lines),
                DealStopper = DealStopper(lines),
                Pruner = Name == "median pruner" ? new MedianPruner(startup: 1, warmUp: 0).Prunes : null,
            };

            var result = EveryTrial
                ? study.Run(PipelineFor, TestContext.Current.CancellationToken)
                : study.Run(deal => PipelineFor(null!, deal), TestContext.Current.CancellationToken);

            return Written(result.Trials, result.Best, result.Winner.Select(Text));
        }

        private static IEnumerable<string> Written(IReadOnlyList<Trial> trials, Trial best, IEnumerable<string> winner) =>
        [
            .. trials.Select(trial =>
                $"trial {trial.Number}: {Text(trial.Candidate.Number("rate"))} {trial.Candidate.Whole("units")} | scores {Text(trial.Scores)} | pruned {trial.Pruned} "
                + $"finished {trial.Finished} | heard {string.Join(" / ", trial.Heard.Select(Text))}"),
            $"best {best.Number}",
            .. winner.Select(trained => $"winner {trained}"),
        ];
    }

    // Which deal of which trial.
    private readonly record struct Place(int Trial, int Deal);

    // Makes the deals of every wave end in reverse, the last of a wave first and each of the others only once the one after it
    // has ended, so a study that took them back in the order they ended, rather than the order they are tried, is caught.
    private sealed class ReversedArrival : IDisposable
    {
        private static readonly TimeSpan Bound = TimeSpan.FromSeconds(30);

        private readonly Dictionary<Place, ManualResetEventSlim> _ended = [];
        private readonly Dictionary<Place, Place> _waitsFor = [];

        // The waves a study trains: the next deals in the order they are tried, as many as it may train at once, of one trial,
        // or, where trials overlap, of the next trials too.
        public ReversedArrival(int deals, int parallelism, bool trialsOverlap)
        {
            var trials = Enumerable.Range(0, Trials).Select(trial => Enumerable.Range(0, deals).Select(deal => new Place(trial, deal)));
            var waves = trialsOverlap ? trials.SelectMany(places => places).Chunk(parallelism) : trials.SelectMany(places => places.Chunk(parallelism));

            foreach (var wave in waves)
            {
                for (var at = 0; at < wave.Length; at++)
                {
                    _ended.Add(wave[at], new ManualResetEventSlim());

                    if (at + 1 < wave.Length)
                    {
                        _waitsFor.Add(wave[at], wave[at + 1]);
                    }
                }
            }
        }

        // A deal has ended: it waits for the deal after it in its wave to end first.
        public void Ended(Place place)
        {
            if (_waitsFor.TryGetValue(place, out var after) && !_ended[after].Wait(Bound, TestContext.Current.CancellationToken))
            {
                throw new TimeoutException($"Deal {after.Deal} of trial {after.Trial} never ended beside deal {place.Deal} of trial {place.Trial}: they were not trained side by side.");
            }

            _ended[place].Set();
        }

        public void Dispose()
        {
            foreach (var ended in _ended.Values)
            {
                ended.Dispose();
            }
        }
    }

    private sealed class EveryTrialAlike : ISampler
    {
        public Candidate Suggest(SearchSpace space, int trial, IReadOnlyList<Trial> finished) => new RandomSampler(11).Suggest(space, trial, finished);
    }
}
