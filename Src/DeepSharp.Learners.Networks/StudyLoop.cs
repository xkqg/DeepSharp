// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using System.Runtime.ExceptionServices;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// What every study is set by, whatever trains its candidates: which candidates it tries, how many, on how many deals, and
/// what hears and may stop its trials. Each guard and each default is said here once, for both faces of a study.
/// </summary>
internal sealed record StudySettings
{
    /// <summary>Which candidate each trial tries; random, drawn from a seed, unless said.</summary>
    public ISampler Sampler
    {
        get;
        init => field = value ?? throw new ArgumentNullException(nameof(value));
    } = new RandomSampler(20261009);

    /// <summary>How many candidates are tried.</summary>
    public int Trials
    {
        get;
        init => field = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "A study tries at least one candidate.");
    } = 20;

    private readonly int? _deals;
    private readonly IReadOnlyList<DealKind>? _kinds;

    /// <summary>
    /// How many times the rows are divided again, each candidate being trained on every division: as many as the kinds hold,
    /// where they are said, and one, unless either is said.
    /// </summary>
    public int Deals
    {
        get => _deals ?? _kinds?.Sum(kind => kind.Deals) ?? 1;
        init
        {
            if (value < 1)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "A study uses at least one division of the rows.");
            }

            _deals = _kinds is { } kinds ? Agreeing(value, kinds) : value;
        }
    }

    /// <summary>The kinds the deals are of, kind after kind; one kind of every deal, weighing one, unless said.</summary>
    public IReadOnlyList<DealKind> Kinds
    {
        get => _kinds ?? [new DealKind("deals", Deals, 1)];
        init
        {
            ArgumentNullException.ThrowIfNull(value, nameof(Kinds));

            if (value.Count == 0)
            {
                throw new ArgumentException("A study's deals are of at least one kind.", nameof(Kinds));
            }

            if (value.Any(kind => kind.Name is null))
            {
                throw new ArgumentException("A kind of no deals was given: a kind is declared with new DealKind(name, deals, weight).", nameof(Kinds));
            }

            if (value.GroupBy(kind => kind.Name, StringComparer.Ordinal).FirstOrDefault(named => named.Count() > 1) is { } twice)
            {
                throw new ArgumentException($"The kind '{twice.Key}' is named twice: a refusal names a kind, and two of one name cannot be told apart.", nameof(Kinds));
            }

            _kinds = [.. value];

            if (_deals is { } deals)
            {
                Agreeing(deals, _kinds);
            }
        }
    }

    // The deals, where the kinds hold as many; refused, naming both, where they do not.
    private static int Agreeing(int deals, IReadOnlyList<DealKind> kinds) =>
        kinds.Sum(kind => kind.Deals) == deals
            ? deals
            : throw new ArgumentException(
                $"{nameof(Deals)} says {deals} deals and {nameof(Kinds)} holds {kinds.Sum(kind => kind.Deals)}: say one of the two, or both alike.",
                nameof(Kinds));

    /// <summary>What hears each loss a deal reports as it trains, and says whether to stop the trial there.</summary>
    public Func<Progress, bool>? Pruner { get; init; }

    /// <summary>What hears every deal a trial finishes, and says whether to stop the trial before its next deal.</summary>
    public Func<DealsJudged, bool>? DealStopper { get; init; }

    /// <summary>What is handed every trial as it ends.</summary>
    public Action<Trial>? OnTrial { get; init; }

    /// <summary>How many deals are trained at once, each on a thread of its own; one, unless said.</summary>
    public int Parallelism
    {
        get;
        init => field = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "A study trains at least one deal at a time.");
    } = 1;
}

/// <summary>
/// What trains and judges one deal of one candidate, for one face of a study: the loop the faces share asks it, and nothing
/// else about a trial is the face's own.
/// </summary>
/// <typeparam name="TTrained">What one deal trains: the networks of a candidate, or a model of the caller's.</typeparam>
internal interface IDealTrainer<TTrained>
{
    /// <summary>What the pipelines are run for: what the thing trained behind them needs of their features.</summary>
    Needs Needs { get; }

    /// <summary>Refuses what this face is set to that cannot judge a trial honestly, before anything is prepared.</summary>
    void RefuseHowItIsSet();

    /// <summary>Refuses an earlier trial another kind of study tried, or one that declares otherwise than this one would.</summary>
    /// <param name="earlier">The earlier trial, already held to its number and the space.</param>
    void RequireItsOwn(Trial earlier);

    /// <summary>What a candidate's trial declares, once for the trial: its networks, or none for a model of the caller's.</summary>
    /// <param name="candidate">The candidate.</param>
    /// <param name="trial">The trial's number.</param>
    /// <returns>The declarations, the first of them the trial's own.</returns>
    IReadOnlyList<LearnNetworkStep> Declares(Candidate candidate, int trial);

    /// <summary>Trains one deal of one trial, and judges it.</summary>
    /// <param name="deal">The trial, the rows its deal prepared, what hears it train, and what stops it.</param>
    /// <returns>What the deal trained, and how it was judged.</returns>
    JudgedDeal<TTrained> Trained(DealToTrain deal);

    /// <summary>The refusal of an earlier best trial that, trained again, was judged otherwise than it was handed back.</summary>
    /// <param name="best">The earlier trial.</param>
    /// <returns>The refusal, naming what to hand the study.</returns>
    InvalidOperationException JudgedOtherwise(Trial best);
}

/// <summary>What a trial is: its candidate, the networks it declared, none for a model of the caller's, and its number.</summary>
/// <param name="Candidate">The values the sampler gave.</param>
/// <param name="Steps">The declarations, once for the trial.</param>
/// <param name="Number">The trial's place in its study, from nought.</param>
internal readonly record struct DeclaredTrial(Candidate Candidate, IReadOnlyList<LearnNetworkStep> Steps, int Number);

/// <summary>One deal of one trial, as the face trains it.</summary>
/// <param name="Trial">The trial.</param>
/// <param name="Rows">The rows the deal prepared, one for each thing the trial trains.</param>
/// <param name="Heard">What a loss is reported to as the deal trains; nothing, where the study has no pruner.</param>
/// <param name="Cancellation">What stops the deal: a pruner that pruned it, or the token the study was run with.</param>
internal readonly record struct DealToTrain(DeclaredTrial Trial, IReadOnlyList<PreparedData> Rows, Action<double>? Heard, CancellationToken Cancellation);

/// <summary>What one deal trained, and the number it is judged by.</summary>
/// <param name="Trained">What the deal trained.</param>
/// <param name="Score">The one number the deal is judged by; no number for a deal weighed on objectives instead.</param>
internal readonly record struct JudgedDeal<TTrained>(TTrained Trained, double Score)
{
    /// <summary>The numbers the deal is weighed by on every objective; nothing, for a deal judged by its one score.</summary>
    public IReadOnlyList<double>? Objectives { get; init; }

    /// <summary>The losses the deal heard of itself as it trained, where no pruner was there to hear them; nothing otherwise.</summary>
    public IReadOnlyList<double>? Heard { get; init; }
}

/// <summary>What a study found, before its face puts it in its own shape: every trial, the best, and what the best trained on each deal.</summary>
/// <param name="Trials">Every trial, in the order they were tried.</param>
/// <param name="Best">The trial judged best.</param>
/// <param name="Winner">What the best trial trained, one for each deal.</param>
internal readonly record struct StudyOutcome<TTrained>(IReadOnlyList<Trial> Trials, Trial Best, IReadOnlyList<TTrained> Winner);

/// <summary>
/// The one loop every study runs: earlier trials held to the study, a candidate drawn and held to the space, its deals trained
/// side by side, as many at once as the study says, while a pruner and a deal stopper may stop it, every trial handed on as it
/// ends, and the best kept by the one verdict trials are ranked by.
/// </summary>
/// <typeparam name="TTrained">What one deal trains.</typeparam>
/// <remarks>
/// <para>
/// The faces of a study differ in what trains a candidate and how a deal is judged, and in nothing else; they hand that to
/// the loop as an <see cref="IDealTrainer{TTrained}"/>, and the loop does the rest the same way for both.
/// </para>
/// <para>
/// The study's thread declares every trial, prepares every deal and holds its rows, in the order they are tried. The deals of a
/// wave are trained side by side, each writing only its own <see cref="DealAtWork"/>, and once every one has ended the study's
/// thread takes them back in that same order. So whatever order they end in, the trials, their numbers and the first refusal
/// are those of the study that trains one deal at a time.
/// </para>
/// </remarks>
internal sealed class StudyLoop<TTrained>(SearchSpace space, StudySettings settings, IDealTrainer<TTrained> trainer)
{
    // The kinds the deals are of, read once: every trial carries them, and every earlier trial is held to them.
    private readonly IReadOnlyList<DealKind> _kinds = settings.Kinds;

    // The next trials may train beside a trial only where nothing reads the trials before them.
    private readonly bool _trialsOverlap = settings.Pruner is null && settings.DealStopper is null && !settings.Sampler.ReadsFinishedTrials;

    /// <summary>Runs the study on from its earlier trials, with a pipeline for each deal, prepared once for every candidate.</summary>
    /// <param name="pipelineFor">The pipeline for a deal, given its place from nought.</param>
    /// <param name="earlier">The trials already tried, as the study that tried them handed them back.</param>
    /// <param name="cancellation">What stops the study before its next trial, and a trial before its next step.</param>
    /// <returns>Every trial, the best of them, and what the best trained on each deal.</returns>
    public StudyOutcome<TTrained> Run(Func<int, Pipeline> pipelineFor, IReadOnlyList<Trial> earlier, CancellationToken cancellation)
    {
        ArgumentNullException.ThrowIfNull(pipelineFor);

        return Run(earlier, needs => DealPreparation.PerDeal(pipelineFor, _kinds, needs, cancellation), cancellation);
    }

    /// <summary>Runs the study on from its earlier trials, with a pipeline for each candidate on each deal.</summary>
    /// <param name="pipelineFor">The pipeline for a candidate on a deal.</param>
    /// <param name="earlier">The trials already tried.</param>
    /// <param name="cancellation">What stops the study.</param>
    /// <returns>Every trial, the best of them, and what the best trained on each deal.</returns>
    public StudyOutcome<TTrained> Run(Func<Candidate, int, Pipeline> pipelineFor, IReadOnlyList<Trial> earlier, CancellationToken cancellation)
    {
        ArgumentNullException.ThrowIfNull(pipelineFor);

        return Run((candidate, deal) => [pipelineFor(candidate, deal)], earlier, cancellation);
    }

    /// <summary>Runs the study on from its earlier trials, with the pipelines for each candidate on each deal, one for each thing it trains.</summary>
    /// <param name="pipelinesFor">The pipelines for a candidate on a deal.</param>
    /// <param name="earlier">The trials already tried.</param>
    /// <param name="cancellation">What stops the study.</param>
    /// <returns>Every trial, the best of them, and what the best trained on each deal.</returns>
    public StudyOutcome<TTrained> Run(Func<Candidate, int, IReadOnlyList<Pipeline>> pipelinesFor, IReadOnlyList<Trial> earlier, CancellationToken cancellation)
    {
        ArgumentNullException.ThrowIfNull(pipelinesFor);

        return Run(earlier, needs => DealPreparation.PerCandidate(pipelinesFor, _kinds, needs, cancellation), cancellation);
    }

    // The study, once it is known how a candidate's pipelines are prepared: begun only once the earlier trials are held to
    // this study, so a study refused for them prepares nothing.
    private StudyOutcome<TTrained> Run(IReadOnlyList<Trial> earlier, Func<Needs, DealPreparation> begin, CancellationToken cancellation)
    {
        ArgumentNullException.ThrowIfNull(earlier);

        trainer.RefuseHowItIsSet();
        RequireItsOwn(earlier);

        var prepare = begin(trainer.Needs);
        var trials = new List<Trial>(earlier);
        var best = earlier.Aggregate<Trial, Trial?>(null, (sofar, trial) => Beats(trial, sofar) ? trial : sofar);
        IReadOnlyList<TTrained> winner = [];

        Tried(Declared(trials, cancellation), prepare, cancellation, tried =>
        {
            trials.Add(tried.Trial);
            settings.OnTrial?.Invoke(tried.Trial);

            if (Beats(tried.Trial, best))
            {
                best = tried.Trial;
                winner = tried.Trained;
            }
        });

        if (best is null)
        {
            throw new InvalidOperationException($"No trial finished: all {trials.Count} were pruned, or judged by a number that is none, or infinite. Try smaller steps, or look at the candidates the space allows.");
        }

        return new StudyOutcome<TTrained>(trials, best, best.Number < earlier.Count ? TrainedAgain(best, prepare, cancellation) : winner);
    }

    // Whether a trial is better than the best so far: it finished, and its verdict is better; the earlier one stays on a tie.
    private static bool Beats(Trial trial, Trial? best) => trial.Finished && (best is null || trial.Verdict.Better(best.Verdict));

    // The trials still to try, each declared only when its first deal is handed out, from the trials taken back by then.
    private IEnumerable<TrialAtWork> Declared(List<Trial> trials, CancellationToken cancellation)
    {
        for (var number = trials.Count; number < settings.Trials; number++)
        {
            yield return Declared(number, [.. trials], cancellation);
        }
    }

    // One trial: a candidate drawn and held to the space, and what it declares; a refusal is kept, to be thrown in its turn.
    private TrialAtWork Declared(int number, IReadOnlyList<Trial> before, CancellationToken cancellation)
    {
        TrialAtWork? declared = null;

        var refused = new Action(() =>
        {
            cancellation.ThrowIfCancellationRequested();

            var candidate = settings.Sampler.Suggest(space, number, before);

            space.Require(candidate);

            declared = new TrialAtWork(new DeclaredTrial(candidate, trainer.Declares(candidate, number), number), before, settings);
        }).Failure();

        return declared ?? new TrialAtWork(default, before, settings) { Refused = refused };
    }

    // Hands out the deals of the trials in the order they are tried, as many at once as the study says — of one trial, or of
    // the next trials too where they overlap — trains each wave side by side, and takes its deals back in that same order,
    // handing on every trial as it ends.
    private void Tried(IEnumerable<TrialAtWork> trials, DealPreparation prepare, CancellationToken cancellation, Action<TriedTrial> ended)
    {
        using var coming = trials.GetEnumerator();
        TrialAtWork? handing = null;

        while (true)
        {
            var wave = new List<DealAtWork>(settings.Parallelism);

            while (wave.Count < settings.Parallelism)
            {
                if (handing is null || handing.HandedAll)
                {
                    if ((wave.Count > 0 && !_trialsOverlap) || !coming.MoveNext())
                    {
                        break;
                    }

                    handing = coming.Current;
                }

                // The first deal of a wave is held before it trains, as one at a time holds it; every other in its turn.
                wave.Add(handing.Handed(prepare, first: wave.Count == 0));
            }

            if (wave.Count == 0)
            {
                return;
            }

            Trained(wave, cancellation);

            foreach (var deal in wave)
            {
                if (deal.Trial.TakenBack(deal, prepare) is { } tried)
                {
                    ended(tried);
                }
            }
        }
    }

    // Trains the deals of a wave side by side, the first on the study's thread and every other on a thread of its own, and
    // returns once every one has ended.
    private void Trained(List<DealAtWork> wave, CancellationToken cancellation)
    {
        var others = wave.Skip(1)
            .Select(deal => Task.Factory.StartNew(() => deal.Train(trainer, cancellation), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default))
            .ToArray();

        wave[0].Train(trainer, cancellation);
        Task.WaitAll(others, CancellationToken.None);
    }

    // The best trial was one the caller handed back, whose deals were not kept: trained again, heard by no pruner and stopped
    // by nothing, it must be judged as it was.
    private IReadOnlyList<TTrained> TrainedAgain(Trial best, DealPreparation prepare, CancellationToken cancellation)
    {
        var again = default(TriedTrial);

        Tried([new TrialAtWork(new DeclaredTrial(best.Candidate, best.Members, best.Number), [], settings with { Pruner = null, DealStopper = null })], prepare, cancellation, tried => again = tried);

        var matches = best.ObjectiveScores.Count > 0
            ? again.Trial.ObjectiveScores.SequenceEqual(best.ObjectiveScores, VectorEquality.Instance)
            : again.Trial.Scores.SequenceEqual(best.Scores);

        return matches ? again.Trained : throw trainer.JudgedOtherwise(best);
    }

    // Earlier trials are this study's own: numbered from nought without a gap, of its space, of the face's own kind, and dealt
    // as this study deals.
    private void RequireItsOwn(IReadOnlyList<Trial> earlier)
    {
        for (var at = 0; at < earlier.Count; at++)
        {
            var trial = earlier[at] ?? throw new ArgumentException($"Earlier trial {at} is nothing.", nameof(earlier));

            if (trial.Number != at)
            {
                throw new InvalidOperationException($"The earlier trials are numbered from nought without a gap, and the one at place {at} is trial {trial.Number}.");
            }

            space.Require(trial.Candidate);
            trainer.RequireItsOwn(trial);
            RequireDealtAlike(trial);
        }
    }

    // An earlier trial was dealt in this study's kinds — or in none, where this study's deals are of one kind, as every trial's
    // were before kinds were said — and judged on every deal they hold, or on fewer where it was stopped: its score is then
    // weighed as this study weighs a trial of its own.
    private void RequireDealtAlike(Trial earlier)
    {
        if (earlier.Kinds.Count == 0 ? _kinds.Count != 1 : !earlier.Kinds.SequenceEqual(_kinds))
        {
            throw new InvalidOperationException(
                $"Earlier trial {earlier.Number} was dealt in {Described(earlier.Kinds)}, and this study deals in {Described(_kinds)}: it was tried by a study of other deals. Hand it the kinds the trials were tried with.");
        }

        var judged = Math.Max(earlier.Scores.Count, earlier.ObjectiveScores.Count);
        var deals = settings.Deals;

        if (judged > deals || (!earlier.Pruned && judged != deals))
        {
            throw new InvalidOperationException(
                $"Earlier trial {earlier.Number} was judged on {judged} deals, and this study deals {deals}{(earlier.Pruned ? ", and no trial is judged on more" : ", and a trial that was not stopped is judged on every one")}: it was tried by a study of other deals.");
        }
    }

    // Kinds as a refusal names them.
    private static string Described(IReadOnlyList<DealKind> kinds) =>
        kinds.Count == 0 ? "no kinds" : $"the kinds {string.Join(", ", kinds.Select(kind => kind.Described))}";

    // A trial and what it trained, which only the best trial's are kept of: one for each deal it finished.
    private readonly record struct TriedTrial(Trial Trial, IReadOnlyList<TTrained> Trained);

    // A trial while its deals are handed out and taken back, on the study's thread: what they trained and how they were
    // judged, in the order they are tried, until its last deal or the one a pruner or the deal stopper stopped it at.
    private sealed class TrialAtWork(DeclaredTrial declared, IReadOnlyList<Trial> before, StudySettings settings)
    {
        private readonly IReadOnlyList<DealKind> _kinds = settings.Kinds;
        private readonly List<TTrained> _trained = [];
        private readonly List<IReadOnlyList<double>> _heard = [];
        private readonly List<double> _scores = [];
        private readonly List<IReadOnlyList<double>> _objectives = [];
        private int _handed;
        private bool _pruned;
        private bool _stopped;
        private bool _ended;

        public DeclaredTrial Declared => declared;

        public IReadOnlyList<Trial> Before => before;

        public Func<Progress, bool>? Pruner => settings.Pruner;

        // What refused the trial as it was declared: handed out as its one deal, and thrown in its turn.
        public ExceptionDispatchInfo? Refused { get; init; }

        // Every deal it trains is handed out: the last, the one a refusal stands for, or the one it was stopped at.
        public bool HandedAll => _ended || _handed == (Refused is null ? settings.Deals : 1);

        public DealAtWork Handed(DealPreparation prepare, bool first) => new DealAtWork(this, _handed++).Prepared(prepare, first);

        // One of its deals taken back in its turn, refused as it was and heard by the deal stopper as one at a time would hear
        // it; the trial, once it ends with it. A deal after the one the trial was stopped at is passed over.
        public TriedTrial? TakenBack(DealAtWork deal, DealPreparation prepare)
        {
            if (_ended)
            {
                return null;
            }

            deal.TakenBack(prepare);
            _heard.Add(deal.Heard);
            _pruned = deal.Pruned;

            if (!_pruned)
            {
                _trained.Add(deal.Judged.Trained);

                if (deal.Judged.Objectives is { } objectives)
                {
                    _objectives.Add(objectives);
                }
                else
                {
                    _scores.Add(deal.Judged.Score);
                }

                _stopped = deal.Deal < settings.Deals - 1 && settings.DealStopper?.Invoke(new DealsJudged([.. _scores], [.. before]) { Kinds = _kinds }) is true;
            }

            _ended = _pruned || _stopped || deal.Deal == settings.Deals - 1;

            return _ended ? new TriedTrial(Ended(), _trained) : null;
        }

        // The trial as it ended.
        private Trial Ended()
        {
            var steps = declared.Steps;
            var trial = new Trial(declared.Number, declared.Candidate, steps.Count > 0 ? steps[0] : null, _pruned ? [] : _scores)
            {
                Pruned = _pruned || _stopped,
                Heard = _heard,
                ObjectiveScores = _pruned ? [] : _objectives,
                Kinds = _kinds,
            };

            return steps.Count > 1 ? trial with { Members = steps } : trial;
        }
    }

    // One deal of one trial at work: prepared on the study's thread, trained on a thread of its own, and taken back on the
    // study's thread. Its worker writes here and nowhere else, and the study's thread reads it once every deal of its wave ended.
    private sealed class DealAtWork(TrialAtWork trial, int deal)
    {
        private readonly List<double> _soFar = [];
        private IReadOnlyList<PreparedData> _rows = [];
        private ExceptionDispatchInfo? _failure;
        private bool _held;

        public TrialAtWork Trial => trial;

        public int Deal => deal;

        public bool Pruned { get; private set; }

        public JudgedDeal<TTrained> Judged { get; private set; }

        // The losses the deal heard of itself where no pruner heard them; what the pruner heard otherwise.
        public IReadOnlyList<double> Heard => Judged.Heard ?? _soFar;

        // The rows the deal trains on, held at once where it is the first of its wave; a refusal is kept for its turn.
        public DealAtWork Prepared(DealPreparation prepare, bool first)
        {
            _failure = trial.Refused;
            _held = _failure is not null || first;

            if (_failure is null)
            {
                var refused = new Action(() =>
                {
                    _rows = prepare.Of(trial.Declared.Candidate, trial.Declared.Number, deal);

                    if (first)
                    {
                        prepare.Hold(_rows, trial.Declared.Number, deal);
                    }
                }).Failure();

                if (refused is not null)
                {
                    _held = true;
                    _failure = refused;
                }
            }

            return this;
        }

        // Trains the deal, each loss it reports handed to the pruner, which may stop it there; a failure is kept for its turn.
        public void Train(IDealTrainer<TTrained> trainer, CancellationToken cancellation)
        {
            if (_failure is not null)
            {
                return;
            }

            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
            var pruner = trial.Pruner;

            void Heard(double loss)
            {
                _soFar.Add(loss);

                if (pruner!(new Progress(deal, [.. _soFar], [.. trial.Before]) { Trial = trial.Declared.Number }))
                {
                    Pruned = true;
                    stop.Cancel();
                }
            }

            var failed = new Action(() => Judged = trainer.Trained(new DealToTrain(trial.Declared, _rows, pruner is null ? null : Heard, stop.Token))).Failure();

            // The pruner stopped the deal: the trial ends here, with what it heard.
            var stoppedByThePruner = failed?.SourceException is OperationCanceledException && Pruned && !cancellation.IsCancellationRequested;

            if (!stoppedByThePruner)
            {
                _failure = failed;
            }
        }

        // In its turn: held where it was not yet, and refused as it was refused.
        public void TakenBack(DealPreparation prepare)
        {
            if (!_held)
            {
                prepare.Hold(_rows, trial.Declared.Number, deal);
            }

            _failure?.Throw();
        }
    }
}
