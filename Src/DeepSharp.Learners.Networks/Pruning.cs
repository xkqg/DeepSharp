// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// Where a trial's run stands at the end of an epoch, as a study's <see cref="Study.Pruner"/> hears it.
/// </summary>
/// <param name="Deal">The division of the rows the run is training on, from nought.</param>
/// <param name="SoFar">The validation loss of every epoch of this deal so far, the one just ended last.</param>
/// <param name="Earlier">The trials before this one, each with what it heard, those that were pruned among them.</param>
public readonly record struct Progress(int Deal, IReadOnlyList<double> SoFar, IReadOnlyList<Trial> Earlier)
{
    /// <summary>The number the trial has in its study, from nought, as its <see cref="Networks.Trial.Number"/> will say; nought, unless said.</summary>
    public int Trial { get; init; }
}

/// <summary>
/// Where a trial's run stands at the end of a deal, as a study's <see cref="Study.DealStopper"/> hears it.
/// </summary>
/// <param name="Scores">
/// How this trial was judged on every deal that has finished so far, in deal order — the same number
/// <see cref="Study.Judge"/>, a <see cref="Study.Score"/> of the caller's, or the default validation loss already judges
/// a finished deal by, never a raw per-epoch loss.
/// </param>
/// <param name="Earlier">The trials before this one, each with how it was judged.</param>
/// <remarks>Not <see cref="Progress"/>: the two differ in more than their C# shape. A <see cref="Progress"/>'s <see cref="Progress.SoFar"/>
/// is one network's raw loss, once an epoch; this one's <see cref="Scores"/> is the whole trial's judged number, once a deal.</remarks>
public readonly record struct DealsJudged(IReadOnlyList<double> Scores, IReadOnlyList<Trial> Earlier)
{
    /// <summary>The deal that just finished, from nought.</summary>
    public int Deal => Scores.Count - 1;

    /// <summary>
    /// The kinds the study's deals are of, kind after kind, so which kind <see cref="Deal"/> is reads
    /// <c>judged.Kinds.KindOf(judged.Deal)</c>; none, unless said, for deals all of one kind.
    /// </summary>
    public IReadOnlyList<DealKind> Kinds { get; init; } = [];

    /// <summary>
    /// The number the trial is judged by so far: the mean of <see cref="Scores"/>, or, with deals of several kinds, each kind's
    /// mean weighed by its weight over the kinds reached — the very <see cref="Trial.Score"/> a trial stopped here keeps.
    /// </summary>
    public double Score => Kinds.WeighedMean(Scores);
}

/// <summary>
/// Optuna's median rule: a trial is stopped at an epoch when the best validation loss it has reached on a deal by then is
/// worse than the median of what the trials that finished reached at that same epoch of that same deal.
/// </summary>
/// <remarks>
/// A loss halfway through a run is not the loss it ends at, and a run that starts slowly can end best, so the rule waits: it
/// prunes nothing until <see cref="Startup"/> trials have finished, and nothing within a trial's first <see cref="WarmUp"/>
/// epochs. Neither has a default, since how long a slow starter needs is a fact of the run, not of the rule. A trial that
/// was pruned is no finished trial, and does not count towards the median.
/// </remarks>
public sealed class MedianPruner
{
    /// <summary>Declares the rule.</summary>
    /// <param name="startup">How many trials must have finished before any is pruned; nought or more.</param>
    /// <param name="warmUp">How many epochs of a deal a trial runs before it may be pruned; nought or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">Either is below nought.</exception>
    public MedianPruner(int startup, int warmUp)
    {
        Startup = startup >= 0 ? startup : throw new ArgumentOutOfRangeException(nameof(startup), startup, "How many trials finish before any is pruned is a count, nought or more.");
        WarmUp = warmUp >= 0 ? warmUp : throw new ArgumentOutOfRangeException(nameof(warmUp), warmUp, "How many epochs a trial runs before it may be pruned is a count, nought or more.");
    }

    /// <summary>How many trials must have finished before any is pruned.</summary>
    public int Startup { get; }

    /// <summary>How many epochs of a deal a trial runs before it may be pruned.</summary>
    public int WarmUp { get; }

    /// <summary>Whether the trial whose run stands here is stopped.</summary>
    /// <param name="progress">Where the run stands: its deal, its losses so far, and the trials before it.</param>
    /// <returns>Whether its best loss so far is worse than the median of the finished trials' at this epoch of this deal.</returns>
    public bool Prunes(Progress progress)
    {
        ArgumentNullException.ThrowIfNull(progress.SoFar);
        ArgumentNullException.ThrowIfNull(progress.Earlier);

        var epoch = progress.SoFar.Count - 1;
        var finished = progress.Earlier.Where(trial => trial.Finished).ToArray();

        if (finished.Length < Startup || epoch < WarmUp)
        {
            return false;
        }

        double[] reached = [.. Rung.ReachedAt(progress.Deal, epoch, finished).Order()];

        return reached.Length > 0 && progress.SoFar.Min() > TrainingValues.Quantile(reached, 0.5);
    }
}

/// <summary>
/// Optuna's successive halving: at each rung — a number of epochs, or of deals, that grows by <c>reduction</c> from one rung to
/// the next — a trial goes on only while its value is among the best ⌊n ÷ reduction⌋ of the n values reported at that rung,
/// the trials stopped there counted with the rest, and always while it is the best of them.
/// </summary>
/// <remarks>
/// The rungs stand at <c>minResource × reduction^(rate + k)</c> epochs of a deal for <see cref="Prunes"/>, or deals judged for
/// <see cref="Stops"/>, for every k from nought; between two rungs nothing is pruned. A value that is not a number is pruned at
/// its rung, and is no value the trials after it compete with. Lower is better, as it is for a study.
/// </remarks>
public sealed class SuccessiveHalvingPruner
{
    private readonly Rung _rung;

    /// <summary>Declares the rule.</summary>
    /// <param name="minResource">How many epochs, or deals, stand behind the first rung; one or more.</param>
    /// <param name="reduction">By how much the rungs grow, and how few of the trials go on past each: two or more.</param>
    /// <param name="rate">How many rungs above the first the halving starts at; nought or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">One of the three is below what it may be.</exception>
    public SuccessiveHalvingPruner(int minResource, int reduction, int rate) => _rung = new Rung(minResource, reduction, rate);

    /// <summary>Whether the trial whose run stands here is stopped, with an epoch of a deal for a rung: a study's <see cref="Study.Pruner"/>.</summary>
    /// <param name="progress">Where the run stands: its deal, its losses so far, and the trials before it.</param>
    /// <returns>Whether it stands on a rung and its last loss is not among the best reported at that epoch of that deal.</returns>
    public bool Prunes(Progress progress) => _rung.Prunes(progress, _ => true);

    /// <summary>Whether the trial is stopped before its next deal, with a deal for a rung: a study's <see cref="Study.DealStopper"/>.</summary>
    /// <param name="judged">How the trial was judged on every deal so far, and the trials before it.</param>
    /// <returns>Whether it stands on a rung and its score so far is not among the best the trials before it had after as many deals.</returns>
    public bool Stops(DealsJudged judged)
    {
        ArgumentNullException.ThrowIfNull(judged.Scores);
        ArgumentNullException.ThrowIfNull(judged.Earlier);

        var deals = judged.Scores.Count;
        var reached = judged.Earlier
            .Where(trial => trial.Scores.Count >= deals)
            .Select(trial => new DealsJudged([.. trial.Scores.Take(deals)], []) { Kinds = trial.Kinds }.Score);

        return _rung.Prunes(deals, judged.Score, reached);
    }
}

/// <summary>
/// Optuna's Hyperband: several successive halvings side by side, each starting its rungs one higher than the one before, and
/// every trial in one of them — its bracket — competing only with the trials of that bracket.
/// </summary>
/// <remarks>
/// There are ⌊log of <c>maxResource ÷ minResource</c> to the base <c>reduction</c>⌋ + 1 brackets. The earlier brackets, which prune
/// soonest, take more of the trials, as Hyperband shares them out so each bracket spends about as many epochs; the trials go to
/// them by their numbers in turn, where Optuna mixes them by a hash of the study's name, which a study here does not have.
/// </remarks>
public sealed class HyperbandPruner
{
    private readonly Rung[] _brackets;
    private readonly int[] _shares;

    /// <summary>Declares the rule.</summary>
    /// <param name="minResource">How many epochs stand behind the first rung of the first bracket; one or more.</param>
    /// <param name="maxResource">How many epochs a trial runs at most; no fewer than <paramref name="minResource"/>.</param>
    /// <param name="reduction">By how much the rungs grow, and how few of the trials go on past each: two or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">One of the three is below what it may be.</exception>
    public HyperbandPruner(int minResource, int maxResource, int reduction)
    {
        var first = new Rung(minResource, reduction, 0);

        if (maxResource < minResource)
        {
            throw new ArgumentOutOfRangeException(nameof(maxResource), maxResource, "The most epochs a trial runs are no fewer than those behind the first rung.");
        }

        var brackets = (int)Math.Floor(Math.Log((double)maxResource / minResource, reduction)) + 1;

        _brackets = [first, .. Enumerable.Range(1, brackets - 1).Select(rate => new Rung(minResource, reduction, rate))];
        _shares = [.. Enumerable.Range(0, brackets).Select(rate => (int)Math.Ceiling(brackets * Math.Pow(reduction, brackets - 1 - rate) / (brackets - rate)))];
    }

    /// <summary>Whether the trial whose run stands here is stopped: a study's <see cref="Study.Pruner"/>.</summary>
    /// <param name="progress">Where the run stands: the trial's number, its deal, its losses so far, and the trials before it.</param>
    /// <returns>Whether its bracket's halving stops it, among the trials of that bracket.</returns>
    public bool Prunes(Progress progress)
    {
        var bracket = BracketOf(progress.Trial);

        return _brackets[bracket].Prunes(progress, trial => BracketOf(trial.Number) == bracket);
    }

    // The bracket a trial is in: its number, counted round the brackets' shares in turn.
    private int BracketOf(int trial)
    {
        var place = trial % _shares.Sum();
        var bracket = 0;

        while (place >= _shares[bracket])
        {
            place -= _shares[bracket++];
        }

        return bracket;
    }
}

/// <summary>
/// One successive halving's rungs and the rule at each: the one place a value is held to the values reported where it stands,
/// for epochs and for deals alike.
/// </summary>
internal sealed class Rung
{
    private readonly int _minResource;
    private readonly int _reduction;
    private readonly int _rate;

    /// <summary>Declares the rungs.</summary>
    /// <param name="minResource">How many epochs, or deals, stand behind the first rung; one or more.</param>
    /// <param name="reduction">By how much the rungs grow, and how few go on past each: two or more.</param>
    /// <param name="rate">How many rungs above the first the halving starts at; nought or more.</param>
    /// <exception cref="ArgumentOutOfRangeException">One of the three is below what it may be.</exception>
    public Rung(int minResource, int reduction, int rate)
    {
        _minResource = minResource >= 1 ? minResource : throw new ArgumentOutOfRangeException(nameof(minResource), minResource, "A rung stands behind one epoch or deal at least.");
        _reduction = reduction >= 2 ? reduction : throw new ArgumentOutOfRangeException(nameof(reduction), reduction, "A halving keeps a half of the trials or fewer: two or more.");
        _rate = rate >= 0 ? rate : throw new ArgumentOutOfRangeException(nameof(rate), rate, "How many rungs a halving starts above the first is a count, nought or more.");
    }

    /// <summary>What every trial of a population heard at an epoch of a deal, the trials that never reached it left out.</summary>
    /// <param name="deal">The deal, from nought.</param>
    /// <param name="epoch">The epoch, from nought.</param>
    /// <param name="population">The trials.</param>
    /// <returns>One value for each trial that reached it.</returns>
    public static IEnumerable<double> ReachedAt(int deal, int epoch, IEnumerable<Trial> population) =>
        population.Where(trial => trial.Heard.Count > deal && trial.Heard[deal].Count > epoch).Select(trial => trial.Heard[deal][epoch]);

    /// <summary>Whether a run is stopped at the epoch it stands at, among the trials before it that compete with it.</summary>
    /// <param name="progress">Where the run stands.</param>
    /// <param name="competes">Which of the trials before it it competes with.</param>
    /// <returns>Whether the epoch is a rung and its last loss is not among the best there.</returns>
    public bool Prunes(Progress progress, Func<Trial, bool> competes)
    {
        ArgumentNullException.ThrowIfNull(progress.SoFar);
        ArgumentNullException.ThrowIfNull(progress.Earlier);

        var epochs = progress.SoFar.Count;

        return Prunes(epochs, progress.SoFar[^1], ReachedAt(progress.Deal, epochs - 1, progress.Earlier.Where(competes)));
    }

    /// <summary>Whether a trial that has come this far is stopped.</summary>
    /// <param name="reached">How many epochs, or deals, are behind it.</param>
    /// <param name="value">Its value there.</param>
    /// <param name="competing">What the trials before it reported there.</param>
    /// <returns>Whether that is a rung and the value is not among the best ⌊n ÷ reduction⌋ of the n there, or not a number.</returns>
    public bool Prunes(int reached, double value, IEnumerable<double> competing)
    {
        var rung = _minResource * Math.Pow(_reduction, _rate);

        while (rung < reached)
        {
            rung *= _reduction;
        }

        if (!rung.Equals(reached))
        {
            return false;
        }

        if (double.IsNaN(value))
        {
            return true;
        }

        double[] sorted = [.. competing.Where(other => !double.IsNaN(other)).Append(value).Order()];

        return value > sorted[Math.Max((sorted.Length / _reduction) - 1, 0)];
    }
}
