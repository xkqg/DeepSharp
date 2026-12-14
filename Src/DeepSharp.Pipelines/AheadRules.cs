// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

/// <summary>
/// An output that acts on the rows makes its answer from them.
/// </summary>
/// <remarks>
/// Naming the answer is not doing something to the data; the one thing an output may do is make its answer, and it
/// says so by making it. An output acting on the rows any other way would change the data a model is shown under the
/// name of saying what it is asked.
/// </remarks>
internal sealed class AnActingOutputMakesItsAnswer : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is INamesTheAnswer and IActsInAWalk and not IMakesTheAnswer)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "is an output that acts on the rows, and the one thing an output does is name its answer or make it: "
                    + "an output that acts makes its answer.");
            }
        }
    }
}

/// <summary>
/// Only an output reads rows after its own.
/// </summary>
/// <remarks>
/// A feature that knows the future is a leak in mathematical dress: it scores beautifully on every row it is measured
/// on, and on no row it is ever asked about, since those have no later rows yet.
/// </remarks>
internal sealed class OnlyAnOutputReadsAhead : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is IReadsRowsAhead and not INamesTheAnswer)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "reads rows after the row it is on, and only an output may: a feature that knows the future is a leak "
                    + "that scores well on every row it is measured on and on none it is asked about.");
            }
        }
    }
}

/// <summary>
/// An answer read from later rows stands below a split in time whose gap is at least as wide, the rows ordered by the
/// column that split divides by, alone.
/// </summary>
/// <remarks>
/// Without the gap, the last rows a model learns from read their answers from the rows it is measured on. Later rows
/// are later in time only when the rows are ordered by the column the split divides by and nothing else.
/// </remarks>
internal sealed class RowsAheadAreKeptApart : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var split = steps.FirstIndexOf<ISplitStep>();
        var order = steps.FirstOf<IOrdersRows>();

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not IReadsRowsAhead ahead)
            {
                continue;
            }

            if (split < 0 || split > at || steps[split] is not IDividesInTime time)
            {
                yield return new DeclarationFault(
                    at, ahead.Verb,
                    $"reads {ahead.Ahead} rows ahead, so the rows it learns from and the rows it is measured on are divided in time "
                    + $"above it, with a gap of at least {ahead.Ahead}: split.byTime.");
                continue;
            }

            if (time.Gap < ahead.Ahead)
            {
                yield return new DeclarationFault(
                    at, ahead.Verb,
                    $"reads {ahead.Ahead} rows ahead, and the split at step {split + 1} keeps a gap of {time.Gap}: the last rows a "
                    + $"model learns from would read their answers from the rows it is measured on. Keep a gap of at least {ahead.Ahead}.");
                continue;
            }

            // Without an order declared at all, RowOrderIsDeclaredBeforeItIsRead already says so, once.
            if (order is not null && !order.StandsByAlone(time.Column))
            {
                yield return new DeclarationFault(
                    at, ahead.Verb,
                    $"reads rows ahead in the order the rows stand in, and the split divides them by '{time.Column}': order them "
                    + $"by '{time.Column}' alone, so the rows after a row are the ones that came after it.");
            }
        }
    }
}

/// <summary>
/// A step that reads the rows before a row in the order they stand in, such as one that carries the value before a gap
/// forward, stands below a split in time, the rows ordered by the column that split divides by alone; and a step that
/// reads an earlier value reads no column an output already made from rows ahead.
/// </summary>
/// <remarks>
/// A row's part under a split at random, a stratified split or a split in blocks of time has nothing to do with where it
/// stands in the file: a training row can sit right after a validation row, and the value before it is read from whichever
/// part happened to stand there. Only a split in time, with the rows ordered by the very column it divides by, keeps every
/// part a contiguous run, so the row before a training row is always another training row. A history orders by its own
/// columns and knows which rows are training rows, so it is not held to this. Separately, a column an output already made
/// from rows ahead holds a value from later than the row it stands on; reading it as the value whose earlier rows are read
/// carries that later value back in through every earlier row that holds it, however many rows stand between — the same
/// leak <see cref="OnlyAnOutputReadsAhead"/> refuses directly, reached here by a step that is not itself reading ahead.
/// </remarks>
internal sealed class EarlierAnswersFollowTime : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var split = steps.FirstIndexOf<ISplitStep>();
        var order = steps.FirstOf<IOrdersRows>();
        var madeFromRowsAhead = steps
            .Where(step => step is IReadsRowsAhead)
            .OfType<INamesTheAnswer>()
            .SelectMany(step => step.Answers)
            .ToHashSet(StringComparer.Ordinal);

        for (var at = 0; at < steps.Count; at++)
        {
            // A step above the split, or one with no split below it at all, has no part to mix up: nothing here is at risk
            // until a step actually stands below one, and NothingLearnsBeforeTheSplit is the rule that says so for a step
            // that must. Dropping rows is a position, never a value read from another row, so IDropsRows is not this rule's
            // concern either way. Without an order declared at all, RowOrderIsDeclaredBeforeItIsRead already says so, once.
            if (steps[at] is IReadsRowOrder and not IReadsRowsAhead and not IDropsRows && split >= 0 && split < at)
            {
                if (steps[split] is not IDividesInTime time)
                {
                    yield return new DeclarationFault(
                        at, steps[at].Verb,
                        "reads a column's earlier rows, and only a split in time keeps every part a contiguous run: split.byTime.");
                }
                else if (order is not null && !order.StandsByAlone(time.Column))
                {
                    yield return new DeclarationFault(
                        at, steps[at].Verb,
                        $"reads a column's earlier rows, and the split divides by '{time.Column}': order them by '{time.Column}' "
                        + "alone, so a part is a contiguous run.");
                }
            }

            if (steps[at] is IReadsAnEarlierValue reads)
            {
                foreach (var value in (reads as IReadsEarlierValues)?.Values ?? [reads.Value])
                {
                    if (madeFromRowsAhead.Contains(value))
                    {
                        yield return new DeclarationFault(
                            at, steps[at].Verb,
                            $"reads '{value}' as a column whose earlier rows it reads, and that column is an answer made from "
                            + "rows ahead: it already holds a value from later than the row it stands on.");
                    }
                }
            }
        }
    }
}

/// <summary>
/// A step that names what the answers are for stands below the output whose answers it names: a report below the output it
/// measures, a learner below the output it learns to answer.
/// </summary>
/// <typeparam name="TStep">What the step names the answers for.</typeparam>
/// <param name="withoutAnOutput">What the step does, as the message says it when the pipeline names no answer.</param>
/// <param name="aboveItsOutput">What the step does, as the message says it above an output; <c>{0}</c> is the output's step, counting from one.</param>
/// <param name="stands">Where the step stands, in the words a person reads it in.</param>
/// <remarks>
/// What the step names are that output's answers, so without an output it names nothing, and above one it would name them for an
/// answer not named yet where it stands. One rule over two capabilities: a third that names the answers is one more entry of the
/// declaration's rules, not one more rule.
/// </remarks>
internal sealed class StandsBelowTheOutput<TStep>(string withoutAnOutput, string aboveItsOutput, string stands) : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var output = steps.FirstIndexOf<INamesTheAnswer>();

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not TStep || (output >= 0 && output < at))
            {
                continue;
            }

            yield return new DeclarationFault(
                at, steps[at].Verb,
                output < 0
                    ? $"{withoutAnOutput}, and this pipeline names no answer: {stands}."
                    : $"{string.Format(CultureInfo.InvariantCulture, aboveItsOutput, output + 1)}: {stands}.");
        }
    }
}
