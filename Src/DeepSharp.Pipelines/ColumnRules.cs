// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// The columns are declared directly after the source, and every other step stands after them.
/// </summary>
/// <remarks>
/// Everything after the source works on columns, and there are none until the schema says which. A step
/// written above the schema used to fail a whole run later, as a column nobody could find.
/// </remarks>
internal sealed class ColumnsAreDeclaredFirst : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var declared = steps.FirstIndexOf<IBindsColumns>();

        for (var at = 0; at < steps.Count; at++)
        {
            // Sources are the rule above's to place, and a second schema is a fault of its own.
            if (steps[at] is IOpensRows or IBindsColumns || (declared >= 0 && at > declared))
            {
                continue;
            }

            yield return new DeclarationFault(
                at, steps[at].Verb,
                declared < 0
                    ? "works on columns, and no step declares any. The schema, 'declare', comes directly after the source."
                    : $"works on columns, and none are declared until step {declared + 1}. The schema, 'declare', comes directly after the source.");
        }
    }
}

/// <summary>
/// A column whose gaps were settled is not settled or filled again.
/// </summary>
/// <remarks>
/// Settling destroys the difference between absent and measured, permanently: afterwards the column holds no gap, so a
/// second verb reaching for the same column has nothing to do. The marking column keeps saying where the gaps were,
/// because a later marking adds to the first rather than replacing it, but the line itself never acts — and a line that
/// never acts is a person who meant one of the two and wrote both. Said at the declaration, where the line is, rather
/// than left to a run that quietly does nothing.
/// </remarks>
internal sealed class ASettledColumnIsNotFilledAgain : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);

        var settled = new Dictionary<string, int>(StringComparer.Ordinal);

        for (var at = 0; at < steps.Count; at++)
        {
            if (Column(steps[at]) is not { } column)
            {
                continue;
            }

            if (settled.TryGetValue(column, out var first))
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    $"would fill the gaps in '{column}', and settle.gaps at step {first + 1} already settled them: "
                    + "there is no gap left for it to find. Keep the settling, or keep the fill and settle another column.");
            }
            else if (steps[at] is SettleGapsStep)
            {
                settled[column] = at;
            }
        }
    }

    // The column a verb would put a value into, for the two verbs that fill a gap; nothing for every other step.
    private static string? Column(IPipelineStep step) => step switch
    {
        SettleGapsStep settle => settle.Column,
        FillMissingStep fill => fill.Column,
        _ => null,
    };
}

/// <summary>
/// Nothing that learns from the data stands before the rows are split.
/// </summary>
/// <remarks>
/// The rule the whole library exists to keep. It arrives through three doors — the chain, the extension
/// point every other package uses, and a file somebody edited by hand — and the declaration is the only
/// place all three pass through.
/// </remarks>
internal sealed class NothingLearnsBeforeTheSplit : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var split = steps.FirstIndexOf<ISplitStep>();

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not IFittedStep || (split >= 0 && split < at))
            {
                continue;
            }

            yield return new DeclarationFault(
                at, steps[at].Verb,
                "learns from the data, so it cannot stand before the rows are split. "
                + (split < 0
                    ? "This declaration never splits them."
                    : $"The split at step {split + 1} comes after it."));
        }
    }
}

/// <summary>
/// Every column a step reads is there where it reads it, of a kind it can work on.
/// </summary>
/// <remarks>
/// The columns are followed from the schema down, each step saying what it leaves behind. A column the schema
/// left out, or a step above took away, used to fail a whole run later as a column nobody could find; it is
/// refused where it is read, naming the step. The same walk refuses what only the columns can decide — an
/// encoder with no category to encode, a step after the output that takes one of its answers away.
/// </remarks>
internal sealed class ColumnsAreThereWhereTheyAreRead : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps) =>
        ColumnFlow.Follow(steps, ColumnState.None, .., declared: false).Faults;
}

/// <summary>
/// Rows are dropped and put in order before they are divided, never after.
/// </summary>
/// <remarks>
/// A split divides the rows it is given, once. Dropping some of them afterwards changes what each part holds
/// without the parts knowing, and putting them in another order moves rows under steps that learned from them
/// in the first — a run and a replay then disagree about which rows there are.
/// </remarks>
internal sealed class RowsAreSettledBeforeTheSplit : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var split = steps.FirstIndexOf<ISplitStep>();

        for (var at = split + 1; split >= 0 && at < steps.Count; at++)
        {
            if (steps[at] is IDropsRows or IOrdersRows)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    $"rows are {(steps[at] is IDropsRows ? "dropped" : "put in order")} before they are divided, and the split at step {split + 1} has already divided them.");
            }
        }
    }
}

/// <summary>
/// A step that reads the rows in their order stands below the step that declares it.
/// </summary>
/// <remarks>
/// The rows before a row are whichever the file put there, unless an order is declared above: the same
/// prices reversed gave a five-day average of 98.352 where the right one is 99.74.
/// </remarks>
internal sealed class RowOrderIsDeclaredBeforeItIsRead : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        var ordered = false;

        for (var at = 0; at < steps.Count; at++)
        {
            ordered |= steps[at] is IOrdersRows;

            if (steps[at] is IReadsRowOrder && !ordered)
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "reads the rows in their order, and nothing above it says what that order is. "
                    + "Put them in order first, with 'order.by'.");
            }
        }
    }
}
