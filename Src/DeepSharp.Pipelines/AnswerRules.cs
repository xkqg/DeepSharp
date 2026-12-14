// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// A return is made from its column as it was read: no step above it changes that column.
/// </summary>
/// <remarks>
/// A return comes back as a value by the row's own value as it was read, so the return has to be on that value. Made
/// from a scaled price, it came back as a price that was never there.
/// </remarks>
internal sealed class AReturnIsMadeFromItsColumnAsRead : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is not AheadStep { IsMadeFromItsColumnAsRead: true } ahead)
            {
                continue;
            }

            for (var above = 0; above < at; above++)
            {
                if (Changes(steps[above], ahead.Column))
                {
                    yield return new DeclarationFault(
                        at, ahead.Verb,
                        $"is a return on '{ahead.Column}' as it was read, and step {above + 1}, '{steps[above].Verb}', changes "
                        + $"'{ahead.Column}' above it. Put the return above that step.");
                }
            }
        }
    }

    /// <summary>Whether a step changes a column where it stands: learns from it in place, or has a way back for it.</summary>
    /// <param name="step">The step.</param>
    /// <param name="column">The column.</param>
    /// <returns><see langword="true"/> when the column is not as it was read below the step.</returns>
    /// <remarks>One rule for every answer made from columns as they were read.</remarks>
    internal static bool Changes(IPipelineStep step, string column) => step switch
    {
        IFittedStep fitted => fitted.ColumnsRead.Any(read => read.Column == column),
        IUndoesItself undoes => undoes.Undoes(column),
        _ => false,
    };
}

/// <summary>
/// What is left of a distribution's whole is made from its counts as they were read: no step above it changes the bands or
/// how many there were.
/// </summary>
/// <remarks>
/// Each band's share and what is left are the counts over the whole, and they come back as birds by the whole as it was
/// read. Made from a scaled whole, they would come back as birds that were never there.
/// </remarks>
internal sealed class ARemainderIsMadeFromItsCountsAsRead : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        for (var at = 0; at < steps.Count; at++)
        {
            // A remainder is named only with the whole it is left of, which the output refuses to be without.
            if (steps[at] is not DistributionStep { Remainder: { } remainder } distribution)
            {
                continue;
            }

            for (var above = 0; above < at; above++)
            {
                if (distribution.Columns.Append(distribution.ScaleBy!).FirstOrDefault(column => AReturnIsMadeFromItsColumnAsRead.Changes(steps[above], column)) is { } changed)
                {
                    yield return new DeclarationFault(
                        at, distribution.Verb,
                        $"makes '{remainder}' from the counts as they were read, and step {above + 1}, '{steps[above].Verb}', changes "
                        + $"'{changed}' above it. Put the output above that step.");
                }
            }
        }
    }
}

/// <summary>
/// A step asked to rank by the declared id has one declared above it.
/// </summary>
/// <remarks>
/// A step that ranks by an id nobody declared would rank by nothing, which a run would then have to guess at or refuse;
/// said here, once, rather than left for a run that reads no id and has nothing sensible left to do.
/// </remarks>
internal sealed class ARankByIdHasAnId : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps)
    {
        if (steps.IdColumn() is not null)
        {
            yield break;
        }

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is IRanksRows { ById: true })
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    "ranks by the declared id, and no schema above it names one: declare an id, or do not ask to rank by it.");
            }
        }
    }
}

/// <summary>
/// A column the schema says is carried beside the rows — the id, the weight — is not an answer.
/// </summary>
/// <remarks>
/// What is carried beside the rows is never shown to a model, so asking a model for it would ask for what no row taught
/// it: refused where the output names it, by name.
/// </remarks>
internal sealed class ACarriedColumnIsNoAnswer : IDeclarationRule
{
    public IEnumerable<DeclarationFault> FaultsIn(IReadOnlyList<IPipelineStep> steps) =>
        Asked(steps, new(steps.IdColumn(), "the id, which names each row"))
            .Concat(Asked(steps, new(steps.WeightColumn(), "the weight, which says how much each row counts")));

    private static IEnumerable<DeclarationFault> Asked(IReadOnlyList<IPipelineStep> steps, Carried carried)
    {
        if (carried.Column is not { } column)
        {
            yield break;
        }

        for (var at = 0; at < steps.Count; at++)
        {
            if (steps[at] is INamesTheAnswer output && output.Answers.Contains(column, StringComparer.Ordinal))
            {
                yield return new DeclarationFault(
                    at, steps[at].Verb,
                    $"names '{column}' as an answer, and the schema says '{column}' is {carried.Role}: it is carried beside the row, "
                    + "never asked for. Name another column, or say in the schema that it is not.");
            }
        }
    }

    // A column the schema carries, when it says one, and what it is.
    private readonly record struct Carried(string? Column, string Role);
}
