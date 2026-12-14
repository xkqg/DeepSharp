// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>Where a row stands at some place in a pipeline.</summary>
/// <remarks>
/// The part a split puts it in — the split declared below as much as one above — or that it is dropped before
/// the split reaches it, or that nothing divides it at all. Never "training" for a row no split divides: a
/// statistic over every row that calls itself one over the training rows is how the rows a model is measured
/// on come to shape what it is shown.
/// </remarks>
public enum Standing
{
    /// <summary>A row the split puts in training: the rows anything is measured and fitted on.</summary>
    Train,

    /// <summary>A row the split puts in validation.</summary>
    Validation,

    /// <summary>A row the split puts in test.</summary>
    Test,

    /// <summary>A row the split holds back to predict on.</summary>
    Predict,

    /// <summary>A row dropped between here and the split, which lands in no part.</summary>
    Dropped,

    /// <summary>A row nothing divides, because the pipeline has no split.</summary>
    Undivided,

    /// <summary>A row the split keeps apart at the end of its part: fitted on by nothing, handed to nothing.</summary>
    Gap,

    /// <summary>A row the split sets aside to calibrate an interval on: fitted on by nothing, and chosen by nothing.</summary>
    Calibration,
}

/// <summary>
/// The data as it stands after some of a pipeline's steps, with where each row stands.
/// </summary>
/// <remarks>
/// What the grid under a block of a notebook shows, and what evidence at that place measures. The rows are
/// joined to the split wherever it is declared — above this place or below it — by where each row was read,
/// so a range drawn here, or a profile, is drawn over the rows the split trains on and no others.
/// </remarks>
public sealed class PipelineView
{
    internal PipelineView(Table table, IReadOnlyList<Standing> standings, IReadOnlyDictionary<int, Evidence> evidence, ViewedDeclaration declared)
    {
        Table = table;
        Standings = standings;
        Measured = declared.Measured;
        Evidence = evidence;
        Answers = declared.Answers;
        OrderedBy = declared.OrderedBy;
    }

    /// <summary>The data as it stands here.</summary>
    public Table Table { get; }

    /// <summary>Where each row stands, in row order.</summary>
    public IReadOnlyList<Standing> Standings { get; }

    /// <summary>
    /// The rows everything here is measured on: the training rows when the pipeline divides its rows, and the
    /// undivided ones when it does not.
    /// </summary>
    public Standing Measured { get; }

    /// <summary>What each step that produces evidence produced on the way here, by its place.</summary>
    /// <remarks>
    /// The walk to a view goes on to the split when the split is below it, so evidence written below this place and
    /// above the split is here too: each measured over the training rows the split will train on.
    /// </remarks>
    public IReadOnlyDictionary<int, Evidence> Evidence { get; }

    /// <summary>The columns the pipeline's output names as its answers, as the rows hold them; none for an output that makes its answer from later rows.</summary>
    public IReadOnlyList<string> Answers { get; }

    /// <summary>The columns the pipeline puts its rows in order by, or divides them in time by.</summary>
    public IReadOnlyList<string> OrderedBy { get; }

    /// <summary>What the measured rows of a column hold, by the one rule every fit reads them by.</summary>
    /// <param name="column">The column's name.</param>
    /// <returns>The values, their gaps and the values that are not numbers, over the measured rows alone.</returns>
    /// <exception cref="InvalidOperationException">The column holds something that is not a number.</exception>
    public TrainingValues MeasuredValues(string column) =>
        Table.ValuesOf(column, row => Standings[row] == Measured);

    /// <summary>The categories the measured rows of a column hold, by the one rule an encoder learns them by.</summary>
    /// <param name="column">The column's name.</param>
    /// <returns>Every value the measured rows hold, once, in ordinal order; a gap is none.</returns>
    public IReadOnlyList<string> MeasuredCategories(string column) =>
        Table.CategoriesOf(column, row => Standings[row] == Measured);

    /// <summary>The rows everything here is measured on, by their place in the table, in row order.</summary>
    /// <returns>The place of every measured row.</returns>
    internal int[] MeasuredRows() => Standings.RowsOf(Measured);
}

/// <summary>What a view knows of the declaration beyond the rows: the answers, the order, and which rows are measured.</summary>
/// <param name="Answers">The columns the output names as its answers, as the rows hold them; none for an output that makes its answer.</param>
/// <param name="OrderedBy">The columns the rows are put in order by, or divided in time by.</param>
/// <param name="Measured">The rows everything is measured on: the training rows when a split divides them, the undivided ones otherwise.</param>
internal readonly record struct ViewedDeclaration(IReadOnlyList<string> Answers, IReadOnlyList<string> OrderedBy, Standing Measured)
{
    /// <summary>What a declaration says of its answers, its order and the rows it measures on.</summary>
    /// <param name="declaration">The declaration.</param>
    /// <returns>
    /// The answers its rows bring, none an output makes; the columns its rows are ordered or divided by; and the
    /// training rows when it declares a split, the undivided ones when it does not.
    /// </returns>
    public static ViewedDeclaration Of(PipelineDeclaration declaration) => new(
        declaration.Output?.Brought() ?? [],
        [.. declaration.Steps.OfType<IOrdersRows>().SelectMany(order => order.OrderedBy), .. declaration.Steps.OfType<IDividesByAColumn>().Select(split => split.Column)],
        declaration.SplitAt >= 0 ? Standing.Train : Standing.Undivided);

    /// <summary>The columns that are answers or that put the rows in order: the ones a step that is told no columns leaves out of its default.</summary>
    public IReadOnlyList<string> AnswersAndOrder => [.. Answers, .. OrderedBy];
}

/// <summary>
/// What a step takes where it is named no columns.
/// </summary>
internal static class TableDefaults
{
    extension(Table table)
    {
        /// <summary>The columns a step that is told none takes: every column that holds no medium and is not carried beside the rows, less the ones it leaves out.</summary>
        /// <param name="leftOut">The columns it leaves out as well: none, the answers, or the answers and the order the rows stand in.</param>
        /// <returns>The names, in the order the table holds the columns.</returns>
        public IReadOnlyList<string> DefaultColumns(IReadOnlyCollection<string> leftOut) =>
            [.. table.Columns.Where(column => column.Kind != ColumnKind.Media).Select(column => column.Name)
                .Where(name => !table.Carried.Holds(name) && !leftOut.Contains(name, StringComparer.Ordinal))];
    }
}

/// <summary>
/// Joining the rows at one place to the parts the split gave them, by where each was read.
/// </summary>
internal static class Standings
{
    // Every part a split gives a row has the standing of the same name — a standing is a part, or a row dropped
    // before the split reaches it — so the one follows from the other with no rule to forget for a new part.
    private static readonly Standing[] OfPart = [.. Enum.GetValues<Part>().Select(part => Enum.Parse<Standing>(part.ToString()))];

    private static readonly Part[] PartOf =
        [.. Enum.GetValues<Standing>().Select(standing => Enum.TryParse<Part>(standing.ToString(), out var part) ? part : Part.Undivided)];

    extension(Part part)
    {
        /// <summary>Where a row the split put in this part stands.</summary>
        /// <returns>The standing of the same name.</returns>
        internal Standing AsStanding() => OfPart[(int)part];
    }

    extension(Standing standing)
    {
        /// <summary>The part a row that stands so is in.</summary>
        /// <returns>The part of the same name; undivided for a row dropped before the split reaches it, which no part holds.</returns>
        internal Part AsPart() => PartOf[(int)standing];
    }

    /// <summary>Where each row of a table stands, given the rows the split divided and the part each landed in.</summary>
    /// <param name="rows">The rows to place.</param>
    /// <param name="divided">The table the split divided, or nothing when no split was reached.</param>
    /// <param name="parts">The part each divided row landed in.</param>
    /// <returns>One standing per row.</returns>
    internal static Standing[] Of(Table rows, Table? divided, IReadOnlyList<Part>? parts)
    {
        if (divided is null || parts is null)
        {
            return [.. Enumerable.Repeat(Standing.Undivided, rows.RowCount)];
        }

        var landed = new Dictionary<int, Standing>(divided.RowCount);

        for (var row = 0; row < divided.RowCount; row++)
        {
            landed[divided.Identities[row].ReadAt] = parts[row].AsStanding();
        }

        return [.. rows.Identities.Select(identity => landed.GetValueOrDefault(identity.ReadAt, Standing.Dropped))];
    }
}
