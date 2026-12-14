// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;
using Places = DeepSharp.Pipelines.Origin;

namespace DeepSharp.Pipelines;

/// <summary>
/// Split the rows into training, validation and test by where they sit in time.
/// </summary>
/// <remarks>
/// This is the line in the chain. Above it nothing may learn from the data; below it the operations that do
/// become available, and each of them is fitted on the training rows alone.
/// <para>
/// A moment is never divided: every row of one moment lands in the part its first row does, so what happened
/// at one time is on one side of the line or the other. Rows are placed in the order of their time and then
/// of their keys, so the same rows are divided the same way whatever order they arrive in.
/// </para>
/// <para>
/// A gap keeps the last moments of every part apart — before each line and at the end — for an answer read
/// from later rows: without one, the last training rows learn their answers from the rows a model is measured
/// on. The rows in the gap are fitted on by nothing and handed to nothing.
/// </para>
/// </remarks>
public sealed record SplitByTimeStep : ISplitStep, IDividesInTime, IPipelineStep<SplitByTimeStep>, IDescribesColumns
{
    private static readonly ColumnParameter ColumnKey = new(
        "column", "The column that says when a row happened.", "when", ColumnKinds.Ordered);

    private static readonly SplitSharesParameter SharesKey = new();

    private static readonly WholeNumberParameter GapKey = new(
        "gap", "How many of the last moments of every part are kept apart, fitted on by nothing and handed to nothing: at least as many as the rows an answer reads ahead. Left out, none.",
        0)
    {
        AtLeast = 0,
        LeftOut = 0,
    };

    /// <summary>Declares a split in time, by shares that together make a whole.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="shares">How much goes to training, validation, test and predicting.</param>
    /// <exception cref="ArgumentException">The column has no name, or the shares do not make a whole.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share: nothing, or more than everything.</exception>
    public SplitByTimeStep(string column, SplitShares shares)
        : this(column, shares, 0)
    {
    }

    /// <summary>Declares a split in time that keeps the last moments of every part apart.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="shares">How much goes to training, validation, test and predicting.</param>
    /// <param name="gap">How many of the last moments of every part are kept apart; none for no gap.</param>
    /// <exception cref="ArgumentException">The column has no name, or the shares do not make a whole.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share, or the gap is below nothing.</exception>
    public SplitByTimeStep(string column, SplitShares shares, int gap)
    {
        Column = ColumnKey.Require(column);
        Shares = SharesKey.Require(shares);
        Gap = GapKey.Require(gap);
    }

    /// <summary>Declares a split in time whose cut between training and validation is moved to one of several places.</summary>
    /// <param name="column">The column that says when a row happened.</param>
    /// <param name="shares">How much goes to training and test; a validation share, which the origin has no use for, only adds to the rows that are cut.</param>
    /// <param name="gap">How many of the last moments of training and of validation are kept apart; none for no gap.</param>
    /// <param name="origin">Which place the cut stands at.</param>
    /// <exception cref="ArgumentException">The column has no name, or the shares do not make a whole.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A share is not a share, or the gap is below nothing.</exception>
    public SplitByTimeStep(string column, SplitShares shares, int gap, Origin origin)
        : this(column, shares, gap)
    {
        Origin = origin;
    }

    /// <inheritdoc />
    public static StepParameters<SplitByTimeStep> Parameters { get; } = new StepParameters<SplitByTimeStep>()
        .With(ColumnKey, step => step.Column)
        .With(SharesKey, step => step.Shares)
        .With(GapKey, step => step.Gap)
        .With(Places.OriginsKey, step => step.Origin?.Origins ?? 0)
        .With(Places.OriginKey, step => step.Origin?.Index ?? -1);

    /// <summary>The column that says when a row happened.</summary>
    public string Column { get; }

    /// <summary>Which place the cut between training and validation stands at; nothing when the rows are cut once, as the shares say.</summary>
    public Origin? Origin { get; }

    /// <summary>How much goes to training, validation, test and predicting.</summary>
    public SplitShares Shares { get; }

    /// <summary>How many of the last moments of every part are kept apart.</summary>
    public int Gap { get; }

    /// <inheritdoc />
    /// <exception cref="InvalidOperationException">A row has no time, or its time is not a number.</exception>
    public Part[] Assign(Table table)
    {
        ArgumentNullException.ThrowIfNull(table);

        // A row with no time cannot be placed in a split by time, and guessing where it belongs is how a row
        // from next year ends up in the training data.
        var when = table.RowOrderBy(Column);
        var order = Enumerable.Range(0, table.RowCount).ToArray();

        Array.Sort(order, (one, other) =>
        {
            var compared = when(one, other);

            return compared != 0 ? compared : table.Identities[one].Key.CompareTo(table.Identities[other].Key);
        });

        var parts = Shares.Over(table.RowCount).Placed(order);

        bool SameMoment(int one, int other) => when(one, other) == 0;

        parts.KeptTogether(order, SameMoment);

        if (Origin is { } place)
        {
            // The rows that learn in the order of their time, cut into one block more than there are origins: the blocks up to the
            // origin are training, the next is validation, and the rows after it are fitted on by nothing.
            var learning = parts.LearningRows(order);
            var blocks = learning.Pieces(place.Pieces, SameMoment);

            for (var at = 0; at < learning.Length; at++)
            {
                parts[learning[at]] = blocks[at] <= place.Index ? Part.Train : blocks[at] == place.Index + 1 ? Part.Validation : Part.Gap;
            }
        }

        parts.Gapped(order, Gap, SameMoment);

        // A gap wider than a part takes the whole of it, and a model with nothing to learn from, or nothing to be
        // measured on, is a run that should stop rather than succeed.
        ThrowIfTheGapTookAll(parts, Part.Train, "learn from");
        ThrowIfTheGapTookAll(parts, Part.Test, "measure on");

        return parts;
    }

    private void ThrowIfTheGapTookAll(Part[] parts, Part part, string purpose)
    {
        if (Gap > 0 && !parts.Contains(part))
        {
            throw new InvalidOperationException(string.Create(
                CultureInfo.InvariantCulture,
                $"A gap of {Gap} moments takes every row of {part.Word()}, and leaves nothing to {purpose}. Keep fewer moments apart, or divide more rows."));
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Where each part starts and ends, in the column it was divided by: a model trained on one stretch of
    /// time and measured on the next can say which stretches they were.
    /// </remarks>
    public void Describe(Table table, IReadOnlyList<Part> parts, FittedStepValues seen)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(parts);
        ArgumentNullException.ThrowIfNull(seen);

        var column = table[Column];
        var when = Comparer<int>.Create(table.RowOrderBy(Column));

        foreach (var part in Part.Dealt)
        {
            var rows = Enumerable.Range(0, table.RowCount).Where(row => parts[row] == part).Order(when).ToArray();

            if (rows.Length > 0)
            {
                seen.Learned($"moments.{part.Word()}", [Moment(column, rows[0]), Moment(column, rows[^1])]);
            }
        }
    }

    /// <inheritdoc />
    public ColumnState After(ColumnState before) => before;

    // A moment is written the one way that reads the same everywhere; a number as its shortest exact form.
    private static string Moment(IColumn column, int row) =>
        column is Column<DateTime> moments
            ? moments[row]!.Value.ToString("o", CultureInfo.InvariantCulture)
            : column.TextAt(row)!;

    /// <inheritdoc />
    public static string Name => "split.byTime";

    /// <inheritdoc />
    public static string Purpose => "Divides the rows by when they happened: the earliest to learn from, the latest to be measured on.";

    /// <inheritdoc />
    /// <remarks>The second version keeps a moment whole and places rows by what they say, not where they stand.</remarks>
    public static int Since => 2;

    /// <inheritdoc />
    public string Verb => Name;

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    /// <exception cref="FormatException">A parameter is missing or is of the wrong kind.</exception>
    public static SplitByTimeStep ReadFrom(JsonElement element) =>
        Places.ReadFrom(element) is { } placed
            ? new(ColumnKey.Read(element), SharesKey.Read(element), GapKey.Read(element), placed)
            : new(ColumnKey.Read(element), SharesKey.Read(element), GapKey.Read(element));
}
