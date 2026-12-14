// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>
/// A step that puts the rows in an order, learning nothing.
/// </summary>
/// <remarks>
/// The order a file or a query hands rows over in is an accident: a database returns them in whatever order it
/// likes unless it is told, and a file exported the other way round is the same data. A step that reads rows
/// in their order — a moving average, a warm-up at the start, a gap filled with the value before it — has to
/// read an order somebody declared, so declaring it is a step of its own, above the split, at most once.
/// </remarks>
public interface IOrdersRows : IActsInAWalk
{
    /// <summary>The order the rows are to stand in.</summary>
    /// <param name="table">The data as it stands.</param>
    /// <returns>The rows as they are now, in the order they are to stand: every row, once.</returns>
    IReadOnlyList<int> RowOrder(Table table);

    /// <summary>The columns the rows are put in order by, the one that decides first first, when the step says.</summary>
    /// <remarks>Nothing, unless the step orders by columns; a step that reads rows ahead needs to know which.</remarks>
    IReadOnlyList<string> OrderedBy => [];

    /// <inheritdoc />
    void IActsInAWalk.ActOn(Walk walk) => walk.Reorder(RowOrder(walk.Table));
}

/// <summary>
/// A step whose value for a row is read from rows after it, in the declared order.
/// </summary>
/// <remarks>
/// Only an output may: a feature that knows the future is a leak in mathematical dress. And an output may only
/// across a split in time that keeps a gap at least as wide as how far it reads, the rows ordered by the column the
/// split divides by, or the last rows a model learns from read their answers from the rows it is measured on.
/// </remarks>
public interface IReadsRowsAhead : IReadsRowOrder
{
    /// <summary>How many rows later the value is read.</summary>
    int Ahead { get; }
}

/// <summary>
/// A step whose value for a row depends on the rows before it.
/// </summary>
/// <remarks>
/// It says so, and a declaration then refuses it unless the rows were put in order above it: without a
/// declared order, the rows before are whichever the file happened to put there.
/// </remarks>
public interface IReadsRowOrder : IPipelineStep
{
}

/// <summary>
/// A step whose value for a row is the mean, or the carried-forward value, of a column over rows the declared order
/// calls earlier than it.
/// </summary>
/// <remarks>
/// An answer an output already made from rows ahead already holds a value from later than the row it stands on —
/// a history, or any step like it, reading that column as its own value reads that later value back in, through
/// every earlier row that holds it, however many rows stand between.
/// </remarks>
public interface IReadsAnEarlierValue : IPipelineStep
{
    /// <summary>The column whose earlier rows are read.</summary>
    string Value { get; }
}

/// <summary>
/// A step that reads the earlier rows of several columns as one value: the bins of a histogram.
/// </summary>
/// <remarks>
/// Every column it reads is held to what <see cref="IReadsAnEarlierValue"/> says of one: none may be an answer an output made
/// from rows ahead. A histogram an answer is read inside the step that reads it, and never as a column made from the answer
/// beforehand, which a row would hold its own answer in.
/// </remarks>
public interface IReadsEarlierValues : IReadsAnEarlierValue
{
    /// <summary>Every column whose earlier rows are read, <see cref="IReadsAnEarlierValue.Value"/> first.</summary>
    IReadOnlyList<string> Values { get; }
}

/// <summary>
/// A split that divides the rows by one of their columns.
/// </summary>
/// <remarks>
/// What a view needs to know of the split: the column the rows are divided by, which is no feature a person picks by
/// default. A split by when the rows happened says more, and is <see cref="IDividesInTime"/>.
/// </remarks>
public interface IDividesByAColumn : IPipelineStep
{
    /// <summary>The column the rows are divided by.</summary>
    string Column { get; }
}

/// <summary>
/// A split that divides the rows by when they happened into parts that are each one run of time, and keeps a gap between them.
/// </summary>
/// <remarks>
/// What a step reading rows ahead, or reading the rows before a row, needs to know of the split above it: the column it
/// divides by, which the rows are to be ordered by alone, and how many moments it keeps apart at the end of every part. A
/// split that deals blocks of time at random divides by a moment too, but its parts are not runs, so it is only
/// <see cref="IDividesByAColumn"/>.
/// </remarks>
public interface IDividesInTime : IDividesByAColumn
{
    /// <summary>How many of the last moments of every part are kept apart.</summary>
    int Gap { get; }
}

/// <summary>
/// Puts the rows in order by one or more columns, smallest first.
/// </summary>
/// <remarks>
/// Smallest first only, because the steps that read an order look backwards: the rows before a row are the
/// ones that came earlier. The first column decides, the next one decides between rows the first calls equal,
/// and so on; a row with no value in a key, or a key that is not a number, has no place in the order and is
/// refused, and so are two rows every key calls equal — nothing then says which came first, and taking
/// whichever the file put first would be the accident this step exists to end.
/// </remarks>
public sealed record OrderByStep : IPipelineStep<OrderByStep>, IOrdersRows, IDescribesColumns
{
    private static readonly ColumnsParameter ColumnsKey = new(
        "columns", "The columns the rows are put in order by: the first decides, each next one decides between rows the ones before call equal.",
        ["when"], ColumnKinds.Ordered);

    /// <summary>Declares the order the rows stand in.</summary>
    /// <param name="columns">The columns to order by, the one that decides first first.</param>
    /// <exception cref="ArgumentException">There are none, one has no name, or one is named twice.</exception>
    public OrderByStep(IEnumerable<string> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);

        Columns = ColumnsKey.Require([.. columns]);
    }

    /// <summary>The columns the rows are put in order by.</summary>
    public IReadOnlyList<string> Columns { get; }

    /// <inheritdoc />
    public IReadOnlyList<string> OrderedBy => Columns;

    /// <inheritdoc />
    public static string Name => "order.by";

    /// <inheritdoc />
    public static string Purpose => "Puts the rows in order by one or more columns, smallest first, for the steps that read the rows before a row.";

    /// <inheritdoc />
    public static int Since => 2;

    /// <inheritdoc />
    public static StepParameters<OrderByStep> Parameters { get; } =
        new StepParameters<OrderByStep>().With(ColumnsKey, step => step.Columns);

    /// <inheritdoc />
    public string Verb => Name;

    /// <inheritdoc />
    public ColumnState After(ColumnState before) => before;

    /// <inheritdoc />
    /// <exception cref="InvalidOperationException">A key is a gap or not a number, or two rows are equal on every key.</exception>
    public IReadOnlyList<int> RowOrder(Table table)
    {
        ArgumentNullException.ThrowIfNull(table);

        var keys = Columns.Select(table.RowOrderBy).ToArray();
        var order = Enumerable.Range(0, table.RowCount).ToArray();

        Array.Sort(order, (one, other) => Compare(keys, one, other));

        for (var at = 1; at < order.Length; at++)
        {
            if (Compare(keys, order[at - 1], order[at]) == 0)
            {
                var first = Math.Min(order[at - 1], order[at]);
                var second = Math.Max(order[at - 1], order[at]);

                throw new InvalidOperationException(
                    $"Rows {table.Identities[first].Number} and {table.Identities[second].Number} are the same in "
                    + $"{string.Join(" and ", Columns.Select(column => $"'{column}'"))}, so nothing says which came first. "
                    + "Order by another column as well, one that tells them apart.");
            }
        }

        return order;
    }

    /// <summary>Reads this step back out of a file.</summary>
    /// <param name="element">The JSON object the step was written as.</param>
    /// <returns>The step the file describes.</returns>
    public static OrderByStep ReadFrom(JsonElement element) => new(ColumnsKey.Read(element));

    private static int Compare(Comparison<int>[] keys, int one, int other)
    {
        foreach (var key in keys)
        {
            var compared = key(one, other);

            if (compared != 0)
            {
                return compared;
            }
        }

        return 0;
    }
}

/// <summary>
/// What a declared order says of itself.
/// </summary>
internal static class OrderingExtensions
{
    extension(IOrdersRows? order)
    {
        /// <summary>Whether the rows are put in order by one column and no other.</summary>
        /// <param name="column">The column.</param>
        /// <returns>
        /// <see langword="true"/> when the order names that column and nothing else; no order, or one by more columns or by
        /// others, says nothing of it. The rows after a row are the ones that came after it only then.
        /// </returns>
        public bool StandsByAlone(string column) => order?.OrderedBy is [var only] && only == column;

        /// <summary>Whether an order is declared, and by something other than the one column alone.</summary>
        /// <param name="column">The column.</param>
        /// <returns><see langword="true"/> when an order is declared that is not by that column alone; no order says nothing.</returns>
        public bool StandsApartFrom(string column) => order is not null && !order.StandsByAlone(column);
    }
}
