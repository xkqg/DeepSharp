// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

/// <summary>
/// One row as it was read, before any step changed it: what a way back reads when the number alone cannot say
/// where it came from.
/// </summary>
/// <remarks>
/// A share per bird comes back as a count only by the birds of its own row, and a return comes back as a price only
/// by the price it was made from. Only what a way back names is kept as it was read: the column each answer comes
/// back to, and every column a step on the way reads.
/// </remarks>
public readonly record struct RowAsRead
{
    private readonly ColumnsAsRead? _columns;

    /// <summary>A row of the columns kept as they were read.</summary>
    /// <param name="columns">The columns.</param>
    /// <param name="readAt">The row's place among the rows as they were read.</param>
    internal RowAsRead(ColumnsAsRead columns, int readAt)
    {
        _columns = columns;
        ReadAt = readAt;
    }

    /// <summary>The row's place among the rows as they were read, counting from nought.</summary>
    public int ReadAt { get; }

    /// <summary>A column's value in this row as it was read.</summary>
    /// <param name="column">The column's name.</param>
    /// <returns>The value, or nothing where the row held a gap.</returns>
    /// <exception cref="InvalidOperationException">The column is not kept as it was read: no way back names it.</exception>
    public double? this[string column] => _columns is { } columns && columns.Holds(column)
        ? columns.At(column, ReadAt)
        : throw new InvalidOperationException(
            $"'{column}' is not kept as it was read. A way back reads from the row only the columns its steps name, "
            + "and the column its answer comes back to.");

    /// <summary>The value of the correction's key in this row as it was read; nothing for a gap.</summary>
    internal string? Key => _columns!.KeyAt(ReadAt);

    /// <summary>The row's place in the correction's order, as it was read.</summary>
    internal double[] Place => _columns!.PlaceAt(ReadAt);
}

/// <summary>
/// The columns the ways back of a declaration need, as the rows were read into them.
/// </summary>
/// <remarks>
/// Kept once, where the rows are read, for every answer at once: the run's check, predictions put back for a part,
/// and predictions put back for served rows all read the same columns the same way. A declared correction's key and order
/// are kept here too, so it reads every row as it was read, wherever the row is answered.
/// </remarks>
internal sealed class ColumnsAsRead
{
    private readonly Dictionary<string, double?[]> _columns;
    private readonly string?[] _keys;
    private readonly double[][] _places;

    private ColumnsAsRead(Dictionary<string, double?[]> columns, string?[] keys, double[][] places)
    {
        _columns = columns;
        _keys = keys;
        _places = places;
    }

    /// <summary>Nothing kept: before the rows are read, or for a pipeline no run left anything with.</summary>
    public static ColumnsAsRead None { get; } = new([], [], []);

    /// <summary>Keeps, from the rows as they were read, the columns the declaration's ways back need.</summary>
    /// <param name="declaration">The declaration.</param>
    /// <param name="table">The rows as they were read into columns, before any step changed them.</param>
    /// <returns>Those of them that hold numbers: words and moments have no arithmetic to come back through.</returns>
    public static ColumnsAsRead Of(PipelineDeclaration declaration, Table table)
    {
        var columns = new Dictionary<string, double?[]>(StringComparer.Ordinal);

        foreach (var name in UndoChain.ReadBy(declaration))
        {
            if (table.Has(name) && ColumnKinds.Numbers.Contains(table[name].Kind))
            {
                columns[name] = table.NumbersOf(name);
            }
        }

        return declaration.Correction is { } correction
            ? new ColumnsAsRead(columns, [.. Enumerable.Range(0, table.RowCount).Select(table[correction.Key].TextAt)], table.PlacesBy(correction.OrderBy))
            : new ColumnsAsRead(columns, [], []);
    }

    /// <summary>The correction's key in one row as it was read.</summary>
    /// <param name="readAt">The row's place among the rows as they were read.</param>
    /// <returns>The key, or nothing where the row held a gap.</returns>
    public string? KeyAt(int readAt) => _keys[readAt];

    /// <summary>One row's place in the correction's order as it was read.</summary>
    /// <param name="readAt">The row's place among the rows as they were read.</param>
    /// <returns>The place, a number for each order column.</returns>
    public double[] PlaceAt(int readAt) => _places[readAt];

    /// <summary>Whether a column is kept.</summary>
    /// <param name="column">The column's name.</param>
    /// <returns><see langword="true"/> when it is.</returns>
    public bool Holds(string column) => _columns.ContainsKey(column);

    /// <summary>A kept column's value in one row as it was read.</summary>
    /// <param name="column">The column's name.</param>
    /// <param name="readAt">The row's place among the rows as they were read.</param>
    /// <returns>The value, or nothing where the row held a gap.</returns>
    public double? At(string column, int readAt) => _columns[column][readAt];
}

/// <summary>A step on a way back, where it stands, and what it learned.</summary>
/// <param name="At">The step's place in the declaration: a run takes it for every learner.</param>
/// <param name="Step">The step.</param>
/// <param name="Fitted">What it learned, when it learned anything.</param>
internal readonly record struct UndoLink(int At, IUndoesItself Step, FittedStepValues? Fitted);

/// <summary>
/// A step that can put a value back the way it found it.
/// </summary>
/// <remarks>
/// For the answer, and only really for the answer. Scale what a model predicts and its predictions come
/// back scaled: an error of 0.03 means nothing until it is 0.03 of something, and a report in scaled units
/// flatters every model equally. So the way back is part of the saved pipeline rather than a sum somebody
/// does by hand afterwards.
/// <para>
/// The way back follows a column up the steps: a step that undoes it is undone, and the way back goes on with
/// the column the step made it from. Most steps change a column in place and need nothing but the number; a step
/// that made a column from another says which, and a step that needs the row the number belongs to reads it.
/// </para>
/// </remarks>
public interface IUndoesItself : IPipelineStep
{
    /// <summary>The column this step leaves behind.</summary>
    string Produces { get; }

    /// <summary>Puts one value back into the units this step found it in.</summary>
    /// <param name="value">The value as this step left it.</param>
    /// <param name="fitted">What this step learned, when it learned anything.</param>
    /// <returns>The value in the units of the column before this step touched it.</returns>
    double Undo(double value, FittedStepValues? fitted);

    /// <summary>Whether undoing this step is on the way back of a column.</summary>
    /// <param name="column">The column the way back follows.</param>
    /// <returns><see langword="true"/> when this step left that column as it is: the column it produces, unless it says otherwise.</returns>
    bool Undoes(string column) => column == Produces;

    /// <summary>The column a value of a column this step undoes was made from, which the way back goes on to.</summary>
    /// <param name="column">A column this step undoes.</param>
    /// <returns>The same column, unless this step made it from another.</returns>
    string From(string column) => column;

    /// <summary>Puts one value back into the units this step found it in, with the row it belongs to as it was read.</summary>
    /// <param name="value">The value as this step left it.</param>
    /// <param name="fitted">What this step learned, when it learned anything.</param>
    /// <param name="row">
    /// The row the value belongs to, as it was read: the columns this step reads, and the column the answer comes
    /// back to.
    /// </param>
    /// <returns>The value in the units of the column before this step touched it.</returns>
    /// <remarks>
    /// The same as without the row, for a step whose way back is the number alone. A step that needs its row — a
    /// share of the birds in it, a return on the price in it — undoes here, and refuses without the row.
    /// </remarks>
    double Undo(double value, FittedStepValues? fitted, RowAsRead row) => Undo(value, fitted);
}

/// <summary>
/// The way back for one answer: every step that changed it, the last one first, and the column as read it comes
/// back to.
/// </summary>
/// <remarks>
/// Walked from the last step up. A step that undoes the column being followed is undone, and the way back goes on
/// with the column that step made it from, so an answer made into a new column comes back through whatever was done
/// to the column it was made from. Worked out here and nowhere else: putting predictions back, the run's check, and
/// what is kept as it was read all ask it.
/// </remarks>
internal sealed class UndoChain
{
    private static readonly IReadOnlyDictionary<int, FittedStepValues> NothingLearned = new Dictionary<int, FittedStepValues>();

    private UndoChain(string end, IReadOnlyList<UndoLink> links)
    {
        End = end;
        Links = links;
        Ahead = links.Sum(link => link.Step is IReadsRowsAhead ahead ? ahead.Ahead : 0);
    }

    /// <summary>The column as read that the way back comes back to.</summary>
    public string End { get; }

    /// <summary>The steps to undo, the last one first.</summary>
    public IReadOnlyList<UndoLink> Links { get; }

    /// <summary>How many rows later the value it comes back to stands: nought, unless the answer was read ahead.</summary>
    public int Ahead { get; }

    /// <summary>The way back for one answer.</summary>
    /// <param name="declaration">The declaration.</param>
    /// <param name="fitted">What each step learned, by its place.</param>
    /// <param name="answer">The answer column.</param>
    /// <returns>Its way back.</returns>
    public static UndoChain For(PipelineDeclaration declaration, IReadOnlyDictionary<int, FittedStepValues> fitted, string answer)
    {
        var followed = answer;
        var links = new List<UndoLink>();

        for (var at = declaration.Steps.Count - 1; at >= 0; at--)
        {
            if (declaration.Steps[at] is IUndoesItself step && step.Undoes(followed))
            {
                links.Add(new UndoLink(at, step, fitted.GetValueOrDefault(at)));
                followed = step.From(followed);
            }
        }

        return new UndoChain(followed, links);
    }

    /// <summary>The way back for one answer, by the steps alone.</summary>
    /// <param name="declaration">The declaration.</param>
    /// <param name="answer">The answer column.</param>
    /// <returns>Its way back, with nothing learned.</returns>
    public static UndoChain For(PipelineDeclaration declaration, string answer) => For(declaration, NothingLearned, answer);

    /// <summary>Every column the ways back of a declaration's answers need as it was read.</summary>
    /// <param name="declaration">The declaration.</param>
    /// <returns>The column each answer comes back to, and every column a step on the way reads, each once.</returns>
    public static IEnumerable<string> ReadBy(PipelineDeclaration declaration) =>
        (declaration.Output?.Answers ?? [])
            .Select(answer => For(declaration, answer))
            .SelectMany(chain => chain.Links.SelectMany(link => link.Step.ColumnsRead.Select(read => read.Column)).Prepend(chain.End))
            .Distinct(StringComparer.Ordinal);

    /// <summary>One value back, by the steps alone.</summary>
    /// <param name="value">The value as the last step left it.</param>
    /// <returns>The value in the units of the column the way back comes back to.</returns>
    public double Back(double value) => Links.Aggregate(value, (each, link) => link.Step.Undo(each, link.Fitted));

    /// <summary>One value back, with the row it belongs to as it was read.</summary>
    /// <param name="value">The value as the last step left it.</param>
    /// <param name="row">The row it belongs to.</param>
    /// <returns>The value in the units of the column the way back comes back to.</returns>
    public double Back(double value, RowAsRead row) => Links.Aggregate(value, (each, link) => link.Step.Undo(each, link.Fitted, row));
}
