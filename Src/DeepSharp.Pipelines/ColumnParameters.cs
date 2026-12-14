// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>A parameter naming a column the step reads.</summary>
/// <remarks>
/// A name, said to be a column so that a form can offer the columns there are rather than an empty box,
/// and so that a column the source does not have is found before anything runs.
/// </remarks>
public sealed class ColumnParameter : StringParameter
{
    /// <summary>A column the step needs.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    public ColumnParameter(string key, string description, string example, IReadOnlyList<ColumnKind> accepts)
        : base(key, description, example, optional: false) =>
        Accepts = accepts;

    /// <summary>A column the step can do without.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means, and what leaving it out means.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    /// <remarks>
    /// Left out, it names no column: the empty name, which no column can have, so it never stands for one. Nothing is
    /// written for it, nothing is read, and a new block starts without it — which is why it has no example to start with.
    /// </remarks>
    public ColumnParameter(string key, string description, IReadOnlyList<ColumnKind> accepts)
        : base(key, description, string.Empty, optional: true) =>
        Accepts = accepts;

    /// <summary>A column the step reads, said with whether the step can do without it.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value, when the step needs the column.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    /// <param name="optional">Whether the step can do without it.</param>
    [Obsolete("Use ColumnParameter(key, description, example, accepts) for a column the step needs, and ColumnParameter(key, description, accepts) for one it can do without.")]
    public ColumnParameter(string key, string description, string example, IReadOnlyList<ColumnKind> accepts, bool optional = false)
        : base(key, description, example, optional) =>
        Accepts = accepts;

    /// <summary>The kinds of column the step can work on.</summary>
    public IReadOnlyList<ColumnKind> Accepts { get; }

    /// <summary>The column, under 'column', that says when a row happened: what a split in time divides the rows by.</summary>
    internal static ColumnParameter When(IReadOnlyList<ColumnKind> accepts) => new("column", "The column that says when a row happened.", "when", accepts);

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }

    /// <inheritdoc />
    internal override IEnumerable<ColumnRead> ReadsIn(string value) =>
        string.IsNullOrEmpty(value) ? [] : [new ColumnRead(value, Accepts)];
}

/// <summary>A parameter naming a column the step makes.</summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
/// <param name="optional">Whether a file may leave it out, in which case the step decides the name itself.</param>
public sealed class NewColumnParameter(string key, string description, string example, bool optional = false)
    : StepParameter<string?>(key, description, example)
{
    /// <summary>A column the step makes only when a file names it.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means, and what leaving it out means.</param>
    /// <remarks>
    /// Left out, the step makes no such column: nothing is written for it, nothing is read, and a new block starts without
    /// it — which is why it has no example to start with.
    /// </remarks>
    public NewColumnParameter(string key, string description)
        : this(key, description, null!, optional: true)
    {
    }

    /// <summary>Whether a file may leave it out.</summary>
    public bool Optional { get; } = optional;

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <inheritdoc />
    public override string? Read(JsonElement step) =>
        Optional && !step.TryGetProperty(Key, out _) ? null : step.RequiredString(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for a name a file may leave out and was not given, which is what leaving it out means.</remarks>
    public override void Write(Utf8JsonWriter writer, string? value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (Optional && value is null)
        {
            return;
        }

        writer.WriteString(Key, value);
    }

    /// <inheritdoc />
    /// <remarks>An optional name left empty is left to the step, which is what leaving it out of a file means too.</remarks>
    public override string? Require(string? value) =>
        Optional && string.IsNullOrWhiteSpace(value) ? null : Required(value);

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter naming several columns.</summary>
public sealed class ColumnsParameter : StepParameter<IReadOnlyList<string>>
{
    /// <summary>Columns the step reads: at least one, each named once, unless said otherwise.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    public ColumnsParameter(string key, string description, IReadOnlyList<string> example, IReadOnlyList<ColumnKind> accepts)
        : base(key, description, example) =>
        Accepts = accepts;

    /// <summary>Columns the step reads, said with whether none may be named and whether one may stand in several places.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    /// <param name="optional">Whether none may be named.</param>
    /// <param name="repeatable">Whether one column may stand in more than one place.</param>
    [Obsolete("Use ColumnsParameter(key, description, example, accepts) with { Optional = …, Repeatable = … }.")]
    public ColumnsParameter(
        string key, string description, IReadOnlyList<string> example, IReadOnlyList<ColumnKind> accepts, bool optional = false, bool repeatable = false)
        : this(key, description, example, accepts)
    {
        Optional = optional;
        Repeatable = repeatable;
    }

    /// <summary>The kinds of column the step can work on.</summary>
    public IReadOnlyList<ColumnKind> Accepts { get; }

    /// <summary>
    /// Whether none may be named, in which case the step decides — every column, say. None named is written as the key
    /// left out.
    /// </summary>
    public bool Optional { get; init; }

    /// <summary>
    /// Whether one column may stand in more than one place: when each place is a role of its own, as an indicator's high,
    /// low and close are. Otherwise the list is a set of columns, and a column is named in it once.
    /// </summary>
    public bool Repeatable { get; init; }

    /// <summary>
    /// The fewest columns it names, when that is more than one: an answer held in several columns names two at least, since
    /// an answer held in one is a target. Nothing for one at least, or none when <see cref="Optional"/>.
    /// </summary>
    public int? AtLeast { get; init; }

    /// <summary>Why fewer than <see cref="AtLeast"/> are refused, when it says more than what the columns mean.</summary>
    internal string? Fewer { get; init; }

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <summary>The columns of one answer that several columns hold: two at least, each named once, each holding numbers.</summary>
    /// <param name="description">What they mean.</param>
    /// <param name="example">An example of the value.</param>
    /// <returns>The parameter every output of several columns names its columns with, under 'columns'.</returns>
    internal static ColumnsParameter OfOneAnswer(string description, IReadOnlyList<string> example) =>
        new("columns", description, example, ColumnKinds.Numbers)
        {
            AtLeast = 2,
            Fewer = "an answer held in one column is a target.",
        };

    /// <inheritdoc />
    public override IReadOnlyList<string> Read(JsonElement step)
    {
        if (Optional && !step.TryGetProperty(Key, out _))
        {
            return [];
        }

        if (!step.TryGetProperty(Key, out var list) || list.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException($"The step holds a '{Key}' list.");
        }

        return [.. list.EnumerateArray().Select(item => item.ValueKind == JsonValueKind.String
            ? item.GetString()!
            : throw new FormatException($"Every entry in '{Key}' is the name of a column."))];
    }

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, IReadOnlyList<string> value)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        if (Optional && value.Count == 0)
        {
            return;
        }

        writer.WriteStartArray(Key);

        foreach (var column in value)
        {
            writer.WriteStringValue(column);
        }

        writer.WriteEndArray();
    }

    /// <inheritdoc />
    public override IReadOnlyList<string> Require(IReadOnlyList<string> value)
    {
        ArgumentNullException.ThrowIfNull(value);

        if (value.Count == 0 && !Optional)
        {
            throw new ArgumentException($"'{Key}' names at least one column: {Description}", Key);
        }

        if (AtLeast is { } least && value.Count < least)
        {
            throw new ArgumentException($"'{Key}' names at least {Counted(least)} columns: {Fewer ?? Description}", Key);
        }

        var named = new HashSet<string>(StringComparer.Ordinal);

        foreach (var column in value)
        {
            Required(column);

            // A set that names a column twice says nothing more the second time, and a step leaving it out would
            // find it gone by then.
            if (!named.Add(column) && !Repeatable)
            {
                throw new ArgumentException($"'{Key}' names '{column}' twice; name each column once.", Key);
            }
        }

        return value.Valued();
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }

    /// <inheritdoc />
    private protected override bool Same(IReadOnlyList<string> one, IReadOnlyList<string> other) =>
        one.SequenceEqual(other, StringComparer.Ordinal);

    private static readonly string[] CountWords = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

    // A count as a refusal says it: in words up to ten, as a person writes it, and in figures above.
    private static string Counted(int count) =>
        count is >= 0 and <= 10
            ? CountWords[count]
            : count.ToString(CultureInfo.InvariantCulture);

    /// <inheritdoc />
    /// <remarks>A column named in several places — the roles of an indicator — is one column read.</remarks>
    internal override IEnumerable<ColumnRead> ReadsIn(IReadOnlyList<string> value) =>
        value.Distinct(StringComparer.Ordinal).Select(column => new ColumnRead(column, Accepts));
}
