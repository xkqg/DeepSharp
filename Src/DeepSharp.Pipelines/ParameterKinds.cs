// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>A parameter holding words: a description, a name that is not a column.</summary>
public sealed class TextParameter : StepParameter<string>
{
    /// <summary>Words a step needs.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    public TextParameter(string key, string description, string example)
        : this(key, description, example, optional: false)
    {
    }

    /// <summary>Words a step needs, or can do without.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value, when the step needs the words.</param>
    /// <param name="optional">
    /// Whether the step can do without them — which sheet of a workbook, when the first will do. Left out, they are the
    /// empty text: nothing is written for them, nothing is read, and a new block starts without them.
    /// </param>
    public TextParameter(string key, string description, string example, bool optional)
        : base(key, description, optional ? string.Empty : example) =>
        Optional = optional;

    /// <summary>Whether the step can do without the words.</summary>
    public bool Optional { get; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <inheritdoc />
    public override string Read(JsonElement step) =>
        Optional && !step.TryGetProperty(Key, out _) ? string.Empty : step.RequiredString(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for words a step can do without and was not given.</remarks>
    public override void Write(Utf8JsonWriter writer, string value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (Optional && string.IsNullOrEmpty(value))
        {
            return;
        }

        writer.WriteString(Key, value);
    }

    /// <inheritdoc />
    /// <remarks>Optional words of nothing but spaces are none, which is what leaving them out of a file means too.</remarks>
    public override string Require(string value) =>
        Optional && string.IsNullOrWhiteSpace(value) ? string.Empty : Required(value);

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding the path of a file the pipeline reads.</summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
/// <remarks>
/// Words, said to be a path so that whatever resolves a path — against the folder a notebook sits in, say —
/// knows which of a step's words to resolve.
/// </remarks>
public sealed class FilePathParameter(string key, string description, string example)
    : StepParameter<string>(key, description, example)
{
    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override string Read(JsonElement step) => step.RequiredString(Key);

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, string value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteString(Key, value);
    }

    /// <inheritdoc />
    public override string Require(string value) => Required(value);

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter naming a column the step reads.</summary>
/// <remarks>
/// A name, said to be a column so that a form can offer the columns there are rather than an empty box,
/// and so that a column the source does not have is found before anything runs.
/// </remarks>
public sealed class ColumnParameter : StepParameter<string>
{
    /// <summary>A column the step needs.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    public ColumnParameter(string key, string description, string example, IReadOnlyList<ColumnKind> accepts)
        : base(key, description, example) =>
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
        : base(key, description, string.Empty)
    {
        Accepts = accepts;
        Optional = true;
    }

    /// <summary>A column the step reads, said with whether the step can do without it.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value, when the step needs the column.</param>
    /// <param name="accepts">The kinds of column the step can work on.</param>
    /// <param name="optional">Whether the step can do without it.</param>
    [Obsolete("Use ColumnParameter(key, description, example, accepts) for a column the step needs, and ColumnParameter(key, description, accepts) for one it can do without.")]
    public ColumnParameter(string key, string description, string example, IReadOnlyList<ColumnKind> accepts, bool optional = false)
        : this(key, description, optional ? string.Empty : example, accepts) =>
        Optional = optional;

    /// <summary>The kinds of column the step can work on.</summary>
    public IReadOnlyList<ColumnKind> Accepts { get; }

    /// <summary>Whether the step can do without it.</summary>
    public bool Optional { get; }

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <inheritdoc />
    public override string Read(JsonElement step) =>
        Optional && !step.TryGetProperty(Key, out _) ? string.Empty : step.RequiredString(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for no column.</remarks>
    public override void Write(Utf8JsonWriter writer, string value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (Optional && string.IsNullOrEmpty(value))
        {
            return;
        }

        writer.WriteString(Key, value);
    }

    /// <inheritdoc />
    /// <remarks>An optional column left empty is no column, which is what leaving it out of a file means too.</remarks>
    public override string Require(string value) =>
        Optional && string.IsNullOrWhiteSpace(value) ? string.Empty : Required(value);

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

/// <summary>A parameter holding a number that may have a fraction.</summary>
public sealed class NumberParameter : StepParameter<double>
{
    /// <summary>A number, any finite one unless a bound or a least value is said.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    public NumberParameter(string key, string description, double example)
        : base(key, description, example)
    {
    }

    /// <summary>A number, said with the bound it has to be above and the least value it may hold.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="above">A bound the number has to be strictly above, when there is one.</param>
    /// <param name="atLeast">The least value the number may hold, when there is one.</param>
    [Obsolete("Use NumberParameter(key, description, example) with { Above = …, AtLeast = … }.")]
    public NumberParameter(string key, string description, double example, double? above = null, double? atLeast = null)
        : this(key, description, example)
    {
        Above = above;
        AtLeast = atLeast;
    }

    /// <summary>The bound the number has to be strictly above, when there is one.</summary>
    public double? Above { get; init; }

    /// <summary>The least value the number may hold, when there is one.</summary>
    public double? AtLeast { get; init; }

    /// <summary>
    /// The value a file means by leaving the key out, or nothing when the key is required. That value is never written, so
    /// a step that gained the parameter writes itself as it did before, and keeps its keys.
    /// </summary>
    public double? LeftOut { get; init; }

    /// <summary>
    /// Whether the number is a bound of the person's own column, which nothing could suggest: the lowest value a column can
    /// hold, say. A number that only settles how — how far out a step cuts — is not, and starts as its step starts it.
    /// </summary>
    internal bool IsABound { get; init; }

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => IsABound;

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => LeftOut is null ? Keys : [];

    /// <inheritdoc />
    public override double Read(JsonElement step) =>
        LeftOut is { } left && !step.TryGetProperty(Key, out _) ? left : step.RequiredNumber(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for the value leaving the key out means.</remarks>
    public override void Write(Utf8JsonWriter writer, double value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (value != LeftOut)
        {
            writer.WriteNumber(Key, value);
        }
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The number is not finite, or is not above its bound, or lies below its least value.</exception>
    public override double Require(double value) =>
        double.IsFinite(value) && (Above is not { } bound || value > bound) && (AtLeast is not { } least || value >= least)
            ? value
            : throw new ArgumentOutOfRangeException(Key, value, $"'{Key}' is {Said()}: {Description}");

    // What the number may be, in words.
    private string Said() =>
        Above is { } floor ? string.Create(CultureInfo.InvariantCulture, $"a number above {floor}")
        : AtLeast is { } least ? string.Create(CultureInfo.InvariantCulture, $"a number, {least} or more")
        : "a finite number";

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding a whole number: a seed, a limit, a period.</summary>
public sealed class WholeNumberParameter : StepParameter<int>
{
    /// <summary>A whole number a file always writes, any one unless a least value is said.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    public WholeNumberParameter(string key, string description, int example)
        : base(key, description, example)
    {
    }

    /// <summary>A whole number, said with the least value it may hold and the value leaving it out means.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="atLeast">The smallest value it may hold, when there is one.</param>
    /// <param name="leftOut">The value a file means by leaving the key out, when it may.</param>
    [Obsolete("Use WholeNumberParameter(key, description, example) with { AtLeast = …, LeftOut = … }.")]
    public WholeNumberParameter(string key, string description, int example, int? atLeast = null, int? leftOut = null)
        : this(key, description, example)
    {
        AtLeast = atLeast;
        LeftOut = leftOut;
    }

    /// <summary>The smallest value it may hold, when there is one.</summary>
    public int? AtLeast { get; init; }

    /// <summary>The only values it may hold, when they are not every whole number from the smallest up; nothing when any value above the smallest will do.</summary>
    public IReadOnlyList<int>? OneOf { get; init; }

    /// <summary>
    /// The value a file means by leaving the key out, or nothing when the key is required. That value is never written, so
    /// a step that gained the parameter writes itself as it did before, and keeps its keys.
    /// </summary>
    public int? LeftOut { get; init; }

    /// <summary>
    /// Whether a course's skeleton leaves the key out, though the step may do without it: a key whose example would decide what the
    /// person did not — a fold, which turns every split of a course into a cut of its rows — and so is said only by the
    /// person who means it.
    /// </summary>
    internal bool OnlyWhenMeant { get; init; }

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => OnlyWhenMeant;

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => LeftOut is null ? Keys : [];

    /// <inheritdoc />
    public override int Read(JsonElement step) =>
        LeftOut is { } left && !step.TryGetProperty(Key, out _) ? left : step.RequiredWholeNumber(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for the value leaving the key out means.</remarks>
    public override void Write(Utf8JsonWriter writer, int value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (value != LeftOut)
        {
            writer.WriteNumber(Key, value);
        }
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The number is below its smallest value, or is not one of the values it may hold.</exception>
    public override int Require(int value) =>
        AtLeast is { } least && value < least
            ? throw new ArgumentOutOfRangeException(Key, value, $"'{Key}' is at least {least}: {Description}")
            : OneOf is { } only && !only.Contains(value)
                ? throw new ArgumentOutOfRangeException(Key, value, $"'{Key}' is one of {string.Join(", ", only)}: {Description}")
                : value;

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding a share, from nought to one, that a file may leave out.</summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means, and what leaving it out means.</param>
/// <remarks>
/// Left out, there is none, and no number is invented to stand for it: a limit nobody set is no limit, not a
/// guess at a sensible one.
/// </remarks>
public sealed class ShareParameter(string key, string description)
    : StepParameter<double?>(key, description, null)
{
    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => [];

    /// <inheritdoc />
    public override double? Read(JsonElement step) =>
        step.TryGetProperty(Key, out _) ? step.RequiredNumber(Key) : null;

    /// <inheritdoc />
    /// <remarks>Nothing is written for a share that was left out.</remarks>
    public override void Write(Utf8JsonWriter writer, double? value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (value is { } share)
        {
            writer.WriteNumber(Key, share);
        }
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The value is not a share: below nought, above one, or not a number.</exception>
    public override double? Require(double? value) =>
        value is not { } share || (share >= 0 && share <= 1)
            ? value
            : throw new ArgumentOutOfRangeException(Key, value, $"'{Key}' is a share, from nought to one: {Description}");

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding true or false.</summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
public sealed class TrueOrFalseParameter(string key, string description, bool example)
    : StepParameter<bool>(key, description, example)
{
    /// <summary>
    /// The value a file means by leaving the key out, or nothing when the key is required. That value is never written, so
    /// a step that gained the parameter writes itself as it did before, and keeps its keys.
    /// </summary>
    public bool? LeftOut { get; init; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => LeftOut is null ? Keys : [];

    /// <inheritdoc />
    public override bool Read(JsonElement step) =>
        LeftOut is { } left && !step.TryGetProperty(Key, out _) ? left : step.RequiredBoolean(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for the value leaving the key out means.</remarks>
    public override void Write(Utf8JsonWriter writer, bool value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (value != LeftOut)
        {
            writer.WriteBoolean(Key, value);
        }
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding one of a named set of words.</summary>
/// <typeparam name="TEnum">The set of words.</typeparam>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
public sealed class OneOfParameter<TEnum>(string key, string description, TEnum example)
    : StepParameter<TEnum>(key, description, example)
    where TEnum : struct, Enum
{
    /// <summary>The words it may hold, as they are written.</summary>
    public IReadOnlyList<string> Choices => Vocabulary<TEnum>.Words;

    /// <summary>
    /// The word a file means by leaving the key out, or nothing when the key is required. That word is never written, so a
    /// step that gained the parameter writes itself as it did before, and keeps its keys.
    /// </summary>
    public TEnum? LeftOut { get; init; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => LeftOut is null ? Keys : [];

    /// <inheritdoc />
    /// <remarks>One of the words, in whatever case it was typed, and nothing else.</remarks>
    public override TEnum Read(JsonElement step) =>
        LeftOut is { } left && !step.TryGetProperty(Key, out _) ? left : Vocabulary<TEnum>.Read(step.RequiredString(Key), Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for the word leaving the key out means.</remarks>
    public override void Write(Utf8JsonWriter writer, TEnum value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        var word = Vocabulary<TEnum>.WordFor(value, Key);

        if (LeftOut is not { } left || !EqualityComparer<TEnum>.Default.Equals(value, left))
        {
            writer.WriteString(Key, word);
        }
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentOutOfRangeException">The value is none of the words: a number cast to the set.</exception>
    public override TEnum Require(TEnum value)
    {
        Vocabulary<TEnum>.WordFor(value, Key);

        return value;
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding several of a named set of words, or of some of them.</summary>
/// <typeparam name="TEnum">The set of words.</typeparam>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
public sealed class SeveralOfParameter<TEnum>(string key, string description, IReadOnlyList<TEnum> example)
    : StepParameter<IReadOnlyList<TEnum>>(key, description, example)
    where TEnum : struct, Enum
{
    // The words of the set it may hold, in the set's order, and as they are written; nothing when it may hold them all.
    private readonly TEnum[]? _only;
    private readonly IReadOnlyList<string>? _words;

    /// <summary>A parameter holding several of some of a named set of words.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="only">The words of the set it may hold; the others are refused, and offered nowhere.</param>
    /// <exception cref="ArgumentException">It may hold none of the set's words.</exception>
    /// <remarks>
    /// For a step that takes some of a set and not the rest — a report measures the parts a model is trained, chosen and
    /// tested on, and no other rows. The words it may not hold are left out of its choices, so the schema, the reference
    /// and a form offer only these, and a file or a call that names another is refused where it is written.
    /// </remarks>
    public SeveralOfParameter(string key, string description, IReadOnlyList<TEnum> example, IReadOnlyList<TEnum> only)
        : this(key, description, example)
    {
        ArgumentNullException.ThrowIfNull(only);

        _only = [.. Enum.GetValues<TEnum>().Where(only.Contains)];

        if (_only.Length == 0)
        {
            throw new ArgumentException("A parameter that holds some of a set of words may hold at least one of them.", nameof(only));
        }

        _words = [.. _only.Select(each => Vocabulary<TEnum>.WordFor(each, Key))];
    }

    /// <summary>The words it may hold, as they are written.</summary>
    public IReadOnlyList<string> Choices => _words ?? Vocabulary<TEnum>.Words;

    /// <inheritdoc />
    public override IReadOnlyList<TEnum> Read(JsonElement step)
    {
        if (!step.TryGetProperty(Key, out var list) || list.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException($"The step holds a '{Key}' list.");
        }

        return [.. list.EnumerateArray().Select(item => item.ValueKind == JsonValueKind.String
            ? Word(item.GetString()!)
            : throw new FormatException(
                $"'{item}' is not one of the things '{Key}' can hold: {string.Join(", ", Choices)}."))];
    }

    // One of the words it may hold, in whatever case it was typed, and nothing else: a word of the set it may not hold
    // is refused as one it does not know, naming the ones it may.
    private TEnum Word(string written)
    {
        if (_only is null)
        {
            return Vocabulary<TEnum>.Read(written, Key);
        }

        var at = Choices.ToList().FindIndex(word => string.Equals(word, written, StringComparison.OrdinalIgnoreCase));

        return at >= 0
            ? _only[at]
            : throw Vocabulary<TEnum>.NotOneOf(written, Key, Choices);
    }

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, IReadOnlyList<TEnum> value)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        writer.WriteStartArray(Key);

        foreach (var each in value)
        {
            writer.WriteStringValue(Vocabulary<TEnum>.WordFor(each, Key));
        }

        writer.WriteEndArray();
    }

    /// <inheritdoc />
    public override IReadOnlyList<TEnum> Require(IReadOnlyList<TEnum> value)
    {
        ArgumentNullException.ThrowIfNull(value);

        if (value.Count == 0)
        {
            throw new ArgumentException($"'{Key}' holds at least one: {Description}", Key);
        }

        foreach (var each in value)
        {
            Vocabulary<TEnum>.WordFor(each, Key);

            if (_only is not null && !_only.Contains(each))
            {
                throw new ArgumentOutOfRangeException(Key, each, $"'{Key}' holds only {string.Join(", ", Choices)}: {Description}");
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
    private protected override bool Same(IReadOnlyList<TEnum> one, IReadOnlyList<TEnum> other) => one.SequenceEqual(other);
}

/// <summary>A parameter holding how a value is filled: a strategy by name, and its number when it takes one.</summary>
public sealed class FillStrategyParameter : StepParameter<FillStrategy>
{
    /// <summary>The key a strategy carrying a number writes its name under.</summary>
    public const string KindKey = "kind";

    /// <summary>The key a strategy carrying a number writes the number under.</summary>
    public const string ValueKey = "value";

    /// <summary>A strategy, one of those a step allows; what filling does there is said as <see cref="What"/>.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="allowed">The strategies this step may use.</param>
    public FillStrategyParameter(string key, string description, FillStrategy example, IReadOnlyList<string> allowed)
        : base(key, description, example) =>
        Allowed = allowed;

    /// <summary>A strategy, said with what filling does there.</summary>
    /// <param name="key">The key it is written under.</param>
    /// <param name="description">What it means.</param>
    /// <param name="example">An example of the value.</param>
    /// <param name="allowed">The strategies this step may use.</param>
    /// <param name="what">What the strategy does, for the message: "filling a gap".</param>
    [Obsolete("Use FillStrategyParameter(key, description, example, allowed) with { What = … }.")]
    [SetsRequiredMembers]
    public FillStrategyParameter(string key, string description, FillStrategy example, IReadOnlyList<string> allowed, string what)
        : this(key, description, example, allowed) =>
        What = what;

    /// <summary>The strategies this step may use, as they are written.</summary>
    public IReadOnlyList<string> Allowed { get; }

    /// <summary>What the strategy does, in the words a refusal says it in: "filling a gap".</summary>
    public required string What { get; init; }

    /// <summary>The keys a strategy carrying a number is written with.</summary>
    public IReadOnlyList<string> StrategyKeys { get; } = [KindKey, ValueKey];

    /// <inheritdoc />
    /// <remarks>
    /// A strategy with no number is the word alone, which is what a person reads best; one that carries a
    /// number is an object, so the number has somewhere to live — and nothing else may live there.
    /// </remarks>
    public override FillStrategy Read(JsonElement step)
    {
        if (!step.TryGetProperty(Key, out var with))
        {
            throw JsonElementExtensions.MissingText(Key);
        }

        switch (with.ValueKind)
        {
            case JsonValueKind.String:
                return new FillStrategy(with.GetString()!);

            case JsonValueKind.Object:
                foreach (var property in with.EnumerateObject().Where(property => !StrategyKeys.Contains(property.Name)))
                {
                    throw new FormatException(
                        $"A strategy written with its number has no '{property.Name}'. It takes: {string.Join(", ", StrategyKeys)}.");
                }

                return new FillStrategy(with.RequiredString(KindKey), with.RequiredNumber(ValueKey));

            default:
                throw JsonElementExtensions.MissingText(Key);
        }
    }

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, FillStrategy value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        if (value.Value is { } number)
        {
            writer.WriteStartObject(Key);
            writer.WriteString(KindKey, value.Name);
            writer.WriteNumber(ValueKey, number);
            writer.WriteEndObject();
        }
        else
        {
            writer.WriteString(Key, value.Name);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// A strategy is a name, so a default one carries no name at all and a hand-written file can carry any
    /// word. Both are caught here, at the one point a strategy enters a step.
    /// </remarks>
    public override FillStrategy Require(FillStrategy value)
    {
        if (string.IsNullOrWhiteSpace(value.Name))
        {
            throw new ArgumentException($"{char.ToUpperInvariant(What[0])}{What[1..]} needs a strategy; With has the names.", Key);
        }

        if (!With.Knows(value.Name) || !Allowed.Contains(value.Name, StringComparer.Ordinal))
        {
            throw new ArgumentException($"'{value.Name}' is not a way of {What}. With has the names.", Key);
        }

        if (With.TakesAValue(value.Name) != value.Value.HasValue)
        {
            throw new ArgumentException(
                $"The strategy '{value.Name}' is written {(value.Value.HasValue ? "without" : "with")} a number.", Key);
        }

        return value;
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>A parameter holding the shares a split divides the rows into.</summary>
/// <remarks>
/// Four numbers written under four keys, because they are only meaningful together: each is a share and
/// together they make a whole. The share to predict on may be left out of a file, because having none is
/// the ordinary case.
/// </remarks>
public sealed class SplitSharesParameter() : StepParameter<SplitShares>(
    "train",
    "How the rows are shared out: training, validation, test, a part to predict on and a part to calibrate an interval on, which together make the whole.",
    new SplitShares(0.70, 0.15, 0.15))
{
    /// <summary>
    /// The key of the share measured on: the one a person never has to choose, since it is whatever the others
    /// leave — worked out wherever the shares are set one at a time.
    /// </summary>
    public const string TestKey = "test";

    /// <inheritdoc />
    public override IReadOnlyList<string> Keys { get; } = ["train", "validation", TestKey, "predict", "calibration"];

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys { get; } = ["train", "validation", TestKey];

    /// <inheritdoc />
    public override SplitShares Read(JsonElement step) =>
        new(step.RequiredNumber("train"),
            step.RequiredNumber("validation"),
            step.RequiredNumber(TestKey),
            step.OptionalNumber("predict"),
            step.OptionalNumber("calibration"));

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, SplitShares value)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteNumber("train", value.Train);
        writer.WriteNumber("validation", value.Validation);
        writer.WriteNumber(TestKey, value.Test);
        writer.WriteNumber("predict", value.Predict);

        // Only a split that sets rows aside to calibrate on says so: every other one is written as it always was.
        if (value.Calibration > 0)
        {
            writer.WriteNumber("calibration", value.Calibration);
        }
    }

    /// <inheritdoc />
    public override SplitShares Require(SplitShares value)
    {
        value.Validate();

        return value;
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }
}

/// <summary>
/// A parameter holding the columns a schema declares: each one's name, kind, whether it may be absent, whether it is
/// excluded, what a category was before, and whether it is the id.
/// </summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
public sealed class ColumnDeclarationsParameter(string key, string description, IReadOnlyList<ColumnDeclaration> example)
    : StepParameter<IReadOnlyList<ColumnDeclaration>>(key, description, example)
{
    /// <summary>The name of one declared column, as it is written inside the list.</summary>
    public TextParameter Name { get; } = new("name", "The column's name in the source.", "column");

    /// <summary>What one declared column holds, as it is written inside the list.</summary>
    public OneOfParameter<ColumnKind> Kind { get; } = new("kind", "What the column holds.", ColumnKind.Number);

    /// <summary>Whether one declared column may be absent, as it is written inside the list.</summary>
    public TrueOrFalseParameter Optional { get; } = new(
        "optional", "Whether the source is allowed not to have the column at all.", false);

    /// <summary>Whether one declared column is excluded, as it is written inside the list.</summary>
    public TrueOrFalseParameter Excluded { get; } = new(
        "excluded", "Whether the column is left out while its kind is kept, so it can be taken in again as it was. Left out, the column takes part.", false);

    /// <summary>The kind one declared category held before it was made one, as it is written inside the list.</summary>
    public OneOfParameter<ColumnKind> Was { get; } = new(
        "was", "The kind a category column held before it was made one, so it can go back to it. Left out, there is none.", ColumnKind.Integer);

    /// <summary>How one declared timestamp column's moments are written, as it is written inside the list.</summary>
    public TextParameter Format { get; } = new(
        "format", "How a timestamp column's moments are written, as .NET writes a date format: dd/MM/yyyy, say. Left out, they are read as ISO 8601 writes them.", "yyyy-MM-dd");

    /// <summary>The value that stands for a gap in one declared column, as it is written inside the list.</summary>
    public TextParameter Missing { get; } = new(
        "missing", "A value that stands for a gap in the column, read as the gap it is: 0, say, where a file writes 0 for a fare nobody knows. Left out, none does.", "0");

    /// <summary>Whether one declared column is the id, as it is written inside the list.</summary>
    public TrueOrFalseParameter Id { get; } = new(
        "id", "Whether the column names each row: carried with the rows, as read, and never a feature. Left out, it does not.", false);

    /// <summary>The parts one declared column is written with, in the order they are written, each saying whether a file has to hold it.</summary>
    /// <remarks>
    /// Whether it is excluded, what a category was, how a timestamp's moments are written, which value stands for a gap and
    /// whether it is the id are left out unless they say something, so a column written before any of them existed is written exactly as it
    /// was, and keeps its key.
    /// </remarks>
    public IReadOnlyList<ColumnPart> Parts =>
    [
        new(Name, Required: true),
        new(Kind, Required: true),
        new(Optional, Required: true),
        new(Excluded, Required: false),
        new(Was, Required: false, Only: ColumnKind.Category),
        new(Format, Required: false, Only: ColumnKind.Timestamp),
        new(Missing, Required: false),
        new(Id, Required: false),
    ];

    /// <summary>The keys a file has to hold for every declared column.</summary>
    public IReadOnlyList<string> RequiredColumnKeys => [.. Parts.Where(part => part.Required).Select(part => part.Parameter.Key)];

    /// <inheritdoc />
    internal override bool IsLeftToThePerson => true;

    /// <inheritdoc />
    public override IReadOnlyList<ColumnDeclaration> Read(JsonElement step)
    {
        if (!step.TryGetProperty(Key, out var columns) || columns.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException($"A declare step holds a '{Key}' list.");
        }

        var keys = string.Join(", ", Parts.Select(part => part.Parameter.Key));

        return [.. columns.EnumerateArray().Select(column =>
        {
            if (column.ValueKind != JsonValueKind.Object)
            {
                throw new FormatException($"Every entry in '{Key}' is a column: {keys}.");
            }

            foreach (var property in column.EnumerateObject().Where(property => Parts.All(part => part.Parameter.Key != property.Name)))
            {
                throw new FormatException($"A declared column has no '{property.Name}'. It takes: {keys}.");
            }

            return new ColumnDeclaration(Name.Read(column), Kind.Read(column), Optional.Read(column))
            {
                Excluded = column.TryGetProperty(Excluded.Key, out _) && Excluded.Read(column),
                Was = column.TryGetProperty(Was.Key, out _) ? Was.Read(column) : null,
                Format = column.TryGetProperty(Format.Key, out _) ? Format.Read(column) : null,
                Missing = column.TryGetProperty(Missing.Key, out _) ? Missing.Read(column) : null,
                Id = column.TryGetProperty(Id.Key, out _) && Id.Read(column),
            };
        })];
    }

    /// <inheritdoc />
    /// <remarks>Excluded, what a category was, how a timestamp's moments are written, which value stands for a gap and whether it is the id are written only where they say something.</remarks>
    public override void Write(Utf8JsonWriter writer, IReadOnlyList<ColumnDeclaration> value)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        writer.WriteStartArray(Key);

        foreach (var column in value)
        {
            writer.WriteStartObject();
            Name.Write(writer, column.Name);
            Kind.Write(writer, column.Kind);
            Optional.Write(writer, column.Optional);

            if (column.Excluded)
            {
                Excluded.Write(writer, column.Excluded);
            }

            if (column.Was is { } was)
            {
                Was.Write(writer, was);
            }

            if (column.Format is { } format)
            {
                Format.Write(writer, format);
            }

            if (column.Missing is { } missing)
            {
                Missing.Write(writer, missing);
            }

            if (column.Id)
            {
                Id.Write(writer, column.Id);
            }

            writer.WriteEndObject();
        }

        writer.WriteEndArray();
    }

    /// <inheritdoc />
    /// <remarks>
    /// Two declarations of one column cannot both be right, and the second silently winning is how a column
    /// ends up typed one way in the schema and another way in everybody's head.
    /// </remarks>
    public override IReadOnlyList<ColumnDeclaration> Require(IReadOnlyList<ColumnDeclaration> value)
    {
        ArgumentNullException.ThrowIfNull(value);

        if (value.Count == 0)
        {
            throw new ArgumentException("A schema names at least one column.", Key);
        }

        foreach (var column in value)
        {
            Name.Require(column.Name);
            Kind.Require(column.Kind);

            // Only a category was another kind before, and the kind it goes back to is not a category.
            if (column.Was is { } was && (Was.Require(was) == ColumnKind.Category || column.Kind != ColumnKind.Category))
            {
                throw new ArgumentException(
                    $"'{column.Name}' says it was {Vocabulary<ColumnKind>.WordFor(was, Was.Key)}: only a category says which other kind it was before it became one.",
                    Key);
            }

            // Only a column of moments says how they are written, and a format of nothing says nothing.
            if (column.Format is { } format)
            {
                if (string.IsNullOrWhiteSpace(format))
                {
                    throw new ArgumentException($"'{column.Name}' says its moments are written as nothing: a format says how, dd/MM/yyyy, say.", Key);
                }

                if (column.Kind != ColumnKind.Timestamp)
                {
                    throw new ArgumentException(
                        $"'{column.Name}' says its moments are written as {format}: only a timestamp column says how its moments are written.", Key);
                }
            }

            // A value of nothing would stand for every empty cell, which is a gap already.
            if (column.Missing is { } missing && string.IsNullOrWhiteSpace(missing))
            {
                throw new ArgumentException($"'{column.Name}' says nothing but spaces stands for a gap: a value that does is written out, 0 say.", Key);
            }

            // What names a row is a label and never a measurement, so it is a whole number, a category or words.
            if (column.Id && column.Kind is not (ColumnKind.Integer or ColumnKind.Category or ColumnKind.Text))
            {
                throw new ArgumentException(
                    $"'{column.Name}' is said to be the id and holds {Vocabulary<ColumnKind>.WordFor(column.Kind, Kind.Key)}: an id names a row and is never measured, so it holds whole numbers, a category or text.",
                    Key);
            }
        }

        // One column names a row: two would be two answers to which row it is.
        if (value.Where(column => column.Id).Select(column => column.Name).ToArray() is [var first, var second, ..])
        {
            throw new ArgumentException($"'{first}' and '{second}' are both said to be the id, and one column names each row.", Key);
        }

        var duplicate = value.GroupBy(column => column.Name).FirstOrDefault(group => group.Count() > 1);

        return duplicate is null
            ? value.Valued()
            : throw new ArgumentException($"The column '{duplicate.Key}' is declared twice.", Key);
    }

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }

    /// <inheritdoc />
    private protected override bool Same(IReadOnlyList<ColumnDeclaration> one, IReadOnlyList<ColumnDeclaration> other) =>
        one.SequenceEqual(other);
}

/// <summary>One part a declared column is written with, whether a file has to hold it, and which column may.</summary>
/// <param name="Parameter">The part, as the kind of value it holds.</param>
/// <param name="Required">Whether every declared column is written with it; a part a file may leave out means something by its absence.</param>
/// <param name="Only">The one kind of column written with it — a category says what it was, a timestamp how its moments are written; nothing when any column may be.</param>
public readonly record struct ColumnPart(StepParameter Parameter, bool Required, ColumnKind? Only = null);

/// <summary>The kinds of column a step can work on, in the groups the steps share.</summary>
public static class ColumnKinds
{
    /// <summary>Anything a column can hold.</summary>
    public static IReadOnlyList<ColumnKind> Any { get; } = Enum.GetValues<ColumnKind>();

    /// <summary>What reads as a number: a number, a whole number, true or false.</summary>
    public static IReadOnlyList<ColumnKind> Numbers { get; } = [ColumnKind.Number, ColumnKind.Integer, ColumnKind.Boolean];

    /// <summary>What a gap can be filled with a number in: a number or a whole number.</summary>
    public static IReadOnlyList<ColumnKind> Fillable { get; } = [ColumnKind.Number, ColumnKind.Integer];

    /// <summary>What is counted or measured, and so can stand on a cycle of a length: a number or a whole number, never true or false.</summary>
    public static IReadOnlyList<ColumnKind> Quantities { get; } = [ColumnKind.Number, ColumnKind.Integer];

    /// <summary>What can hold a value that is not a number: a number with a fraction.</summary>
    public static IReadOnlyList<ColumnKind> Fractions { get; } = [ColumnKind.Number];

    /// <summary>A moment in time.</summary>
    public static IReadOnlyList<ColumnKind> Moments { get; } = [ColumnKind.Timestamp];

    /// <summary>What rows can be put in order by: a moment, a whole number, a number.</summary>
    public static IReadOnlyList<ColumnKind> Ordered { get; } = [ColumnKind.Timestamp, ColumnKind.Integer, ColumnKind.Number];
}

/// <summary>
/// The words a set of values is written as in a file, and the one rule they are read back by.
/// </summary>
/// <typeparam name="TEnum">The set of values.</typeparam>
/// <remarks>
/// Each value is its name in lower case, and a word is read back when it is one of those names in whatever
/// case it was typed — and nothing else. The runtime's own parser takes more: a number standing for a place
/// in the list, and several names joined by commas, which it adds up into a different one.
/// </remarks>
internal static class Vocabulary<TEnum>
    where TEnum : struct, Enum
{
    private static readonly TEnum[] Values = Enum.GetValues<TEnum>();

    /// <summary>The words, in the order of the values they stand for.</summary>
    public static IReadOnlyList<string> Words { get; } = [.. Enum.GetNames<TEnum>().Select(name => name.ToLowerInvariant())];

    /// <summary>The value a written word stands for.</summary>
    /// <param name="written">The word as a file holds it.</param>
    /// <param name="key">The key it was written under, for the message.</param>
    /// <returns>The value.</returns>
    /// <exception cref="FormatException">The word is none of the words.</exception>
    public static TEnum Read(string written, string key)
    {
        for (var at = 0; at < Words.Count; at++)
        {
            if (string.Equals(Words[at], written, StringComparison.OrdinalIgnoreCase))
            {
                return Values[at];
            }
        }

        throw NotOneOf(written, key, Words);
    }

    /// <summary>What is said of a word that is none of the ones a key can be written as.</summary>
    /// <param name="written">The word as a file holds it.</param>
    /// <param name="key">The key it was written under.</param>
    /// <param name="words">The words the key may be written as.</param>
    /// <returns>The refusal, naming the words.</returns>
    public static FormatException NotOneOf(string written, string key, IEnumerable<string> words) =>
        new($"'{written}' is not one of the things '{key}' can be: {string.Join(", ", words)}.");

    /// <summary>Whether a value is one of the set's, and not a number cast to it.</summary>
    /// <param name="value">The value.</param>
    /// <returns>Whether it has a word.</returns>
    public static bool Has(TEnum value) => Array.IndexOf(Values, value) >= 0;

    /// <summary>The word a value is written as.</summary>
    /// <param name="value">The value.</param>
    /// <param name="key">The key it is written under, for the message.</param>
    /// <returns>The word.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The value is none of the words: a number cast to the set.</exception>
    public static string WordFor(TEnum value, string key)
    {
        var at = Array.IndexOf(Values, value);

        return at >= 0
            ? Words[at]
            : throw new ArgumentOutOfRangeException(
                key, value, $"'{key}' is one of: {string.Join(", ", Words)}.");
    }
}

/// <summary>The words a pipeline file writes its choices in.</summary>
public static class WordExtensions
{
    extension<TEnum>(TEnum value)
        where TEnum : struct, Enum
    {
        /// <summary>
        /// The word a pipeline file writes a choice as — <c>train</c>, <c>rmse</c>, <c>drawn</c> — by the one rule its reader and
        /// its writer use, so a chart or a notebook that names the choice names it as the file does.
        /// </summary>
        /// <returns>Its word.</returns>
        /// <exception cref="ArgumentOutOfRangeException">The value is none of the set's: a number cast to it.</exception>
        public string Word() => Vocabulary<TEnum>.WordFor(value, typeof(TEnum).Name);
    }
}
