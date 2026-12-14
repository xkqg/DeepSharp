// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Diagnostics.CodeAnalysis;
using System.Text.Json;

namespace DeepSharp.Pipelines;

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

    /// <summary>Whether one declared column is each row's weight, as it is written inside the list.</summary>
    public TrueOrFalseParameter Weight { get; } = new(
        "weight", "Whether the column says how much each row counts: carried beside the answers into every loss and measure, and never a feature. Left out, it does not.", false);

    /// <summary>The parts one declared column is written with, in the order they are written, each saying whether a file has to hold it.</summary>
    /// <remarks>
    /// Whether it is excluded, what a category was, how a timestamp's moments are written, which value stands for a gap and
    /// whether it is the id or the weight are left out unless they say something, so a column written before any of them existed is written exactly as it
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
        new(Weight, Required: false),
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
                Weight = column.TryGetProperty(Weight.Key, out _) && Weight.Read(column),
            };
        })];
    }

    /// <inheritdoc />
    /// <remarks>Excluded, what a category was, how a timestamp's moments are written, which value stands for a gap, whether it is the id and whether it is the weight are written only where they say something.</remarks>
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

            if (column.Weight)
            {
                Weight.Write(writer, column.Weight);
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

            // How much a row counts is a number, and what names a row is never measured.
            if (column.Weight && (column.Id || column.Kind is not (ColumnKind.Number or ColumnKind.Integer)))
            {
                throw new ArgumentException(
                    $"'{column.Name}' is said to be each row's weight and {(column.Id ? "the id too" : $"holds {Vocabulary<ColumnKind>.WordFor(column.Kind, Kind.Key)}")}: a weight says how much a row counts, so it holds a number, and an id names a row and is never measured.",
                    Key);
            }
        }

        // One column names a row, and one says how much it counts: two would be two answers to which row it is, or how much.
        ThrowIfTwo(value, column => column.Id, (first, second) => $"'{first}' and '{second}' are both said to be the id, and one column names each row.");
        ThrowIfTwo(value, column => column.Weight, (first, second) => $"'{first}' and '{second}' are both said to be each row's weight, and one column says how much a row counts.");

        var duplicate = value.GroupBy(column => column.Name).FirstOrDefault(group => group.Count() > 1);

        return duplicate is null
            ? value.Valued()
            : throw new ArgumentException($"The column '{duplicate.Key}' is declared twice.", Key);
    }

    // A part only one column of a schema may say.
    private void ThrowIfTwo(IReadOnlyList<ColumnDeclaration> value, Func<ColumnDeclaration, bool> says, Func<string, string, string> refusal)
    {
        if (value.Where(says).Select(column => column.Name).ToArray() is [var first, var second, ..])
        {
            throw new ArgumentException(refusal(first, second), Key);
        }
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
