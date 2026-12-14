// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Pipelines;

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

/// <summary>A parameter holding several numbers, in order: the points of a curve, the shares quantiles are read at.</summary>
/// <param name="key">The key it is written under.</param>
/// <param name="description">What it means.</param>
/// <param name="example">An example of the value.</param>
/// <remarks>Left out, it holds none, which only a parameter said to be optional may: nothing is then written for it.</remarks>
public sealed class NumbersParameter(string key, string description, IReadOnlyList<double> example)
    : StepParameter<IReadOnlyList<double>>(key, description, example)
{
    /// <summary>Whether none may be said, written as the key left out.</summary>
    public bool Optional { get; init; }

    /// <summary>The least value each number may hold, when there is one.</summary>
    public double? AtLeast { get; init; }

    /// <summary>The largest value each number may hold, when there is one.</summary>
    public double? AtMost { get; init; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <inheritdoc />
    public override IReadOnlyList<double> Read(JsonElement step)
    {
        if (!step.TryGetProperty(Key, out var list))
        {
            return Optional ? ValueList<double>.None : throw new FormatException($"The step holds a '{Key}' list.");
        }

        return list.ValueKind == JsonValueKind.Array && list.EnumerateArray().All(item => item.ValueKind == JsonValueKind.Number)
            ? [.. list.EnumerateArray().Select(item => item.GetDouble())]
            : throw new FormatException($"'{Key}' holds a list of numbers: {Description}");
    }

    /// <inheritdoc />
    /// <remarks>Nothing is written for an optional list that holds none.</remarks>
    public override void Write(Utf8JsonWriter writer, IReadOnlyList<double> value)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(value);

        if (Optional && value.Count == 0)
        {
            return;
        }

        writer.WriteStartArray(Key);

        foreach (var number in value)
        {
            writer.WriteNumberValue(number);
        }

        writer.WriteEndArray();
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentException">It holds none, and is not optional.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A number is not finite, or lies outside its bounds.</exception>
    public override IReadOnlyList<double> Require(IReadOnlyList<double> value)
    {
        ArgumentNullException.ThrowIfNull(value);

        if (value.Count == 0 && !Optional)
        {
            throw new ArgumentException($"'{Key}' holds at least one number: {Description}", Key);
        }

        foreach (var number in value)
        {
            if (!double.IsFinite(number) || number < AtLeast || number > AtMost)
            {
                throw new ArgumentOutOfRangeException(Key, number, $"'{Key}' holds {Said()}: {Description}");
            }
        }

        return value.Valued();
    }

    // What each number may be, in words.
    private string Said() =>
        AtLeast is { } least
            ? AtMost is { } most
                ? string.Create(CultureInfo.InvariantCulture, $"numbers from {least} to {most}")
                : string.Create(CultureInfo.InvariantCulture, $"numbers, each {least} or more")
            : "finite numbers";

    /// <inheritdoc />
    public override TResult Accept<TResult>(IStepParameterVisitor<TResult> visitor)
    {
        ArgumentNullException.ThrowIfNull(visitor);

        return visitor.Visit(this);
    }

    /// <inheritdoc />
    private protected override bool Same(IReadOnlyList<double> one, IReadOnlyList<double> other) => one.SequenceEqual(other);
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
