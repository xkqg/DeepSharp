// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

namespace DeepSharp.Pipelines;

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

    /// <summary>
    /// What a file means by leaving the key out, or nothing when the key is required. That value is never written, so a step
    /// that gained the parameter writes itself as it did before.
    /// </summary>
    public IReadOnlyList<TEnum>? LeftOut { get; init; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => LeftOut is null ? Keys : [];

    /// <inheritdoc />
    public override IReadOnlyList<TEnum> Read(JsonElement step)
    {
        if (LeftOut is { } left && !step.TryGetProperty(Key, out _))
        {
            return left;
        }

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

        if (LeftOut is { } left && value.SequenceEqual(left))
        {
            return;
        }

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
