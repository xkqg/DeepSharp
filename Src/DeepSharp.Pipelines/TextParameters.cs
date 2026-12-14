// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>A parameter holding text a step needs, or can do without: left out, it is the empty text.</summary>
public abstract class StringParameter : StepParameter<string>
{
    private protected StringParameter(string key, string description, string example, bool optional)
        : base(key, description, optional ? string.Empty : example) =>
        Optional = optional;

    /// <summary>Whether the step can do without it.</summary>
    public bool Optional { get; }

    /// <inheritdoc />
    public override IReadOnlyList<string> RequiredKeys => Optional ? [] : Keys;

    /// <inheritdoc />
    public override string Read(JsonElement step) =>
        Optional && !step.TryGetProperty(Key, out _) ? string.Empty : step.RequiredString(Key);

    /// <inheritdoc />
    /// <remarks>Nothing is written for text a step can do without and was not given.</remarks>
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
    /// <remarks>Optional text of nothing but spaces is none, which is what leaving it out of a file means too.</remarks>
    public override string Require(string value) =>
        Optional && string.IsNullOrWhiteSpace(value) ? string.Empty : Required(value);
}

/// <summary>A parameter holding words: a description, a name that is not a column.</summary>
public sealed class TextParameter : StringParameter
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
        : base(key, description, example, optional)
    {
    }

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
