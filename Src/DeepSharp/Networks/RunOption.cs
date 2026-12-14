// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;

namespace DeepSharp.Networks;

/// <summary>
/// An option a run goes under beside its batch size and its early stopping's numbers, as everything that says it says it: what
/// a run's options say of it, the key a training part writes it under and the version it is written from, how a part's value
/// is read, and how a refusal names a run under it — the one table a checkpoint's pace, its writer, its reader and its version
/// all go through.
/// </summary>
/// <param name="Key">The key a training part writes it under.</param>
/// <param name="Since">What it says, as a refusal names it, and the version of a training part that first says it.</param>
/// <param name="Shape">How it is written, as a refusal names it.</param>
internal sealed record RunOption(string Key, PartSince Since, string Shape)
{
    /// <summary>Every option, in the order a part writes them and a refusal names them.</summary>
    public static IReadOnlyList<RunOption> All { get; } =
    [
        new(NetworkDocument.ClipNormKey, PartSince.ClipNorm, "a number above nothing")
        {
            Of = options => options.GradientClip?.MaxNorm,
            Read = written => written.AsNumber() is { } norm && norm.IsAboveNothing() ? norm : null,
            Was = new("whose gradients were never clipped", "whose gradients were clipped to a norm of {0}"),
            Going = new("without clipping them", "clipping them to a norm of {0}"),
            Would = "move every step otherwise",
        },
        new(NetworkDocument.ClipValueKey, PartSince.ClipValue, "a number above nothing")
        {
            Of = options => options.ClipValue,
            Read = written => written.AsNumber() is { } bound && bound.IsAboveNothing() ? bound : null,
            Was = new("whose gradients were never clipped value by value", "whose gradients were clipped value by value to {0}"),
            Going = new("without clipping them that way", "clipping them value by value to {0}"),
            Would = "move every step otherwise",
        },
        new(NetworkDocument.StepEveryKey, PartSince.StepEvery, "a whole number from two")
        {
            Of = options => options.StepEvery == 1 ? null : options.StepEvery,
            Read = written => written.AsWhole() is { } batches && batches >= 2 ? batches : null,
            Was = new("that took a step every batch", "that took a step once every {0} batches"),
            Going = new("taking one every batch", "taking one once every {0} batches"),
            Would = "take other rows into every step",
        },
        new(NetworkDocument.AverageKey, PartSince.Average, "a number above nothing and below one")
        {
            Of = options => options.Average,
            Read = written => written.AsNumber() is { } share && share.IsAboveNothing() && share < 1 ? share : null,
            Was = new("that kept no average of its weights", "that kept an average of its weights at {0}"),
            Going = new("without one", "keeping one at {0}"),
            Would = "end it holding other weights",
        },
        new(NetworkDocument.JudgedByAverageKey, PartSince.JudgedByAverage, "true")
        {
            Of = options => options.JudgedByAverage ? true : null,
            Read = written => written.ValueKind == JsonValueKind.True ? true : null,
            Was = new("whose epochs were judged by the weights as they stand", "whose epochs were judged by the average of its weights"),
            Going = new("judging them by the weights as they stand", "judging them by the average of its weights"),
            Would = "stop it and keep its best otherwise",
        },
        new(NetworkDocument.WatchKey, PartSince.Watched, "the name of what judged them")
        {
            Of = options => options.EarlyStopping?.Watching is { } judge and not ValidationLossJudge ? judge.Name : null,
            Read = written => written.ValueKind == JsonValueKind.String && written.GetString() is { Length: > 0 } name ? name : null,
            Was = new("whose epochs were judged by the validation loss", "whose epochs were judged by {0}"),
            Going = new("judging them by the validation loss", "judging them by {0}"),
            Would = "stop it and keep its best otherwise",
        },
    ];

    /// <summary>What a run's options say of it; nothing where they leave it as a run that says nothing of it goes.</summary>
    public required Func<FitOptions, object?> Of { get; init; }

    /// <summary>The value a part writes; nothing where it is written as anything but what it is.</summary>
    public required Func<JsonElement, object?> Read { get; init; }

    /// <summary>How a refusal names the run a checkpoint was taken of.</summary>
    public required Wording Was { get; init; }

    /// <summary>How a refusal names the run that is to go on.</summary>
    public required Wording Going { get; init; }

    /// <summary>What going on otherwise would do, as a refusal ends.</summary>
    public required string Would { get; init; }

    /// <summary>The refusal of a run that goes on under another value than the checkpoint was taken under; nothing under the same.</summary>
    /// <param name="taken">The value the checkpoint was taken under; nothing where its run said nothing of it.</param>
    /// <param name="handed">The value the run that is to go on is handed; nothing where it says nothing of it.</param>
    /// <returns>The sentence naming both; nothing when they are the same.</returns>
    public string? Unlike(object? taken, object? handed) =>
        Equals(taken, handed) ? null : $"The checkpoint was taken of a run {Was.Of(taken)}, and going on {Going.Of(handed)} would {Would}.";

    /// <summary>Writes the value under its key, as the kind of value it is.</summary>
    /// <param name="writer">The writer, inside the training part.</param>
    /// <param name="value">The value a run's options said.</param>
    public void Write(Utf8JsonWriter writer, object value)
    {
        switch (value)
        {
            case double number:
                writer.WriteNumber(Key, number);
                break;
            case int whole:
                writer.WriteNumber(Key, whole);
                break;
            case bool truth:
                writer.WriteBoolean(Key, truth);
                break;
            default:
                writer.WriteString(Key, (string)value);
                break;
        }
    }
}

/// <summary>How a refusal names a run by one option: without it, and under a value of it.</summary>
/// <param name="None">The words for a run that says nothing of it.</param>
/// <param name="Some">The words for a run under a value, which stands where <c>{0}</c> does.</param>
internal readonly record struct Wording(string None, string Some)
{
    /// <summary>The words for a run under this value, or for a run that says nothing of it.</summary>
    /// <param name="value">The value; nothing where the run says nothing of it.</param>
    /// <returns>The words.</returns>
    public string Of(object? value) => value is null ? None : string.Format(CultureInfo.InvariantCulture, Some, value);
}
