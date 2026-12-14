// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>The mean of the squared difference between every output and its answer: for answers that are numbers.</summary>
public sealed class MeanSquaredError : Loss, ISaved<MeanSquaredError>
{
    /// <inheritdoc />
    public static string Name => "meanSquaredError";

    /// <inheritdoc />
    public static MeanSquaredError Rebuild(JsonElement settings, Rebuilding rebuilding) => new();

    /// <inheritdoc />
    /// <remarks>Nothing: it has no settings.</remarks>
    public void WriteSettings(Utf8JsonWriter writer)
    {
    }

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Identity;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var misses = backend.Subtract(outputs, answers);

        return reduction.Mean(backend.Multiply(misses, misses));
    }
}

/// <summary>The mean of the size of the difference between every output and its answer: for answers that are numbers, PyTorch's <c>L1Loss</c>.</summary>
/// <remarks>The size is the rectified difference and the rectified opposite, whose slope at nought is nought, as PyTorch's is.</remarks>
public sealed class MeanAbsoluteError : Loss, ISaved<MeanAbsoluteError>
{
    /// <inheritdoc />
    public static string Name => "meanAbsoluteError";

    /// <inheritdoc />
    public static MeanAbsoluteError Rebuild(JsonElement settings, Rebuilding rebuilding) => new();

    /// <inheritdoc />
    /// <remarks>Nothing: it has no settings.</remarks>
    public void WriteSettings(Utf8JsonWriter writer)
    {
    }

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Identity;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction) =>
        reduction.Mean(reduction.Backend.SizeOf(reduction.Backend.Subtract(outputs, answers)));
}

/// <summary>
/// Half the square of the difference near nought and the difference's size away from it: PyTorch's <c>HuberLoss</c> and Keras's
/// <c>Huber</c>, for answers that are numbers some of which are far off.
/// </summary>
/// <remarks>
/// Within delta of the answer it is half the square of the miss, beyond it delta times the size of the miss less half of delta,
/// so the two meet with the same slope. PyTorch's <c>SmoothL1Loss</c> is this over delta, its <c>beta</c>, and is not a second kind.
/// </remarks>
public sealed class Huber : Loss, ISaved<Huber>
{
    private const string DeltaKey = "delta";

    /// <summary>The Huber loss bending at the given distance.</summary>
    /// <param name="delta">How far from the answer it stops being squared: a number above nothing, one in both PyTorch and Keras.</param>
    /// <exception cref="ArgumentOutOfRangeException">It is not a finite number above nothing.</exception>
    public Huber(double delta = 1) =>
        Delta = delta.AboveNothing(nameof(delta), "The distance from the answer a Huber loss bends at");

    /// <summary>How far from the answer it stops being squared.</summary>
    public double Delta { get; }

    /// <inheritdoc />
    public static string Name => "huber";

    /// <inheritdoc />
    public static Huber Rebuild(JsonElement settings, Rebuilding rebuilding)
    {
        ArgumentNullException.ThrowIfNull(rebuilding);

        return new(rebuilding.Number(settings, DeltaKey));
    }

    /// <inheritdoc />
    public void WriteSettings(Utf8JsonWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteNumber(DeltaKey, Delta);
    }

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Identity;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;

        // The size of the miss, the part of it within delta, and what is left beyond: half the square of the first, and delta
        // times the rest.
        var size = backend.SizeOf(backend.Subtract(outputs, answers));
        var within = backend.Subtract(size, backend.Relu(backend.Subtract(size, backend.Fill(size.Shape, (float)Delta))));
        var squared = backend.Scale(backend.Multiply(within, within), backend.Scalar(0.5));

        return reduction.Mean(backend.Add(squared, backend.Scale(backend.Subtract(size, within), backend.Scalar(Delta))));
    }
}

/// <summary>
/// The pinball loss of a quantile: a miss above the answer weighed by one less the quantile, one below it by the quantile — for a
/// model that answers with the value the answer stays below that share of the time, rather than with its mean.
/// </summary>
/// <remarks>
/// Scikit-learn's <c>mean_pinball_loss</c> at that alpha; neither PyTorch nor Keras has one, so a network read from either is told
/// it by its caller. Each miss is a rectified difference, whose slope at nought is nought.
/// </remarks>
public sealed class Quantile : Loss, ISaved<Quantile>
{
    private const string QuantileKey = "quantile";

    /// <summary>The pinball loss of the given quantile.</summary>
    /// <param name="quantile">The share of the time the answer stays below the value asked for: above nothing and below one.</param>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share above nothing and below one.</exception>
    public Quantile(double quantile) =>
        Share = quantile is > 0 and < 1
            ? quantile
            : throw new ArgumentOutOfRangeException(nameof(quantile), quantile, "A quantile is a share above nothing and below one.");

    /// <summary>The share of the time the answer stays below the value asked for.</summary>
    public double Share { get; }

    /// <inheritdoc />
    public static string Name => "quantile";

    /// <inheritdoc />
    public static Quantile Rebuild(JsonElement settings, Rebuilding rebuilding)
    {
        ArgumentNullException.ThrowIfNull(rebuilding);

        return new(rebuilding.Number(settings, QuantileKey));
    }

    /// <inheritdoc />
    public void WriteSettings(Utf8JsonWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);

        writer.WriteNumber(QuantileKey, Share);
    }

    /// <inheritdoc />
    public override OutputActivation Activation => OutputActivation.Identity;

    /// <inheritdoc />
    protected override Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        var backend = reduction.Backend;
        var below = backend.Scale(backend.Relu(backend.Subtract(answers, outputs)), backend.Scalar(Share));
        var above = backend.Scale(backend.Relu(backend.Subtract(outputs, answers)), backend.Scalar(1 - Share));

        return reduction.Mean(backend.Add(below, above));
    }
}
