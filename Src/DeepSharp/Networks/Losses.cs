// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Tensors;

namespace DeepSharp.Networks;

/// <summary>What a network's outputs go through on their way out as predictions.</summary>
public enum OutputActivation
{
    /// <summary>Nothing: an output is the prediction, as it is for a number.</summary>
    Identity,

    /// <summary>Each row's shares: an output is one class's logit among its row's.</summary>
    Softmax,

    /// <summary>The logistic curve: an output is the logit of a one.</summary>
    Sigmoid,

    /// <summary>The exponential: an output is the logarithm of a count's rate, as a Poisson loss on logarithms takes it.</summary>
    Exp,

    /// <summary>
    /// Which side of nought it falls: an output above nought is a one and any other a nought, as a hinge loss reads its margin —
    /// a class, never a chance.
    /// </summary>
    Margin,
}

/// <summary>
/// What a network is trained to bring down: one value for a batch, from its outputs and the answers it should have given.
/// </summary>
/// <remarks>
/// A loss is named by the person who trains, as Keras's <c>compile</c> has it; nothing picks one for them. It takes the
/// network's raw outputs — the logits, for a loss of classes — and applies the activation it is written with itself,
/// which is steadier than a network ending in one and is what PyTorch does; <see cref="Predictions"/> applies the same
/// activation to what is served. So a network compiled with a loss does not end in the activation the loss applies: a stack
/// whose last layer is that activation is refused where it is compiled, and a description in Keras's words that ends in it,
/// as Keras's habit is, leaves it out. Each loss also says which answers it could have meant, and a row handed over with
/// any other is refused before anything is trained on it.
/// </remarks>
public abstract class Loss
{
    /// <summary>What the outputs go through on their way out as predictions.</summary>
    public abstract OutputActivation Activation { get; }

    /// <summary>
    /// Whether a layer is the output activation this loss applies to a network's outputs itself — a sigmoid, for a loss whose
    /// outputs are the logits of a one — so that a network compiled with it ends before one.
    /// </summary>
    /// <param name="layer">The layer.</param>
    /// <returns>
    /// Whether it is a <see cref="Sigmoid"/> before a loss whose outputs are logits of a one, or a <see cref="Softmax"/> before one
    /// whose outputs are a row's logits.
    /// </returns>
    public bool Applies(Layer layer) => Activation.Closes(layer);

    /// <summary>The loss of a batch.</summary>
    /// <param name="outputs">The network's raw outputs: a row for each example.</param>
    /// <param name="answers">The answers it should have given, of the same shape.</param>
    /// <param name="backend">The backend the arithmetic runs on: a recording one, for a loss whose gradients are wanted.</param>
    /// <returns>One value with no axes: the mean over the batch.</returns>
    /// <exception cref="ArgumentException">The outputs and the answers are of different shapes.</exception>
    public Tensor Of(Tensor outputs, Tensor answers, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);

        return Of(outputs, answers, new Reduction(backend, null));
    }

    /// <summary>The loss of a batch whose rows may weigh more than one another: each row's loss counts by its weight.</summary>
    /// <param name="outputs">The network's raw outputs: a row for each of the rows.</param>
    /// <param name="rows">The rows the outputs are for: their answers, and the weight of each when they have one.</param>
    /// <param name="backend">The backend the arithmetic runs on: a recording one, for a loss whose gradients are wanted.</param>
    /// <returns>One value with no axes: the mean over the batch, each row's share in it by its weight.</returns>
    /// <exception cref="ArgumentException">The outputs and the answers are of different shapes.</exception>
    public Tensor Of(Tensor outputs, TrainingData rows, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(backend);

        return Of(outputs, rows.Answers, new Reduction(backend, rows.Weights));
    }

    /// <summary>The loss of a batch, its rows' means taken by <paramref name="reduction"/>.</summary>
    internal Tensor Of(Tensor outputs, Tensor answers, Reduction reduction)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        ArgumentNullException.ThrowIfNull(answers);

        if (outputs.Shape != answers.Shape)
        {
            throw new ArgumentException(
                $"A loss compares each output with its answer, and was handed {outputs.Shape} outputs and {answers.Shape} answers.", nameof(answers));
        }

        return Computed(outputs, answers, reduction);
    }

    /// <summary>The predictions the outputs stand for: the outputs through <see cref="Activation"/>.</summary>
    /// <param name="outputs">The network's raw outputs.</param>
    /// <param name="backend">The backend the arithmetic runs on.</param>
    /// <returns>The predictions, of the outputs' shape.</returns>
    public Tensor Predictions(Tensor outputs, ITensorBackend backend)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        ArgumentNullException.ThrowIfNull(backend);

        return Activation.Applied(outputs, backend);
    }

    /// <summary>Why a row's answers cannot be what this loss is trained against, when they cannot.</summary>
    /// <param name="answers">One row's answers, each a finite number.</param>
    /// <returns>The reason, or nothing when the row can be trained on.</returns>
    public string? Refusal(IReadOnlyList<double> answers)
    {
        ArgumentNullException.ThrowIfNull(answers);

        return Refused(answers);
    }

    /// <summary>
    /// The loss of a batch whose outputs and answers are of one shape, each mean over its rows taken by
    /// <paramref name="reduction"/>; unless the loss says otherwise, the loss of rows of no weight, refused for rows of one.
    /// </summary>
    /// <param name="outputs">The network's raw outputs.</param>
    /// <param name="answers">The answers, of the same shape.</param>
    /// <param name="reduction">The backend the arithmetic runs on, and how a mean over the rows weighs each.</param>
    /// <returns>One value with no axes.</returns>
    /// <exception cref="NotSupportedException">The rows have weights, and the loss takes its means over them unweighed.</exception>
    protected virtual Tensor Computed(Tensor outputs, Tensor answers, Reduction reduction)
    {
        ArgumentNullException.ThrowIfNull(reduction);

        return reduction.Weighted
            ? throw new NotSupportedException($"{GetType().Name} takes its means over the rows itself, so it cannot weigh a row by its weight; it is trained on rows of no weight.")
            : Computed(outputs, answers, reduction.Backend);
    }

    /// <summary>The loss of a batch of rows of no weight whose outputs and answers are of one shape.</summary>
    /// <param name="outputs">The network's raw outputs.</param>
    /// <param name="answers">The answers, of the same shape.</param>
    /// <param name="backend">The backend the arithmetic runs on.</param>
    /// <returns>One value with no axes.</returns>
    /// <exception cref="NotSupportedException">The loss computes neither this nor the batch through a reduction.</exception>
    protected virtual Tensor Computed(Tensor outputs, Tensor answers, ITensorBackend backend) =>
        throw new NotSupportedException($"{GetType().Name} computes no loss: a loss computes a batch's, through a reduction or on a backend.");

    /// <summary>Why a row's answers cannot be trained against; nothing, unless the loss says otherwise.</summary>
    /// <param name="answers">One row's answers.</param>
    /// <returns>The reason, or nothing.</returns>
    protected virtual string? Refused(IReadOnlyList<double> answers) => null;
}

/// <summary>
/// How a loss takes a mean over a batch's rows: plainly, or each row counting by its weight — the backend the arithmetic runs on
/// with it.
/// </summary>
public sealed class Reduction
{
    private readonly IReadOnlyList<double>? _weights;

    internal Reduction(ITensorBackend backend, IReadOnlyList<double>? weights)
    {
        Backend = backend;
        _weights = weights;
    }

    /// <summary>The backend the arithmetic runs on.</summary>
    public ITensorBackend Backend { get; }

    /// <summary>Whether a row counts by a weight of its own.</summary>
    internal bool Weighted => _weights is not null;

    /// <summary>
    /// The mean of every value, each counting by its row's weight: the backend's own mean when the rows have none.
    /// </summary>
    /// <param name="values">A value or more for each row of the batch, the row first.</param>
    /// <returns>One value with no axes.</returns>
    /// <exception cref="ArgumentException">The rows have weights, and the values are not a value or more for each.</exception>
    public Tensor Mean(Tensor values)
    {
        ArgumentNullException.ThrowIfNull(values);

        if (_weights is null)
        {
            return Backend.Mean(values);
        }

        if (values.Shape[0] != _weights.Count)
        {
            throw new ArgumentException($"A mean over rows takes a value or more for each of the {_weights.Count} rows, the row first; these are {values.Shape}.", nameof(values));
        }

        var width = values.Shape.Count / values.Shape[0];
        var spread = new float[values.Shape.Count];

        for (var row = 0; row < _weights.Count; row++)
        {
            spread.AsSpan(row * width, width).Fill((float)_weights[row]);
        }

        return Backend.Mean(Backend.Multiply(values, Tensor.From(values.Shape, spread)));
    }

    /// <summary>The same rows, each laid out <paramref name="times"/> times in a row, as a batch of several answers a row is.</summary>
    internal Reduction Repeated(int times) =>
        _weights is null ? this : new(Backend, [.. _weights.SelectMany(weight => Enumerable.Repeat(weight, times))]);
}
