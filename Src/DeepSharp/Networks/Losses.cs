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
        ArgumentNullException.ThrowIfNull(outputs);
        ArgumentNullException.ThrowIfNull(answers);
        ArgumentNullException.ThrowIfNull(backend);

        if (outputs.Shape != answers.Shape)
        {
            throw new ArgumentException(
                $"A loss compares each output with its answer, and was handed {outputs.Shape} outputs and {answers.Shape} answers.", nameof(answers));
        }

        return Computed(outputs, answers, backend);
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

    /// <summary>The loss of a batch whose outputs and answers are of one shape.</summary>
    /// <param name="outputs">The network's raw outputs.</param>
    /// <param name="answers">The answers, of the same shape.</param>
    /// <param name="backend">The backend the arithmetic runs on.</param>
    /// <returns>One value with no axes.</returns>
    protected abstract Tensor Computed(Tensor outputs, Tensor answers, ITensorBackend backend);

    /// <summary>Why a row's answers cannot be trained against; nothing, unless the loss says otherwise.</summary>
    /// <param name="answers">One row's answers.</param>
    /// <returns>The reason, or nothing.</returns>
    protected virtual string? Refused(IReadOnlyList<double> answers) => null;
}
