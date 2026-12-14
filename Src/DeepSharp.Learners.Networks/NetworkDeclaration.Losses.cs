// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public sealed partial class NetworkDeclaration
{
    /// <summary>Judges the answers by the mean of their squared differences: an answer that is an amount.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration MeanSquaredError() => Judged("meanSquaredError");

    /// <summary>Judges one answer among several classes, read through a softmax.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration CrossEntropy() => Judged("crossEntropy");

    /// <summary>Judges an answer that is a chance, read through a sigmoid.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration BinaryCrossEntropy() => Judged("binaryCrossEntropy");

    /// <summary>Judges an answer of shares in an order by how far its shares have to move along the order, read through a softmax.</summary>
    /// <returns>The declaration.</returns>
    /// <remarks>Only an output whose answers are in an order can mean it: a distribution said to be ordered.</remarks>
    public NetworkDeclaration EarthMoversDistance() => Judged("earthMoversDistance");

    /// <summary>Judges one answer among several classes, read through a softmax, against answers softened by a share spread evenly over the classes.</summary>
    /// <param name="smoothing">The share: nought or more, below one.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration CrossEntropy(double smoothing) => Judged("crossEntropy", Smoothed(smoothing));

    /// <summary>Judges an answer that is a chance, read through a sigmoid, against answers moved a share of the way towards a half.</summary>
    /// <param name="smoothing">The share: nought or more, below one.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration BinaryCrossEntropy(double smoothing) => Judged("binaryCrossEntropy", Smoothed(smoothing));

    /// <summary>Judges the answers by the mean of the size of their differences: an amount, some far off.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration MeanAbsoluteError() => Judged("meanAbsoluteError");

    /// <summary>Judges the answers by half the square of the difference near them and its size further off: an amount with outliers.</summary>
    /// <param name="delta">How far from the answer the loss stops being squared; one, as both libraries leave it, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Huber(double delta = NetworkWords.HuberDelta) => Judged("huber", new PartSetting("delta", PartValue.Of(delta)));

    /// <summary>Judges the answers by the pinball loss of a quantile: the value the answer stays below that share of the time.</summary>
    /// <param name="quantile">The share: above nought and below one.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Quantile(double quantile) => Judged("quantile", new PartSetting("quantile", PartValue.Of(quantile)));

    /// <summary>Judges labels by a binary cross-entropy that weighs down the ones the network is already sure of, read through a sigmoid: a rare class.</summary>
    /// <param name="gamma">How hard a sure label is weighed down; two, as both libraries leave it, unless said.</param>
    /// <param name="alpha">
    /// What a one is weighed by, and a nought by one less it, or minus one for no weight, as torchvision writes it; each library's own,
    /// unless said: a quarter in torchvision, none in Keras.
    /// </param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Focal(double gamma = NetworkWords.FocalGamma, double? alpha = null) => Judged(
        "focal",
        new PartSetting("gamma", PartValue.Of(gamma)),
        new PartSetting("alpha", PartValue.Of(alpha ?? _words.Unsaid(NetworkWords.FocalAlpha))));

    /// <summary>Judges labels by how far each answer falls short of a margin of one on its side of nought, as Keras's hinge does; read by the side it falls.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Hinge() => Judged("hinge");

    /// <summary>Judges counts by the negative log-likelihood of a Poisson count.</summary>
    /// <param name="logInput">
    /// Whether the network answers with the logarithm of each count's rate; each library's own, unless said: the logarithm in
    /// PyTorch, the rate itself in Keras.
    /// </param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Poisson(bool? logInput = null) => Judged(
        "poisson",
        new PartSetting("logInput", PartValue.Of(logInput ?? _words.Unsaid(NetworkWords.CountLogInput))),
        new PartSetting("epsilon", PartValue.Of(_words.Unsaid(NetworkWords.CountEpsilon))));
}
