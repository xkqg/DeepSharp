// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public sealed partial class NetworkDeclaration
{
    /// <summary>How the run goes: the number every draw is worked out from, how many passes, and how many rows a step.</summary>
    /// <param name="seed">The number every random draw of the run is worked out from.</param>
    /// <param name="epochs">How many times the run goes over the training rows, at most; a hundred, unless said.</param>
    /// <param name="batch">How many rows one step is worked out from; thirty-two, unless said, as both libraries leave it.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Run(int seed, int epochs = LearnNetworkStep.DefaultEpochs, int batch = LearnNetworkStep.DefaultBatch)
    {
        _seed = seed;
        _epochs = epochs;
        _batch = batch;

        return this;
    }

    /// <summary>Stops the run once the validation loss has not fallen for as many passes as it waits.</summary>
    /// <param name="patience">How many passes without a better one it waits.</param>
    /// <param name="least">How far the loss has to fall below the best for a pass to count as better; nothing, unless said.</param>
    /// <param name="restoreBest">Whether the run ends holding the numbers of its best pass; it does, unless said otherwise.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration StoppingAfter(int patience, double least = NetworkWords.StoppingLeast, bool restoreBest = NetworkWords.StoppingBest)
    {
        _stopping = new PartDeclaration("patience", [
            new PartSetting("patience", PartValue.Of(patience)),
            new PartSetting("least", PartValue.Of(least)),
            new PartSetting("best", PartValue.Of(restoreBest)),
        ]);

        return this;
    }

    /// <summary>Stops the run once a measure of the validation rows has not improved for as many passes as it waits.</summary>
    /// <param name="patience">How many passes without a better one it waits.</param>
    /// <param name="watching">The measure every pass is judged by, as a report takes it: better higher or lower as the measure is.</param>
    /// <param name="least">How far the measure has to improve on the best for a pass to count as better; nothing, unless said.</param>
    /// <param name="restoreBest">Whether the run ends holding the numbers of its best pass; it does, unless said otherwise.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration StoppingAfter(int patience, Metric watching, double least = NetworkWords.StoppingLeast, bool restoreBest = NetworkWords.StoppingBest)
    {
        StoppingAfter(patience, least, restoreBest);
        _stopping = _stopping with { Settings = [.. _stopping.Settings, new PartSetting("watch", PartValue.Of(watching.Word()))] };

        return this;
    }

    /// <summary>Multiplies the rate by a factor every so many epochs: PyTorch's StepLR.</summary>
    /// <param name="every">How many epochs pass between two falls.</param>
    /// <param name="factor">What the rate is multiplied by at each fall; a tenth, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>One schedule a declaration: the last that is said is the one written.</remarks>
    public NetworkDeclaration StepDecay(int every, double factor = NetworkWords.FallFactor) =>
        Scheduled("stepDecay", new PartSetting("every", PartValue.Of(every)), new PartSetting("factor", PartValue.Of(factor)));

    /// <summary>Multiplies the rate by a factor every epoch: PyTorch's ExponentialLR.</summary>
    /// <param name="factor">What the rate is multiplied by from one epoch to the next.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>One schedule a declaration: the last that is said is the one written.</remarks>
    public NetworkDeclaration ExponentialDecay(double factor) => Scheduled("exponentialDecay", new PartSetting("factor", PartValue.Of(factor)));

    /// <summary>Lowers the rate along half a cosine to its least over so many epochs: PyTorch's CosineAnnealingLR.</summary>
    /// <param name="epochs">How many epochs the fall takes.</param>
    /// <param name="minimum">The least rate, reached at the last of them; nought, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>One schedule a declaration: the last that is said is the one written.</remarks>
    public NetworkDeclaration CosineDecay(int epochs, double minimum = NetworkWords.FallLeast) =>
        Scheduled("cosineDecay", new PartSetting("epochs", PartValue.Of(epochs)), new PartSetting("minimum", PartValue.Of(minimum)));

    /// <summary>
    /// Warms the rate up in a straight line from a share of itself to the whole of it over so many epochs, and holds it after:
    /// PyTorch's LinearLR.
    /// </summary>
    /// <param name="epochs">How many epochs the warm-up takes.</param>
    /// <param name="start">The share of the rate the first epoch takes, above nought and at most one; a third, unless said, as PyTorch leaves it.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>
    /// One schedule a declaration: the last that is said is the one written, so a warm-up declared here hands over to the
    /// optimizer's own rate. A warm-up that hands over to a decay is written as code, as a <c>LinearWarmup</c> holding the
    /// schedule that follows it.
    /// </remarks>
    public NetworkDeclaration WarmUp(int epochs, double start = NetworkWords.WarmupStart) =>
        Scheduled("linearWarmup", new PartSetting("epochs", PartValue.Of(epochs)), new PartSetting("start", PartValue.Of(start)));

    /// <summary>
    /// Lowers the rate by a factor once the training loss has stopped falling for as many epochs as it waits: PyTorch's
    /// ReduceLROnPlateau, watching the training loss and never the validation loss.
    /// </summary>
    /// <param name="patience">How many epochs without a fall are waited out; ten, unless said, as PyTorch leaves it.</param>
    /// <param name="factor">What the rate is multiplied by when it is lowered, above nought and below one; a tenth, unless said.</param>
    /// <param name="minimum">The least rate it is lowered to; nought, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>
    /// One schedule a declaration: the last that is said is the one written. A fall counts when the loss is a ten-thousandth below
    /// the best, and no epochs are left uncounted after a lowering; a file says other numbers, and code says them as a
    /// <c>TrainingPlateau</c> with a threshold and a cooldown.
    /// </remarks>
    public NetworkDeclaration Plateau(int patience = NetworkWords.PlateauWait, double factor = NetworkWords.PlateauFactor, double minimum = NetworkWords.PlateauLeast) =>
        Scheduled(
            "trainingPlateau",
            new PartSetting("patience", PartValue.Of(patience)),
            new PartSetting("factor", PartValue.Of(factor)),
            new PartSetting("threshold", PartValue.Of(1e-4)),
            new PartSetting("cooldown", PartValue.Of(0)),
            new PartSetting("minimum", PartValue.Of(minimum)));

    /// <summary>
    /// Clips every step's gradients to the given norm together before they move the network, as PyTorch's
    /// <c>clip_grad_norm_</c> clips them.
    /// </summary>
    /// <param name="norm">The most norm the gradients may have together.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The norm is not a number above nought.</exception>
    public NetworkDeclaration ClipGradients(double norm)
    {
        _clip = new GradientClip(norm).MaxNorm;

        return this;
    }

    /// <summary>
    /// Clips every value of a step's gradients to the given bound either side of nothing before they move the network, as
    /// PyTorch's <c>clip_grad_value_</c> does; before the whole norm is clipped, when it is.
    /// </summary>
    /// <param name="bound">The most any value may reach: a number above nothing.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The bound is not a finite number above nothing.</exception>
    public NetworkDeclaration ClipValue(double bound)
    {
        _clipValue = new FitOptions(0) { ClipValue = bound }.ClipValue!.Value;

        return this;
    }

    /// <summary>Takes a step from the mean of the gradients of so many batches, as accumulating gradients does.</summary>
    /// <param name="batches">How many batches go into a step: one or more.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is below one.</exception>
    /// <remarks>A window never goes across the end of an epoch: the last batches of one are stepped as a window of however many are left.</remarks>
    public NetworkDeclaration StepEvery(int batches)
    {
        _stepEvery = new FitOptions(0) { StepEvery = batches }.StepEvery;

        return this;
    }

    /// <summary>Keeps an exponential moving average of the weights, written over them when the run ends.</summary>
    /// <param name="share">The share of itself the average keeps at every step: above nothing and below one.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is not a share above nothing and below one.</exception>
    public NetworkDeclaration Average(double share)
    {
        _average = new FitOptions(0) { Average = share }.Average!.Value;

        return this;
    }

    /// <summary>
    /// Judges every epoch by the average of the weights rather than by the weights as they are, so early stopping watches — and,
    /// where it restores the best, brings back — the weights the run ends holding.
    /// </summary>
    /// <returns>The declaration.</returns>
    /// <remarks>Said of a run that keeps no <see cref="Average"/>, the step is refused where it is made.</remarks>
    public NetworkDeclaration JudgedByAverage()
    {
        _judgedByAverage = true;

        return this;
    }

    /// <summary>
    /// Scales the loss by a scale that begins at the given number, so that small gradients survive an engine that keeps its work in a
    /// narrow width: lowered when a step's gradients are not numbers, raised after a run of clean steps, as PyTorch's gradient scaler
    /// does. Another growth, interval or backoff is code: a <see cref="FitOptions"/> with its own <c>LossScale</c>.
    /// </summary>
    /// <param name="initial">The scale the run begins at: a power of two, such as 65536.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is not a power of two above nothing.</exception>
    public NetworkDeclaration LossScale(double initial)
    {
        _lossScale = global::DeepSharp.Networks.LossScale.Dynamic(initial).Initial;

        return this;
    }

    /// <summary>
    /// Throws the workings of every layer away after its forward pass and works them out again when the way back reaches it, so that a
    /// larger batch fits in the same memory: one more forward pass, and no number of the run changed. It pays for layers whose workings
    /// are larger than what they make — attention, a recurrent layer, a block — and little for a stack of dense layers. Which layers, rather
    /// than all of them, is code: a <c>FitOptions</c> with its own <c>Recompute</c>.
    /// </summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Recompute()
    {
        _recompute = true;

        return this;
    }

    /// <summary>Runs on the engine that goes by this name.</summary>
    /// <param name="engine">The engine's name, as the application gives it — and with it, the device it works on.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration On(string engine)
    {
        _engine = engine;

        return this;
    }
}
