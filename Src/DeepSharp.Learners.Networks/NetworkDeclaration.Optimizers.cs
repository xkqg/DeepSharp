// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public sealed partial class NetworkDeclaration
{
    /// <summary>Moves the network's numbers against their gradients.</summary>
    /// <param name="rate">How far one step moves them; each library's own, unless said.</param>
    /// <param name="momentum">How much of the last step's velocity carries on; none, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Sgd(double? rate = null, double momentum = NetworkWords.Carried)
    {
        _optimizer = new PartDeclaration("sgd", [
            new PartSetting("rate", PartValue.Of(rate ?? _words.Unsaid(NetworkWords.SgdRate))),
            new PartSetting("momentum", PartValue.Of(momentum)),
        ]);

        return this;
    }

    /// <summary>Moves the network's numbers by a running mean of their gradients over the root of a running mean of their squares.</summary>
    /// <param name="rate">How far one step moves them; a thousandth, unless said, as both libraries leave it.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; each library's own, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Adam(double rate = NetworkWords.StepRate, double? epsilon = null)
    {
        _optimizer = new PartDeclaration("adam", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(AdamFamily.DefaultBetas.First)),
            new PartSetting("secondMoment", PartValue.Of(AdamFamily.DefaultBetas.Second)),
            new PartSetting("epsilon", PartValue.Of(epsilon ?? _words.Unsaid(NetworkWords.AdamEpsilon))),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers as Adam does, every number shrunk towards nought before its step, apart from its gradient:
    /// PyTorch's AdamW.
    /// </summary>
    /// <param name="rate">How far one step moves them; a thousandth, unless said.</param>
    /// <param name="weightDecay">How far every number is shrunk at each step, as a share of the step's rate; a hundredth, unless said.</param>
    /// <param name="betas">How much of each running mean carries on; nine tenths and 0.999, unless said.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; a hundred-millionth, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>
    /// The numbers left unsaid are PyTorch's in both vocabularies. Keras's AdamW decays the same way and leaves a decay of
    /// 0.004 and an epsilon of a ten-millionth unsaid; a declaration in Keras's words that wants those names them.
    /// </remarks>
    public NetworkDeclaration AdamW(double rate = NetworkWords.StepRate, double weightDecay = NetworkWords.Decay, Betas? betas = null, double epsilon = AdamFamily.DefaultEpsilon)
    {
        var said = betas ?? AdamFamily.DefaultBetas;

        _optimizer = new PartDeclaration("adamw", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(said.First)),
            new PartSetting("secondMoment", PartValue.Of(said.Second)),
            new PartSetting("epsilon", PartValue.Of(epsilon)),
            new PartSetting("weightDecay", PartValue.Of(weightDecay)),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers by their gradients over the root of a running mean of the squares of their gradients:
    /// PyTorch's RMSprop. Declared in PyTorch's words only.
    /// </summary>
    /// <param name="rate">How far one step moves them; a hundredth, unless said.</param>
    /// <param name="alpha">How much of the running mean of the squares carries on; 0.99, unless said.</param>
    /// <param name="momentum">How much of the last step carries into the next; none, unless said.</param>
    /// <param name="epsilon">The small number added to the root so nothing is divided by nought; a hundred-millionth, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">
    /// The network is declared in Keras's words: Keras's RMSprop adds its epsilon under the root and carries the rate in its
    /// momentum, so its words would name an optimizer this library does not run.
    /// </exception>
    public NetworkDeclaration RmsProp(double rate = NetworkWords.SquaresRate, double alpha = NetworkWords.SquaresAlpha, double momentum = NetworkWords.Carried, double epsilon = AdamFamily.DefaultEpsilon)
    {
        RequirePyTorchsWords("RMSprop", "RmsProp");

        _optimizer = new PartDeclaration("rmsprop", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("alpha", PartValue.Of(alpha)),
            new PartSetting("epsilon", PartValue.Of(epsilon)),
            new PartSetting("momentum", PartValue.Of(momentum)),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers as Adam does, with Nesterov's momentum warmed up over the steps: PyTorch's NAdam. Declared
    /// in PyTorch's words only.
    /// </summary>
    /// <param name="rate">How far one step moves them; two thousandths, unless said.</param>
    /// <param name="betas">How much of each running mean carries on; nine tenths and 0.999, unless said.</param>
    /// <param name="momentumDecay">How fast the momentum warms up over the steps; four thousandths, unless said.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; a hundred-millionth, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">
    /// The network is declared in Keras's words: Keras's Nadam holds its momentum's decay fixed and leaves other numbers
    /// unsaid, so its words would name an optimizer this library does not run.
    /// </exception>
    public NetworkDeclaration Nadam(double rate = NetworkWords.NesterovRate, Betas? betas = null, double momentumDecay = NetworkWords.WarmingDecay, double epsilon = AdamFamily.DefaultEpsilon)
    {
        RequirePyTorchsWords("Nadam", "Nadam");

        var said = betas ?? AdamFamily.DefaultBetas;

        _optimizer = new PartDeclaration("nadam", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(said.First)),
            new PartSetting("secondMoment", PartValue.Of(said.Second)),
            new PartSetting("epsilon", PartValue.Of(epsilon)),
            new PartSetting("momentumDecay", PartValue.Of(momentumDecay)),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers as Adam does, with the step rectified once the running mean of the squares has seen
    /// enough of the gradients to trust its spread: PyTorch's RAdam. Declared in PyTorch's words only.
    /// </summary>
    /// <param name="rate">How far one step moves them; a thousandth, unless said.</param>
    /// <param name="betas">How much of each running mean carries on; nine tenths and 0.999, unless said.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; a hundred-millionth, unless said.</param>
    /// <param name="decoupledWeightDecay">Whether a weight decay said after shrinks the parameter first, decoupled from the gradient, as AdamW's does; it is not, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, which names no RAdam.</exception>
    public NetworkDeclaration RAdam(double rate = NetworkWords.StepRate, Betas? betas = null, double epsilon = AdamFamily.DefaultEpsilon, bool decoupledWeightDecay = false)
    {
        RequirePyTorchsWords("RAdam", "RAdam");

        var said = betas ?? AdamFamily.DefaultBetas;

        _optimizer = new PartDeclaration("radam", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(said.First)),
            new PartSetting("secondMoment", PartValue.Of(said.Second)),
            new PartSetting("epsilon", PartValue.Of(epsilon)),
            new PartSetting("decoupledWeightDecay", PartValue.Of(decoupledWeightDecay)),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers against the sign of an interpolation of a kept momentum and its gradient: lucidrains's
    /// <c>lion-pytorch</c>, since PyTorch ships no Lion of its own. Declared in PyTorch's words only.
    /// </summary>
    /// <param name="rate">How far one step moves them; a ten-thousandth, unless said.</param>
    /// <param name="betas">How much the step's interpolation takes of the kept momentum, and how much the kept momentum itself carries on after the step; nine tenths and 0.99, unless said.</param>
    /// <param name="weightDecay">How far every number is shrunk towards nought at each step, decoupled from the gradient; nought, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, which names no Lion this library runs.</exception>
    public NetworkDeclaration Lion(double rate = NetworkWords.LionRate, Betas? betas = null, double weightDecay = NetworkWords.CoupledDecay)
    {
        RequirePyTorchsWords("Lion", "Lion");

        var said = betas ?? new Betas(0.9, 0.99);

        _optimizer = new PartDeclaration("lion", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(said.First)),
            new PartSetting("secondMoment", PartValue.Of(said.Second)),
            new PartSetting("weightDecay", PartValue.Of(weightDecay)),
        ]);

        return this;
    }

    /// <summary>
    /// Moves the network's numbers by a running mean of its gradients and of how they differ step to step, over the root of
    /// a running mean of their combined squares: sail-sg's <c>Adan</c>, since PyTorch ships no Adan of its own. Declared in
    /// PyTorch's words only.
    /// </summary>
    /// <param name="rate">How far one step moves them; a thousandth, unless said.</param>
    /// <param name="betas">How much of each running mean carries on; 0.98, 0.92 and 0.99, unless said, as sail-sg's own leaves them.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; a hundred-millionth, unless said.</param>
    /// <param name="weightDecay">How far every number is shrunk, by its proximal division after the step; nought, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, which names no Adan.</exception>
    public NetworkDeclaration Adan(double rate = NetworkWords.StepRate, AdanBetas? betas = null, double epsilon = AdamFamily.DefaultEpsilon, double weightDecay = NetworkWords.CoupledDecay)
    {
        RequirePyTorchsWords("Adan", "Adan");

        var said = betas ?? new AdanBetas(0.98, 0.92, 0.99);

        _optimizer = new PartDeclaration("adan", [
            new PartSetting("rate", PartValue.Of(rate)),
            new PartSetting("firstMoment", PartValue.Of(said.First)),
            new PartSetting("secondMoment", PartValue.Of(said.Second)),
            new PartSetting("thirdMoment", PartValue.Of(said.Third)),
            new PartSetting("epsilon", PartValue.Of(epsilon)),
            new PartSetting("weightDecay", PartValue.Of(weightDecay)),
        ]);

        return this;
    }

    /// <summary>
    /// Adds a share of every number to its gradient before the step moves it, as PyTorch's <c>weight_decay</c> does for SGD, Adam,
    /// RMSprop and NAdam. Declared in PyTorch's words only.
    /// </summary>
    /// <param name="decay">The share: nought or more.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, where the weight decay is decoupled from the gradient.</exception>
    /// <remarks>Said before or after the optimizer; it is held until the step is made, and refused then by an optimizer that has none (AdamW has its own).</remarks>
    public NetworkDeclaration WeightDecay(double decay)
    {
        RequirePyTorchsOption("WeightDecay", "adds a share of every number to its gradient, which Keras's weight_decay does not: it decays the number itself");
        _decay = decay;

        return this;
    }

    /// <summary>Lets the velocity take in less of each new gradient, but not the first: PyTorch's SGD <c>dampening</c>. Declared in PyTorch's words only.</summary>
    /// <param name="dampening">The share left out: from nothing to one.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, where SGD has no dampening.</exception>
    public NetworkDeclaration Dampening(double dampening)
    {
        RequirePyTorchsOption("Dampening", "lets the velocity take in less of each new gradient, which Keras's SGD has no word for");
        _dampening = dampening;

        return this;
    }

    /// <summary>Takes the step from the gradient plus the momentum times the velocity, as Nesterov has it: PyTorch's SGD <c>nesterov</c>. Declared in PyTorch's words only.</summary>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words.</exception>
    /// <remarks>It needs a momentum above nothing and no dampening, and the step that is made refuses it without.</remarks>
    public NetworkDeclaration Nesterov()
    {
        RequirePyTorchsOption("Nesterov", "takes the step from the gradient plus the momentum times the velocity");
        _nesterov = true;

        return this;
    }

    /// <summary>Takes the step over the largest mean of the squares there has been, as AMSGrad has it: PyTorch's <c>amsgrad</c> for Adam and AdamW. Declared in PyTorch's words only.</summary>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words, whose AMSGrad places its epsilon otherwise.</exception>
    public NetworkDeclaration AmsGrad()
    {
        RequirePyTorchsOption("AmsGrad", "takes the step over the largest mean of the squares there has been, which Keras's Adam works out with its epsilon placed otherwise");
        _amsgrad = true;

        return this;
    }

    /// <summary>Takes the root of the mean of the squares less the square of the mean of the gradients: PyTorch's RMSprop <c>centered</c>. Declared in PyTorch's words only.</summary>
    /// <returns>The declaration.</returns>
    /// <exception cref="NotSupportedException">The network is declared in Keras's words.</exception>
    public NetworkDeclaration Centered()
    {
        RequirePyTorchsOption("Centered", "takes the root of the mean of the squares less the square of the mean of the gradients");
        _centered = true;

        return this;
    }
}
