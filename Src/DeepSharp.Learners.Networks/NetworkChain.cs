// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// Declaring a network in the chain that prepares its rows, in either of the two vocabularies.
/// </summary>
/// <remarks>
/// The course from raw data to a validated model is one artefact: the steps that prepare the rows, and then the network
/// those rows train. Both doors write the same declaration — the words TensorFlow and Keras use and the words PyTorch
/// uses lower onto one model, and both run on whichever engine the declaration names. Where a caller leaves a number
/// unsaid, each door fills in the number its own library leaves there, and the declaration writes it down, so the file
/// says which run was asked for rather than which library asked for it.
/// </remarks>
public static class NetworkChainExtensions
{
    extension(FittingBuilder fitting)
    {
        /// <summary>Declares the network this pipeline trains, in the words PyTorch uses.</summary>
        /// <param name="network">The network: its layers, what moves them, what judges them, and how the run goes.</param>
        /// <returns>The chain, with the network declared.</returns>
        /// <exception cref="ArgumentNullException">There is no chain, or nothing describes the network.</exception>
        /// <exception cref="DeclarationException">The declaration names no answer yet, or already names a learner.</exception>
        public FittingBuilder WithTorch(Func<NetworkDeclaration, NetworkDeclaration> network)
        {
            ArgumentNullException.ThrowIfNull(fitting);
            ArgumentNullException.ThrowIfNull(network);

            return fitting.Add(NetworkDeclaration.Written(Vocabularies.Torch, network));
        }

        /// <summary>Declares the network this pipeline trains, in the words TensorFlow and Keras use.</summary>
        /// <param name="network">The network: its layers, what moves them, what judges them, and how the run goes.</param>
        /// <returns>The chain, with the network declared.</returns>
        /// <exception cref="ArgumentNullException">There is no chain, or nothing describes the network.</exception>
        /// <exception cref="DeclarationException">The declaration names no answer yet, or already names a learner.</exception>
        public FittingBuilder WithTensorflow(Func<NetworkDeclaration, NetworkDeclaration> network)
        {
            ArgumentNullException.ThrowIfNull(fitting);
            ArgumentNullException.ThrowIfNull(network);

            return fitting.Add(NetworkDeclaration.Written(Vocabularies.Keras, network));
        }
    }
}

/// <summary>Which library's words a network is declared in, and whose numbers fill in what a caller leaves unsaid.</summary>
public enum Vocabularies
{
    /// <summary>PyTorch's: Adam's epsilon a hundred-millionth, as <c>torch.optim.Adam</c> leaves it.</summary>
    Torch,

    /// <summary>TensorFlow's and Keras's: Adam's epsilon a ten-millionth, as <c>keras.optimizers.Adam</c> leaves it.</summary>
    Keras,
}

/// <summary>
/// A network written out word by word: add the layers, say what moves them and what judges them, say how the run goes.
/// </summary>
/// <remarks>
/// The shape both libraries already use — stack the layers, compile the model, fit it to the data — written as one
/// chain, and it ends as a step in the pipeline's own declaration. Every number is written down, the ones a caller
/// names and the ones their library leaves unsaid alike.
/// </remarks>
public sealed partial class NetworkDeclaration
{
    private readonly List<PartDeclaration> _layers = [];
    private readonly Vocabularies _words;

    private PartDeclaration _optimizer;
    private PartDeclaration _loss;
    private PartDeclaration _stopping;
    private PartDeclaration _schedule = NetworkWords.NoSchedule;
    private double _clip;
    private double _clipValue;
    private int _stepEvery = LearnNetworkStep.DefaultStepEvery;
    private double _average;
    private bool _judgedByAverage;
    private double _lossScale;
    private bool _recompute;
    private double? _decay;
    private double? _dampening;
    private bool _nesterov;
    private bool _amsgrad;
    private bool _centered;
    private string _engine = LearnNetworkStep.LightEngine;
    private int _seed = DeclaredSeeds.Run;
    private int _epochs = LearnNetworkStep.DefaultEpochs;
    private int _batch = LearnNetworkStep.DefaultBatch;

    internal NetworkDeclaration(Vocabularies words)
    {
        _words = words;
        _optimizer = default;
        _loss = default;
        _stopping = NetworkWords.NoStopping;
    }

    // The step a network written in a vocabulary stands as.
    internal static LearnNetworkStep Written(Vocabularies words, Func<NetworkDeclaration, NetworkDeclaration> network) => network(new NetworkDeclaration(words)).Step();

    // The step this declaration stands as, held to every rule a step written by hand is held to.
    internal LearnNetworkStep Step() => new(_layers, WithOptions(_optimizer), _loss)
    {
        Schedule = _schedule,
        Clip = _clip,
        ClipValue = _clipValue,
        StepEvery = _stepEvery,
        Average = _average,
        JudgedByAverage = _judgedByAverage,
        LossScaleStart = _lossScale,
        Recompute = _recompute,
        Stopping = _stopping,
        Engine = _engine,
        Seed = _seed,
        Epochs = _epochs,
        Batch = _batch,
    };

    private NetworkDeclaration Layer(string kind, params PartSetting[] settings) => Layer(new PartDeclaration(kind, settings));

    // A rule for the layer written last, said as a setting its word takes: refused by name by a word that takes none.
    private NetworkDeclaration OnTheLastLayer(string door, string key, double value) => OnTheLastLayer(door, key, PartValue.Of(value));

    private NetworkDeclaration OnTheLastLayer(string door, string key, bool value) => OnTheLastLayer(door, key, PartValue.Of(value));

    private NetworkDeclaration OnTheLastLayer(string door, string key, PartValue value)
    {
        if (_layers.Count == 0)
        {
            throw new InvalidOperationException($"{door} is said of the layer written last, and none is written yet.");
        }

        var last = _layers[^1];

        if (Kind(last.Kind).Setting(key) is null)
        {
            throw new NotSupportedException($"A '{last.Kind}' takes no '{key}', so {door} cannot be said of it: say it of a layer that learns numbers.");
        }

        _layers[^1] = last.With(key, value);

        return this;
    }

    private NetworkDeclaration Layer(PartDeclaration layer)
    {
        _layers.Add(layer);

        return this;
    }

    // The kind of layer a name stands for, so that a layer is declared from what its kind starts with rather than from keys
    // written out again here.
    private static PartKind Kind(string name) => NetworkWords.LayerVocabulary.Kind(name);

    private NetworkDeclaration Judged(string kind, params PartSetting[] settings)
    {
        _loss = new PartDeclaration(kind, settings);

        return this;
    }

    // The smoothing of a loss of classes, written only where there is some, so an unsoftened loss is declared as it always was.
    private static PartSetting[] Smoothed(double smoothing) => smoothing is 0d ? [] : [new PartSetting("smoothing", PartValue.Of(smoothing))];

    private NetworkDeclaration Scheduled(string kind, params PartSetting[] settings)
    {
        _schedule = new PartDeclaration(kind, settings);

        return this;
    }

    // The optimizer with the options said beside it, each held until now: an option the optimizer's word does not take is refused
    // by name, here, where the optimizer is known.
    private PartDeclaration WithOptions(PartDeclaration optimizer)
    {
        optimizer = Optioned(optimizer, "WeightDecay", "weightDecay", _decay is { } decay ? PartValue.Of(decay) : null);
        optimizer = Optioned(optimizer, "Dampening", "dampening", _dampening is { } dampening ? PartValue.Of(dampening) : null);
        optimizer = Optioned(optimizer, "Nesterov", "nesterov", _nesterov ? PartValue.Of(true) : null);
        optimizer = Optioned(optimizer, "AmsGrad", "amsgrad", _amsgrad ? PartValue.Of(true) : null);

        return Optioned(optimizer, "Centered", "centered", _centered ? PartValue.Of(true) : null);
    }

    private static PartDeclaration Optioned(PartDeclaration optimizer, string door, string key, PartValue? said)
    {
        if (said is not { } value)
        {
            return optimizer;
        }

        if (optimizer.Kind is null || NetworkWords.OptimizerVocabulary.Kind(optimizer.Kind).Setting(key) is null)
        {
            throw new NotSupportedException($"{door} is not something {(optimizer.Kind is null ? "no optimizer" : $"the '{optimizer.Kind}' optimizer")} takes: name an optimizer that does.");
        }

        // AdamW's, Lion's and Adan's weight decay is their own, decoupled or proximal, and said as their own number; RAdam's
        // is its own only once it is declared with its own decoupled decay — any other optimizer's weightDecay is the one
        // WeightDecay adds to the gradient, which is the setting these four do not take by that door.
        if (key == "weightDecay" && optimizer.Kind is "adamw" or "lion" or "adan")
        {
            throw new NotSupportedException($"WeightDecay adds a share of every number to its gradient, which the '{optimizer.Kind}' optimizer does not: its weight decay is its own, said as its own number.");
        }

        if (key == "weightDecay" && optimizer.Kind == "radam" && optimizer.YesOrNo("decoupledWeightDecay"))
        {
            throw new NotSupportedException("WeightDecay adds a share of every number to its gradient, which RAdam's decoupled weight decay does not: say RAdam(weightDecay: …, decoupledWeightDecay: true) instead.");
        }

        return optimizer.With(key, value);
    }

    // An option of PyTorch's optimizers that Keras's words cannot say, refused in them rather than written as something else.
    private void RequirePyTorchsOption(string door, string meaning) =>
        _words.RequirePyTorchs(door, $"{door} {meaning}, and this library runs it as PyTorch's optimizers do");

    // An optimizer whose Keras namesake runs other arithmetic is declared in PyTorch's words only, and refused in Keras's
    // rather than written down as an optimizer they would name otherwise.
    private void RequirePyTorchsWords(string keras, string door) =>
        _words.RequirePyTorchs(door, $"Keras's {keras} works its steps out otherwise than PyTorch's, which this library runs");
}
