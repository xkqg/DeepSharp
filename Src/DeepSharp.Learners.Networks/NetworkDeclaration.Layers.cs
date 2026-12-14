// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public sealed partial class NetworkDeclaration
{
    /// <summary>A layer that answers with this many numbers, each a weighted sum of the ones below it, plus a bias of its own.</summary>
    /// <param name="units">How many numbers it answers with.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>The form 0.9.0 had, kept so that a program built against it still finds it; the one below says the rest.</remarks>
    public NetworkDeclaration Dense(int units) => Dense(units, bias: true);

    /// <summary>A layer that answers with this many numbers, each a weighted sum of the ones below it.</summary>
    /// <param name="units">How many numbers it answers with.</param>
    /// <param name="bias">Whether the layer adds a bias of its own to every sum; it does, unless said.</param>
    /// <param name="weights">How the weights start; as PyTorch starts a linear layer's, unless said.</param>
    /// <param name="biasStart">How the bias starts, when there is one; as PyTorch starts it, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentException">The layer has no bias and says how its bias starts.</exception>
    /// <remarks>
    /// Saying none of the three is the layer this method always declared, written as it always was. Keras starts its dense
    /// layers at Glorot's weights and a bias of nought; neither vocabulary changes what is left unsaid, so a declaration that
    /// wants Keras's start says so: <c>weights: InitialiserWord.GlorotUniform, biasStart: InitialiserWord.Zeros</c>.
    /// </remarks>
    public NetworkDeclaration Dense(int units, bool bias = true, InitialiserWord? weights = null, InitialiserWord? biasStart = null)
    {
        var layer = Kind("dense").Declared().With("units", PartValue.Of(units)).With("bias", PartValue.Of(bias));

        if (weights is { } startWeights)
        {
            layer = layer.With("weights", PartValue.Of(startWeights.Word()));
        }

        if (biasStart is { } startBias)
        {
            layer = layer.With("biasStart", PartValue.Of(startBias.Word()));
        }

        return Layer(layer);
    }

    /// <summary>Adds a share of the sum of the absolute values of the weights of the layer written last to the loss, as Keras's L1 regularizer does.</summary>
    /// <param name="penalty">The share: nought or more.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is below nothing, or not a finite number.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last has no weights to penalise.</exception>
    /// <remarks>The reported loss includes it, in training and in validation, and only for numbers that learn.</remarks>
    public NetworkDeclaration L1(double penalty) => OnTheLastLayer("L1", "l1", new SlotRules { L1 = penalty }.L1);

    /// <summary>Adds a share of the sum of the squares of the weights of the layer written last to the loss, as Keras's L2 regularizer does.</summary>
    /// <param name="penalty">The share: nought or more.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is below nothing, or not a finite number.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last has no weights to penalise.</exception>
    /// <remarks>
    /// Keras's L2 has no half in it, and neither has this: a share of the squares themselves, which is not the weight decay an
    /// optimizer adds to the gradient — that one takes a half of it, so the two are the same number twice over.
    /// </remarks>
    public NetworkDeclaration L2(double penalty) => OnTheLastLayer("L2", "l2", new SlotRules { L2 = penalty }.L2);

    /// <summary>Holds the numbers of each unit of the layer written last under a norm after every step, as Keras's MaxNorm does.</summary>
    /// <param name="bound">The most norm a unit's numbers may have: above nothing.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is not a finite number above nothing.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last has no weights to bound.</exception>
    public NetworkDeclaration MaxNorm(double bound) => OnTheLastLayer("MaxNorm", "maxNorm", new SlotRules { MaxNorm = bound }.MaxNorm!.Value);

    /// <summary>Holds the numbers of the layer written last still, as Keras's trainable = False does: no step moves them.</summary>
    /// <returns>The declaration.</returns>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last has no numbers to hold.</exception>
    public NetworkDeclaration Held() => OnTheLastLayer("Held", "learns", false);

    /// <summary>Gives the numbers of the layer written last a share of the run's rate to move at: a learning rate of their own for a part of the network.</summary>
    /// <param name="share">The share of the rate: above nothing; one is the whole rate, as a layer that says none has.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">It is not a finite number above nothing.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last has no numbers to give a share.</exception>
    /// <remarks>
    /// PyTorch's learning rate of a parameter group, said of a layer, so a network read from elsewhere can be trained further with
    /// its first layers moving slower than its last. A step moves the layer's numbers by the rate the schedule gives the epoch
    /// times the share. To hold numbers still, say <see cref="Held"/>: a share of nothing is refused.
    /// </remarks>
    public NetworkDeclaration RateShare(double share) => OnTheLastLayer("RateShare", "rateShare", new SlotRules { RateShare = share }.RateShare!.Value);

    /// <summary>Keeps a low-rank pair beside the held kernel of the dense layer written last, as Keras's <c>enable_lora</c> does.</summary>
    /// <param name="rank">The rank of the pair: at least one.</param>
    /// <param name="alpha">What the pair's product is scaled by over the rank; the rank itself, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The rank is below one, or the alpha is not a finite number above nothing.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last is no dense layer.</exception>
    /// <remarks>
    /// The kernel is held still and the pair and the bias learn; the layer answers with the kernel's product plus the pair's,
    /// scaled by alpha over the rank. The network's file then names the seventh version of the network's part.
    /// </remarks>
    public NetworkDeclaration LowRank(int rank, double? alpha = null)
    {
        _ = new LowRank(rank, alpha);

        var ranked = OnTheLastLayer("LowRank", "rank", (double)rank);

        return alpha is { } scaled ? ranked.OnTheLastLayer("LowRank", "alpha", scaled) : ranked;
    }

    /// <summary>Gives the layer written last a name, so a later layer can take what it made and its numbers are found under it.</summary>
    /// <param name="name">The name: some text with no dot or comma in it, which is no whole number and is not <c>input</c>.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentException">The name cannot stand in a path, is a place, is the input's, or holds a comma.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last reads the rows as the pipeline hands them over, and is no step to name.</exception>
    /// <remarks>A layer called second holds second.weight, as the module a network written as code calls second does. The network's file then names the eighth version of the network's part.</remarks>
    public NetworkDeclaration Named(string name) => OnTheLastLayer("Named", "name", PartValue.Of(NetworkWords.StepName(name)));

    /// <summary>Has the layer written last work on the named steps instead of the one before it.</summary>
    /// <param name="steps">The names of the steps — <c>input</c> for the rows the network is handed; the place of a layer nobody named.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentException">No step is named, or a name is empty or holds a comma.</exception>
    /// <exception cref="InvalidOperationException">No layer is written yet.</exception>
    /// <exception cref="NotSupportedException">The layer written last reads the rows as the pipeline hands them over, and takes no steps.</exception>
    public NetworkDeclaration Takes(params string[] steps) => OnTheLastLayer("Takes", "takes", PartValue.Of(NetworkWords.StepList(steps)));

    /// <summary>Adds up what the named steps made, value by value: a residual block's way of handing on what it was given beside what it made.</summary>
    /// <param name="steps">The names of the steps added up: two or more, of one shape, <c>input</c> for the rows the network is handed.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentException">No step is named, or a name is empty or holds a comma.</exception>
    /// <remarks>Said of the steps, the join is a layer of its own and may be given a name after it.</remarks>
    public NetworkDeclaration Add(params string[] steps) => Layer("add", new PartSetting("takes", PartValue.Of(NetworkWords.StepList(steps))));

    /// <summary>Lays what the named steps made side by side along the last axis, in the order they are named: a block that reads everything made before it.</summary>
    /// <param name="steps">The names of the steps laid side by side: two or more, alike in every axis but the last, <c>input</c> for the rows the network is handed.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentException">No step is named, or a name is empty or holds a comma.</exception>
    public NetworkDeclaration Concatenate(params string[] steps) => Layer("concatenate", new PartSetting("takes", PartValue.Of(NetworkWords.StepList(steps))));

    /// <summary>Takes some of the columns of a row as a step of its own: how a network of two inputs reads each of them from the one row it is handed.</summary>
    /// <param name="first">The first column taken, counted from nought.</param>
    /// <param name="count">How many columns: one at least.</param>
    /// <returns>The declaration.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The first column is below nought, or no column is taken.</exception>
    /// <remarks>It takes the step before it unless <see cref="Takes"/> says <c>input</c> after it, which is how each input of a network of two is cut from the row.</remarks>
    public NetworkDeclaration Columns(int first, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(first);
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);

        return Layer("columns", new PartSetting("first", PartValue.Of(first)), new PartSetting("count", PartValue.Of(count)));
    }

    /// <summary>A layer that leaves what is below nought at nought.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Relu() => Layer("relu");

    /// <summary>A layer that squashes every number between minus one and one.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Tanh() => Layer("tanh");

    /// <summary>A layer that squashes every number between nought and one.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Sigmoid() => Layer("sigmoid");

    /// <summary>A layer that leaves a share of the numbers out at every pass while training.</summary>
    /// <param name="rate">The share.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Dropout(double rate) => Layer("dropout", new PartSetting("rate", PartValue.Of(rate)));

    /// <summary>A variation that mirrors images at random while the network trains, and not while it answers.</summary>
    /// <param name="seed">The number the flips are drawn from: the layer's own, which the run's seed moves nothing of.</param>
    /// <param name="horizontal">Whether an image is mirrored across its columns.</param>
    /// <param name="vertical">Whether an image is mirrored across its rows.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>It varies the rows themselves, so it stands first, before any layer that learns.</remarks>
    public NetworkDeclaration RandomFlip(int seed, bool horizontal = true, bool vertical = false) => Layer(
        "randomFlip",
        new PartSetting("horizontal", PartValue.Of(horizontal)),
        new PartSetting("vertical", PartValue.Of(vertical)),
        new PartSetting("seed", PartValue.Of(seed)));

    /// <summary>A variation that shifts images at random while the network trains: each padded and a window of its own size cut out.</summary>
    /// <param name="pad">How many places an image is padded by on every side, and so how far it can move.</param>
    /// <param name="seed">The number the shifts are drawn from: the layer's own.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration RandomCrop(int pad, int seed) => Layer(
        "randomCrop", new PartSetting("pad", PartValue.Of(pad)), new PartSetting("seed", PartValue.Of(seed)));

    /// <summary>A variation that adds normal noise to every number while the network trains.</summary>
    /// <param name="spread">The standard deviation of the noise.</param>
    /// <param name="seed">The number the noise is drawn from: the layer's own.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration GaussianNoise(double spread, int seed) => Layer(
        "gaussianNoise", new PartSetting("spread", PartValue.Of(spread)), new PartSetting("seed", PartValue.Of(seed)));

    /// <summary>A layer that lays an example out as one row of numbers: an image as the row of its pixels.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Flatten() => Layer("flatten");

    /// <summary>A layer that brings every number to the mean and spread of the rows it was trained on.</summary>
    /// <param name="momentum">How much of what was measured before carries on; each library's own, unless said.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; each library's own, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>The form 0.9.0 had, kept so that a program built against it still finds it; it keeps a scale and a shift.</remarks>
    public NetworkDeclaration BatchNorm(double? momentum = null, double? epsilon = null) => BatchNorm(momentum, epsilon, scale: true);

    /// <summary>A layer that brings every number to the mean and spread of the rows it was trained on, with the libraries' own momentum and epsilon.</summary>
    /// <param name="scale">Whether it multiplies what it normalised by a scale of its own.</param>
    /// <param name="shift">Whether it adds a shift of its own; it does, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration BatchNorm(bool scale, bool shift = true) => BatchNorm(null, null, scale, shift);

    /// <summary>A layer that brings every number to the mean and spread of the rows it was trained on.</summary>
    /// <param name="momentum">How much of what was measured before carries on; each library's own, unless said.</param>
    /// <param name="epsilon">The small number added so nothing is divided by nought; each library's own, unless said.</param>
    /// <param name="scale">Whether it multiplies what it normalised by a scale of its own; it does, unless said.</param>
    /// <param name="shift">Whether it adds a shift of its own; it does, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration BatchNorm(double? momentum, double? epsilon, bool scale, bool shift = true) => Layer(
        Kind("batchNorm").Declared()
            .With("momentum", PartValue.Of(momentum ?? _words.Unsaid(NetworkWords.NormMomentum)))
            .With("epsilon", PartValue.Of(epsilon ?? _words.Unsaid(NetworkWords.NormEpsilon)))
            .With("scale", PartValue.Of(scale))
            .With("shift", PartValue.Of(shift)));

    /// <summary>A layer that brings every number of one row to that row's own mean and spread.</summary>
    /// <param name="epsilon">The small number added so nothing is divided by nought; each library's own, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>The form 0.9.0 had, kept so that a program built against it still finds it; it keeps a scale and a shift.</remarks>
    public NetworkDeclaration LayerNorm(double? epsilon = null) => LayerNorm(epsilon, scale: true);

    /// <summary>A layer that brings every number of one row to that row's own mean and spread, with the libraries' own epsilon.</summary>
    /// <param name="scale">Whether it multiplies what it normalised by a scale of its own.</param>
    /// <param name="shift">Whether it adds a shift of its own; it does, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration LayerNorm(bool scale, bool shift = true) => LayerNorm(null, scale, shift);

    /// <summary>A layer that brings every number of one row to that row's own mean and spread.</summary>
    /// <param name="epsilon">The small number added so nothing is divided by nought; each library's own, unless said.</param>
    /// <param name="scale">Whether it multiplies what it normalised by a scale of its own; it does, unless said.</param>
    /// <param name="shift">Whether it adds a shift of its own; it does, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration LayerNorm(double? epsilon, bool scale, bool shift = true) => Layer(
        Kind("layerNorm").Declared()
            .With("epsilon", PartValue.Of(epsilon ?? _words.Unsaid(NetworkWords.NormEpsilon)))
            .With("scale", PartValue.Of(scale))
            .With("shift", PartValue.Of(shift)));

    /// <summary>A layer that weighs every number by the share of a normal curve below it: the GELU.</summary>
    /// <param name="approximate">Whether it is the hyperbolic tangent's approximation; exact, as both libraries leave it, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Gelu(bool approximate = false) => Layer("gelu", new PartSetting("approximate", PartValue.Of(approximate)));

    /// <summary>A layer that weighs every number by its own sigmoid: the SiLU, also called swish.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Silu() => Layer("silu");

    /// <summary>A layer that weighs every number by the hyperbolic tangent of its softplus: mish.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Mish() => Layer("mish");

    /// <summary>A layer that leaves what is above nought and lets a share of what is below it through.</summary>
    /// <param name="negativeSlope">The share; each library's own, unless said: a hundredth in PyTorch, three tenths in Keras's layer.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration LeakyRelu(double? negativeSlope = null) =>
        Layer("leakyRelu", new PartSetting("negativeSlope", PartValue.Of(negativeSlope ?? _words.Unsaid(NetworkWords.LeakySlope))));

    /// <summary>A layer that leaves what is above nought and lets a share of what is below it through that it learns.</summary>
    /// <param name="eachFeature">
    /// Whether every number of the row learns a share of its own; each library's own, unless said: one share for them all in
    /// PyTorch, one for each in Keras.
    /// </param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration PRelu(bool? eachFeature = null) =>
        Layer("prelu", new PartSetting("eachFeature", PartValue.Of(eachFeature ?? _words.Unsaid(NetworkWords.SlopeOfEachFeature))));

    /// <summary>A layer that leaves what is above nought and bends what is below it towards minus alpha: the ELU.</summary>
    /// <param name="alpha">What it bends towards, below nought; one, as both libraries leave it, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Elu(double alpha = 1) => Layer("elu", new PartSetting("alpha", PartValue.Of(alpha)));

    /// <summary>A layer that bends as the ELU does at the alpha and the scale that keep a network's numbers normalised: the SELU.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Selu() => Layer("selu");

    /// <summary>A layer that turns the numbers of a row into shares of one whole.</summary>
    /// <returns>The declaration.</returns>
    /// <remarks>Last, before a cross-entropy, it is lifted into the loss, which applies the softmax itself.</remarks>
    public NetworkDeclaration Softmax() => Layer("softmax");

    /// <summary>A layer that divides every number of one row by the root of the mean of the row's squares, and scales it.</summary>
    /// <param name="epsilon">The small number added to the mean of the squares; each library's own, unless said.</param>
    /// <param name="scale">Whether it scales what it normalised by a scale of its own; it does, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration RmsNorm(double? epsilon = null, bool scale = true) => Layer(
        Kind("rmsNorm").Declared()
            .With("epsilon", PartValue.Of(epsilon ?? _words.Unsaid(NetworkWords.RootNormEpsilon)))
            .With("scale", PartValue.Of(scale)));

    /// <summary>
    /// A layer that turns every number of the row into its cosines and sines at frequencies it learns, through a linear layer:
    /// Gorishniy et al.'s periodic embedding, their PLR once a <see cref="Relu"/> follows it.
    /// </summary>
    /// <param name="sigma">The spread of the normal curve the frequencies start from: said every time, since the right one depends on the data.</param>
    /// <param name="frequencies">How many frequencies each number has; forty-eight, as their package leaves it, unless said.</param>
    /// <param name="width">How many numbers each number comes out as; twenty-four, as their package leaves it, unless said.</param>
    /// <param name="lite">Whether one linear layer is shared by every number of the row; it is not, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Periodic(double sigma, int frequencies = 48, int width = 24, bool lite = false) => Layer(
        "periodic",
        new PartSetting("frequencies", PartValue.Of(frequencies)),
        new PartSetting("sigma", PartValue.Of(sigma)),
        new PartSetting("width", PartValue.Of(width)),
        new PartSetting("lite", PartValue.Of(lite)));

    /// <summary>
    /// A layer that turns the columns a category was written down as into a small vector it learns for each category: an
    /// embedding, over the block the pipeline's encoder wrote, its own vector for a category the training rows never held and for
    /// a gap.
    /// </summary>
    /// <param name="column">The column of words, as it was named before the pipeline wrote it down one column per category.</param>
    /// <param name="width">How many numbers each category's vector holds.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>It reads the rows as the pipeline hands them over, so every embedding stands before the first layer that is not one.</remarks>
    public NetworkDeclaration Embedding(string column, int width) => Layer(
        "embedding",
        new PartSetting("column", PartValue.Of(column)),
        new PartSetting("width", PartValue.Of(width)));

    /// <summary>
    /// A layer that turns a text, the ids a pipeline's tokenizer cut it into, into one small vector: each id looked up in vectors the layer
    /// learns, and the vectors of the words averaged.
    /// </summary>
    /// <param name="vocabulary">How many ids there are, as the tokenizer was told: padding and the id of a word never seen among them.</param>
    /// <param name="width">How many numbers each id's vector holds.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>It reads the rows as the pipeline hands them over, so it stands first. Padding, id nought, is left out of the average.</remarks>
    public NetworkDeclaration TokenEmbedding(int vocabulary, int width) => Layer(
        "tokenEmbedding",
        new PartSetting("vocabulary", PartValue.Of(vocabulary)),
        new PartSetting("width", PartValue.Of(width)));

    /// <summary>
    /// A layer that turns a text, the ids a pipeline's tokenizer cut it into, into small vectors it learns, either averaged into one or kept
    /// a step at a time.
    /// </summary>
    /// <param name="vocabulary">How many ids there are, as the tokenizer was told: padding and the id of a word never seen among them.</param>
    /// <param name="width">How many numbers each id's vector holds.</param>
    /// <param name="keepSteps">Whether each id keeps its own vector at its step, the padding nothing, for a recurrent layer to read; the average of the words' otherwise.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>It reads the rows as the pipeline hands them over, so it stands first. The network's file then names the eighth version of the network's part.</remarks>
    public NetworkDeclaration TokenEmbedding(int vocabulary, int width, bool keepSteps) =>
        keepSteps
            ? Layer("tokenEmbedding", new PartSetting("vocabulary", PartValue.Of(vocabulary)), new PartSetting("width", PartValue.Of(width)), new PartSetting("keepSteps", PartValue.Of(true)))
            : TokenEmbedding(vocabulary, width);

    /// <summary>The mask of a row of ids: a one where an id is a word, a nought where it is padding.</summary>
    /// <returns>The declaration.</returns>
    /// <remarks>It takes the ids the embedding reads, so it is written <c>.Unpadded().Takes("input")</c>; a recurrent layer takes it as its second step.</remarks>
    public NetworkDeclaration Unpadded() => Layer("unpadded");

    /// <summary>Multi-head attention across the steps of a series, as PyTorch's <c>nn.MultiheadAttention</c> works it out.</summary>
    /// <param name="heads">How many heads the width of a step is split into, each looking for itself; they divide the width.</param>
    /// <param name="causal">Whether a step may look only at the steps up to its own; at every step, unless said.</param>
    /// <param name="dropout">The share of the attention's weights left out while it trains; none, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>Given a mask as its second step — <c>.Takes("steps", "mask")</c> — a padding step is looked past. The network's file then names the eighth version of the network's part.</remarks>
    public NetworkDeclaration MultiHeadAttention(int heads, bool causal = false, double dropout = 0) => Looking("multiHeadAttention", heads, causal, dropout);

    /// <summary>Scaled dot-product attention with no number of its own, as PyTorch's <c>scaled_dot_product_attention</c> works it out.</summary>
    /// <param name="heads">How many heads the width of a step is split into, each looking for itself; they divide the width.</param>
    /// <param name="causal">Whether a step may look only at the steps up to its own; at every step, unless said.</param>
    /// <param name="dropout">The share of the attention's weights left out while it trains; none, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>Given one step it looks across that series; given three — <c>.Takes("queries", "keys", "values")</c> — at keys and values apart from the queries; a mask of the steps that take part is the last step it is given.</remarks>
    public NetworkDeclaration Attention(int heads, bool causal = false, double dropout = 0) => Looking("attention", heads, causal, dropout);

    /// <summary>Adds to each step of a series the place it stands at, as the sine and cosine waves of 'Attention Is All You Need' write it.</summary>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration SinePositions() => Layer("sinePositions");

    /// <summary>A long short-term memory layer that reads each series a step at a time, as PyTorch's <c>nn.LSTM</c> does.</summary>
    /// <param name="hidden">How many numbers the state it carries along a series holds.</param>
    /// <param name="bothWays">Whether a second state reads each series back from its own end, the two laid side by side; one direction, unless said.</param>
    /// <param name="layers">How many layers are stacked, each reading the steps of the one below; one, unless said.</param>
    /// <param name="sequences">Whether it makes its state at every step instead of the last; the last, unless said.</param>
    /// <returns>The declaration.</returns>
    /// <remarks>Given a mask as its second step — <c>.Takes("steps", "mask")</c> — a batch of series of unequal lengths is read each as it would be read alone.</remarks>
    public NetworkDeclaration Lstm(int hidden, bool bothWays = false, int layers = 1, bool sequences = false) => Recurrent("lstm", hidden, new Stacking(bothWays, layers, sequences));

    /// <summary>A gated recurrent unit that reads each series a step at a time, as PyTorch's <c>nn.GRU</c> does.</summary>
    /// <param name="hidden">How many numbers the state it carries along a series holds.</param>
    /// <param name="bothWays">Whether a second state reads each series back from its own end, the two laid side by side; one direction, unless said.</param>
    /// <param name="layers">How many layers are stacked, each reading the steps of the one below; one, unless said.</param>
    /// <param name="sequences">Whether it makes its state at every step instead of the last; the last, unless said.</param>
    /// <returns>The declaration.</returns>
    public NetworkDeclaration Gru(int hidden, bool bothWays = false, int layers = 1, bool sequences = false) => Recurrent("gru", hidden, new Stacking(bothWays, layers, sequences));

    // How a recurrent layer is stacked and what it gives: its directions, its layers, and every step or the last.
    private readonly record struct Stacking(bool BothWays, int Layers, bool Sequences);

    // An attention layer: what is left at its default is left out of the layer, so a file that says nothing of it means the default.
    private NetworkDeclaration Looking(string kind, int heads, bool causal, double dropout)
    {
        var layer = Kind(kind).Declared().With("heads", PartValue.Of(heads));

        if (causal)
        {
            layer = layer.With("causal", PartValue.Of(true));
        }

        if (dropout > 0)
        {
            layer = layer.With("dropout", PartValue.Of(dropout));
        }

        return Layer(layer);
    }

    // A recurrent layer: what is left at its default is left out of the layer, so a file that says nothing of it means the default.
    private NetworkDeclaration Recurrent(string kind, int hidden, Stacking stacking)
    {
        var layer = Kind(kind).Declared().With("units", PartValue.Of(hidden));

        if (stacking.Layers != 1)
        {
            layer = layer.With("layers", PartValue.Of(stacking.Layers));
        }

        if (stacking.BothWays)
        {
            layer = layer.With("bothWays", PartValue.Of(true));
        }

        if (stacking.Sequences)
        {
            layer = layer.With("sequences", PartValue.Of(true));
        }

        return Layer(layer);
    }
}
