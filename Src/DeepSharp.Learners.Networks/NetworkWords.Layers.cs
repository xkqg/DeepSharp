// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Learners.Networks;

public static partial class NetworkWords
{
    extension(IReadOnlyList<PartDeclaration> layers)
    {
        /// <summary>The network a declaration's layers describe, in the words TensorFlow and Keras use.</summary>
        /// <returns>The description, ready to be compiled.</returns>
        /// <exception cref="ArgumentNullException">There are no layers.</exception>
        /// <exception cref="NotSupportedException">A layer gives a name these words do not know.</exception>
        public Sequential Described()
        {
            ArgumentNullException.ThrowIfNull(layers);

            var described = new Sequential();

            foreach (var layer in layers)
            {
                // A layer written by hand may leave out what a file may leave out: it is lowered as the layer it means.
                described = Made(described, layer);
            }

            return described;
        }

        /// <summary>
        /// The network a declaration's layers describe, for the rows a run of its pipeline hands over: an embedding's column turned
        /// into the places of its block among the columns those rows hold.
        /// </summary>
        /// <param name="prepared">The run whose rows the network is trained on.</param>
        /// <returns>The description, ready to be compiled.</returns>
        /// <exception cref="InvalidOperationException">
        /// An embedding stands after a layer that is not one, or names a column the pipeline did not write down one column per
        /// category, or one whose block the rows do not hold whole.
        /// </exception>
        /// <remarks>
        /// An embedding reads a row as the pipeline hands it over, so the embeddings stand first; each replaces its block by its
        /// vector, and the next one finds its block among the columns that leaves.
        /// </remarks>
        internal Sequential Described(PreparedData prepared)
        {
            var embeddings = layers.TakeWhile(layer => layer.Kind == EmbeddingWord).Count();

            if (layers.Skip(embeddings).Any(layer => layer.Kind == EmbeddingWord))
            {
                throw new InvalidOperationException(
                    "An embedding reads a category from the row as the pipeline hands it over, so every embedding stands before the first layer that is not one.");
            }

            if (embeddings == 0)
            {
                return layers.Described();
            }

            List<string> columns = [.. prepared.Batch(Part.Train, TrainedNetwork.FeatureNeeds).FeatureNames];
            var described = new Sequential();

            foreach (var layer in layers.Take(embeddings))
            {
                var column = layer.Text(EmbeddingColumnKey.Key);
                var width = layer.Whole(EmbeddingWidthKey.Key);
                var names = prepared.CategoryBlock(column);
                var block = names.Select(name => columns.IndexOf(name)).ToArray();

                if (block.Any(place => place < 0))
                {
                    throw new InvalidOperationException(
                        $"An embedding of '{column}' reads its block of categories, and the rows handed over do not hold '{names[Array.IndexOf(block, -1)]}' of it: leave the block whole.");
                }

                described = described.Embedding(block, width);

                var first = block.Min();
                columns = [
                    .. columns.Take(first).Where(name => !names.Contains(name)),
                    .. Enumerable.Range(0, width).Select(number => $"{column}_vector{number}"),
                    .. columns.Skip(first).Where(name => !names.Contains(name)),
                ];
            }

            foreach (var layer in layers.Skip(embeddings))
            {
                described = Made(described, layer);
            }

            return described;
        }

        /// <summary>Refuses layers that contradict themselves: a bias that is not there, and told how to start.</summary>
        /// <exception cref="ArgumentException">A dense layer has no bias and says how its bias starts.</exception>
        internal void RequireCoherent()
        {
            var learned = -1;

            for (var at = 0; at < layers.Count; at++)
            {
                var varies = layers[at].Kind is "randomFlip" or "randomCrop" or "gaussianNoise";

                if (!varies && learned < 0)
                {
                    learned = at;
                }
                else if (varies && learned >= 0)
                {
                    throw new ArgumentException(
                        $"A '{layers[at].Kind}' varies the rows themselves, made on the values as the batch carries them: it stands first, before the '{layers[learned].Kind}' written ahead of it.",
                        nameof(layers));
                }
            }

            foreach (var layer in layers.Where(each => each.Holds(NameKey.Key) && each.Text(NameKey.Key).Length > 0))
            {
                _ = StepName(layer.Text(NameKey.Key));
            }

            foreach (var layer in layers.Where(each => each.Holds(TakesKey.Key) && each.Text(TakesKey.Key).Length > 0))
            {
                _ = StepList(layer.Text(TakesKey.Key).Split(','));
            }

            foreach (var layer in layers.Where(each => each.Kind is "add" or "concatenate" or "multiply" && !(each.Holds(TakesKey.Key) && each.Text(TakesKey.Key).Length > 0)))
            {
                throw new ArgumentException($"An '{layer.Kind}' works on the steps it takes, and this one takes none: name them in '{TakesKey.Key}'.", nameof(layers));
            }

            foreach (var layer in layers.Where(each => each.Kind == "dense" && !each.YesOrNo(BiasKey.Key) && each.Text(BiasStartKey.Key) != BiasStartKey.LeftOut?.Word()))
            {
                throw new ArgumentException(
                    $"A dense layer with 'bias' false has no bias to start, and this one gives a '{BiasStartKey.Key}' of '{layer.Text(BiasStartKey.Key)}': either it has no bias or it says how the bias starts.",
                    nameof(layers));
            }
        }
    }

    extension(InitialiserWord word)
    {
        /// <summary>The initialiser a word names, with the numbers it leaves unsaid.</summary>
        /// <returns>The initialiser.</returns>
        /// <exception cref="ArgumentOutOfRangeException">The value is none of the words: a number cast to the set.</exception>
        public Initialiser Made() => word switch
        {
            InitialiserWord.KaimingUniform => new KaimingUniform(),
            InitialiserWord.GlorotUniform => new GlorotUniform(),
            InitialiserWord.FanInUniform => new FanInUniform(),
            InitialiserWord.Zeros => new Zeros(),
            InitialiserWord.Ones => new Ones(),
            InitialiserWord.Normal => new Normal(),
            InitialiserWord.TruncatedNormal => new TruncatedNormal(),
            InitialiserWord.Orthogonal => new Orthogonal(),
            _ => throw new ArgumentOutOfRangeException(nameof(word), word, "No such way of starting numbers is a word of a declared network."),
        };
    }

    // A layer's kind, with the two things every step may say beside what its word takes, a name and the steps it takes, and
    // the description it puts on.
    private static KindWord<Func<Sequential, PartDeclaration, Sequential>> Step(
        string name, string purpose, IReadOnlyList<StepParameter> settings, Func<Sequential, PartDeclaration, Sequential> lower) =>
        new(name, purpose, [.. settings, NameKey, TakesKey], lower);

    /// <summary>The name of a step, held to the rule a name written in a description is held to.</summary>
    /// <param name="name">The name.</param>
    /// <returns>The name.</returns>
    /// <exception cref="ArgumentException">It cannot stand in a path, is a place, is the input's, or holds a comma.</exception>
    internal static string StepName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);

        if (name.Contains(',', StringComparison.Ordinal))
        {
            throw new ArgumentException($"A name is written in a list with a comma between the names, so '{name}' cannot hold one.", nameof(name));
        }

        // The rule lives where a description is lowered, and is held here by asking it: one rule, not a copy of it.
        _ = new Sequential().Relu().Named(name);

        return name;
    }

    /// <summary>The steps a layer takes, written as the one text a declaration holds them in.</summary>
    /// <param name="steps">The names of the steps, <c>input</c> for the rows the network is handed.</param>
    /// <returns>The names, with a comma between them.</returns>
    /// <exception cref="ArgumentException">No step is named, or a name is empty or holds a comma.</exception>
    internal static string StepList(IReadOnlyList<string> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);

        if (steps.Count == 0 || steps.Any(step => string.IsNullOrEmpty(step) || step.Contains(',', StringComparison.Ordinal)))
        {
            throw new ArgumentException("Steps are named one by one, each some text with no comma in it, and at least one is named.", nameof(steps));
        }

        return string.Join(',', steps);
    }

    // One declared layer put on the description: what its word makes, then the name and the steps it says of the step that word made.
    private static Sequential Made(Sequential described, PartDeclaration layer)
    {
        var word = LayerVocabulary.Lowered(layer);
        var kind = LayerVocabulary.Kind(layer.Kind);
        var completed = kind.Completed(layer);
        var made = word(described, completed);

        if (kind.Setting(NameKey.Key) is not null && completed.Text(NameKey.Key) is { Length: > 0 } name)
        {
            made = made.Named(name);
        }

        return kind.Setting(TakesKey.Key) is not null && !IsJoin(layer.Kind) && completed.Text(TakesKey.Key) is { Length: > 0 } takes ? made.Takes(takes.Split(',')) : made;
    }

    private static bool IsJoin(string kind) => kind is "add" or "concatenate" or "multiply";

    // The steps a join works on: the steps its word takes, and no join works on none.
    private static string[] StepsOf(PartDeclaration layer) =>
        layer.Text(TakesKey.Key) is { Length: > 0 } takes
            ? takes.Split(',')
            : throw new ArgumentException($"An '{layer.Kind}' works on the steps it takes, and this one takes none: name them in '{TakesKey.Key}'.");

    // How a declared dense layer starts: the weights and the bias by the word each is told, or no bias at all.
    private static Beginning StartOf(PartDeclaration layer) => new()
    {
        Weights = Enum.Parse<InitialiserWord>(layer.Text(WeightsKey.Key), ignoreCase: true).Made(),
        Bias = layer.YesOrNo(BiasKey.Key) ? Enum.Parse<InitialiserWord>(layer.Text(BiasStartKey.Key), ignoreCase: true).Made() : null,
        WithoutBias = !layer.YesOrNo(BiasKey.Key),
        LowRank = layer.Whole(RankKey.Key) is > 0 and var rank ? new LowRank(rank, layer.Number(PairAlphaKey.Key) is > 0 and var alpha ? alpha : null) : null,
    };

    // The rules a declared layer says of its numbers, put on the layer the description just made: a penalty and a bound on its
    // weights, and a hold on all of them. A layer whose word takes none of them is left as it was made.
    private static Sequential GovernedBy(PartDeclaration layer, Sequential described)
    {
        var rules = layer.Holds(L1Key.Key)
            ? new SlotRules { L1 = layer.Number(L1Key.Key), L2 = layer.Number(L2Key.Key), MaxNorm = layer.Number(MaxNormKey.Key) is > 0 and var bound ? bound : null }
            : default;

        if (rules != default)
        {
            described = described.Ruled(rules);
        }

        if (layer.Holds(RateShareKey.Key) && layer.Number(RateShareKey.Key) is var share && share != RateShareKey.LeftOut)
        {
            described = described.RateShare(share);
        }

        return layer.YesOrNo(LearnsKey.Key) ? described : described.Held();
    }

    // What a declared normalisation keeps: both a scale and a shift, unless it says it keeps neither or one.
    private static Affine KeptBy(PartDeclaration layer) => new()
    {
        WithoutScale = !layer.YesOrNo(ScaleKey.Key),
        WithoutShift = !layer.YesOrNo(ShiftKey.Key),
    };

    // How a declared attention looks: its heads, whether it is causal, and the share of its weights it leaves out as it trains.
    private static Attending Looking(PartDeclaration layer) =>
        new(layer.Whole(HeadsKey.Key)) { Causal = layer.YesOrNo(CausalKey.Key), Dropout = layer.Number(AttentionDropoutKey.Key) };
}
