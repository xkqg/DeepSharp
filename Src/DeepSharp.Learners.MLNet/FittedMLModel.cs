// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Learners.ML;
using DeepSharp.Networks;
using DeepSharp.Pipelines;
using DeepSharp.Tensors;
using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;

namespace DeepSharp.Learners.MLNet;

/// <summary>What a <see cref="FittedMLModel"/> was fitted on: how many rows, how many features a row, and whether the answer is a class.</summary>
internal readonly record struct FittedOn(int Rows, int Width, bool Classes);

/// <summary>
/// A trainer from ML.NET, fitted on rows a caller handed over directly: no pipeline, and nothing of one kept with it.
/// </summary>
/// <remarks>
/// <para>
/// What <see cref="DeepSharp.Networks.CompiledNetwork"/> is to a network trained by hand, this is to a tree: a bare
/// primitive that fits and predicts, and promises nothing a bare primitive cannot keep. It is not saved as a file —
/// <see cref="CompiledNetwork"/> has none either — and it answers nothing about the rows that were never its own:
/// no measures, no interval, no replay of a pipeline's feature engineering on rows served later. A caller who wants
/// those keeps to the pipeline-backed door, <see cref="TrainWithMLExtensions"/>, which this type is built underneath.
/// </para>
/// <para>
/// Once fitted it answers only what it was fitted on: the same number of features a row, and the same choice between a
/// class and a number. Nothing about it changes after <see cref="Fit"/> returns.
/// </para>
/// </remarks>
public sealed class FittedMLModel
{
    private readonly ITransformer _model;
    private readonly MLContext _context;
    private readonly LearnMLStep _step;

    private FittedMLModel(ITransformer model, MLContext context, LearnMLStep step, FittedOn on)
    {
        _model = model;
        _context = context;
        _step = step;
        On = on;
    }

    private FittedOn On { get; }

    /// <summary>The trainer this was fitted with, and the settings it was given.</summary>
    public PartDeclaration Trainer => _step.Trainer;

    /// <summary>The number the trainer's random draws were worked out from.</summary>
    public int Seed => _step.Seed;

    /// <summary>How many rows this was fitted on.</summary>
    public int Rows => On.Rows;

    /// <summary>How many features a row holds.</summary>
    public int Width => On.Width;

    /// <summary>Whether the answer it learned is one of two classes rather than a number.</summary>
    public bool Classes => On.Classes;

    // ML.NET's own model and the context it was fitted under: not in this type's public surface, so a caller never
    // takes a dependency on ML.NET's own types through it. The pipeline-backed door keeps them to save its archive.
    internal ITransformer Model => _model;

    internal MLContext Context => _context;

    /// <summary>What this model answers for rows handed over the same way it was fitted on.</summary>
    /// <param name="features">The features, a row for each example, of the same width this was fitted on.</param>
    /// <returns>One answer a row, in the order the rows were handed in: a probability between nought and one for a class answer, the number itself otherwise.</returns>
    /// <exception cref="ArgumentNullException">There are no rows.</exception>
    /// <exception cref="ArgumentException">A row holds another number of features than this was fitted on.</exception>
    public Tensor Predict(Tensor features)
    {
        ArgumentNullException.ThrowIfNull(features);

        var width = features.Shape.Count / features.Shape[0];

        if (width != Width)
        {
            throw new ArgumentException(
                $"This model was fitted on rows of {Width} features, and these rows hold {width}.", nameof(features));
        }

        var scored = _model.Transform(HandedRows.Of(_context, features, Classes));

        return Tensor.From(
            new Shape([features.Shape[0], 1]),
            [.. _context.Data.CreateEnumerable<ScoredRow>(scored, reuseRowObject: false, ignoreMissingColumns: true).Select(row => Classes ? row.Probability : row.Score)]);
    }

    /// <summary>Fits a trainer from ML.NET on rows handed over directly.</summary>
    /// <param name="trainer">The trainer, and the settings it takes.</param>
    /// <param name="seed">The number the trainer's own random draws are worked out from.</param>
    /// <param name="train">The rows: the features and the one answer every row names.</param>
    /// <returns>The fitted model.</returns>
    /// <exception cref="ArgumentNullException">There are no rows.</exception>
    /// <exception cref="ArgumentException">
    /// There are no rows, the answer is not one column wide, or an answer is not a finite number.
    /// </exception>
    internal static FittedMLModel Fit(PartDeclaration trainer, int seed, TrainingData train)
    {
        ArgumentNullException.ThrowIfNull(train);

        if (train.Count == 0)
        {
            throw new ArgumentException("A trainer from ML.NET is fitted on at least one row.", nameof(train));
        }

        if (train.Answers.Shape[1] != 1)
        {
            throw new ArgumentException(
                $"A trainer from ML.NET learns one answer, and these rows name {train.Answers.Shape[1]}.", nameof(train));
        }

        if (train.Answers.Values.ToArray().Any(value => !float.IsFinite(value)))
        {
            throw new ArgumentException("A trainer from ML.NET learns from answers that are finite numbers.", nameof(train));
        }

        var step = new LearnMLStep(trainer) { Seed = seed };
        var classes = train.Answers.Values.ToArray().All(value => value is 0f or 1f);
        var width = train.Features.Shape.Count / train.Features.Shape[0];
        var context = new MLContext(seed);
        var model = Trained(context, step, HandedRows.Of(context, train, classes), classes);

        return new FittedMLModel(model, context, step, new FittedOn(train.Count, width, classes));
    }

    // One trainer, pinned to the seed the declaration carries: every setting the word takes is written there, so nothing
    // about the model is decided by whatever the library defaults to today. A binary arm that ML.NET does not calibrate
    // on its own (FastForest) is given a Platt calibrator fitted on the same rows, so every class answer this hands back
    // is a probability between nought and one — the same promise the networks side's own activation keeps.
    private static ITransformer Trained(MLContext context, LearnMLStep step, IDataView rows, bool classes)
    {
        var trees = TreeSettings.Of(step.Trainer);

        return step.Trainer.Kind switch
        {
            "fastTree" when classes => context.BinaryClassification.Trainers.FastTree(Boosted<FastTreeBinaryTrainer.Options>(trees, step.Seed)).Fit(rows),

            "fastForest" when classes => context.BinaryClassification.Trainers.FastForest(Pinned<FastForestBinaryTrainer.Options>(trees, step.Seed))
                .Append(context.BinaryClassification.Calibrators.Platt()).Fit(rows),

            "fastTree" => context.Regression.Trainers.FastTree(Boosted<FastTreeRegressionTrainer.Options>(trees, step.Seed)).Fit(rows),

            // Every word the vocabulary offers is one of the four arms above, and a test holds the two lists to each
            // other, so there is no arm here for a word that cannot be written.
            _ => context.Regression.Trainers.FastForest(Pinned<FastForestRegressionTrainer.Options>(trees, step.Seed)).Fit(rows),
        };
    }

    // The options every tree trainer is given, whichever it is: the columns the rows were handed over in — how much each row
    // counts among them — the size of the trees and the seed, so nothing is decided by what the library defaults to today.
    private static TOptions Pinned<TOptions>(TreeSettings trees, int seed)
        where TOptions : TreeOptions, new() =>
        new()
        {
            FeatureColumnName = HandedRows.FeaturesColumn,
            LabelColumnName = HandedRows.LabelColumn,
            ExampleWeightColumnName = HandedRows.WeightColumn,
            NumberOfLeaves = trees.Leaves,
            NumberOfTrees = trees.Trees,
            MinimumExampleCountPerLeaf = trees.LeastRows,
            Seed = seed,
        };

    // The same, and how much of each tree's correction a boosted trainer takes.
    private static TOptions Boosted<TOptions>(TreeSettings trees, int seed)
        where TOptions : BoostedTreeOptions, new()
    {
        var options = Pinned<TOptions>(trees, seed);

        options.LearningRate = trees.Rate;

        return options;
    }
}

/// <summary>What a tree trainer's word says of its trees: how big they grow, how many there are, and how much of each correction is taken.</summary>
/// <param name="Leaves">How many leaves one tree may grow to.</param>
/// <param name="Trees">How many trees are grown.</param>
/// <param name="LeastRows">The fewest training rows a leaf may stand for.</param>
/// <param name="Rate">How much of each tree's correction is taken; nought for a forest, whose trees are grown apart and take none.</param>
internal readonly record struct TreeSettings(int Leaves, int Trees, int LeastRows, double Rate)
{
    /// <summary>The settings a trainer's word carries, read once.</summary>
    /// <param name="trainer">The trainer, as a pipeline declares it.</param>
    /// <returns>The settings; the rate nought where the word takes none.</returns>
    public static TreeSettings Of(PartDeclaration trainer) =>
        new(trainer.Whole("leaves"), trainer.Whole("trees"), trainer.Whole("leastRows"), trainer.Holds("rate") ? trainer.Number("rate") : 0);
}

/// <summary>One row as ML.NET hands a prediction back.</summary>
internal sealed class ScoredRow
{
    /// <summary>The number the model answers with, where the answer is a number.</summary>
    public float Score { get; init; }

    /// <summary>The probability the model answers with, where the answer is one of two classes.</summary>
    public float Probability { get; init; }
}
