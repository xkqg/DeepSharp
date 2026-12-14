// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// Regression trees grown on what earlier trials scored, each on a sample of them drawn with replacement, as SMAC grows the
/// forest it searches hyperparameters with: a point is answered with the mean of what the trees say, and how far the trees and
/// their leaves spread around it.
/// </summary>
/// <remarks>
/// A tree cuts a node on the place, of every dimension, that leaves the least squared spread of the scores on its two sides, and
/// a node no cut divides — one trial, or trials that all stand at one place — is a leaf. Only the samples are drawn, from the draws
/// each tree is handed, so the same trials and the same draws grow the same forest.
/// </remarks>
internal sealed class RegressionForest
{
    private const int Trees = 10;

    private readonly Node[] _roots;

    private RegressionForest(Node[] roots) => _roots = roots;

    /// <summary>Grows the forest.</summary>
    /// <param name="places">Where each trial stood, one place for each dimension of the space.</param>
    /// <param name="scores">What each trial scored, in the same order.</param>
    /// <param name="drawsOfTree">The draws a tree's sample is drawn from, by the tree's number.</param>
    /// <returns>The forest.</returns>
    public static RegressionForest Grown(IReadOnlyList<double[]> places, IReadOnlyList<double> scores, Func<int, Draws> drawsOfTree)
    {
        var grower = new Grower(places, scores);
        var roots = new Node[Trees];

        for (var tree = 0; tree < Trees; tree++)
        {
            var draws = drawsOfTree(tree);

            roots[tree] = grower.Grown([.. places.Select(_ => draws.NextInt(places.Count))]);
        }

        return new RegressionForest(roots);
    }

    /// <summary>What the forest expects a point to score, and how sure it is.</summary>
    /// <param name="place">The point, one place for each dimension.</param>
    /// <returns>The mean of the leaves the point falls in, and their spread around it and within each.</returns>
    public Prediction Predicted(double[] place)
    {
        var leaves = _roots.Select(root => root.LeafOf(place)).ToArray();
        var mean = leaves.Average(leaf => leaf.Mean);

        // The law of total variance: the spread within each leaf, and of the leaves' means around the forest's.
        return new Prediction(mean, Math.Max(leaves.Average(leaf => leaf.Variance + (leaf.Mean * leaf.Mean)) - (mean * mean), 0));
    }

    private sealed record Node(double Mean, double Variance)
    {
        public int Place { get; init; }

        public double Cut { get; init; }

        public Node? Below { get; init; }

        public Node? Above { get; init; }

        public Node LeafOf(double[] place) => Below is null ? this : (place[Place] <= Cut ? Below : Above!).LeafOf(place);
    }

    // The growing of a tree over the trials' places and scores, from the rows of its sample.
    private sealed class Grower(IReadOnlyList<double[]> places, IReadOnlyList<double> scores)
    {
        public Node Grown(int[] rows)
        {
            var mean = rows.Average(row => scores[row]);
            var leaf = new Node(mean, rows.Average(row => (scores[row] - mean) * (scores[row] - mean)));

            return Split(rows) is { } split
                ? leaf with { Place = split.Place, Cut = split.Cut, Below = Grown(split.Below), Above = Grown(split.Above) }
                : leaf;
        }

        // The cut of least squared spread, halfway between two places that differ; nothing where no two do.
        private Split? Split(int[] rows)
        {
            Split? best = null;
            var least = double.PositiveInfinity;

            for (var place = 0; place < places[0].Length; place++)
            {
                var sorted = rows.OrderBy(row => places[row][place]).ToArray();
                double belowSum = 0, belowSquares = 0;
                var totalSum = sorted.Sum(row => scores[row]);
                var totalSquares = sorted.Sum(row => scores[row] * scores[row]);

                for (var at = 1; at < sorted.Length; at++)
                {
                    belowSum += scores[sorted[at - 1]];
                    belowSquares += scores[sorted[at - 1]] * scores[sorted[at - 1]];

                    var here = places[sorted[at - 1]][place];
                    var next = places[sorted[at]][place];
                    var spread = belowSquares - (belowSum * belowSum / at)
                        + (totalSquares - belowSquares) - ((totalSum - belowSum) * (totalSum - belowSum) / (sorted.Length - at));

                    if (here < next && spread < least)
                    {
                        least = spread;
                        best = new Split(place, (here + next) / 2, sorted[..at], sorted[at..]);
                    }
                }
            }

            return best;
        }
    }

    private sealed record Split(int Place, double Cut, int[] Below, int[] Above);
}

/// <summary>What a forest expects a point to score, and how far that may be off.</summary>
/// <param name="Mean">The score it expects.</param>
/// <param name="Variance">How far the trees and their leaves spread around it, squared.</param>
internal readonly record struct Prediction(double Mean, double Variance);
