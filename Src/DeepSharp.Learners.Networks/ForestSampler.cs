// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Tensors;

namespace DeepSharp.Learners.Networks;

/// <summary>
/// Suggests the candidate that a forest of regression trees, grown on the trials that finished, expects to improve most on the
/// best of them: SMAC's search, behind the same seam random search stands behind.
/// </summary>
/// <remarks>
/// <para>
/// The first <see cref="Startup"/> trials are random search's own, and so is every trial until two have finished. After that,
/// each trial before teaches the forest where it stood and what it scored — one that was stopped, or went to no number, as the
/// worst score that finished — and the next candidate is the one, of a thousand drawn at random and a hundred near each of the
/// five best trials, whose expected improvement on the best score is the largest. A dimension that is not there for a trial
/// stands below every place a value has, so one cut of a tree tells the trials that have it from those that do not.
/// </para>
/// <para>
/// Every number is drawn from the seed, the trial's place and what it is for, so the same seed and the same finished trials give
/// the same candidate, to the bit, and a study gone on from its earlier trials is the study that never stopped. It reads the
/// trials before each one, so a study tries its trials one after another. It learns from the one number a trial is judged by,
/// and refuses a study whose <see cref="Study.Objectives"/> judge a trial by several.
/// </para>
/// </remarks>
public sealed class ForestSampler : ISampler
{
    private const int Drawn = 1000;
    private const int Nearest = 5;
    private const int Near = 100;
    private const double Step = 0.05;
    private const double Absent = -1;

    private readonly RandomSampler _startup;
    private readonly RandomStream _stream;

    /// <summary>Starts a sampler.</summary>
    /// <param name="seed">The number every draw is worked out from.</param>
    public ForestSampler(long seed)
    {
        Seed = seed;
        _startup = new RandomSampler(seed);
        _stream = new RandomStream(seed);
    }

    /// <summary>The number every draw is worked out from.</summary>
    public long Seed { get; }

    /// <summary>How many trials are random search's own before the forest chooses; ten, unless said.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The count is below nought.</exception>
    public int Startup
    {
        get;
        init
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);

            field = value;
        }
    } = 10;

    /// <inheritdoc />
    /// <exception cref="InvalidOperationException">A trial before was judged by several numbers, a study's <see cref="Study.Objectives"/>.</exception>
    public Candidate Suggest(SearchSpace space, int trial, IReadOnlyList<Trial> finished)
    {
        ArgumentNullException.ThrowIfNull(space);
        ArgumentNullException.ThrowIfNull(finished);
        ArgumentOutOfRangeException.ThrowIfNegative(trial);

        if (finished.Any(each => each.ObjectiveScores.Count > 0))
        {
            throw new InvalidOperationException(
                $"A {nameof(ForestSampler)} learns from the one number each trial is judged by, and this study judges its trials by several, "
                + $"its {nameof(Study.Objectives)}: search it with a {nameof(RandomSampler)}.");
        }

        // The trials that finished, the best first.
        var taught = finished.Where(each => each.Finished).OrderBy(each => each.Score).ToArray();

        if (trial < Startup || taught.Length < 2)
        {
            return _startup.Suggest(space, trial, finished);
        }

        var forest = RegressionForest.Grown(
            [.. finished.Select(each => PlacesOf(space, each.Candidate.Settings))],
            [.. finished.Select(each => each.Finished ? each.Score : taught[^1].Score)],
            tree => _stream.Draw("forest:tree", trial, tree));

        return new Candidate(Pool(space, taught, _stream.Draw("forest:pool", trial, 0)).MaxBy(settings => Improvement(taught[0].Score, forest.Predicted(PlacesOf(space, settings))))!);
    }

    // A thousand candidates drawn at random, and a hundred near each of the five best trials, each of whose places moves by a
    // normal draw a twentieth of the way from nought to one wide.
    private static IEnumerable<List<Setting>> Pool(SearchSpace space, IReadOnlyList<Trial> bestFirst, Draws draws)
    {
        for (var each = 0; each < Drawn; each++)
        {
            yield return SettingsAt(space, [.. space.Select(_ => draws.NextDouble())]);
        }

        foreach (var near in bestFirst.Take(Nearest))
        {
            var places = PlacesOf(space, near.Candidate.Settings);

            for (var each = 0; each < Near; each++)
            {
                yield return SettingsAt(space, [.. places.Select(place => place == Absent ? draws.NextDouble() : Math.Clamp(place + (Step * draws.NextNormal()), 0, 1))]);
            }
        }
    }

    // The settings at the places, for the dimensions that are there for what was set before them.
    private static List<Setting> SettingsAt(SearchSpace space, double[] places)
    {
        var drawn = new List<Setting>();

        for (var at = 0; at < space.Count; at++)
        {
            if (space[at].IsThereAmong(drawn))
            {
                drawn.Add(space[at].At(places[at]));
            }
        }

        return drawn;
    }

    // Where the settings stand, one place for each dimension of the space, and below every place for one that is not there.
    private static double[] PlacesOf(SearchSpace space, IReadOnlyList<Setting> settings) =>
        [.. space.Select(dimension => settings.FirstOrDefault(setting => setting.Name == dimension.Name) is { Name: not null } setting ? dimension.PlaceOf(setting) : Absent)];

    // How much a point is expected to improve on the best score: (best − μ) Φ(z) + σ φ(z), where z = (best − μ) / σ.
    private static double Improvement(double best, Prediction predicted)
    {
        var spread = Math.Sqrt(predicted.Variance);
        var gain = best - predicted.Mean;

        if (spread == 0)
        {
            return Math.Max(gain, 0);
        }

        var z = gain / spread;

        return (gain * NormalDistribution.Cumulative(z)) + (spread * NormalDistribution.Density(z));
    }
}
