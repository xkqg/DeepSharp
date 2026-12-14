// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using DeepSharp.Learners.Networks;

namespace DeepSharp.Tests.Learners;

/// <summary>
/// Successive halving, as Optuna prunes by it: at a rung, a number of epochs or of deals that grows by the reduction from one
/// rung to the next, a trial goes on only while its value is among the best ⌊n ÷ reduction⌋ of the n values reported at that
/// rung, the trials pruned there among them, and always while it is the best. Hyperband runs several such halvings side by
/// side, each trial in the bracket its number falls in. Optuna's own decisions are the reference: <c>Fixtures/halving.json</c>,
/// which <c>halving-fixtures.py</c> wrote.
/// </summary>
public class SuccessiveHalvingPrunerTests
{
    private static readonly JsonElement Fixture =
        JsonDocument.Parse(File.ReadAllText(Path.Join(AppContext.BaseDirectory, "Learners", "Fixtures", "halving.json"))).RootElement;

    private static readonly Candidate Tried = new([new Setting("rate", 0.01, null)]);

    public static TheoryData<string> Scenarios => [.. Fixture.GetProperty("scenarios").EnumerateArray().Select(scenario => scenario.GetProperty("name").GetString()!)];

    [Fact]
    public void TheReference_IsOptuna500()
    {
        Assert.Equal("5.0.0", Fixture.GetProperty("optuna").GetString());
    }

    [Theory]
    [MemberData(nameof(Scenarios))]
    public void EveryTrial_IsPrunedAtTheStepOptunaPrunesIt_AndNeverBefore(string name)
    {
        var scenario = Fixture.GetProperty("scenarios").EnumerateArray().Single(each => each.GetProperty("name").GetString() == name);
        var earlier = new List<Trial>();
        var optuna = new List<string>();
        var ours = new List<string>();

        foreach (var reported in scenario.GetProperty("trials").EnumerateArray())
        {
            var number = reported.GetProperty("number").GetInt32();
            var values = Numbers(reported.GetProperty("values"));
            var decisions = reported.GetProperty("decisions").EnumerateArray().Select(decision => decision.GetBoolean()).ToArray();
            var pruned = decisions[^1];

            optuna.Add($"trial {number}: {Said(decisions)}");
            ours.Add($"trial {number}: {Said(Enumerable.Range(1, decisions.Length).Select(step => Prunes(scenario, reported, step, earlier)))}");

            earlier.Add(scenario.GetProperty("kind").GetString() == "deals"
                ? new Trial(number, Tried, null, Numbers(reported.GetProperty("scores"))) { Pruned = pruned }
                : new Trial(number, Tried, null, pruned ? [] : [values[^1]]) { Pruned = pruned, Heard = [values] });
        }

        Assert.Equal(optuna, ours);
    }

    [Fact]
    public void ARungOfNoResource_AReductionBelowTwo_ARateBelowNought_OrTooFewEpochsForOneBracket_IsRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SuccessiveHalvingPruner(minResource: 0, reduction: 2, rate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SuccessiveHalvingPruner(minResource: 1, reduction: 1, rate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SuccessiveHalvingPruner(minResource: 1, reduction: 2, rate: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HyperbandPruner(minResource: 0, maxResource: 9, reduction: 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HyperbandPruner(minResource: 4, maxResource: 3, reduction: 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HyperbandPruner(minResource: 1, maxResource: 9, reduction: 1));
    }

    // Whether the scenario's pruner stops this trial once it has reported this many steps.
    private static bool Prunes(JsonElement scenario, JsonElement reported, int step, IReadOnlyList<Trial> earlier)
    {
        var number = reported.GetProperty("number").GetInt32();
        var progress = new Progress(0, Numbers(reported.GetProperty("values"))[..step], earlier) { Trial = number };
        int Read(string key) => scenario.GetProperty(key).GetInt32();

        return scenario.GetProperty("kind").GetString() switch
        {
            "halving" => new SuccessiveHalvingPruner(Read("minResource"), Read("reduction"), Read("rate")).Prunes(progress),
            "hyperband" => new HyperbandPruner(Read("minResource"), Read("maxResource"), Read("reduction")).Prunes(progress),
            _ => new SuccessiveHalvingPruner(Read("minResource"), Read("reduction"), Read("rate"))
                .Stops(new DealsJudged(Numbers(reported.GetProperty("scores"))[..step], earlier)),
        };
    }

    // A fixture's numbers, a null standing for a value that is not a number.
    private static double[] Numbers(JsonElement values) =>
        [.. values.EnumerateArray().Select(value => value.ValueKind == JsonValueKind.Null ? double.NaN : value.GetDouble())];

    // A trial's decisions, step by step: k for kept, p for pruned.
    private static string Said(IEnumerable<bool> decisions) => string.Concat(decisions.Select(pruned => pruned ? 'p' : 'k'));
}
