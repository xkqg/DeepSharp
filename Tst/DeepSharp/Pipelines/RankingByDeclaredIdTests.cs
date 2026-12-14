// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>
/// A split at random, a stratified split and a shuffle all rank a row by a digest of the whole record, so a
/// column the source gains or loses moves rows between parts even though nothing about the rows themselves
/// changed. When the schema declares an id, the three now rank by that id instead, and every row of one id
/// lands together: a source column gained or lost no longer moves anyone, and a flock's own two deliveries
/// never end up in two different parts.
/// </summary>
public class RankingByDeclaredIdTests
{
    // Ten flocks, two deliveries each, with different weights so the two rows of a flock are never exact
    // copies of one another and landing together is the id rule's doing, not the existing exact-duplicate
    // rule's. "sensor" is the column a newer export has and an older one does not: present only when asked for.
    private static InMemoryRowSource Flocks(bool withSensor) =>
        new(
            withSensor ? ["flock", "weight", "sensor"] : ["flock", "weight"],
            [.. Enumerable.Range(1, 10).SelectMany(flock => Enumerable.Range(0, 2).Select(delivery =>
                (IReadOnlyList<string?>)(withSensor
                    ? [flock.ToString(), (flock * 100 + delivery).ToString(), (flock + delivery).ToString()]
                    : [flock.ToString(), (flock * 100 + delivery).ToString()])))]);

    private static PreparedData Split(bool withSensor, bool declareId, int seed = 7, double train = 0.6) =>
        Pdd.Create()
            .Read(Flocks(withSensor), "flocks")
            .Declare(schema =>
            {
                if (declareId)
                {
                    schema.Id("flock", ColumnKind.Text);
                }
                else
                {
                    schema.Text("flock");
                }

                schema.Number("weight");

                if (withSensor)
                {
                    schema.Number("sensor");
                }
            })
            .SplitAtRandom(train, 0.2, seed)
            .Build()
            .Run();

    [Fact]
    public void WithAnIdDeclared_AGainedSourceColumn_MovesNoRowToAnotherPart()
    {
        var withSensor = Split(withSensor: true, declareId: true);
        var withoutSensor = Split(withSensor: false, declareId: true);

        Assert.Equal(withoutSensor.Parts, withSensor.Parts);
    }

    [Fact]
    public void WithNoIdDeclared_AGainedSourceColumn_CanStillMoveARowToAnotherPart()
    {
        // The existing, unchanged behaviour: ranking by the whole record means a column the source gains is part
        // of what every row is ranked by, so gaining one can and does redeal the rows. This pins today's rule so
        // the id branch above is seen to be the one thing that changed for a declared id.
        var moved = Enumerable.Range(1, 20)
            .Select(seed => !Split(withSensor: true, declareId: false, seed).Parts
                .SequenceEqual(Split(withSensor: false, declareId: false, seed).Parts));

        Assert.Contains(true, moved);
    }

    // A training share of 0.55 cuts the twenty rows after the eleventh: between the two rows of one flock, wherever it ranks.
    [Theory]
    [InlineData(0.6)]
    [InlineData(0.55)]
    public void WithAnIdDeclared_EveryRowOfOneId_LandsInOnePart(double train)
    {
        var prepared = Split(withSensor: true, declareId: true, train: train);

        var byFlock = Enumerable.Range(0, prepared.Table.RowCount).GroupBy(row => prepared.Table["flock"].TextAt(row));

        Assert.All(byFlock, group => Assert.Single(group.Select(row => prepared.Parts[row]).Distinct()));
    }

    [Theory]
    [InlineData(typeof(SplitAtRandomStep))]
    [InlineData(typeof(SplitStratifiedStep))]
    [InlineData(typeof(ShuffleStep))]
    public void AStepThatRanksById_WithNoIdDeclaredAboveIt_IsRefused(Type stepType)
    {
        IPipelineStep RankingStep() => stepType == typeof(SplitAtRandomStep)
            ? new SplitAtRandomStep(SplitShares.Of(70, 15), seed: 1) { ById = true }
            : stepType == typeof(SplitStratifiedStep)
                ? new SplitStratifiedStep("weight", SplitShares.Of(70, 15), seed: 1) { ById = true }
                : new ShuffleStep(seed: 1) { ById = true };

        var refused = Assert.Throws<DeclarationException>(() => new PipelineDeclaration(
        [
            new DeclareStep([new ColumnDeclaration("weight", ColumnKind.Number, Optional: false)]),
            RankingStep(),
        ]));

        Assert.Contains("ranks by the declared id", refused.Message, StringComparison.Ordinal);
    }

    // A group of a row's own beside the id: each flock's two rows in two groups, so the rows dealt together are the flock's.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WithAnIdDeclared_ArrivingInAnotherOrder_DealsTheSameWay(bool grouped)
    {
        PreparedData Run(bool reversed)
        {
            var rows = Flocks(withSensor: false);
            var declared = Pdd.Create()
                .Read(new InMemoryRowSource(rows.ColumnNames, reversed ? rows.Rows.Reverse() : rows.Rows), "flocks")
                .Declare(schema => schema.Id("flock", ColumnKind.Text).Number("weight"));

            return (grouped ? declared.SplitAtRandom(0.6, 0.2, "weight", seed: 7) : declared.SplitAtRandom(0.6, 0.2, seed: 7))
                .Build()
                .Run();
        }

        // Every row of one flock lands in the same part (the rule under test), so the single distinct part per
        // flock is well-defined regardless of which physical row a run happens to read first.
        Dictionary<string, Part> PartsByFlock(PreparedData prepared) => Enumerable.Range(0, prepared.Table.RowCount)
            .GroupBy(row => prepared.Table["flock"].TextAt(row)!)
            .ToDictionary(group => group.Key, group => group.Select(row => prepared.Parts[row]).Distinct().Single());

        Assert.Equal(PartsByFlock(Run(reversed: false)), PartsByFlock(Run(reversed: true)));
    }

    [Fact]
    public void AGroupNamedLikeTheId_DealsAsTheIdDoes_WithTheIdDeclaredOrNot()
    {
        PreparedData Run(bool declareId, string? group, int seed)
        {
            var declared = Pdd.Create()
                .Read(Flocks(withSensor: false), "flocks")
                .Declare(schema => (declareId ? schema.Id("flock", ColumnKind.Text) : schema.Text("flock")).Number("weight"));

            return (group is null ? declared.SplitAtRandom(0.6, 0.2, seed) : declared.SplitAtRandom(0.6, 0.2, group, seed)).Build().Run();
        }

        foreach (var seed in Enumerable.Range(1, 20))
        {
            var byId = Run(declareId: true, group: null, seed).Parts;

            Assert.Equal(byId, Run(declareId: true, group: "flock", seed).Parts);
            Assert.Equal(byId, Run(declareId: false, group: "flock", seed).Parts);
        }
    }

    // Twelve producers, six cycles of 56 days, three houses each: a flock is thinned on day 35 or 36 of its cycle and cleared a
    // week later, so one flock is in two deliveries, and one delivery holds the flocks of one producer on one day.
    private static InMemoryRowSource Deliveries() =>
        new(
            ["flock", "delivery", "weight"],
            [
                .. from producer in Enumerable.Range(0, 12)
                   from cycle in Enumerable.Range(0, 6)
                   from house in Enumerable.Range(0, 3)
                   from week in new[] { 0, 7 }
                   let day = (producer * 5) + (cycle * 56) + 35 + (house % 2) + week
                   select (IReadOnlyList<string?>)[$"P{producer}-{cycle}-{house}", $"P{producer}|{day}", (day + house).ToString(CultureInfo.InvariantCulture)],
            ]);

    private static PipelineBuilder Delivered(bool declareId) =>
        Pdd.Create()
            .Read(Deliveries(), "deliveries")
            .Declare(schema => (declareId ? schema.Id("flock", ColumnKind.Text) : schema.Text("flock")).Text("delivery").Number("weight"));

    private static bool IsWhole(PreparedData prepared, string column) =>
        Enumerable.Range(0, prepared.Table.RowCount)
            .GroupBy(row => prepared.Table[column].TextAt(row))
            .All(rows => rows.Select(row => prepared.Parts[row]).Distinct().Count() == 1);

    [Theory]
    [InlineData("once", false)]
    [InlineData("once", true)]
    [InlineData("testSeed", true)]
    [InlineData("folds", false)]
    [InlineData("folds", true)]
    public void AGroup_NeverStraddlesTwoPartsOrTwoSlices_NorDoesAnIdAcrossTwoGroups(string deal, bool declareId)
    {
        IEnumerable<PreparedData> Dealt(PipelineBuilder declared) => deal switch
        {
            "once" => [declared.SplitAtRandom(0.6, 0.2, "delivery", seed: 3).Build().Run()],
            "testSeed" => [declared.Split(new SplitAtRandomStep(SplitShares.Of(0.6, 0.2), 3, 99) { Group = "delivery" }).Build().Run()],
            _ => Enumerable.Range(0, 4).Select(index => Delivered(declareId).SplitAtRandom(0.8, new Fold(4, index), "delivery", seed: 3).Build().Run()),
        };

        foreach (var prepared in Dealt(Delivered(declareId)))
        {
            Assert.True(IsWhole(prepared, "delivery"), "a delivery straddles two parts");
            Assert.Equal(declareId, IsWhole(prepared, "flock"));
            Assert.Contains(Part.Validation, prepared.Parts);
            Assert.Contains(Part.Test, prepared.Parts);
        }
    }

    [Fact]
    public void AGroupSplit_SaysInItsFit_HowManyGroupsItDealt_AndTheShareOfTheLargest()
    {
        // Two deliveries joined by a flock deal as one: 144 such groups of 432 rows, the largest of four rows.
        var prepared = Delivered(declareId: true).SplitAtRandom(0.7, 0.15, "delivery").Build().Run();
        var seen = prepared.Fitted[Enumerable.Range(0, prepared.Declaration.Steps.Count).Single(at => prepared.Declaration.Steps[at] is ISplitStep)];

        Assert.Equal(144, seen.Number("groups"));
        Assert.Equal(4 / 432.0, seen.Number("groups.largest"), 12);
        Assert.False(Split(withSensor: false, declareId: true).Fitted[2].Numbers.ContainsKey("groups"));
    }

    [Fact]
    public void AGapInTheGroup_IsRefused_NamingTheRowAndTheColumn()
    {
        var rows = Deliveries();
        var gapped = new InMemoryRowSource(rows.ColumnNames, rows.Rows.Select((row, at) => at == 5 ? (IReadOnlyList<string?>)[row[0], null, row[2]] : row));

        var refused = Assert.Throws<InvalidOperationException>(() => Pdd.Create()
            .Read(gapped, "deliveries")
            .Declare(schema => schema.Text("flock").Optional("delivery", ColumnKind.Text).Number("weight"))
            .SplitAtRandom(0.6, 0.2, "delivery")
            .Build()
            .Run());

        Assert.Contains("Row 6", refused.Message, StringComparison.Ordinal);
        Assert.Contains("'delivery'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AGroup_IsWrittenInTheFile_AndReadBackEqual_AndASplitWithoutOneWritesNoKeyForIt()
    {
        var grouped = new SplitAtRandomStep(SplitShares.Of(0.7, 0.15), 42) { Group = "delivery" };
        var written = JsonDocument.Parse(grouped.Canonical()).RootElement;

        Assert.Equal("delivery", written.GetProperty("group").GetString());
        Assert.Equal(grouped, SplitAtRandomStep.ReadFrom(written));
        Assert.NotEqual(grouped, new SplitAtRandomStep(SplitShares.Of(0.7, 0.15), 42));
        Assert.False(JsonDocument.Parse(new SplitAtRandomStep(SplitShares.Of(0.7, 0.15), 42).Canonical()).RootElement.TryGetProperty("group", out _));
    }

    [Fact]
    public void ASplitThatKeepsAMixture_TakesNoGroup_SinceAGroupAcrossTwoValuesCannotBeKeptWhole()
    {
        var json = $$"""{"version": {{PipelineDeclaration.Version}}, "declaration": [{"step": "read.csv", "path": "x.csv"}, {"step":"split.stratified","column":"survived","train":0.7,"validation":0.15,"test":0.15,"predict":0,"seed":42,"group":"delivery"}]}""";

        var refused = Assert.Throws<PipelineFileException>(() => PipelineDeclaration.FromJson(json, StepCatalog.BuiltIn()));

        Assert.Contains("'group'", refused.Message, StringComparison.Ordinal);
    }
}
