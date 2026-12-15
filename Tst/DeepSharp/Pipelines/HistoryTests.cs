// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json.Nodes;
using DeepSharp.Learners.Networks;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>
/// What the earlier rows of the same kind held, as one number: the mean of a column over the training rows of a row's key that
/// came strictly before it, pulled towards the mean of every training row by a weight the person says — the m-estimate a type
/// history of flocks is. Learned from the training rows alone, it is replayed on every other row and on one served row as the
/// same number, and no row ever reads its own value or a later one.
/// </summary>
/// <remarks>
/// The rows, in the order of their dates, and what each reads with a weight of two, the training rows' mean being 35:
/// training — 1 A 10: nothing earlier, 35; 2 B 20: 35; 3 A 30: row 1, (10 + 70) / 3; 4 A 50, the same date as row 3, which is
/// not earlier: row 1 alone, (10 + 70) / 3; 5 B 40: row 2, (20 + 70) / 3; 6 A 60: rows 1, 3 and 4, (90 + 70) / 5. Validation
/// and test read the training rows before them — 7 A: (150 + 70) / 6; 8 B: (60 + 70) / 4; 9 A: (150 + 70) / 6 — and 10, of a
/// key no training row holds, the mean, 35.
/// </remarks>
public class HistoryTests
{
    private const string Rows =
        "t,date,round,key,v,y\n"
        + "1,2025-01-01,1,A,10,0\n"
        + "2,2025-01-01,1,B,20,1\n"
        + "3,2025-01-02,1,A,30,0\n"
        + "4,2025-01-02,2,A,50,1\n"
        + "5,2025-01-03,1,B,40,0\n"
        + "6,2025-01-04,1,A,60,1\n"
        + "7,2025-01-05,1,A,70,0\n"
        + "8,2025-01-06,1,B,80,1\n"
        + "9,2025-01-07,1,A,90,0\n"
        + "10,2025-01-08,1,C,100,1\n";

    private static PreparedData Prepared(string rows = Rows, params string[] orderBy) =>
        Pdd.Create()
            .Read(CsvRowSource.FromText(rows), "rows")
            .Declare(schema => schema.Integer("t", "round").Timestamp("date").Category("key").Number("v", "y"))
            .SplitByTime("t", train: 0.6, validation: 0.2)
            .Target("y")
            .History("key", "v", 2, orderBy.Length > 0 ? orderBy : ["date"])
            .Drop("t", "date", "round", "key")
            .Build()
            .Run();

    private static double[] Read(PreparedData prepared, Part part)
    {
        var batch = prepared.Batch(part);
        var at = batch.FeatureNames.ToList().IndexOf("v_history_key");

        return [.. batch.Features.Select(row => row[at])];
    }

    [Fact]
    public void ARowOutsideTheTrainingRows_ReadsTheTrainingRowsBeforeIt_AndAKeyTheyNeverHeld_ReadsTheirMean()
    {
        var prepared = Prepared();

        Assert.Equal([220 / 6.0, 130 / 4.0], Read(prepared, Part.Validation), new Close());
        Assert.Equal([220 / 6.0, 35], Read(prepared, Part.Test), new Close());
        Assert.Equal(35, prepared.Fitted.Single(each => each.Value.Numbers.ContainsKey("prior")).Value.Number("prior"));
    }

    [Fact]
    public void ALaterRowOfAKey_ChangesNoEarlierRowOfIt_ButThroughTheMeanOfEveryTrainingRow()
    {
        // Row 6, the last training row of A, made a hundred times larger: rows 1 to 5 read what they read, but for the one
        // mean every training row shares, which is learned from them all as a scale's mean is.
        var changed = Rows.Replace("6,2025-01-04,1,A,60,1", "6,2025-01-04,1,A,6000,1", StringComparison.Ordinal);
        const double Prior = (10 + 20 + 30 + 50 + 40 + 6000) / 6.0;

        Assert.Equal([Prior, Prior, (10 + (2 * Prior)) / 3, (10 + (2 * Prior)) / 3, (20 + (2 * Prior)) / 3], Read(Prepared(changed), Part.Train).Take(5), new Close());
    }

    [Fact]
    public void SeveralColumnsOrderTheRows_SoARowOfTheSameDateButALaterRound_ComesAfter()
    {
        // Ordered by the date and then the round, row 4 comes after row 3, and reads rows 1 and 3: (10 + 30 + 70) / 4.
        Assert.Equal([35, 35, 80 / 3.0, 110 / 4.0], Read(Prepared(Rows, "date", "round"), Part.Train).Take(4), new Close());
    }

    [Fact]
    public void ARowWithAGapWhereItsOrderIsSaid_IsRefused_NamingTheRow()
    {
        var gap = Rows.Replace("5,2025-01-03,1,B,40,0", "5,,1,B,40,0", StringComparison.Ordinal);

        var refused = Assert.Throws<InvalidOperationException>(() => Pdd.Create()
            .Read(CsvRowSource.FromText(gap), "rows")
            .Declare(schema => schema.Integer("t", "round").Optional("date", ColumnKind.Timestamp).Category("key").Number("v", "y"))
            .SplitByTime("t", train: 0.6, validation: 0.2)
            .Target("y")
            .History("key", "v", 2, "date")
            .Drop("t", "date", "round", "key")
            .Build()
            .Run());

        Assert.Contains("Row 5", refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void AWeightOfNothingOrBelow_IsRefusedWhereTheStepIsMade(double shrink) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new HistoryStep("key", "v", ["date"], shrink));

    [Fact]
    public void TheWeight_HasNoDefault_AndTheStepIsWrittenAndReadBackAsItWas()
    {
        var description = StepCatalog.BuiltIn().Describe(HistoryStep.Name);
        var prepared = Prepared();

        Assert.Contains("shrink", description.Parameters.SelectMany(parameter => parameter.RequiredKeys));
        Assert.Equal(prepared.ToJson(), PreparedData.FromJson(prepared.ToJson(), StepCatalog.BuiltIn()).ToJson());

        // Everything a history may say is written and read back as it was, and a step that says none of it writes none of it.
        foreach (var step in new IPipelineStep[] { new HistoryStep("b1", "b1", ["t"], Everything), new KnownHistoryStep("b1", "b1", ["t"], Everything) })
        {
            Assert.Equal(step, StepCatalog.BuiltIn().ReadStep(StepParameterContractTests.Written(step)));
        }

        Assert.DoesNotContain("summaries", StepParameterContractTests.Written(new HistoryStep("key", "v", ["date"], 2)), StringComparison.Ordinal);
    }

    // A reach that says everything a history may: near rows weighed by a curve, every summary, a least count, a histogram.
    private static readonly HistoryReach Everything = new(0, 2)
    {
        Near = new HistoryNear("age", 2) { Curve = [1, 0.5, 0] },
        Summaries = [HistorySummary.Mean, HistorySummary.Median, HistorySummary.Iqr, HistorySummary.Quantiles, HistorySummary.Count],
        Shares = [0.1, 0.9],
        Least = 2,
        Bins = new HistoryBins(["b1", "b2", "b3"], [1, 2, 3]),
    };

    [Fact]
    public void AWholeNumberOrANumber_OrdersTheRows_AsADateDoes()
    {
        // t numbers the rows and v grows with them on every key, so both put row 4 after row 3, as the date and the round do.
        double[] expected = [35, 35, 80 / 3.0, 110 / 4.0, 30, 32];

        Assert.Equal(expected, Read(Prepared(Rows, "t"), Part.Train), new Close());
        Assert.Equal(expected, Read(Prepared(Rows, "v"), Part.Train), new Close());
    }

    [Fact]
    public void AColumnOfWords_HasNoOrderToPutRowsIn_AndIsRefusedWhereThePipelineIsDeclared()
    {
        var refused = Assert.Throws<DeclarationException>(() => Prepared(Rows, "key"));

        Assert.Contains("'key'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TwoStepsAreTheSame_WhenTheySayTheSame()
    {
        var step = new HistoryStep("key", "v", ["date"], 2);

        Assert.Equal(step, new HistoryStep("key", "v", ["date"], 2));
        Assert.Equal(step.GetHashCode(), new HistoryStep("key", "v", ["date"], 2).GetHashCode());
        Assert.NotEqual(step, new HistoryStep("key", "v", ["date", "round"], 2));
        Assert.NotEqual(step, new HistoryStep("key", "v", ["date"], 3));
        Assert.NotEqual(step, new HistoryStep("other", "v", ["date"], 2));
        Assert.False(step.Equals(null));

        // What it reads is part of what it says: two steps reading alike are equal, lists and all.
        Assert.Equal(new HistoryStep("b1", "b1", ["t"], Everything), new HistoryStep("b1", "b1", ["t"], Everything with { Near = Everything.Near! with { Curve = [1, 0.5, 0] } }));
        Assert.NotEqual(new HistoryStep("b1", "b1", ["t"], Everything), new HistoryStep("b1", "b1", ["t"], Everything with { Least = 3 }));
        Assert.NotEqual(new HistoryStep("b1", "b1", ["t"], Everything), new HistoryStep("b1", "b1", ["t"], Everything with { Shares = [0.2, 0.9] }));
    }

    // Twelve rows of two keys, an id t, two of them on one date, dealt at random by the id: what every history promises is held
    // over both verbs and three ways of reading — a mean pulled towards the training rows' mean, a median, and the spread between
    // the quartiles of the rows near in age.
    private const string Twelve =
        "t,date,age,key,v\n"
        + "1,2025-01-01,20,A,10\n"
        + "2,2025-01-01,21,B,20\n"
        + "3,2025-01-02,21,A,30\n"
        + "4,2025-01-02,22,A,50\n"
        + "5,2025-01-03,20,B,40\n"
        + "6,2025-01-04,23,A,60\n"
        + "7,2025-01-05,21,A,70\n"
        + "8,2025-01-06,22,B,80\n"
        + "9,2025-01-07,20,A,90\n"
        + "10,2025-01-08,24,A,100\n"
        + "11,2025-01-09,21,B,110\n"
        + "12,2025-01-10,22,A,120\n";

    private static IPipelineStep Reading(string verb, string reading)
    {
        var reach = reading switch
        {
            "mean" => new HistoryReach(2, 0),
            "median" => new HistoryReach(0, 0) { Summaries = [HistorySummary.Median] },
            _ => new HistoryReach(0, 0) { Near = new HistoryNear("age", 2), Summaries = [HistorySummary.Iqr] },
        };

        return verb == HistoryStep.Name ? new HistoryStep("key", "v", ["date"], reach) : new KnownHistoryStep("key", "v", ["date"], reach);
    }

    // The rows dealt at random into the three parts, or split in the order of t.
    private static PreparedData Dealt(string rows, IPipelineStep reading, bool atRandom = true)
    {
        var declared = Pdd.Create()
            .Read(CsvRowSource.FromText(rows), "rows")
            .Declare(schema => schema.Id("t", ColumnKind.Integer).Timestamp("date").Integer("age").Category("key").Optional("v", ColumnKind.Number));

        return (atRandom ? declared.SplitAtRandom(0.5, 0.25, seed: 3) : declared.SplitByTime("t", 0.6, 0.2)).Add(reading).Build().Run();
    }

    private static IReadOnlyList<string> Made(IPipelineStep reading) => reading is HistoryStep history ? history.Made : ((KnownHistoryStep)reading).Made;

    private static double?[][] Written(Table table, IPipelineStep reading) => [.. Made(reading).Select(table.NumbersOf)];

    [Theory]
    [InlineData("history", "mean")]
    [InlineData("history", "median")]
    [InlineData("history", "near+iqr")]
    [InlineData("history.known", "mean")]
    [InlineData("history.known", "median")]
    [InlineData("history.known", "near+iqr")]
    public void WhatAHistoryReads_IsLearnedFromTheTrainingRowsAlone_ReplayedAsFitted_TheSameServedAlone_AndOnlyFromRowsStrictlyBefore(string verb, string reading)
    {
        var step = Reading(verb, reading);
        var dealt = Dealt(Twelve, step);
        var written = Written(dealt.Table, step);
        var lines = Twelve.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        var dates = lines.Skip(1).Select(line => line.Split(',')[1]).ToArray();
        var measured = Enumerable.Range(0, dealt.Table.RowCount).Where(row => dealt.Parts[row] != Part.Train).ToArray();

        Assert.True(measured.Length >= 3, "The deal leaves rows a model is chosen or measured on.");

        // Replayed over the rows it was fitted on, it writes what it wrote.
        Assert.Equal(written, Written(dealt.Replay(CsvRowSource.FromText(Twelve)), step));

        // A row a model is chosen or measured on, changed, moves no training row, no row before it and not itself.
        foreach (var changed in measured)
        {
            var rows = string.Join('\n', lines.Select((line, at) => at == changed + 1 ? line[..line.LastIndexOf(',')] + ",999" : line)) + "\n";
            var after = Dealt(rows, step);

            Assert.Equal(dealt.Parts, after.Parts);

            foreach (var row in Enumerable.Range(0, dealt.Table.RowCount).Where(row => dealt.Parts[row] == Part.Train || string.CompareOrdinal(dates[row], dates[changed]) <= 0))
            {
                Assert.Equal(written.Select(column => column[row]), Written(after.Table, step).Select(column => column[row]));
            }
        }

        // The first such row of a key, served alone with no answer, reads what it reads in the set.
        var first = measured.Where(row => lines[row + 1].Split(',')[3] == "A").MinBy(row => dates[row]);
        var alone = dealt.Replay(CsvRowSource.FromText(lines[0] + "\n" + lines[first + 1][..lines[first + 1].LastIndexOf(',')] + ",\n"));

        Assert.Equal(written.Select(column => column[first]), Written(alone, step).Select(column => column[0]));
    }

    // Rows of three keys drawn at random — a day, an age, a value or now and then a gap — read by a step drawn at random, and what
    // it writes held against every row's earlier rows picked out one by one.
    [Fact]
    public void WhatAHistoryReads_IsWhatTheEarlierRowsItMayRead_GiveWhenEachIsPickedOutByHand()
    {
        for (var seed = 1; seed <= 40; seed++)
        {
            var random = new Random(seed);
            var drawn = Drawn.At(random, 40, 12);
            var step = Drawn.Step(random);
            var dealt = Dealt(drawn.Text, step);

            Assert.Equal<IEnumerable<double?>>(drawn.Read(step, dealt.Parts), Written(dealt.Table, step), new Gaps());
        }
    }

    [Fact]
    public void AQuantileOfWeighedNumbers_WithEqualWeights_IsTheOneQuantile_AndLiesBetweenTheNumbersItFallsBetween()
    {
        var random = new Random(5);

        for (var draw = 0; draw < 200; draw++)
        {
            var sorted = Enumerable.Range(0, random.Next(1, 9)).Select(_ => random.NextDouble() * 100).Order().ToArray();
            var share = random.Next(5) == 0 ? random.Next(2) : random.NextDouble();
            var weight = random.NextDouble() + 0.1;
            var weights = sorted.Select(_ => random.NextDouble() + 0.1).ToArray();
            var weighed = TrainingValues.Quantile(sorted, weights, share);

            Assert.Equal(TrainingValues.Quantile(sorted, share), TrainingValues.Quantile(sorted, [.. sorted.Select(_ => weight)], share));
            Assert.Equal(Drawn.Quantile(sorted, weights, share), weighed, 9);
            Assert.InRange(weighed, sorted[0], sorted[^1]);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => TrainingValues.Quantile([1, 2], [1, 2], 1.5));
    }

    [Fact]
    public void AFileAnEarlierReleaseWrote_ReadsTheMeanItReadThen_ToTheLastBit()
    {
        var folder = Path.Join(AppContext.BaseDirectory, "Learners", "Fixtures");
        var bits = JsonNode.Parse(File.ReadAllText(Path.Join(folder, "history-0.14.0.bits.json")))!.AsObject();
        var rows = File.ReadAllText(Path.Join(folder, "flocks-0.14.0.csv"));

        foreach (var (name, kept) in bits)
        {
            var replayed = PreparedData.FromJson(File.ReadAllText(Path.Join(folder, $"flocks-0.14.0.{name}.run.json")), StepCatalog.BuiltIn().WithNetworks())
                .Replay(CsvRowSource.FromText(rows))
                .NumbersOf("Age_history_Farm");

            Assert.Equal(kept!.AsArray().Select(bit => (string)bit!), replayed.Select(value => BitConverter.DoubleToInt64Bits(value!.Value).ToString("X16", CultureInfo.InvariantCulture)));
        }
    }

    // Two farms, a thousand flocks each and then two thousand, each flock reading the median of the earlier flocks of its farm
    // of the same age give or take two weeks: a row costs a walk over its farm's flocks and nothing it keeps, so twice the
    // flocks costs twice the memory to read, where sorting each row's flocks again would cost four times as much.
    [Fact]
    public void ReadingAMedianOfTheFlocksOfAFarm_CostsEachRowAWalkOverThemAndNoSort()
    {
        var step = new HistoryStep("key", "v", ["date"], new HistoryReach(0, 0) { Near = new HistoryNear("age", 14), Summaries = [HistorySummary.Median] });

        long Allocated(int flocks)
        {
            var rows = Drawn.Farms(flocks);
            var dealt = Dealt(rows, step);

            dealt.Replay(CsvRowSource.FromText(rows));

            var before = GC.GetAllocatedBytesForCurrentThread();

            dealt.Replay(CsvRowSource.FromText(rows));

            return GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Assert.InRange(Allocated(2000) / (double)Allocated(1000), 1.5, 2.6);
    }

    // Five rows of one key, each a histogram over three bins of centres 1, 2 and 3; the first three are training rows, the fourth,
    // with a gap, is not read. Shares as parts of the whole: (1, 0, 0), (0, ½, ½), (0, 0, 1), and a mean of 6.5 / 3 over them.
    [Fact]
    public void AHistogram_ReadsTheMeanOfTheEarlierRowsMeans_AndTheMedianOfTheirHistogramsLaidOnOneAnother()
    {
        var step = new HistoryStep("farm", "b1", ["t"], new HistoryReach(0, 0)
        {
            Summaries = [HistorySummary.Mean, HistorySummary.Median, HistorySummary.Count],
            Bins = new HistoryBins(["b1", "b2", "b3"], [1, 2, 3]),
        });
        var prepared = Pdd.Create()
            .Read(CsvRowSource.FromText("t,farm,b1,b2,b3,part\n1,A,1,0,0,0\n2,A,0,1,1,0\n3,A,0,0,2,0\n4,A,,1,1,1\n5,A,1,1,0,1\n"), "histograms")
            .Declare(schema => schema.Integer("t").Category("farm").Optional("b1", ColumnKind.Number).Number("b2", "b3", "part"))
            .Split(new SplitByPartColumnStep("part"))
            .Add(step)
            .Build()
            .Run();

        // Rows 4 and 5 read rows 1 to 3: bins of weight 1, ½ and 1½ laid end to end, a half of 3 lies an eighth into the third.
        Assert.Equal<IEnumerable<double?>>(
            [[6.5 / 3, 1, 1.75, 6.5 / 3, 6.5 / 3], [null, 1, 11 / 6.0, 2.125, 2.125], [0, 1, 2, 3, 3]],
            Written(prepared.Table, step),
            new Gaps());
        Assert.Equal(["b1_history_farm.mean", "b1_history_farm.median", "b1_history_farm.count"], step.Made);
    }

    [Fact]
    public void ACurve_WeighsAnEarlierRowByHowFarItLies_AndARowBeyondTheWidthIsNotRead()
    {
        // Rows 1 to 3 are training rows. Row 4, aged 22, reads them, aged 20, 21 and 22: weights ½ (two away, the curve's end),
        // ¾ and 1; row 5, aged 25, none.
        var step = new HistoryStep("key", "v", ["date"], new HistoryReach(0, 0)
        {
            Near = new HistoryNear("age", 2) { Curve = [1, 0.5] },
            Summaries = [HistorySummary.Mean, HistorySummary.Count],
            Least = 2,
        });
        var prepared = Dealt("t,date,age,key,v\n1,2025-01-01,20,A,10\n2,2025-01-02,21,A,30\n3,2025-01-03,22,A,50\n4,2025-01-04,22,A,70\n5,2025-01-05,25,A,90\n", step, atRandom: false);
        var read = Written(prepared.Table, step);

        Assert.Equal(((0.5 * 10) + (0.75 * 30) + 50) / 2.25, read[0][3]!.Value, 9);
        Assert.Equal(((0.5 * 10) + (0.75 * 30)) / 1.25, read[0][2]!.Value, 9);
        Assert.Equal<double?>([0, 1, 2, 3, 0], read[1]);
        Assert.Equal<double?>([null, null, read[0][2], read[0][3], null], read[0]);
    }

    [Theory]
    [InlineData(ColumnKind.Integer, "20", "21", "22")]
    [InlineData(ColumnKind.Timestamp, "2025-03-20", "2025-03-21", "2025-03-22")]
    public void ARowWithNoValueInTheNearColumn_ReadsNoEarlierRow_AndIsReadByNone(ColumnKind kind, string first, string third, string fourth)
    {
        // Rows 1 to 3 are training rows; rows 2 and 5 have no value in n. Row 3 reads row 1 alone, row 4 rows 1 and 3, and
        // row 5 none, whether n holds whole numbers or dates: a date lies as many days from another as it is apart.
        var step = new HistoryStep("key", "v", ["date"], new HistoryReach(0, 0)
        {
            Near = new HistoryNear("n", 2),
            Summaries = [HistorySummary.Mean, HistorySummary.Count],
            Least = 1,
        });
        var prepared = Pdd.Create()
            .Read(CsvRowSource.FromText($"t,date,n,key,v\n1,2025-01-01,{first},A,10\n2,2025-01-02,,A,30\n3,2025-01-03,{third},A,50\n4,2025-01-04,{fourth},A,70\n5,2025-01-05,,A,90\n"), "rows")
            .Declare(schema => schema.Id("t", ColumnKind.Integer).Timestamp("date").Optional("n", kind).Category("key").Number("v"))
            .SplitByTime("t", 0.6, 0.2)
            .Add(step)
            .Build()
            .Run();
        var read = Written(prepared.Table, step);

        Assert.Equal<double?>([null, null, 10, 30, null], read[0]);
        Assert.Equal<double?>([0, 0, 1, 2, 0], read[1]);
    }

    [Theory]
    [InlineData("shrink")]
    [InlineData("quantiles")]
    [InlineData("shares")]
    [InlineData("curve")]
    [InlineData("width")]
    [InlineData("bins")]
    [InlineData("centres")]
    public void WhatMeansNothingWhereItIsSaid_IsRefusedWhereTheStepIsMade(string said)
    {
        var reach = said switch
        {
            "shrink" => new HistoryReach(2, 0) { Summaries = [HistorySummary.Median] },
            "quantiles" => new HistoryReach(0, 0) { Summaries = [HistorySummary.Quantiles] },
            "shares" => new HistoryReach(2, 0) { Shares = [0.5] },
            "curve" => new HistoryReach(2, 0) { Near = new HistoryNear("age", 2) { Curve = [1] } },
            "width" => new HistoryReach(2, 0) { Near = new HistoryNear("age", 0) { Curve = [1, 0.5] } },
            "bins" => new HistoryReach(2, 0) { Bins = new HistoryBins(["b2", "v"], [1, 2]) },
            _ => new HistoryReach(2, 0) { Bins = new HistoryBins(["v", "b2"], [2, 1]) },
        };

        var refused = Assert.ThrowsAny<ArgumentException>(() => new HistoryStep("key", "v", ["date"], reach));

        Assert.Contains(said is "bins" or "centres" ? "histogram" : said is "quantiles" ? "shares" : said, refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AWidthWithoutANearColumn_IsRefusedWhereTheFileIsRead()
    {
        var written = StepParameterContractTests.Written(new HistoryStep("key", "v", ["date"], 2)).Replace("\"shrink\"", "\"width\": 2, \"shrink\"", StringComparison.Ordinal);

        Assert.Contains("'near'", Assert.ThrowsAny<FormatException>(() => StepCatalog.BuiltIn().ReadStep(written)).Message, StringComparison.Ordinal);
    }

    // Rows drawn at random, and what a history reads of them worked out row by row from the rows it may read.
    private sealed record Drawn(int[] Day, int[] Age, string[] Key, double?[] Value)
    {
        public string Text => "t,date,age,key,v\n" + string.Concat(Enumerable.Range(0, Day.Length).Select(row =>
            string.Create(CultureInfo.InvariantCulture, $"{row + 1},{new DateTime(2025, 1, 1).AddDays(Day[row]):yyyy-MM-dd},{Age[row]},{Key[row]},{Value[row]}\n")));

        public static Drawn At(Random random, int rows, int days) => new(
            [.. Enumerable.Range(0, rows).Select(_ => random.Next(days))],
            [.. Enumerable.Range(0, rows).Select(_ => random.Next(6))],
            [.. Enumerable.Range(0, rows).Select(_ => "ABC"[random.Next(3)].ToString())],
            [.. Enumerable.Range(0, rows).Select(_ => random.Next(12) == 0 ? (double?)null : Math.Round(random.NextDouble() * 100, 6))]);

        // Two farms of as many flocks, one placed every five days, aged from nought to eighty days.
        public static string Farms(int flocks)
        {
            var random = new Random(1);
            var rows = Enumerable.Range(0, 2 * flocks).ToArray();

            return new Drawn([.. rows.Select(row => row / 2 * 5)], [.. rows.Select(_ => random.Next(80))], [.. rows.Select(row => row % 2 == 0 ? "A" : "B")], [.. rows.Select(_ => (double?)random.NextDouble())]).Text;
        }

        public static IPipelineStep Step(Random random)
        {
            var summaries = Enum.GetValues<HistorySummary>().Where(_ => random.Next(2) == 0).DefaultIfEmpty(HistorySummary.Mean).ToArray();
            var width = random.Next(3);
            var reach = new HistoryReach(summaries is [HistorySummary.Mean] ? 2 : 0, new[] { 0, 1, 3 }[random.Next(3)])
            {
                Near = random.Next(3) switch
                {
                    0 => null,
                    1 => new HistoryNear("age", width),
                    _ => new HistoryNear("age", width + 1) { Curve = new[] { new[] { 1, 0.5 }, [1, 0.25, 0], [0.5, 1] }[random.Next(3)] },
                },
                Summaries = summaries,
                Shares = summaries.Contains(HistorySummary.Quantiles) ? [0.1, 0.9] : null,
                Least = random.Next(2) * 2,
            };

            return random.Next(2) == 0 ? new HistoryStep("key", "v", ["date"], reach) : new KnownHistoryStep("key", "v", ["date"], reach);
        }

        // Every row's earlier rows, picked out one by one: of its key, with a value, strictly before it, training rows alone for
        // a training row or a history, on the window's last days, near in age; then each summary of them.
        public double?[][] Read(IPipelineStep step, IReadOnlyList<Part> parts)
        {
            var history = step is HistoryStep;
            var reach = step is HistoryStep said
                ? new Said(said.Shrink, said.Window, said.Near, said.Summaries) { Shares = said.Shares, Least = said.Least }
                : step is KnownHistoryStep known ? new Said(known.Shrink, known.Window, known.Near, known.Summaries) { Shares = known.Shares, Least = known.Least } : null!;
            var prior = Enumerable.Range(0, Day.Length).Where(row => parts[row] == Part.Train && Value[row] is not null).Average(row => Value[row]!.Value);
            var columns = new List<double?>[Made(step).Count].Select(_ => new List<double?>()).ToArray();

            for (var row = 0; row < Day.Length; row++)
            {
                var floorAlone = history || parts[row] == Part.Train;
                var earlier = Enumerable.Range(0, Day.Length)
                    .Where(other => Key[other] == Key[row] && Value[other] is not null && Day[other] < Day[row] && (parts[other] == Part.Train || !floorAlone))
                    .ToArray();
                var days = earlier.Select(other => Day[other]).Distinct().OrderDescending().Take(reach.Window == 0 ? int.MaxValue : reach.Window).ToHashSet();
                var read = earlier.Where(other => days.Contains(Day[other]))
                    .Select(other => new Weighed(Value[other]!.Value, reach.Near is null ? 1 : Weight(reach.Near, Math.Abs(Age[other] - Age[row]))))
                    .Where(each => each.Weight > 0)
                    .OrderBy(each => each.Value)
                    .ToArray();
                var weight = read.Sum(each => each.Weight);
                var values = new List<double?>();

                foreach (var summary in reach.Summaries)
                {
                    double[] shares = summary switch { HistorySummary.Median => [0.5], HistorySummary.Iqr => [0.25, 0.75], HistorySummary.Quantiles => [.. reach.Shares], _ => [] };
                    var quantiles = read.Length == 0 ? [] : shares.Select(share => Quantile([.. read.Select(each => each.Value)], [.. read.Select(each => each.Weight)], share)).ToArray();
                    var mean = weight + reach.Shrink is 0 ? prior : (read.Sum(each => each.Weight * each.Value) + (reach.Shrink * prior)) / (weight + reach.Shrink);
                    double?[] made = summary switch
                    {
                        HistorySummary.Count => [read.Length],
                        _ when read.Length < reach.Least => [.. shares.Select(_ => (double?)null).DefaultIfEmpty(null).Take(summary is HistorySummary.Iqr ? 1 : int.MaxValue)],
                        HistorySummary.Mean => [mean],
                        _ when read.Length == 0 => [.. shares.Select(_ => (double?)null).Take(summary is HistorySummary.Iqr ? 1 : int.MaxValue)],
                        HistorySummary.Iqr => [quantiles[1] - quantiles[0]],
                        _ => [.. quantiles.Select(quantile => (double?)quantile)],
                    };

                    values.AddRange(made);
                }

                for (var column = 0; column < columns.Length; column++)
                {
                    columns[column].Add(values[column]);
                }
            }

            return [.. columns.Select(column => column.ToArray())];
        }

        private static double Weight(HistoryNear near, double distance)
        {
            if (distance > near.Width)
            {
                return 0;
            }

            if (near.Curve.Count == 0)
            {
                return 1;
            }

            var step = near.Width / (near.Curve.Count - 1);
            var point = Enumerable.Range(0, near.Curve.Count - 1).First(at => distance <= (at + 1) * step + 1e-12);

            return near.Curve[point] + ((near.Curve[point + 1] - near.Curve[point]) * (distance - (point * step)) / step);
        }

        // Each value stands at the middle of its weight laid end to end; the share is read off between the first and the last.
        public static double Quantile(double[] sorted, double[] weights, double share)
        {
            if (weights.All(weight => weight.Equals(weights[0])))
            {
                return TrainingValues.Quantile(sorted, share);
            }

            var middles = weights.Select((weight, at) => weights.Take(at).Sum() + (weight / 2)).ToArray();
            var target = middles[0] + (share * (middles[^1] - middles[0]));
            var at = Enumerable.Range(0, sorted.Length - 1).FirstOrDefault(at => target <= middles[at + 1], sorted.Length - 1);

            return at == sorted.Length - 1 ? sorted[^1] : sorted[at] + ((sorted[at + 1] - sorted[at]) * (target - middles[at]) / (middles[at + 1] - middles[at]));
        }
    }

    private readonly record struct Weighed(double Value, double Weight);

    // What a step says of how it reads, whichever of the two it is.
    private sealed record Said(double Shrink, int Window, HistoryNear? Near, IReadOnlyList<HistorySummary> Summaries)
    {
        public IReadOnlyList<double> Shares { get; init; } = [];

        public int Least { get; init; }
    }

    // Two lists of columns are equal when they hold gaps in the same rows and numbers within a billionth everywhere else.
    private sealed class Gaps : IEqualityComparer<IEnumerable<double?>>
    {
        public bool Equals(IEnumerable<double?>? left, IEnumerable<double?>? right) =>
            left!.Count() == right!.Count() && left!.Zip(right!, (one, other) => one is null ? other is null : other is { } number && Math.Abs(one.Value - number) <= 1e-9 * Math.Max(1, Math.Abs(number))).All(same => same);

        public int GetHashCode(IEnumerable<double?> obj) => 0;
    }

    private sealed class Close : IEqualityComparer<double>
    {
        public bool Equals(double left, double right) => Math.Abs(left - right) < 1e-9;

        public int GetHashCode(double value) => 0;
    }
}
