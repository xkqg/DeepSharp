// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text;
using System.Text.Json;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>
/// The kinds of value a parameter can hold, each on its own: what it reads, what it writes, and what it
/// refuses. A package that brings a verb builds its parameters from these, so they are held to their word
/// here rather than only through the steps that happen to use them today.
/// </summary>
public class ParameterKindTests
{
    internal static JsonElement Step(string json)
    {
        using var document = JsonDocument.Parse(json);

        return document.RootElement.Clone();
    }

    internal static string Written<T>(StepParameter<T> parameter, T value)
    {
        var buffer = new MemoryStream();

        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            parameter.Write(writer, value);
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.ToArray());
    }

    [Fact]
    public void EveryKeyAFileHoldsBeyondAParameters_IsNamedOnce_AndWrittenUnderThatName()
    {
        // The keys inside a way of filling, the share worked out from the others, and the key a step's verb is
        // written under: each is said once, publicly, so a form or an editor never types it again.
        var with = new FillStrategyParameter("with", "How a gap is filled.", With.Constant(1), ["constant", "mean"]) { What = "filling a gap" };
        var strategy = Step(Written(with, With.Constant(2.5))).GetProperty("with");

        Assert.Equal("constant", strategy.GetProperty(FillStrategyParameter.KindKey).GetString());
        Assert.Equal(2.5, strategy.GetProperty(FillStrategyParameter.ValueKey).GetDouble());
        Assert.Equal([FillStrategyParameter.KindKey, FillStrategyParameter.ValueKey], with.StrategyKeys);

        var shares = new SplitSharesParameter();

        Assert.Contains(SplitSharesParameter.TestKey, shares.Keys);
        Assert.Equal(0.15, Step(Written(shares, new SplitShares(0.70, 0.15, 0.15))).GetProperty(SplitSharesParameter.TestKey).GetDouble());
        Assert.Equal(StepCatalog.StepKey, Step(StepCatalog.BuiltIn().Describe("read.csv").Template).EnumerateObject().First().Name);
    }

    [Fact]
    public void ANumberWithNoBound_TakesAnyFiniteNumberAndNothingElse()
    {
        var number = new NumberParameter("weight", "How much it weighs.", 1.5);

        Assert.Equal(-3.25, number.Require(-3.25));
        Assert.Equal(-3.25, number.Read(Step("""{"weight":-3.25}""")));
        Assert.Equal("""{"weight":-3.25}""", Written(number, -3.25));

        var refused = Assert.Throws<ArgumentOutOfRangeException>(() => number.Require(double.PositiveInfinity));

        Assert.Contains("a finite number", refused.Message, StringComparison.Ordinal);
        Assert.Null(number.Above);
    }

    [Fact]
    public void ANumberWithABound_RefusesTheBoundItself()
    {
        var number = new NumberParameter("at", "How far out.", 1.5) { Above = 0 };

        var refused = Assert.Throws<ArgumentOutOfRangeException>(() => number.Require(0));

        Assert.Contains("a number above 0", refused.Message, StringComparison.Ordinal);
        Assert.Equal(0, number.Above);
        Assert.Null(number.AtLeast);
    }

    [Fact]
    public void ANumberWithALeastValue_TakesItAndRefusesWhatLiesBelow()
    {
        var number = new NumberParameter("at", "How far out.", 1.5) { AtLeast = 0 };

        Assert.Equal(0, number.Require(0));
        Assert.Equal(0, number.AtLeast);
        Assert.Contains("a number, 0 or more", Assert.Throws<ArgumentOutOfRangeException>(() => number.Require(-0.5)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AKindWithNoRuleOfItsOwn_TakesEveryValueItCanHold()
    {
        var choice = new OneOfParameter<Scale>("scale", "Which scale.", Scale.Standard);
        var flag = new TrueOrFalseParameter("asCategories", "Whether they are groups.", true);

        Assert.Equal(Scale.Robust, choice.Require(Scale.Robust));
        Assert.False(flag.Require(false));
        Assert.Equal(["standard", "minmax", "maxabs", "robust", "quantile", "power", "midrange"], choice.Choices);
        Assert.Equal("""{"asCategories":false}""", Written(flag, false));
    }

    [Fact]
    public void AnOptionalNewColumnLeftOut_IsLeftToTheStep()
    {
        // The result of a reshaping goes into the column it came from unless a file says otherwise, and a
        // file that says nothing means exactly that.
        var reshaped = MathsStep.ReadFrom(Step("""{"step":"maths","column":"fare","maths":"log1p"}"""));

        Assert.Equal("fare", reshaped.Into);
        Assert.True(new NewColumnParameter("into", "Where it goes.", "column", optional: true).Optional);
        Assert.Null(new NewColumnParameter("into", "Where it goes.", "column", optional: true).Require(" "));
        Assert.Throws<ArgumentException>(() => new NewColumnParameter("name", "What it is called.", "feature").Require(" "));
    }

    [Fact]
    public void AnOptionalColumnLeftOut_IsNoColumn_NeitherRequiredNorWritten()
    {
        // A column a step can do without — what a distribution's shares are shares of — is left out of a file as
        // nothing at all: no name, which no column can have, so it never stands for one.
        var scale = new ColumnParameter("scaleBy", "What the shares are shares of.", ColumnKinds.Numbers);
        var column = new ColumnParameter("column", "What it reads.", "column", ColumnKinds.Any);

        Assert.True(scale.Optional);
        Assert.False(column.Optional);
        Assert.Equal(string.Empty, scale.Example);
        Assert.Equal("column", column.Example);
        Assert.Equal(ColumnKinds.Numbers, scale.Accepts);
        Assert.Empty(scale.RequiredKeys);
        Assert.Equal(["column"], column.RequiredKeys);
        Assert.Equal(string.Empty, scale.Read(Step("""{"step":"x"}""")));
        Assert.Equal("birds", scale.Read(Step("""{"step":"x","scaleBy":"birds"}""")));
        Assert.Equal("{}", Written(scale, string.Empty));
        Assert.Equal("""{"scaleBy":"birds"}""", Written(scale, "birds"));
        Assert.Equal(string.Empty, scale.Require(" "));
        Assert.Throws<ArgumentException>(() => column.Require(" "));
    }

    [Fact]
    public void AnOptionalTextLeftOut_SaysNothing_NeitherRequiredNorWritten()
    {
        // Words a step can do without — which sheet of a workbook, when the first will do — are left out of a file as
        // nothing, and a new block starts without them; words a step needs are still refused when they are only spaces.
        var sheet = new TextParameter("sheet", "Which sheet.", "Sheet1", optional: true);
        var description = new TextParameter("description", "What it is.", "rows");

        Assert.True(sheet.Optional);
        Assert.False(description.Optional);
        Assert.Empty(sheet.RequiredKeys);
        Assert.Equal(["description"], description.RequiredKeys);
        Assert.Equal(string.Empty, sheet.Example);
        Assert.Equal(string.Empty, sheet.Read(Step("""{"step":"x"}""")));
        Assert.Equal("pets", sheet.Read(Step("""{"step":"x","sheet":"pets"}""")));
        Assert.Equal("{}", Written(sheet, string.Empty));
        Assert.Equal("""{"sheet":"pets"}""", Written(sheet, "pets"));
        Assert.Equal(string.Empty, sheet.Require(" "));
        Assert.Equal("pets", sheet.Require("pets"));
        Assert.Throws<ArgumentException>(() => description.Require(" "));
        Assert.Throws<ArgumentNullException>(() => sheet.Write(null!, "pets"));
    }

    [Fact]
    public void SeveralOfAKind_ReadsEveryOneAndRefusesAWordNobodyDefined()
    {
        var parts = new SeveralOfParameter<TimePart>("parts", "Which pieces.", [TimePart.Month]);

        Assert.Equal([TimePart.Hour, TimePart.Season], parts.Read(Step("""{"parts":["hour","Season"]}""")));
        Assert.Throws<FormatException>(() => parts.Read(Step("""{"parts":["fortnight"]}""")));
        Assert.Throws<FormatException>(() => parts.Read(Step("""{"parts":[7]}""")));
        Assert.Throws<FormatException>(() => parts.Read(Step("""{"parts":"hour"}""")));
        Assert.Throws<ArgumentException>(() => parts.Require([]));
        Assert.Equal(8, parts.Choices.Count);
    }

    [Fact]
    public void AChoice_IsNamedByTheWordAFileWritesItAs_OneRuleForEveryReader()
    {
        // What a chart, a notebook or a reference calls a part or a measure is the word the file holds, taken from the one
        // rule the reader and the writer use, so no second spelling can drift from it.
        Assert.Equal("validation", Part.Validation.Word());
        Assert.Equal("confusionmatrix", Metric.ConfusionMatrix.Word());
        Assert.Equal("drawn", Shown.Drawn.Word());
        Assert.Throws<ArgumentOutOfRangeException>(() => ((Part)99).Word());
    }

    [Fact]
    public void SeveralOfSomeOfAKind_OffersOnlyThose_AndRefusesTheRestInAFileAndInCode()
    {
        // A set some of whose words a step cannot take says so in its choices, so the schema, the reference and a form
        // offer only those, and the reader and the step refuse the rest rather than one of them alone.
        var parts = new SeveralOfParameter<TimePart>("parts", "Which pieces of a day.", [TimePart.Hour], [TimePart.Hour, TimePart.Minute]);

        Assert.Equal(["minute", "hour"], parts.Choices);
        Assert.Equal([TimePart.Hour, TimePart.Minute], parts.Read(Step("""{"parts":["Hour","minute"]}""")));
        Assert.Equal([TimePart.Minute], parts.Require([TimePart.Minute]));

        var read = Assert.Throws<FormatException>(() => parts.Read(Step("""{"parts":["hour","month"]}""")));

        Assert.Equal("'month' is not one of the things 'parts' can be: minute, hour.", read.Message);

        var required = Assert.ThrowsAny<ArgumentException>(() => parts.Require([TimePart.Hour, TimePart.Month]));

        Assert.Contains("'parts'", required.Message, StringComparison.Ordinal);
        Assert.Contains("minute, hour", required.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentNullException>(() => new SeveralOfParameter<TimePart>("parts", "Which.", [TimePart.Hour], null!));
        Assert.Throws<ArgumentException>(() => new SeveralOfParameter<TimePart>("parts", "Which.", [TimePart.Hour], []));
    }

    [Fact]
    public void ColumnsAreNames_AndOnlyNames()
    {
        var columns = new ColumnsParameter("columns", "Which columns.", ["a"], ColumnKinds.Numbers);

        Assert.Equal(["a", "b"], columns.Read(Step("""{"columns":["a","b"]}""")));
        Assert.Throws<FormatException>(() => columns.Read(Step("""{"columns":["a",3]}""")));
        Assert.Throws<ArgumentException>(() => columns.Require(["a", " "]));
        Assert.Equal(ColumnKinds.Numbers, columns.Accepts);
    }

    [Fact]
    public void AColumnNamedTwiceInOneList_IsRefused_ByName()
    {
        // Leaving a column out twice would pass every rule and fail when the rows run, on a column already gone.
        var twice = Assert.Throws<ArgumentException>(() => new DropColumnsStep(["age", "fare", "age"]));

        Assert.Contains("'age'", twice.Message, StringComparison.Ordinal);
        Assert.Contains("twice", twice.Message, StringComparison.Ordinal);
        Assert.Equal("columns", twice.ParamName);
    }

    [Fact]
    public void AListWhosePlacesAreRoles_MayNameOneColumnInMoreThanOne()
    {
        // An indicator's columns are its high, its low and its close: rows with one price have it as all three.
        var roles = new ColumnsParameter("columns", "Roles.", ["high", "low", "close"], ColumnKinds.Numbers) { Repeatable = true };

        Assert.True(roles.Repeatable);
        Assert.False(roles.Optional);
        Assert.Equal(["close", "close", "close"], roles.Require(["close", "close", "close"]));
        Assert.False(new ColumnsParameter("columns", "Which.", ["a"], ColumnKinds.Any).Repeatable);
    }

    [Fact]
    public void AListThatMayNameNone_IsLeftOutOfAFileWhenItNamesNone()
    {
        // Which columns to profile, when every column will do: none named is the key left out, and a file that leaves it
        // out names none.
        var columns = new ColumnsParameter("columns", "Which columns.", ["column"], ColumnKinds.Any) { Optional = true };

        Assert.True(columns.Optional);
        Assert.False(columns.Repeatable);
        Assert.Empty(columns.RequiredKeys);
        Assert.Empty(columns.Read(Step("""{"step":"x"}""")));
        Assert.Empty(columns.Require([]));
        Assert.Equal("{}", Written(columns, []));
        Assert.Equal(["column"], columns.Example);
        Assert.Throws<ArgumentException>(() => new ColumnsParameter("columns", "Which columns.", ["column"], ColumnKinds.Any).Require([]));
    }

    [Fact]
    public void AWholeNumberWithALeastValueAndOneAFileMayLeaveOut_HoldsToBoth()
    {
        // How many moments a split keeps apart: none unless said, which is never written, and never fewer than none.
        var gap = new WholeNumberParameter("gap", "How many are kept apart.", 0) { AtLeast = 0, LeftOut = 0 };

        Assert.Equal(0, gap.AtLeast);
        Assert.Equal(0, gap.LeftOut);
        Assert.Empty(gap.RequiredKeys);
        Assert.Equal(0, gap.Read(Step("""{"step":"x"}""")));
        Assert.Equal("{}", Written(gap, 0));
        Assert.Equal("""{"gap":2}""", Written(gap, 2));
        Assert.Contains("at least 0", Assert.Throws<ArgumentOutOfRangeException>(() => gap.Require(-1)).Message, StringComparison.Ordinal);
        Assert.Equal(["seed"], new WholeNumberParameter("seed", "The seed.", 1).RequiredKeys);
    }

    [Fact]
    public void TrueOrFalseThatAFileMayLeaveOut_MeansItsLeftOutValueWhenAbsent_AndIsNeverWrittenAsIt()
    {
        // Whether a distribution's bands are in an order: not, unless said, which a file written before the key existed
        // says by not having it; so the value that means it is never written, and the step writes itself as it did.
        var ordered = new TrueOrFalseParameter("ordered", "Whether the bands are in an order.", true) { LeftOut = false };
        var best = new TrueOrFalseParameter("best", "Whether the best is kept.", true);

        Assert.False(ordered.LeftOut);
        Assert.Null(best.LeftOut);
        Assert.Empty(ordered.RequiredKeys);
        Assert.Equal(["best"], best.RequiredKeys);
        Assert.False(ordered.Read(Step("""{"step":"x"}""")));
        Assert.True(ordered.Read(Step("""{"step":"x","ordered":true}""")));
        Assert.False(ordered.Read(Step("""{"step":"x","ordered":false}""")));
        Assert.Equal("{}", Written(ordered, false));
        Assert.Equal("""{"ordered":true}""", Written(ordered, true));
        Assert.Equal("""{"best":false}""", Written(best, false));
        Assert.Throws<FormatException>(() => best.Read(Step("""{"step":"x"}""")));
        Assert.Throws<ArgumentNullException>(() => ordered.Write(null!, true));
    }

    [Fact]
    public void ColumnsThatNameAtLeastSome_RefuseFewer_SayingHowManyAndWhy()
    {
        // An answer of several columns is said once, by the parameter that names them, whichever output names them.
        var columns = new ColumnsParameter("columns", "The columns of one answer.", ["a", "b"], ColumnKinds.Numbers) { AtLeast = 2 };

        Assert.Equal(2, columns.AtLeast);
        Assert.Null(new ColumnsParameter("columns", "Which.", ["a"], ColumnKinds.Any).AtLeast);
        Assert.Equal(["a", "b"], columns.Require(["a", "b"]));

        var refused = Assert.Throws<ArgumentException>(() => columns.Require(["a"]));

        Assert.Contains("'columns' names at least two columns", refused.Message, StringComparison.Ordinal);
        Assert.Equal("columns", refused.ParamName);
        Assert.Contains("names at least 12 columns", Assert.Throws<ArgumentException>(
            () => new ColumnsParameter("columns", "Months.", ["a"], ColumnKinds.Any) { AtLeast = 12 }.Require(["a"])).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnOptionalNewColumnLeftOut_IsNotWritten()
    {
        // A column a step can make, or not — what is left of a whole — is left out of a file when it is not made.
        var made = new NewColumnParameter("remainder", "What is left.", "other", optional: true);

        Assert.Equal("{}", Written(made, null));
        Assert.Equal("""{"remainder":"other"}""", Written(made, "other"));
        Assert.Null(made.Read(Step("""{"step":"x"}""")));
    }

    [Fact]
    public void TheLongFormsAnEarlierReleasePublished_MakeTheParametersTheShortFormsMake()
    {
        // 0.4.0 published these constructors with five and six parameters, and code written against it still calls them.
        // They are kept, obsolete in favour of the shorter forms above, and this is the one place that calls them: to
        // hold each to making the very parameter its shorter form makes.
#pragma warning disable CS0618
        var column = new ColumnParameter("scaleBy", "What the shares are shares of.", "count", ColumnKinds.Numbers, optional: true);
        var needed = new ColumnParameter("column", "What it reads.", "column", ColumnKinds.Any, optional: false);
        var columns = new ColumnsParameter("columns", "Roles.", ["close"], ColumnKinds.Numbers, optional: true, repeatable: true);
        var number = new NumberParameter("at", "How far out.", 1.5, above: 0, atLeast: 1);
        var whole = new WholeNumberParameter("gap", "How many.", 0, atLeast: 0, leftOut: 0);
        var with = new FillStrategyParameter("with", "What goes in.", With.Mean, ["mean", "zero"], "filling a gap");
#pragma warning restore CS0618

        Assert.True(column.Optional);
        Assert.Equal(string.Empty, column.Example);
        Assert.Equal(ColumnKinds.Numbers, column.Accepts);
        Assert.False(needed.Optional);
        Assert.Equal("column", needed.Example);
        Assert.True(columns.Optional);
        Assert.True(columns.Repeatable);
        Assert.Equal(0, number.Above);
        Assert.Equal(1, number.AtLeast);
        Assert.Equal(0, whole.AtLeast);
        Assert.Equal(0, whole.LeftOut);
        Assert.Equal("filling a gap", with.What);
        Assert.Equal(["mean", "zero"], with.Allowed);
        Assert.Contains("is not a way of filling a gap", Assert.Throws<ArgumentException>(() => with.Require(With.Median)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AColumnSaysWhichKindsOfColumnItCanWorkOn()
    {
        var column = new ColumnParameter("column", "The column.", "column", ColumnKinds.Moments);

        Assert.Equal([ColumnKind.Timestamp], column.Accepts);
        Assert.Contains(ColumnKind.Category, ColumnKinds.Any);
        Assert.Equal([ColumnKind.Number, ColumnKind.Integer], ColumnKinds.Fillable);
        Assert.Equal([ColumnKind.Number], ColumnKinds.Fractions);
        Assert.Equal([ColumnKind.Timestamp, ColumnKind.Integer, ColumnKind.Number], ColumnKinds.Ordered);
    }

    [Fact]
    public void ADeclaredColumnWithAKeyNobodyDefined_IsRefused()
    {
        var declared = new ColumnDeclarationsParameter("columns", "The columns.", [new ColumnDeclaration("a", ColumnKind.Number, false)]);

        var refused = Assert.Throws<FormatException>(
            () => declared.Read(Step("""{"columns":[{"name":"a","kind":"number","optional":false,"colour":"red"}]}""")));

        Assert.Contains("'colour'", refused.Message, StringComparison.Ordinal);
        Assert.Contains("name, kind, optional, excluded, was", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ADeclaredColumnIsWrittenWithItsParts_ThreeOfThemRequired()
    {
        // Excluded, what a category was and how a timestamp's moments are written are left out unless they say
        // something, so every column written before them is written exactly as it was, and keeps its key; and only a
        // category says what it was, only a timestamp how its moments are written.
        var declared = new ColumnDeclarationsParameter("columns", "The columns.", [new ColumnDeclaration("a", ColumnKind.Number, false)]);

        Assert.Equal(["name", "kind", "optional", "excluded", "was", "format", "missing", "id", "weight"], declared.Parts.Select(part => part.Parameter.Key));
        Assert.Equal(["name", "kind", "optional"], declared.RequiredColumnKeys);
        Assert.Equal([true, true, true, false, false, false, false, false, false], declared.Parts.Select(part => part.Required));
        Assert.Equal([null, null, null, null, ColumnKind.Category, ColumnKind.Timestamp, null, null, null], declared.Parts.Select(part => part.Only));
    }

    [Fact]
    public void AFillStrategySaysWhichNamesItAllows()
    {
        var with = new FillStrategyParameter("with", "What goes in.", With.Mean, ["mean", "zero"]) { What = "filling a gap" };

        Assert.Equal(["mean", "zero"], with.Allowed);
        Assert.Equal("filling a gap", with.What);
        Assert.Contains("'median' is not a way of filling a gap", Assert.Throws<ArgumentException>(() => with.Require(With.Median)).Message, StringComparison.Ordinal);
        Assert.Contains("Filling a gap needs a strategy", Assert.Throws<ArgumentException>(() => with.Require(default)).Message, StringComparison.Ordinal);
        Assert.Equal("""{"with":{"kind":"constant","value":-1}}""", Written(with, With.Constant(-1)));
    }

    [Theory]
    [InlineData("""{"other":1}""", "with")]
    [InlineData("""{"with":3}""", "with")]
    [InlineData("""{"with":{"value":1}}""", "kind")]
    public void AFillStrategyWithoutItsWord_IsRefusedNamingTheKeyThatLacksIt(string written, string key)
    {
        var with = new FillStrategyParameter("with", "What goes in.", With.Mean, ["mean", "zero"]) { What = "filling a gap" };

        var refused = Assert.Throws<FormatException>(() => with.Read(Step(written)));

        Assert.Equal($"The step is missing a text value for '{key}'.", refused.Message);
    }

    [Fact]
    public void AParameterNeedsAKeyAndSaysWhatItMeans()
    {
        Assert.Throws<ArgumentException>(() => new TextParameter(" ", "Something.", "x"));
        Assert.Throws<ArgumentException>(() => new TextParameter("key", " ", "x"));
        Assert.Equal(["key"], new TextParameter("key", "Something.", "x").Keys);
        Assert.Equal(["train", "validation", "test", "predict", "calibration"], new SplitSharesParameter().Keys);
    }

    [Theory]
    // A word is one of the words, in whatever case a person typed it — and nothing else. The reader used to
    // take whatever the runtime's enum parser took: a number standing for a place in the list, a list of
    // words joined by a comma that added up to a different one, a word with spaces round it.
    [InlineData("MinMax", true)]
    [InlineData("minmax", true)]
    [InlineData("1", false)]
    [InlineData("standard,minmax", false)]
    [InlineData(" minmax", false)]
    [InlineData("min max", false)]
    public void AWordIsOneOfItsChoices_InAnyCase_AndNothingElse(string written, bool read)
    {
        var scale = new OneOfParameter<Scale>("scale", "Which scale.", Scale.Standard);
        var parts = new SeveralOfParameter<Scale>("scales", "Which scales.", [Scale.Standard]);

        if (read)
        {
            Assert.Equal(Scale.MinMax, scale.Read(Step($$"""{"scale":"{{written}}"}""")));
            Assert.Equal([Scale.MinMax], parts.Read(Step($$"""{"scales":["{{written}}"]}""")));

            return;
        }

        var refused = Assert.Throws<FormatException>(() => scale.Read(Step($$"""{"scale":"{{written}}"}""")));

        Assert.Equal($"'{written}' is not one of the things 'scale' can be: {string.Join(", ", scale.Choices)}.", refused.Message);
        Assert.Throws<FormatException>(() => parts.Read(Step($$"""{"scales":["{{written}}"]}""")));
    }

    [Fact]
    public void AValueThatIsNoneOfTheWords_IsRefusedAtTheCSharpDoorToo()
    {
        // A number cast to the set compiles, and was carried until the file was written — where it came out
        // as a number no reader takes. The C# door and the file door hold a word to one rule.
        Assert.Throws<ArgumentOutOfRangeException>(() => new NormaliseStep("a", (Scale)99));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TimePartsStep("t", [TimePart.Hour, (TimePart)42]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeclareStep([new ColumnDeclaration("a", (ColumnKind)7, false)]));
    }

    [Theory]
    // A whole number written with a fraction of nought is that whole number: nothing is lost, and it is what
    // any JSON Schema calls an integer. A fraction of anything else is refused, and so is a size nobody can hold.
    [InlineData("3", 3)]
    [InlineData("3.0", 3)]
    [InlineData("1e2", 100)]
    [InlineData("-2147483648", int.MinValue)]
    public void AWholeNumber_IsReadWhenItIsOne(string written, int read)
    {
        var seed = new WholeNumberParameter("seed", "The seed.", 1);

        Assert.Equal(read, seed.Read(Step($$"""{"seed":{{written}}}""")));
    }

    [Theory]
    [InlineData("3.5")]
    [InlineData("2147483648")]
    [InlineData("1e10")]
    [InlineData("\"3\"")]
    public void AWholeNumberThatIsNotOne_IsRefusedNamingItsKey(string written)
    {
        var seed = new WholeNumberParameter("seed", "The seed.", 1);

        var refused = Assert.Throws<FormatException>(() => seed.Read(Step($$"""{"seed":{{written}}}""")));

        Assert.Contains("'seed'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ANumberTooLargeToHold_IsRefusedNamingItsKey()
    {
        // 1e400 is a number to JSON and an infinity to a double; the reader used to let the runtime refuse it
        // in words that named neither the step nor the key.
        var at = new NumberParameter("at", "How far out.", 1.5);

        var refused = Assert.Throws<FormatException>(() => at.Read(Step("""{"at":1e400}""")));

        Assert.Contains("'at'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryKind_IsVisitedAsItself()
    {
        // The kinds are a closed set and the things built from them — a form, a schema, a reference page —
        // are open, so each of those visits the kinds rather than asking every value what type it is.
        StepParameter[] kinds =
        [
            new TextParameter("text", "Words.", "x"),
            new FilePathParameter("path", "A path.", "x.csv"),
            new ColumnParameter("column", "A column.", "x", ColumnKinds.Any),
            new NewColumnParameter("made", "A new column.", "x"),
            new ColumnsParameter("columns", "Columns.", ["x"], ColumnKinds.Any),
            new NumberParameter("number", "A number.", 1),
            new WholeNumberParameter("whole", "A whole number.", 1),
            new TrueOrFalseParameter("flag", "A flag.", true),
            new ShareParameter("share", "A share."),
            new OneOfParameter<Scale>("scale", "A scale.", Scale.Standard),
            new SeveralOfParameter<TimePart>("parts", "Parts.", [TimePart.Month]),
            new FillStrategyParameter("with", "A strategy.", With.Mean, ["mean"]) { What = "filling a gap" },
            new SplitSharesParameter(),
            new ColumnDeclarationsParameter("columns", "Declared columns.", [new ColumnDeclaration("x", ColumnKind.Text, false)]),
            new PartsParameter("layers", "The layers.", [new PartDeclaration("relu", [])], [new PartKind("relu", "A layer.", [])]),
        ];

        Assert.Equal(
            ["Text", "FilePath", "Column", "NewColumn", "Columns", "Number", "WholeNumber", "TrueOrFalse", "Share", "OneOf",
             "SeveralOf", "FillStrategy", "SplitShares", "ColumnDeclarations", "Parts"],
            kinds.Select(kind => kind.Accept(new KindName())));

        // A kind that came after the visitor was written is refused by name, never visited as another.
        var later = Assert.Throws<NotSupportedException>(() => new NumbersParameter("weights", "Weights.", [1, 0.5]).Accept(new KindName()));

        Assert.Contains("'weights'", later.Message, StringComparison.Ordinal);
    }

    /// <summary>Says which kind it was handed.</summary>
    private sealed class KindName : IStepParameterVisitor<string>
    {
        public string Visit(TextParameter parameter) => "Text";

        public string Visit(FilePathParameter parameter) => "FilePath";

        public string Visit(ColumnParameter parameter) => "Column";

        public string Visit(NewColumnParameter parameter) => "NewColumn";

        public string Visit(ColumnsParameter parameter) => "Columns";

        public string Visit(NumberParameter parameter) => "Number";

        public string Visit(WholeNumberParameter parameter) => "WholeNumber";

        public string Visit(TrueOrFalseParameter parameter) => "TrueOrFalse";

        public string Visit(ShareParameter parameter) => "Share";

        public string Visit<TEnum>(OneOfParameter<TEnum> parameter)
            where TEnum : struct, Enum => "OneOf";

        public string Visit<TEnum>(SeveralOfParameter<TEnum> parameter)
            where TEnum : struct, Enum => "SeveralOf";

        public string Visit(FillStrategyParameter parameter) => "FillStrategy";

        public string Visit(SplitSharesParameter parameter) => "SplitShares";

        public string Visit(ColumnDeclarationsParameter parameter) => "ColumnDeclarations";

        public string Visit(PartsParameter parameter) => "Parts";
    }

    [Fact]
    public void AParameterIsWrittenOnlyWhereAWriterIsGiven()
    {
        Assert.Throws<ArgumentNullException>(() => new TextParameter("key", "Something.", "x").Write(null!, "x"));
        Assert.Throws<ArgumentNullException>(() => new StepParameters<ReadCsvStep>().With<string>(null!, step => step.Path));
        Assert.Throws<ArgumentNullException>(
            () => new StepParameters<ReadCsvStep>().With(new FilePathParameter("path", "Where.", "x.csv"), null!));
    }
}
