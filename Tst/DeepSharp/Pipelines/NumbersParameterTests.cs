// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using DeepSharp.Pipelines;

namespace DeepSharp.Tests.Pipelines;

/// <summary>A parameter holding several numbers: read as a list, left out as none where it may be, each held to its bounds.</summary>
public class NumbersParameterTests
{
    [Theory]
    [InlineData("""{"w":[1,0.5]}""", "1,0.5")]
    [InlineData("""{}""", "")]
    [InlineData("""{"w":"1"}""", null)]
    [InlineData("""{"w":[1,"a"]}""", null)]
    public void SeveralNumbers_AreReadAsAList_LeftOutAsNone_AndAnythingElseIsRefused(string json, string? read)
    {
        var weights = new NumbersParameter("w", "Weights.", [1, 0.5]) { Optional = true, AtLeast = 0, AtMost = 1 };

        if (read is null)
        {
            Assert.Contains("'w'", Assert.Throws<FormatException>(() => weights.Read(ParameterKindTests.Step(json))).Message, StringComparison.Ordinal);
            return;
        }

        Assert.Equal(read, string.Join(',', weights.Read(ParameterKindTests.Step(json)).Select(number => number.ToString(CultureInfo.InvariantCulture))));
        Assert.Equal(json, ParameterKindTests.Written<IReadOnlyList<double>>(weights, weights.Read(ParameterKindTests.Step(json))));
    }

    [Fact]
    public void SeveralNumbers_HoldEachNumberToItsBounds_AndOneThatIsNotOptional_HoldsOneAtLeast()
    {
        var shares = new NumbersParameter("shares", "Shares.", [0.5]) { AtLeast = 0, AtMost = 1 };
        var weights = new NumbersParameter("weights", "Weights.", [1]) { AtLeast = 0 };

        Assert.Contains("from 0 to 1", Assert.Throws<ArgumentOutOfRangeException>(() => shares.Require([1.5])).Message, StringComparison.Ordinal);
        Assert.Contains("0 or more", Assert.Throws<ArgumentOutOfRangeException>(() => weights.Require([-1])).Message, StringComparison.Ordinal);
        Assert.Contains("finite numbers", Assert.Throws<ArgumentOutOfRangeException>(() => new NumbersParameter("x", "X.", [1]).Require([double.NaN])).Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => weights.Require([]));
        Assert.Throws<FormatException>(() => weights.Read(ParameterKindTests.Step("{}")));
        Assert.Equal(["weights"], weights.RequiredKeys);
        Assert.Equal(new[] { 0.5 }, shares.Require([0.5]));
    }
}
