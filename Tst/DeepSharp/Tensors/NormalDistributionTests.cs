// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Tensors;

namespace DeepSharp.Tests.Tensors;

/// <summary>
/// The standard normal distribution is worked out in one place, from the one error function the light engine's own <c>Erf</c>
/// reads: how likely a draw is to fall below a number, and how dense the draws are there, both to the digits a double holds,
/// far into the lower tail too, where one plus the error function would have lost them.
/// </summary>
public class NormalDistributionTests
{
    [Theory]
    [InlineData(0, 0.5, 0.3989422804014327)]
    [InlineData(1, 0.8413447460685429, 0.24197072451914337)]
    [InlineData(-1, 0.15865525393145707, 0.24197072451914337)]
    [InlineData(2, 0.9772498680518208, 0.05399096651318806)]
    [InlineData(-1.96, 0.024997895148220435, 0.05844094433345147)]
    [InlineData(-3, 0.0013498980316300946, 0.0044318484119380075)]
    [InlineData(-8, 6.220960574271785e-16, 5.052271083536893e-15)]
    public void TheProbabilityBelowANumber_AndTheDensityAtIt_AreTheStandardNormals(double value, double below, double density)
    {
        Assert.Equal(below, NormalDistribution.Cumulative(value), below * 1e-12);
        Assert.Equal(density, NormalDistribution.Density(value), density * 1e-12);
    }
}
