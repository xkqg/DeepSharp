// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Tensors;

/// <summary>
/// The standard normal distribution — a mean of nought and a spread of one — and the error function it is written in, each
/// worked out once, in double precision, for every reader: the light engine's <c>Erf</c>, and a sampler's expected improvement.
/// </summary>
/// <remarks>
/// .NET has no error function. Near nothing it is its power series, which converges in a few dozen terms; from two and a half
/// outwards it is one less the complementary function, by its continued fraction, which is where the series would lose its
/// digits to the cancelling of large terms. The probability below a number reads the complementary function directly in the
/// tail, so a probability of a millionth of a billionth keeps its digits rather than being one less a number close to one.
/// </remarks>
public static class NormalDistribution
{
    /// <summary>The error function: odd, nought at nought, and one in the limit. A value that is no number stays none.</summary>
    /// <param name="value">Where to work it out.</param>
    /// <returns>erf(value), between minus one and one.</returns>
    public static double ErrorFunction(double value)
    {
        var size = Math.Abs(value);
        var erf = size < 2.5 ? Series(size) : 1 - Complement(size);

        return value < 0 ? -erf : erf;
    }

    /// <summary>How likely a draw of the standard normal is to fall below a number: Φ(value) = ½ erfc(−value / √2).</summary>
    /// <param name="value">The number.</param>
    /// <returns>The probability, between nought and one.</returns>
    public static double Cumulative(double value)
    {
        var size = Math.Abs(value) / Math.Sqrt(2);
        var beyond = 0.5 * (size < 2.5 ? 1 - Series(size) : Complement(size));

        return value < 0 ? beyond : 1 - beyond;
    }

    /// <summary>How densely the draws of the standard normal fall at a number: φ(value) = e^(−value² / 2) / √(2π).</summary>
    /// <param name="value">The number.</param>
    /// <returns>The density, above nought.</returns>
    public static double Density(double value) => Math.Exp(-0.5 * value * value) / Math.Sqrt(2 * Math.PI);

    // 2/√π · Σ (−1)ⁿ x²ⁿ⁺¹ / (n! (2n+1)), stopped once a term no longer moves the sum.
    private static double Series(double x)
    {
        double sum = x, term = x;

        for (var n = 1; n < 100; n++)
        {
            term *= -(x * x) / n;
            var added = term / ((2d * n) + 1);

            sum += added;

            if (Math.Abs(added) <= Math.Abs(sum) * 1e-17)
            {
                break;
            }
        }

        return 2 / Math.Sqrt(Math.PI) * sum;
    }

    // The complementary function's continued fraction e^(−x²)/√π · 1/(x + ½/(x + 1/(x + 3⁄2/(x + …)))), by Lentz's method.
    private static double Complement(double x)
    {
        const double Tiny = 1e-300;
        double fraction = x, c = x, d = 0;

        for (var n = 1; n < 500; n++)
        {
            var a = n / 2.0;

            d = 1 / Math.Max(x + (a * d), Tiny);
            c = Math.Max(x + (a / c), Tiny);
            var delta = c * d;

            fraction *= delta;

            if (Math.Abs(delta - 1) <= 1e-16)
            {
                break;
            }
        }

        return Math.Exp(-(x * x)) / (Math.Sqrt(Math.PI) * fraction);
    }
}
