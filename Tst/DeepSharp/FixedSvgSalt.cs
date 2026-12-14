// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Runtime.CompilerServices;
using MatPlotLibNet.Styling;

namespace DeepSharp.Tests;

/// <summary>Hashes the ids of every SVG this suite draws with one fixed salt (matplotlib's <c>svg.hashsalt</c>), so a chart is
/// compared with the figure it draws as text: without it each figure hashes its ids with a salt of its own.</summary>
internal static class FixedSvgSalt
{
    /// <summary>Fixes the salt before any test makes a figure.</summary>
    [ModuleInitializer]
    internal static void Fix() => RcParams.Default.Set(RcParamKeys.SvgHashSalt, "deepsharp-tests");
}
