// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Pipelines;
using MatPlotLibNet;

namespace DeepSharp.Charts;

/// <summary>
/// What every chart of this package settles the same way: when there is nothing to draw, how large a figure is, and what a
/// part's panel is called.
/// </summary>
internal static class Drawing
{
    private const int Side = 360;

    /// <summary>Refuses a chart that has nothing to draw.</summary>
    /// <param name="count">How many of the thing there are.</param>
    /// <param name="what">What the chart draws one of, such as <c>epoch</c>.</param>
    /// <param name="parameter">The name of the argument that held them.</param>
    /// <exception cref="ArgumentException">There are none.</exception>
    public static void Require(int count, string what, string parameter)
    {
        if (count == 0)
        {
            throw new ArgumentException($"There is no {what} to draw.", parameter);
        }
    }

    extension(FigureBuilder builder)
    {
        /// <summary>A figure of one panel.</summary>
        /// <returns>The builder.</returns>
        public FigureBuilder WithSingleSize() => builder.WithSize(640, 400);

        /// <summary>A figure of panels, each a square of one side.</summary>
        /// <param name="across">How many panels stand side by side.</param>
        /// <param name="down">How many stand one below another.</param>
        /// <returns>The builder.</returns>
        public FigureBuilder WithPanels(int across, int down) => builder.WithSize(Side * (double)across, Side * (double)down);
    }

    extension(Part part)
    {
        /// <summary>What a panel of this part is called.</summary>
        /// <param name="answer">The answer or class the panel is of; nothing when the panel is of the part alone.</param>
        /// <returns>The part's word, and the answer after a colon when there is one.</returns>
        public string Titled(string? answer) => answer is null ? part.Word() : $"{part.Word()}: {answer}";
    }
}
