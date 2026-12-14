// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Tensors;

/// <summary>Rows of numbers as a learner is handed them — doubles, a row each — as one tensor of floats.</summary>
/// <remarks>
/// The one conversion between the two: the rows a model learns from, is judged by, is measured on and serves all go
/// through it, so each reaches the model the same way.
/// </remarks>
public static class RowsOfNumbersExtensions
{
    extension(IReadOnlyList<double[]> rows)
    {
        /// <summary>The rows as one tensor of floats: row after row in their order, each value the float nearest it.</summary>
        /// <param name="width">How many values each row holds.</param>
        /// <param name="example">The shape of one example — an image, a sound — each row is laid out as; nothing for a flat row.</param>
        /// <returns>A tensor as tall as there are rows, and as wide as said, or each row the shape of an example.</returns>
        public Tensor Floats(int width, IReadOnlyList<int>? example = null)
        {
            ArgumentNullException.ThrowIfNull(rows);

            return Tensor.From(example is null ? new Shape(rows.Count, width) : new Shape([rows.Count, .. example]), [.. rows.SelectMany(row => row.Select(value => (float)value))]);
        }
    }
}
