// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Networks;
using DeepSharp.Pipelines;
using DeepSharp.Tensors;

namespace DeepSharp.Learners.Networks;

/// <summary>Rows as a pipeline hands them over, as a network learns from them; and two sets of answers made one.</summary>
/// <remarks>
/// The rows a network learns from and is judged by reach it as one tensor of floats each, their weights beside them. A pair
/// of networks whose answers are added, or one taken from the truth, combines them here number by number.
/// </remarks>
internal static class HandedRowsExtensions
{
    extension(Batch batch)
    {
        /// <summary>The batch's rows as a loop takes them: its features, the given answers and each row's weight.</summary>
        /// <param name="answers">The answers to learn, a row each: the batch's own, or what is left of them to learn.</param>
        /// <param name="rowNames">What each row is called in a refusal; by its place, when nothing.</param>
        /// <returns>The rows, each counting by its weight when the batch has them.</returns>
        internal TrainingData AsTrainingData(IReadOnlyList<double[]> answers, IReadOnlyList<string>? rowNames) =>
            new(batch.Features.Floats(batch.Width, batch.ExampleShape), answers.Floats(batch.AnswerNames!.Count))
            {
                RowNames = rowNames,
                Weights = batch.Weights,
            };
    }

    extension(IReadOnlyList<double[]> rows)
    {
        /// <summary>One set of answers made of two: each number of these rows with the matching number of the others.</summary>
        /// <param name="second">The rows to combine these with, a row for each of these, as wide.</param>
        /// <param name="combine">What becomes of a number of these rows and the matching number of the others.</param>
        /// <returns>The rows as these are shaped, each number what the operation made of the two.</returns>
        internal double[][] Combined(IReadOnlyList<double[]> second, Func<double, double, double> combine) =>
            [.. rows.Select<double[], double[]>((row, at) => [.. row.Select((value, column) => combine(value, second[at][column]))])];
    }
}
