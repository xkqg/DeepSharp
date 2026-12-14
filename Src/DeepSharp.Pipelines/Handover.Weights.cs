// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

// How much each handed-over row counts, as the column the schema says weighs the rows holds it.
public static partial class Handover
{
    // How much each row counts, as the column the schema says weighs the rows holds it; nothing when none does, or none reached
    // the end. A row it cannot weigh is refused as an answer is, and so are rows none of which counts.
    private static double[]? WeightsOf(Table table, int[] rows, IReadOnlyDictionary<string, IReadOnlyList<string>> madeFrom)
    {
        if (table.Carried.Weight is not { } column || !table.Has(column))
        {
            return null;
        }

        var known = table.NumbersOf(column);
        var weights = new double[rows.Length];

        for (var at = 0; at < rows.Length; at++)
        {
            var readAt = table.Identities[rows[at]].ReadAt;
            var weight = Handed(known[rows[at]], column, readAt, madeFrom);

            weights[at] = weight >= 0
                ? weight
                : throw new InvalidOperationException(string.Create(
                    CultureInfo.InvariantCulture,
                    $"Row {RowIdentity.NumberAt(readAt)} of '{column}' weighs {weight}: a weight says how much a row counts, so it is nought or more."));
        }

        return weights.Length > 0 && weights.All(weight => weight == 0)
            ? throw new InvalidOperationException($"Every one of these {weights.Length} rows weighs nought in '{column}', so none of them would count.")
            : weights;
    }
}
