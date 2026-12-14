// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

// What a part's rows are to anything that holds the rows of several pipelines to each other.
public static partial class Handover
{
    extension(PreparedData prepared)
    {
        /// <summary>The key of each row of one part, in the order the part hands them over, and nothing of its features.</summary>
        /// <param name="part">Which part.</param>
        /// <returns>The keys, the same <see cref="Batch.Keys"/> holds for that part whatever a learner needs of its features.</returns>
        /// <exception cref="InvalidOperationException">The pipeline holds no rows, as one read from its file holds none.</exception>
        /// <remarks>
        /// Which rows a part holds does not hang on what a learner needs of the features, so it is read without them: a run whose
        /// features one learner would refuse still says which rows it measures on.
        /// </remarks>
        internal IReadOnlyList<RowKey> KeysOf(Part part)
        {
            prepared.RequireRows();

            return [.. prepared.RowsOf(part).Select(row => prepared.Table.Identities[row].Key)];
        }

        /// <summary>What each row of one part is to a study or an ensemble that holds several pipelines' rows to each other.</summary>
        /// <param name="part">Which part.</param>
        /// <returns>Each row's sameness, in the order the part hands the rows over.</returns>
        /// <exception cref="InvalidOperationException">The pipeline holds no rows, or a row's id is a gap.</exception>
        /// <remarks>
        /// With an id declared and standing, a row is its id and what it answers as it was read — the column each answer comes back
        /// to, before any step changed it — so a pipeline that reads a column of its own, or shapes a feature or the answer another
        /// way, still holds the same rows. An answer made by a step that cannot be undone, such as an encoded category, has no
        /// column as read, and only the id speaks for it. Without an id, a row is its own key: the whole record it was read from.
        /// </remarks>
        internal IReadOnlyList<RowSameness> SamenessOf(Part part)
        {
            prepared.RequireRows();

            return RowSameness.Counted(prepared.SameKeysOf(prepared.RowsOf(part)));
        }

        /// <summary>What each of some rows is to a study or an ensemble, before it is counted: the key of <see cref="SamenessOf"/>.</summary>
        /// <param name="rows">The rows, by where they stand in the table.</param>
        /// <returns>Each row's key, in the order given.</returns>
        internal IReadOnlyList<RowKey> SameKeysOf(IEnumerable<int> rows)
        {
            var table = prepared.Table;

            if (table.IdColumnInForce is not { } id)
            {
                return [.. rows.Select(row => table.Identities[row].Key)];
            }

            string[] read = [.. AnswersNamed(prepared, table).Select(answer => UndoChain.For(prepared.Declaration, answer).End).Where(prepared.AsRead.Holds)];
            var digest = new RecordDigest([id.Name, .. read]);

            return
            [
                .. rows.Select(row => digest.Of(
                [
                    table.NameAt(id, row),
                    .. read.Select(column => string.Create(CultureInfo.InvariantCulture, $"{prepared.AsRead.At(column, table.Identities[row].ReadAt):R}")),
                ])),
            ];
        }
    }
}
