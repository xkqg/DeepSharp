// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

namespace DeepSharp.Pipelines;

public sealed partial class FittingBuilder
{
    /// <summary>
    /// Writes beside each row the mean of a column over the training rows of its key that came strictly before it, pulled
    /// towards the mean of every training row: a type history, a farm history.
    /// </summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read; it may be the answer.</param>
    /// <param name="shrink">How many rows' worth of weight the training rows' mean has beside a key's own rows, above nothing.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <returns>This builder, so the next verb can be written after it.</returns>
    /// <remarks>The column it makes is named after the value, 'history' and the key; <see cref="HistoryStep"/> has the whole rule.</remarks>
    public FittingBuilder History(string key, string value, double shrink, params string[] orderBy) =>
        Add(new HistoryStep(key, value, orderBy, shrink));

    /// <summary>Writes beside each row the mean of a column over the last places of the order before it, among the training rows of its key.</summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read.</param>
    /// <param name="reach">How many of the last places are read, and how much the training rows' mean weighs beside them.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <returns>The builder.</returns>
    /// <remarks>Rows of one place count as one, and a window that holds none reads the mean of every training row; <see cref="HistoryStep"/> has the whole rule.</remarks>
    public FittingBuilder History(string key, string value, HistoryReach reach, params string[] orderBy) =>
        Add(new HistoryStep(key, value, orderBy, reach));

    /// <summary>
    /// Writes beside each row the mean of a column over the earlier rows of its key already known at the time it is asked
    /// for: the training rows' floor <see cref="History(string,string,HistoryReach,string[])"/> already gives, plus, for a row
    /// that is not a training row, every other earlier row of the key in the table, whatever part it is in.
    /// </summary>
    /// <param name="key">The column whose value says which rows are of one kind.</param>
    /// <param name="value">The column of numbers whose earlier mean is read; not an answer made from rows ahead.</param>
    /// <param name="reach">How many of the last places are read, and how much the training rows' mean weighs beside them.</param>
    /// <param name="orderBy">The columns that say which rows came before a row, the one that decides first first.</param>
    /// <returns>The builder.</returns>
    /// <remarks><see cref="KnownHistoryStep"/> has the whole rule.</remarks>
    public FittingBuilder KnownHistory(string key, string value, HistoryReach reach, params string[] orderBy) =>
        Add(new KnownHistoryStep(key, value, orderBy, reach));
}
