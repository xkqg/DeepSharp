// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Net;

namespace DeepSharp.Verso.Notebooks;

/// <summary>
/// Text as the notebook writes it: for the markup it draws, and for the numbers it shows and reads, the same way on every machine.
/// </summary>
internal static class TextExtensions
{
    extension(string text)
    {
        /// <summary>The text as HTML text, with what the markup would read as its own written out.</summary>
        /// <returns>The encoded text.</returns>
        public string Encoded() => WebUtility.HtmlEncode(text);
    }

    extension(string? text)
    {
        /// <summary>Reads a number of nought or more: digits and nothing else.</summary>
        /// <param name="number">The number, when the text is one.</param>
        /// <returns><see langword="true"/> when the text is one.</returns>
        public bool TryWholeNumber(out int number) => int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out number);
    }

    extension<T>(T number) where T : IFormattable
    {
        /// <summary>The number as text, the same on every machine.</summary>
        /// <returns>The number, written as the invariant culture writes it.</returns>
        public string Invariant() => number.ToString(null, CultureInfo.InvariantCulture);
    }

    extension(double number)
    {
        /// <summary>The number as a person reads it on a grid: six significant digits, the same on every machine.</summary>
        /// <returns>The number, shortened.</returns>
        public string Shown() => number.ToString("G6", CultureInfo.InvariantCulture);
    }
}
