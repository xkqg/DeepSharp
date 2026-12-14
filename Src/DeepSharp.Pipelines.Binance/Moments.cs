// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;

namespace DeepSharp.Pipelines;

/// <summary>
/// A moment as the venue counts it, in milliseconds since the epoch, and as the landing writes it, in ISO 8601 universal time.
/// </summary>
internal static class Moments
{
    extension(long milliseconds)
    {
        /// <summary>The moment these milliseconds since the epoch name.</summary>
        /// <returns>The moment, universal.</returns>
        /// <exception cref="ArgumentOutOfRangeException">The number names no moment.</exception>
        public DateTime AsMoment() => DateTimeOffset.FromUnixTimeMilliseconds(milliseconds).UtcDateTime;
    }

    extension(DateTime moment)
    {
        /// <summary>The milliseconds since the epoch this moment falls at.</summary>
        /// <returns>The milliseconds.</returns>
        public long AsMilliseconds() => new DateTimeOffset(moment).ToUnixTimeMilliseconds();

        /// <summary>The moment spelled in ISO 8601 universal time to the millisecond, as a message and the manifest write it.</summary>
        /// <returns>The spelling, such as <c>2026-01-02T03:04:05.006Z</c>.</returns>
        public string Spelled() => moment.ToString("yyyy-MM-dd'T'HH:mm:ss.fff'Z'", CultureInfo.InvariantCulture);

        /// <summary>The moment spelled in ISO 8601 universal time to the second, as the candles file and the manifest write it.</summary>
        /// <returns>The spelling, such as <c>2026-01-02T03:04:05Z</c>.</returns>
        public string SpelledToSeconds() => moment.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);
    }
}
