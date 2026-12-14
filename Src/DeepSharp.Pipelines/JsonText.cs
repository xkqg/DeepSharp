// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Buffers;
using System.Text;
using System.Text.Json;

namespace DeepSharp.Pipelines;

/// <summary>The text of a JSON document a writer wrote, the same text on every system.</summary>
internal static class JsonText
{
    /// <summary>A JSON document, indented, with a line feed between lines on every system.</summary>
    /// <param name="write">Writes the document.</param>
    /// <returns>The text.</returns>
    /// <remarks>A writer ends its lines the way the machine does on some runtimes; a file is the same file everywhere.</remarks>
    internal static string Written(Action<Utf8JsonWriter> write)
    {
        var buffer = new ArrayBufferWriter<byte>();

        using (var writer = new Utf8JsonWriter(buffer, new JsonWriterOptions { Indented = true }))
        {
            write(writer);
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan).ReplaceLineEndings("\n");
    }
}
