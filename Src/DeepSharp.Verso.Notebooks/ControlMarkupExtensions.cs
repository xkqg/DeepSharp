// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text;

namespace DeepSharp.Verso.Notebooks;

/// <summary>
/// The controls of a grid or a card as markup: each one carries the action it sends and the extension that handles it.
/// </summary>
internal static class ControlMarkupExtensions
{
    extension(StringBuilder html)
    {
        /// <summary>Writes the opening of a select.</summary>
        /// <param name="action">What the select carries in its <c>data-action</c>.</param>
        /// <param name="enabled">Whether a person can pick from it.</param>
        /// <returns>The builder.</returns>
        public StringBuilder Select(string action, bool enabled = true) =>
            html.Append("<select ").Control(action).Append(enabled ? ">" : " disabled>");

        /// <summary>Writes a check box.</summary>
        /// <param name="action">What the box carries in its <c>data-action</c>.</param>
        /// <param name="ticked">Whether it is ticked.</param>
        /// <param name="enabled">Whether a person can tick it.</param>
        /// <returns>The builder.</returns>
        public StringBuilder Checkbox(string action, bool ticked = false, bool enabled = true) =>
            html.Append("<input type=\"checkbox\" ").Control(action).Append(ticked ? " checked" : string.Empty).Append(enabled ? ">" : " disabled>");

        /// <summary>Writes the opening of a button.</summary>
        /// <param name="action">The button's gesture.</param>
        /// <param name="payload">What the button carries in its <c>data-payload</c>, or nothing when the gesture says it all.</param>
        /// <returns>The builder.</returns>
        public StringBuilder Button(string action, string? payload = null) =>
            html.Append("<button type=\"button\" ").Control(action).Append(payload is null ? string.Empty : $" data-payload=\"{payload}\"").Append('>');

        private StringBuilder Control(string action) =>
            html.Append("data-action=\"").Append(action.Encoded()).Append("\" data-extension-id=\"").Append(StepRenderer.Id).Append('"');
    }
}
