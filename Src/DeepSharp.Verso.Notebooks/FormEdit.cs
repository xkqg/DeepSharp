// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using DeepSharp.Pipelines;

namespace DeepSharp.Verso.Notebooks;

/// <summary>
/// One change made in the form, written into the step's JSON by the kind of the parameter the field belongs to.
/// </summary>
/// <param name="field">The field that changed.</param>
/// <param name="value">What it was set to.</param>
/// <param name="scope">The columns known around the block.</param>
/// <param name="read">The step as it reads, before the change.</param>
/// <remarks>
/// Each kind says whether the field is one of its own and writes the value the way a pipeline file holds it, into the
/// step's JSON as the step writes itself; the step is then read back through the catalog, which holds it to every rule the
/// text is held to. A value that cannot be one of the kind — a word where a number goes, a number with a decimal comma —
/// is refused here, in the words the form shows, and nothing is written.
/// </remarks>
internal sealed class FormEdit(string field, FieldValue value, FormScope scope, IPipelineStep read) : IStepParameterVisitor<bool>
{
    // The step's JSON, as the step writes itself, changed in place by the kind the field belongs to.
    private readonly JsonObject _step = JsonNode.Parse(read.AsBlockText())!.AsObject();

    /// <summary>The field that changed.</summary>
    public string Field => @field;

    /// <summary>What it was set to.</summary>
    public FieldValue Value => value;

    /// <summary>The step as it reads, before the change.</summary>
    public IPipelineStep Read => read;

    /// <summary>The step's JSON with the change written into it, once a kind has claimed the field.</summary>
    public JsonObject Json => _step;

    public bool Visit(TextParameter parameter) => Set(parameter.Key, () => Words());

    public bool Visit(FilePathParameter parameter) => Set(parameter.Key, () => Words());

    public bool Visit(ColumnParameter parameter) =>
        Set(parameter.Key, () => parameter.Optional && string.IsNullOrWhiteSpace(value.Text) ? null : Words());

    public bool Visit(NewColumnParameter parameter) =>
        Set(parameter.Key, () => parameter.Optional && string.IsNullOrWhiteSpace(value.Text) ? null : Words());

    public bool Visit(ColumnsParameter parameter)
    {
        if (field == parameter.Key)
        {
            return Written(parameter.Key, parameter.Optional, List());
        }

        List<string> names = [.. _step[parameter.Key]?.AsArray().Select(item => item!.GetValue<string>()) ?? []];

        if (parameter.Repeatable)
        {
            if (!parameter.IsPlace(field, out var place) || place >= names.Count)
            {
                return false;
            }

            names[place] = Words();
        }
        else if (!parameter.IsMember(field, out var column))
        {
            return false;
        }
        else if (!Switch())
        {
            names.Remove(column);
        }
        else if (!names.Contains(column, StringComparer.Ordinal))
        {
            names.Add(column);
        }

        return Written(parameter.Key, parameter.Optional, names);
    }

    public bool Visit(NumberParameter parameter) => Emptied(parameter.Key, parameter.LeftOut);

    public bool Visit(WholeNumberParameter parameter) => Emptied(parameter.Key, parameter.LeftOut);

    // Several numbers are written as a list; a list a file may leave out is left out when its field is emptied.
    public bool Visit(NumbersParameter parameter) =>
        Set(parameter.Key, () => parameter.Optional && string.IsNullOrWhiteSpace(value.Text) ? null : Numbers());

    // A number a file may leave out is left out when its field is emptied.
    private bool Emptied<T>(string key, T? leftOut)
        where T : struct => Set(key, () => leftOut is not null && string.IsNullOrWhiteSpace(value.Text) ? null : Number());

    public bool Visit(TrueOrFalseParameter parameter) => Set(parameter.Key, () => Switch());

    public bool Visit(ShareParameter parameter) =>
        Set(parameter.Key, () => string.IsNullOrWhiteSpace(value.Text) ? null : Number());

    // A word a file may leave out is left out when the word leaving it out is picked: the text then says nothing of it, as a
    // text that never had it does.
    public bool Visit<TEnum>(OneOfParameter<TEnum> parameter)
        where TEnum : struct, Enum =>
        Set(parameter.Key, () => parameter.LeftOut is { } left && string.Equals(Words(), left.Word(), StringComparison.OrdinalIgnoreCase) ? null : Words());

    public bool Visit<TEnum>(SeveralOfParameter<TEnum> parameter)
        where TEnum : struct, Enum =>
        Set(parameter.Key, () => parameter.LeftOut is { } left && value.Picked.SequenceEqual(left.Select(word => word.Word()), StringComparer.OrdinalIgnoreCase)
            ? null
            : new JsonArray([.. value.Picked.Select(item => (JsonNode?)item)]));

    // A way of filling that takes a number is written with one, starting at nought; its number is set on its own.
    public bool Visit(FillStrategyParameter parameter)
    {
        if (field == parameter.Number())
        {
            if (_step[parameter.Key] is not JsonObject strategy)
            {
                return false;
            }

            strategy[FillStrategyParameter.ValueKey] = Number();

            return true;
        }

        return Set(parameter.Key, () =>
        {
            var name = Words();
            var number = (_step[parameter.Key] as JsonObject)?[FillStrategyParameter.ValueKey]?.DeepClone() ?? 0;

            return With.TakesAValue(name)
                ? (JsonNode)new JsonObject { [FillStrategyParameter.KindKey] = name, [FillStrategyParameter.ValueKey] = number }
                : name;
        });
    }

    // The share set is taken as written, and test is what the others leave: worked out in decimals, so the four
    // make a whole exactly as a person reads them.
    public bool Visit(SplitSharesParameter parameter)
    {
        if (field == SplitSharesParameter.TestKey || !parameter.Keys.Contains(field, StringComparer.Ordinal))
        {
            return false;
        }

        _step[field] = Share();

        // A split writes train, validation, test and predict, and calibration when it sets rows aside for it: a share it leaves out is nought.
        var others = parameter.Keys.Where(key => key != SplitSharesParameter.TestKey).Sum(key => _step[key]?.GetValue<decimal>() ?? 0m);

        _step[SplitSharesParameter.TestKey] = 1m - others;

        return true;
    }

    // A column's kind, or "not taken", is the schema's own operation on the step as it reads, and the columns are
    // written back as the schema writes itself: a column not taken stays in it, excluded with its kind, and a step
    // below that reads it says so at its own block. Whether a taken column may be absent is written into it, and how a
    // taken column's moments are written, which of its values stands for a gap and whether it names each row are the
    // schema's own operations too: an empty field reads the moments as ISO 8601, and says no value stands for a gap.
    public bool Visit(ColumnDeclarationsParameter parameter)
    {
        if (read is not DeclareStep declare)
        {
            return false;
        }

        if (parameter.IsKind(field, out var name))
        {
            var kind = Words();

            Declared(parameter, kind == FormVocabulary.NotTaken
                ? () => declare.WithColumnExcluded(name)
                : () => Kinded(declare, name, KindOf(parameter, kind)));

            return true;
        }

        if (parameter.IsAbsent(field, out var absent))
        {
            if (declare.Taking.All(column => column.Name != absent))
            {
                throw new FormatException($"'{absent}' is not taken, so whether it may be absent says nothing.");
            }

            var taken = _step[parameter.Key]!.AsArray().OfType<JsonObject>().First(column => Named(parameter, column) == absent);

            taken[parameter.Optional.Key] = Switch();

            return true;
        }

        if (parameter.IsFormat(field, out var written))
        {
            if (declare.Taking.All(column => column.Name != written))
            {
                throw new FormatException($"'{written}' is not taken, so how its moments are written says nothing.");
            }

            Declared(parameter, () => declare.WithColumnFormat(written, string.IsNullOrWhiteSpace(value.Text) ? null : value.Text));

            return true;
        }

        if (parameter.IsMissing(field, out var gap))
        {
            if (declare.Taking.All(column => column.Name != gap))
            {
                throw new FormatException($"'{gap}' is not taken, so which of its values stands for a gap says nothing.");
            }

            Declared(parameter, () => declare.WithColumnMissing(gap, string.IsNullOrWhiteSpace(value.Text) ? null : value.Text));

            return true;
        }

        if (parameter.IsId(field, out var naming))
        {
            if (declare.Taking.All(column => column.Name != naming))
            {
                throw new FormatException($"'{naming}' is not taken, so whether it names each row says nothing.");
            }

            var id = Switch();

            Declared(parameter, () => declare.WithColumnId(naming, id));

            return true;
        }

        return false;
    }

    // The schema as one of its own operations changes it, written back into the step as the schema writes itself; what
    // the schema refuses is said in the form, and nothing is written.
    private void Declared(ColumnDeclarationsParameter parameter, Func<DeclareStep> change)
    {
        DeclareStep changed;

        try
        {
            changed = change();
        }
        catch (ArgumentException refused)
        {
            throw new FormatException(refused.Message, refused);
        }

        _step[parameter.Key] = JsonNode.Parse(changed.AsBlockText())![parameter.Key]!.DeepClone();
    }

    // A kind picked for a column: given to it when the schema takes it; otherwise the column is taken in with that kind,
    // back where the schema names it or where the source has it.
    private DeclareStep Kinded(DeclareStep declare, string name, ColumnKind kind) =>
        (declare.Taking.Any(column => column.Name == name) ? declare : declare.WithColumn(name, kind, scope.Source ?? [])).WithColumnKind(name, kind);

    // A kind's word read by the kind's own reader, so a word it does not know is refused in its words.
    private static ColumnKind KindOf(ColumnDeclarationsParameter parameter, string word)
    {
        using var written = JsonDocument.Parse(new JsonObject { [parameter.Kind.Key] = word }.ToJsonString());

        return parameter.Kind.Read(written.RootElement);
    }

    private static string Named(ColumnDeclarationsParameter parameter, JsonObject column) =>
        column[parameter.Name.Key]!.GetValue<string>();

    // Sets a key when the field is the key's own; a value of nothing leaves the key out.
    // A part's name, or one of its settings, written back into the step's own JSON. Changing the name writes the part
    // that name starts with, settings and all, because another name takes other settings. Nothing here knows which step
    // the parts belong to: the place in the list and the setting's key are the whole of what a field says.
    public bool Visit(PartsParameter parameter)
    {
        var isPlace = parameter.IsPlace(field, out var at);

        // A key the step leaves out holds the parts leaving it out means, and the form draws those: they are written in
        // first, so a field drawn from them is changed where it stands.
        if ((isPlace || parameter.IsSetting(field, out _, out _)) && _step[parameter.Key] is null && parameter.LeftOut is { } left)
        {
            _step[parameter.Key] = parameter.AsJson(left);
        }

        if (isPlace && Part(parameter, at) is not null)
        {
            var named = parameter.Kinds.FirstOrDefault(kind => kind.Name == Words());

            if (named is null)
            {
                return false;
            }

            Write(parameter, at, named.Declared().AsJson());

            return true;
        }

        if (!parameter.IsSetting(field, out var place, out var setting) || Part(parameter, place) is not { } holding)
        {
            return false;
        }

        var kind = parameter.Kinds.FirstOrDefault(each => each.Name == holding["kind"]?.GetValue<string>());

        // A setting the part leaves out is drawn at what leaving it out means, and a change to it writes it in as that kind of value.
        if (kind?.Setting(setting) is null || (holding[setting] ?? kind.Declared().AsJson()[setting]) is not JsonValue held)
        {
            return false;
        }

        // A setting holds one value, and the kind it holds is what the part says it is: the new value is written as
        // that kind, so a part comes back out of the form as the step's own reader takes it.
        holding[setting] = held.GetValueKind() switch
        {
            JsonValueKind.Number => Number(),
            JsonValueKind.True or JsonValueKind.False => Switch(),
            _ => Words(),
        };

        return true;
    }

    // The part at a place, as the step's JSON holds it; nothing when the step holds no such part.
    private JsonObject? Part(PartsParameter parameter, int place) =>
        parameter.Single
            ? place == 0 ? _step[parameter.Key] as JsonObject : null
            : _step[parameter.Key] is JsonArray parts && place >= 0 && place < parts.Count ? parts[place] as JsonObject : null;

    private void Write(PartsParameter parameter, int place, JsonObject part)
    {
        if (parameter.Single)
        {
            _step[parameter.Key] = part;
        }
        else
        {
            _step[parameter.Key]!.AsArray()[place] = part;
        }
    }

    private bool Set(string key, Func<JsonNode?> written)
    {
        if (field != key)
        {
            return false;
        }

        if (written() is { } node)
        {
            _step[key] = node;
        }
        else
        {
            _step.Remove(key);
        }

        return true;
    }

    private bool Written(string key, bool optional, IReadOnlyList<string> names)
    {
        if (optional && names.Count == 0)
        {
            _step.Remove(key);
        }
        else
        {
            _step[key] = new JsonArray([.. names.Select(name => (JsonNode?)name)]);
        }

        return true;
    }

    private string Words() => value.Text ?? throw new FormatException($"'{field}' needs a value.");

    private bool Switch() => value.Flag ?? throw new FormatException($"'{value.Text}' is neither true nor false.");

    // A list written as JSON, so a name may hold a comma.
    private List<string> List()
    {
        try
        {
            return JsonSerializer.Deserialize<List<string>>(Words()) ?? [];
        }
        catch (JsonException)
        {
            throw new FormatException($"'{value.Text}' is not a list of names written as JSON, as [\"a\", \"b\"].");
        }
    }

    // Several numbers, written as JSON, as a pipeline file writes them.
    private JsonArray Numbers()
    {
        try
        {
            return new JsonArray([.. (JsonSerializer.Deserialize<List<double>>(Words()) ?? []).Select(number => (JsonNode?)number)]);
        }
        catch (JsonException)
        {
            throw new FormatException($"'{value.Text}' is not a list of numbers written as JSON, as [1, 0.5].");
        }
    }

    // A number as a pipeline file writes one: the invariant spelling, with a full stop. A decimal comma is not
    // guessed at, since 1,5 could as well be fifteen; the form says how to write it instead.
    private JsonNode Number()
    {
        var text = Spelled();

        if (decimal.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var exact))
        {
            return exact;
        }

        return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var number) && double.IsFinite(number)
            ? number
            : throw new FormatException($"'{text}' is not a number.");
    }

    // A share is at most one, so it is always a decimal: summed as one, the shares make a whole exactly.
    private decimal Share()
    {
        var text = Spelled();

        return decimal.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var share)
            ? share
            : throw new FormatException($"'{text}' is not a share: a number from nought to one.");
    }

    private string Spelled()
    {
        var text = Words().Trim();

        return text.Contains(',', StringComparison.Ordinal)
            ? throw new FormatException($"'{text}' is written with a comma; a pipeline writes a number with a full stop, as {text.Replace(',', '.')}.")
            : text;
    }
}
