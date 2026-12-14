// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using DeepSharp.Import.Onnx;
using DeepSharp.Networks;
using Google.Protobuf;
using Onnx;

namespace DeepSharp.Tests.Import;

public partial class OnnxFileTests
{
    [Theory]
    [InlineData("FLOAT16", false)]
    [InlineData("FLOAT16", true)]
    [InlineData("BFLOAT16", false)]
    [InlineData("BFLOAT16", true)]
    [InlineData("DOUBLE", false)]
    [InlineData("DOUBLE", true)]
    [InlineData("FLOAT", true)]
    public void NumbersKeptInAnotherWidth_OrInTheTypedFields_AreWidenedOrRoundedIntoSingleOnes(string width, bool typed)
    {
        var expected = new List<TensorProto>();
        var read = new OnnxFile(new BinaryCrossEntropy()).Read(OnnxFixtures.Edited("onnx-titanic-torchscript.onnx", model =>
        {
            foreach (var tensor in model.Graph.Initializer)
            {
                var values = FloatsOf(tensor);
                var kept = Kept(width, typed, values);
                kept.Name = tensor.Name;
                kept.Dims.Add(tensor.Dims);
                expected.Add(OnnxFixtures.Floats(tensor.Name, [.. tensor.Dims], [.. values.Select(value => Widened(width, value))]));
                model.Graph.Initializer[model.Graph.Initializer.IndexOf(tensor)] = kept;
            }
        })).Network;
        var widened = new OnnxFile(new BinaryCrossEntropy()).Read(OnnxFixtures.Edited("onnx-titanic-torchscript.onnx", model =>
        {
            model.Graph.Initializer.Clear();
            model.Graph.Initializer.Add(expected);
        })).Network;

        Assert.Equal(Bits(widened), Bits(read));
    }

    [Fact]
    public void NumbersKeptBesideTheGraph_AreReadFromWhereTheirRecordSays_ThePartOfTheFileItNamesOrItsEnd()
    {
        using var folder = new GraphFolder();
        var model = OnnxFixtures.Model("onnx-titanic-torchscript.onnx");
        using var beside = new MemoryStream();
        beside.Write(new byte[7]);

        // Every number moved into one file beside the graph: the first ones at an offset with a length, the last one
        // running to the file's end, as a record without a length says.
        for (var at = 0; at < model.Graph.Initializer.Count; at++)
        {
            var tensor = model.Graph.Initializer[at];
            var last = at == model.Graph.Initializer.Count - 1;
            tensor.DataLocation = TensorProto.Types.DataLocation.External;
            tensor.ExternalData.Add(new StringStringEntryProto { Key = "location", Value = "numbers.bin" });
            tensor.ExternalData.Add(new StringStringEntryProto { Key = "offset", Value = beside.Length.ToString(System.Globalization.CultureInfo.InvariantCulture) });

            if (!last)
            {
                tensor.ExternalData.Add(new StringStringEntryProto { Key = "length", Value = tensor.RawData.Length.ToString(System.Globalization.CultureInfo.InvariantCulture) });
            }

            beside.Write(tensor.RawData.Span);
            tensor.RawData = ByteString.Empty;
        }

        folder.Beside("numbers.bin", beside.ToArray());

        using var graph = folder.Written(model);
        using var original = OnnxFixtures.Open("onnx-titanic-torchscript.onnx");

        Assert.Equal(Bits(new OnnxFile(new BinaryCrossEntropy()).Read(original).Network), Bits(new OnnxFile(new BinaryCrossEntropy()).Read(graph).Network));
    }

    // Numbers kept in another width, in the raw bytes or in the field ONNX keeps that width in.
    private static TensorProto Kept(string width, bool typed, float[] values)
    {
        var tensor = new TensorProto();

        switch (width)
        {
            case "FLOAT16":
                tensor.DataType = (int)TensorProto.Types.DataType.Float16;
                KeepSixteen(tensor, typed, [.. values.Select(value => BitConverter.HalfToUInt16Bits((Half)value))]);
                break;
            case "BFLOAT16":
                tensor.DataType = (int)TensorProto.Types.DataType.Bfloat16;
                KeepSixteen(tensor, typed, [.. values.Select(BrainFloat)]);
                break;
            case "DOUBLE":
                tensor.DataType = (int)TensorProto.Types.DataType.Double;
                var doubles = values.Select(Doubled).ToArray();

                if (typed)
                {
                    tensor.DoubleData.Add(doubles);
                }
                else
                {
                    tensor.RawData = ByteString.CopyFrom([.. doubles.SelectMany(BitConverter.GetBytes)]);
                }

                break;
            default:
                tensor.DataType = (int)TensorProto.Types.DataType.Float;
                tensor.FloatData.Add(values);
                break;
        }

        return tensor;
    }

    private static void KeepSixteen(TensorProto tensor, bool typed, ushort[] bits)
    {
        if (typed)
        {
            tensor.Int32Data.Add(bits.Select(each => (int)each));
        }
        else
        {
            tensor.RawData = ByteString.CopyFrom([.. bits.SelectMany(BitConverter.GetBytes)]);
        }
    }

    // What a number kept in a width becomes as a single one: a half or a brain float exactly, a double rounded to nearest.
    private static float Widened(string width, float value) => width switch
    {
        "FLOAT16" => (float)(Half)value,
        "BFLOAT16" => BitConverter.UInt32BitsToSingle((uint)BrainFloat(value) << 16),
        "DOUBLE" => (float)Doubled(value),
        _ => value,
    };

    // A double just off the single it came from, so rounding it back is a rounding.
    private static double Doubled(float value) => value * (1 + 1e-9);

    // The upper half of a single, rounded to nearest, ties to even: bfloat16 as PyTorch makes it.
    private static ushort BrainFloat(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);

        return (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
    }
}
