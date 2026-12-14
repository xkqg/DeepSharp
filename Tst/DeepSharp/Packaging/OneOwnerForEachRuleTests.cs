// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace DeepSharp.Tests.Packaging;

/// <summary>
/// A rule written at two places drifts apart at the first change that reaches only one of them. Each row names a rule, the shape
/// of code that writes it, and the files of its one owner; the shape anywhere else in the library is refused, with where it stands.
/// </summary>
public sealed class OneOwnerForEachRuleTests
{
    // The collections that gather by membership, where a set or a count of keys says which rows are the same rows.
    private static readonly string[] Gathering =
        ["HashSet", "ISet", "IReadOnlySet", "SortedSet", "FrozenSet", "Dictionary", "IDictionary", "IReadOnlyDictionary", "SortedDictionary", "FrozenDictionary", "ConcurrentDictionary", "ILookup"];

    // What gathers the keys a part hands over into a set, a count or a comparison of sets.
    private static readonly string[] Gathered =
        ["ToHashSet", "ToDictionary", "ToLookup", "ToFrozenSet", "GroupBy", "CountBy", "Distinct", "SetEquals", "SequenceEqual", "Except", "Intersect", "Union"];

    private static readonly Dictionary<string, Rule> Rules = new(StringComparer.Ordinal)
    {
        ["Rows are gathered by their keys only beside RowKey, so two pipelines' rows are the same rows by RowSameness alone"] =
            new(GathersRowKeys, ["Src/DeepSharp.Pipelines/RowIdentity.cs"]),
        ["The light engine is made by CpuBackend.Light alone, so which engine a run takes when none is named is said once"] =
            new(root => Creations(root, "CpuBackend"), ["Src/DeepSharp/Tensors/CpuBackend.cs"]),
        ["A run's engines are made where the names are resolved, so a study hands one set of engines to every trial"] =
            new(root => Creations(root, "Engines"), ["Src/DeepSharp.Learners.Networks/DeclaredNetwork.cs"]),
        ["The seed a declaration takes when it names none is DeclaredSeeds.Run alone"] =
            new(root => Literals(root, "20260929"), ["Src/DeepSharp.Pipelines/DeclaredSeeds.cs"]),
        ["The seed a split deals by when it names none is DeclaredSeeds.Deal alone"] =
            new(root => Literals(root, "20260923"), ["Src/DeepSharp.Pipelines/DeclaredSeeds.cs"]),
        ["Which rows a part holds is asked of RowsOf and CountOf alone, however the rows are labelled"] =
            new(HoldsRowsOfAPart, ["Src/DeepSharp.Pipelines/Part.cs"]),
        ["A cell holds a finite number by IsFiniteNumber alone"] =
            new(WritesFiniteNumber, ["Src/DeepSharp.Pipelines/TrainingValues.cs"]),
        ["The number a person reads for a row is RowIdentity.Number alone, the place it was read at and one more"] =
            new(root => root.DescendantNodes().OfType<BinaryExpressionSyntax>().Where(IsPlacePlusOne), ["Src/DeepSharp.Pipelines/RowIdentity.cs"]),
        ["What a study's deals share is written by the study's own thread alone, so the study takes no lock and no concurrent collection"] =
            new(root => Synchronised(root, "StudyLoop", "MeasuredRows", "DealPreparation"), []),
        ["A median or any other quantile is read off sorted numbers by TrainingValues.Quantile alone"] =
            new(root => root.DescendantNodes().OfType<ElementAccessExpressionSyntax>().Where(IsHalfway), ["Src/DeepSharp.Pipelines/TrainingValues.cs"]),
        ["What earlier trials heard at an epoch of a deal is asked of Rung.ReachedAt alone"] =
            new(root => root.DescendantNodes().OfType<ElementAccessExpressionSyntax>().Where(node => node.Expression is ElementAccessExpressionSyntax inner && inner.Expression.ToString().EndsWith("Heard", StringComparison.Ordinal)),
                ["Src/DeepSharp.Learners.Networks/Pruning.cs"]),
    };

    // values[values.Length / 2], or [(count - 1) / 2]: the middle of some numbers, read by hand.
    private static bool IsHalfway(ElementAccessExpressionSyntax node) =>
        node.ArgumentList.Arguments.Any(argument => argument.DescendantNodes().OfType<BinaryExpressionSyntax>().Any(half => half.IsKind(SyntaxKind.DivideExpression) && half.Right.ToString() == "2"));

    // A construction of the named type with nothing handed to it: the default of that type, made again.
    private static IEnumerable<SyntaxNode> Creations(SyntaxNode root, string type) =>
        root.DescendantNodes().OfType<ObjectCreationExpressionSyntax>()
            .Where(node => node.Type.ToString() == type && node.ArgumentList?.Arguments.Count == 0 && node.Initializer is null);

    // The number written out, wherever it stands.
    private static IEnumerable<SyntaxNode> Literals(SyntaxNode root, string number) =>
        root.DescendantTokens().Where(token => token.IsKind(SyntaxKind.NumericLiteralToken) && token.ValueText == number).Select(token => token.Parent!);

    // parts[row] == part, or each == part inside a count of them.
    private static IEnumerable<SyntaxNode> HoldsRowsOfAPart(SyntaxNode root) =>
        root.DescendantNodes().OfType<BinaryExpressionSyntax>().Where(node =>
            node.IsKind(SyntaxKind.EqualsExpression) && node.Right.ToString() == "part"
            && (node.Left.ToString() == "each" || node.Left is ElementAccessExpressionSyntax { ArgumentList.Arguments: [{ Expression: IdentifierNameSyntax { Identifier.ValueText: "row" } }] }));

    // value is { } number && double.IsFinite(number), however many conditions stand about it.
    private static IEnumerable<SyntaxNode> WritesFiniteNumber(SyntaxNode root) =>
        root.DescendantNodes().OfType<InvocationExpressionSyntax>().Where(call =>
            call.Expression.ToString() == "double.IsFinite" && call.ArgumentList.Arguments.Count == 1
            && AllOfTheAnd(call).DescendantNodes().OfType<IsPatternExpressionSyntax>().Any(
                pattern => pattern.Pattern.ToString() == $"{{ }} {call.ArgumentList.Arguments[0]}"));

    private static SyntaxNode AllOfTheAnd(SyntaxNode node) =>
        node.Parent is BinaryExpressionSyntax parent && parent.IsKind(SyntaxKind.LogicalAndExpression) ? AllOfTheAnd(parent) : node;

    // A lock, or a concurrent collection, anywhere inside the named types.
    private static IEnumerable<SyntaxNode> Synchronised(SyntaxNode root, params string[] types) =>
        root.DescendantNodes().OfType<TypeDeclarationSyntax>().Where(type => types.Contains(type.Identifier.ValueText)).SelectMany(type => type.DescendantNodes())
            .Where(node => node is LockStatementSyntax || (node is SimpleNameSyntax name && name.Identifier.ValueText.StartsWith("Concurrent", StringComparison.Ordinal)));

    // x.ReadAt + 1, or readAt[row] + 1, or readAt + 1.
    private static bool IsPlacePlusOne(BinaryExpressionSyntax node) =>
        node.IsKind(SyntaxKind.AddExpression) && node.Right.ToString() == "1"
        && (node.Left.ToString().EndsWith("ReadAt", StringComparison.Ordinal) || node.Left.ToString().StartsWith("readAt", StringComparison.Ordinal) || node.Left.ToString() == "landsAt");

    /// <summary>The rules, by name.</summary>
    public static TheoryData<string> Named => [.. Rules.Keys];

    [Theory]
    [MemberData(nameof(Named))]
    public void ARule_IsWrittenOnlyByItsOwner(string rule)
    {
        var (written, owners) = Rules[rule];
        var elsewhere = new List<string>();

        foreach (var source in Directory.EnumerateFiles(Path.Join(Repository.Root, "Src"), "*.cs", SearchOption.AllDirectories))
        {
            var relative = Path.GetRelativePath(Repository.Root, source).Replace('\\', '/');

            if (relative.Split('/').Any(part => part is "bin" or "obj") || owners.Contains(relative, StringComparer.Ordinal))
            {
                continue;
            }

            var root = CSharpSyntaxTree.ParseText(File.ReadAllText(source), cancellationToken: TestContext.Current.CancellationToken)
                .GetRoot(TestContext.Current.CancellationToken);

            elsewhere.AddRange(written(root).Select(node => $"{relative}:{node.GetLocation().GetLineSpan().StartLinePosition.Line + 1}: {node}"));
        }

        Assert.Empty(elsewhere);
    }

    // A set or a dictionary of RowKey, or the keys of a part gathered into one or compared as sets.
    private static IEnumerable<SyntaxNode> GathersRowKeys(SyntaxNode root) =>
        root.DescendantNodes().Where(node =>
            (node is GenericNameSyntax generic && Gathering.Contains(generic.Identifier.ValueText) && generic.TypeArgumentList.Arguments.Any(argument => argument.ToString() == "RowKey"))
            || (node is InvocationExpressionSyntax { Expression: MemberAccessExpressionSyntax { Expression: InvocationExpressionSyntax inner } gathered }
                && Gathered.Contains(gathered.Name.Identifier.ValueText)
                && inner.Expression.ToString().EndsWith("KeysOf", StringComparison.Ordinal)));

    /// <summary>A rule: the code that writes it, and the files of its owner.</summary>
    /// <param name="Written">Where in one file's syntax the rule is written.</param>
    /// <param name="Owners">The files allowed to write it, from the repository's root.</param>
    private readonly record struct Rule(Func<SyntaxNode, IEnumerable<SyntaxNode>> Written, IReadOnlyList<string> Owners);
}
