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
    };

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
