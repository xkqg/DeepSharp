// Copyright (c) 2026 H.P. Gansevoort. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for full license information.

using System.Text.Json;
using System.Xml.Linq;
using DeepSharp.Verso.Serve;
using Microsoft.AspNetCore.Builder;

namespace DeepSharp.Tests.Serve;

/// <summary>
/// What <c>deepsharp-serve</c> is as a package: a .NET tool, told to pack at all — the web SDK packs nothing otherwise
/// and says so only in a warning — told to keep starting on the newer runtime once .NET 10 is gone, and carrying the
/// runtime, ASP.NET, Verso's engine through the host's package, and a closed list of anything else.
/// </summary>
public class PackageTests
{
    private static XDocument Project() =>
        XDocument.Load(Path.Join(Repository.Root, "Src", "DeepSharp.Verso.Serve", "DeepSharp.Verso.Serve.csproj"));

    private static string Property(XDocument project, string name) => project.Descendants(name).Single().Value;

    [Fact]
    public void TheToolPacks_AsDeepSharpServe_AndKeepsStartingOnTheNewerRuntime()
    {
        var project = Project();

        Assert.Equal("Microsoft.NET.Sdk.Web", project.Root!.Attribute("Sdk")!.Value);
        Assert.Equal("true", Property(project, "IsPackable"));
        Assert.Equal("true", Property(project, "PackAsTool"));
        Assert.Equal("deepsharp-serve", Property(project, "ToolCommandName"));
        Assert.Equal("Major", Property(project, "RollForward"));
        Assert.Equal("DeepSharp.Verso.Serve", Property(project, "PackageId"));
    }

    [Fact]
    public void EveryLibraryTheToolCarries_IsNamedInItsThirdPartyNotices_AtTheVersionItCarries()
    {
        // A tool package carries the libraries it runs on beside its own code, and each licence asks for its notice to
        // travel with it. So every package whose assemblies the tool carries is named in the notices, at the version it
        // carries: a library that comes in later, through another one as much as directly, is a notice somebody writes.
        using var deps = JsonDocument.Parse(File.ReadAllText(Path.Join(AppContext.BaseDirectory, "DeepSharp.Verso.Serve.deps.json")));
        var target = deps.RootElement.GetProperty("targets").EnumerateObject().First().Value;
        var notices = File.ReadAllText(Path.Join(Repository.Root, "Src", "DeepSharp.Verso.Serve", "THIRD-PARTY-NOTICES.txt")).ReplaceLineEndings("\n");
        string[] carried =
        [
            .. deps.RootElement.GetProperty("libraries").EnumerateObject()
                .Where(library => library.Value.GetProperty("type").GetString() == "package"
                                  && target.TryGetProperty(library.Name, out var assets) && assets.TryGetProperty("runtime", out _))
                .Select(library => library.Name.Replace('/', ' ')),
        ];

        Assert.Contains("Parquet.Net 6.1.0", carried);
        Assert.Contains("Verso 1.3.0", carried);

        var unnamed = carried.Where(library => !notices.Contains($"\n\n{library}\n", StringComparison.Ordinal)).ToArray();

        Assert.True(unnamed.Length == 0, $"The notices name none of: {string.Join(", ", unnamed)}.");
    }

    [Fact]
    public void TheToolReferencesTheRuntime_AspNet_AndAClosedListOfPackages()
    {
        // The socket a page speaks over is ASP.NET's own on both runtimes, so the host's package and Verso's engine are all.
        string[] allowed = ["DeepSharp.Verso.Api", "Verso", "Verso.Abstractions"];
        var runtime = System.Runtime.InteropServices.RuntimeEnvironment.GetRuntimeDirectory();
        var aspNet = Path.GetDirectoryName(typeof(WebApplication).Assembly.Location)!;

        var outside = typeof(NotebookServer).Assembly.GetReferencedAssemblies()
            .Select(reference => reference.Name!)
            .Where(name => !File.Exists(Path.Join(runtime, $"{name}.dll")) && !File.Exists(Path.Join(aspNet, $"{name}.dll")))
            .Except(allowed)
            .ToArray();

        Assert.True(outside.Length == 0, $"The tool references {string.Join(", ", outside)}.");
    }
}
