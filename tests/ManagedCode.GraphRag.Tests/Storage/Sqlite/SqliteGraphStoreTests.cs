using GraphRag.Graphs;
using GraphRag.Storage.Sqlite;
using ManagedCode.GraphRag.Tests.Integration;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace ManagedCode.GraphRag.Tests.Storage.Sqlite;

public sealed class SqliteGraphStoreTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("graph-store-");
    private static readonly Dictionary<string, object?> _empty = [];
    private string PathName => Path.Combine(_root.FullName, "data;1.sqlite");
    private IGraphStore Store => new SqliteGraphStore(new() { FilePath = PathName });

    private async Task<IGraphStore> SeedAsync()
    {
        var store = Store;
        await store.InitializeAsync();
        await store.UpsertNodesAsync([new("a", "Item", _empty), new("b", "Item", _empty), new("c", "Item", _empty)]);
        return store;
    }

    [Fact]
    public async Task ReopeningPreservesParallelEdgesAndDirectionAsync()
    {
        var store = await SeedAsync();
        await store.UpsertRelationshipsAsync([
            new("a", "b", "one", _empty),
            new("a", "b", "two", _empty),
            new("b", "a", "three", _empty),
            new("b", "c", "", _empty, Bidirectional: true)
        ]);

        var reopened = Store;
        await reopened.InitializeAsync();
        var outgoing = await reopened.GetOutgoingRelationshipsAsync("a").ToListAsync();
        Assert.Equal(["one", "two"], outgoing.Select(e => e.Type));
        Assert.All(outgoing, e => Assert.Equal("b", e.TargetId));
        Assert.Equal("three", (await reopened.GetRelationshipsAsync(new() { Skip = 2, Take = 1 }).SingleAsync()).Type);
        Assert.Equal("", (await reopened.GetOutgoingRelationshipsAsync("c").SingleAsync()).Type);

        await reopened.DeleteRelationshipsAsync([new("a", "b", "one")]);
        Assert.Equal("two", (await reopened.GetOutgoingRelationshipsAsync("a").SingleAsync()).Type);
        await reopened.DeleteNodesAsync(["b"]);
        Assert.Empty(await reopened.GetRelationshipsAsync().ToListAsync());
        Assert.Equal("c", (await reopened.GetNodesAsync(new() { Skip = 1 }).SingleAsync()).Id);
    }

    [Fact]
    public async Task FailedBatchRollsBackAllWritesAsync()
    {
        var store = await SeedAsync();
        await store.UpsertRelationshipAsync("a", "b", "edge", new Dictionary<string, object?> { ["n"] = 1 });
        var error = await Assert.ThrowsAsync<SqliteException>(() => store.UpsertRelationshipsAsync([
            new("a", "b", "edge", new Dictionary<string, object?> { ["n"] = 2 }),
            new("b", "missing", "edge", _empty)
        ]));
        Assert.Equal(19, error.SqliteErrorCode);
        Assert.Equal(1L, (await store.GetRelationshipsAsync().SingleAsync()).Properties["n"]);
    }

    [Fact]
    public async Task FailedReplacementKeepsGraphAndHostRevisionTogetherAsync()
    {
        var store = await SeedAsync();
        await store.UpsertRelationshipAsync("a", "b", "original", _empty);
        using var db = SqliteGraphStore.OpenConnection(PathName);
        using var revision = db.CreateCommand();
        revision.CommandText = "CREATE TABLE revision (id INTEGER); INSERT INTO revision VALUES (1);";
        revision.ExecuteNonQuery();

        using (var tx = db.BeginTransaction())
        {
            revision.Transaction = tx;
            revision.CommandText = "UPDATE revision SET id = 2";
            revision.ExecuteNonQuery();
            var error = Assert.Throws<SqliteException>(() => SqliteGraphStore.ReplaceGraph(tx,
                [new("d", "Item", _empty)], [new("d", "missing", "new", _empty)]));
            Assert.Equal(19, error.SqliteErrorCode);
        }

        revision.Transaction = null;
        revision.CommandText = "SELECT id FROM revision";
        Assert.Equal(1L, revision.ExecuteScalar());
        Assert.Equal("original", (await Store.GetRelationshipsAsync().SingleAsync()).Type);
        Assert.Equal(["a", "b", "c"], await Store.GetNodesAsync().Select(n => n.Id).ToArrayAsync());
    }

    [Fact]
    public async Task ParallelReadersSeeOnlyCommittedGraphsAsync()
    {
        var store = await SeedAsync();
        using var db = SqliteGraphStore.OpenConnection(PathName);
        using var tx = db.BeginTransaction();
        SqliteGraphStore.ReplaceGraph(tx, [new("d", "Item", _empty)], []);
        var readers = Enumerable.Range(0, 8).Select(_ => Task.Run(async () =>
            await Store.GetNodesAsync().Select(n => n.Id).ToArrayAsync())).ToArray();
        foreach (var ids in await Task.WhenAll(readers))
        {
            Assert.Equal(["a", "b", "c"], ids);
        }

        tx.Commit();
        Assert.Equal("d", (await store.GetNodesAsync().SingleAsync()).Id);
    }

    [Fact]
    public async Task RetrievalPreservesOrientationAndIgnoresCyclesAsync()
    {
        var store = await SeedAsync();
        await store.UpsertRelationshipsAsync([new("a", "b", "out", _empty, true), new("b", "c", "next", _empty)]);
        using var db = SqliteGraphStore.OpenConnection(PathName);
        using var tx = db.BeginTransaction(deferred: true);
        var graph = SqliteGraphStore.ReadSnapshot(tx);
        Assert.Equal(["a", "b", "c"], graph.ShortestPath("a", "c").Nodes.Select(n => n.Id));
        Assert.Empty(graph.ShortestPath("c", "a").Nodes);
        Assert.Single(graph.Neighbors("c").Edges);
        Assert.Equal("next", Assert.Single(graph.Search(_ => false, e => e.Type == "next").Edges).Type);
    }

    [Fact]
    public async Task HostedInitializationAndDefaultRespectRegistrationOrderAsync()
    {
        using var services = new ServiceCollection()
            .AddSqliteGraphStore("first", options => options.FilePath = PathName)
            .AddSqliteGraphStore("second", options => options.FilePath = Path.Combine(_root.FullName, "other.sqlite"))
            .BuildServiceProvider();
        foreach (var initializer in services.GetServices<IHostedService>())
        {
            await initializer.StartAsync(default);
        }

        var first = services.GetRequiredService<IGraphStore>();
        Assert.Same(first, services.GetRequiredKeyedService<IGraphStore>("first"));
        await first.UpsertNodeAsync("a", "Item", new Dictionary<string, object?> { ["old"] = 1, ["keep"] = true });
        await first.UpsertNodeAsync("a", "Item", new Dictionary<string, object?> { ["old"] = null });
        var node = await Store.GetNodesAsync().SingleAsync();
        Assert.DoesNotContain("old", node.Properties.Keys);
        Assert.Equal(true, node.Properties["keep"]);
        Assert.Empty(await services.GetRequiredKeyedService<IGraphStore>("second").GetNodesAsync().ToListAsync());
    }

    [Fact]
    public Task DriftRetrievesAndCitesStoredEvidence() =>
        DriftSearchIntegrationTests.VerifyCitedEvidenceAsync(Store, "Item");

    public void Dispose() => _root.Delete(true);
}
