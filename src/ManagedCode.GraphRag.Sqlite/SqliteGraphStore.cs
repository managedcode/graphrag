using System.Text.Json;
using GraphRag.Graphs;
using Microsoft.Data.Sqlite;
using Microsoft.Extensions.DependencyInjection;

namespace GraphRag.Storage.Sqlite;

/// <summary>A file-backed graph. Each operation owns its connection, and each batch is atomic.</summary>
public sealed partial class SqliteGraphStore([FromKeyedServices] SqliteGraphStoreOptions options) : IGraphStore
{
    private readonly string _path = Path.GetFullPath(options.FilePath);

    private const string Schema = """
        CREATE TABLE IF NOT EXISTS graph_nodes (
            id TEXT PRIMARY KEY NOT NULL CHECK(length(id) > 0),
            label TEXT NOT NULL, properties TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS graph_edges (
            source TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
            target TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
            type TEXT NOT NULL, properties TEXT NOT NULL,
            PRIMARY KEY(source, target, type)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS graph_incoming ON graph_edges(target, source);
        """;

    /// <summary>Open a local WAL database suitable for an application-owned transaction.</summary>
    public static SqliteConnection OpenConnection(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        var path = Path.GetFullPath(filePath);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var db = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = path,
            ForeignKeys = true,
            Pooling = false
        }.ToString());
        try
        {
            db.Open();
            using var command = db.CreateCommand();
            command.CommandText = "PRAGMA journal_mode=WAL";
            command.ExecuteNonQuery();
            return db;
        }
        catch
        {
            db.Dispose();
            throw;
        }
    }

    public Task InitializeAsync(CancellationToken cancellationToken = default) =>
        Write(tx => Execute(tx, Schema), cancellationToken);

    /// <summary>Replace only the graph tables in the caller's transaction. Roll back on failure.</summary>
    public static void ReplaceGraph(SqliteTransaction transaction, IEnumerable<GraphNodeUpsert> nodes,
        IEnumerable<GraphRelationshipUpsert> relationships, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Execute(transaction, Schema + "\nDELETE FROM graph_edges; DELETE FROM graph_nodes;");
        WriteNodes(transaction, nodes, cancellationToken);
        WriteRelationships(transaction, relationships, cancellationToken);
    }

    public Task UpsertNodeAsync(string id, string label, IReadOnlyDictionary<string, object?> properties,
        CancellationToken cancellationToken = default) =>
        UpsertNodesAsync([new(id, label, properties)], cancellationToken);

    public Task UpsertNodesAsync(IReadOnlyCollection<GraphNodeUpsert> nodes, CancellationToken cancellationToken = default) =>
        Write(tx => WriteNodes(tx, nodes, cancellationToken), cancellationToken);

    public Task UpsertRelationshipAsync(string sourceId, string targetId, string type,
        IReadOnlyDictionary<string, object?> properties, CancellationToken cancellationToken = default) =>
        UpsertRelationshipsAsync([new(sourceId, targetId, type, properties)], cancellationToken);

    public Task UpsertRelationshipsAsync(IReadOnlyCollection<GraphRelationshipUpsert> relationships,
        CancellationToken cancellationToken = default) =>
        Write(tx => WriteRelationships(tx, relationships, cancellationToken), cancellationToken);

    public Task DeleteNodesAsync(IReadOnlyCollection<string> nodeIds, CancellationToken cancellationToken = default) =>
        Write(tx =>
        {
            using var command = Command(tx, "DELETE FROM graph_nodes WHERE id=$id");
            var id = command.Parameters.Add("$id", SqliteType.Text);
            foreach (var node in nodeIds)
            {
                cancellationToken.ThrowIfCancellationRequested();
                id.Value = node;
                command.ExecuteNonQuery();
            }
        }, cancellationToken);

    public Task DeleteRelationshipsAsync(IReadOnlyCollection<GraphRelationshipKey> relationships,
        CancellationToken cancellationToken = default) =>
        Write(tx =>
        {
            using var command = Command(tx, "DELETE FROM graph_edges WHERE source=$from AND target=$to AND type=$type");
            foreach (var key in relationships)
            {
                cancellationToken.ThrowIfCancellationRequested();
                BindEdge(command, key.SourceId, key.TargetId, key.Type);
                command.ExecuteNonQuery();
            }
        }, cancellationToken);

    private Task Write(Action<SqliteTransaction> action, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        using var db = OpenConnection(_path);
        using var transaction = db.BeginTransaction();
        action(transaction);
        token.ThrowIfCancellationRequested();
        transaction.Commit();
        return Task.CompletedTask;
    }

    private static SqliteCommand Command(SqliteTransaction transaction, string sql)
    {
        var command = transaction.Connection!.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = sql;
        return command;
    }

    private static void Execute(SqliteTransaction transaction, string sql)
    {
        using var command = Command(transaction, sql);
        command.ExecuteNonQuery();
    }

    private static void WriteNodes(SqliteTransaction transaction, IEnumerable<GraphNodeUpsert> nodes, CancellationToken token)
    {
        using var command = Command(transaction, """
            INSERT INTO graph_nodes VALUES ($id, $label, json_patch('{}', $props))
            ON CONFLICT(id) DO UPDATE SET label=$label, properties=json_patch(properties, $props)
            """);
        var id = command.Parameters.Add("$id", SqliteType.Text);
        var label = command.Parameters.Add("$label", SqliteType.Text);
        var props = command.Parameters.Add("$props", SqliteType.Text);
        foreach (var node in nodes)
        {
            token.ThrowIfCancellationRequested();
            ArgumentException.ThrowIfNullOrWhiteSpace(node.Id);
            id.Value = node.Id;
            label.Value = node.Label;
            props.Value = JsonSerializer.Serialize(node.Properties);
            command.ExecuteNonQuery();
        }
    }

    private static void WriteRelationships(SqliteTransaction transaction, IEnumerable<GraphRelationshipUpsert> relationships,
        CancellationToken token)
    {
        using var command = Command(transaction, """
            INSERT INTO graph_edges VALUES ($from, $to, $type, json_patch('{}', $props))
            ON CONFLICT(source,target,type) DO UPDATE SET properties=json_patch(properties, $props)
            """);
        foreach (var edge in relationships)
        {
            token.ThrowIfCancellationRequested();
            BindEdge(command, edge.SourceId, edge.TargetId, edge.Type);
            command.Parameters.AddWithValue("$props", JsonSerializer.Serialize(edge.Properties));
            command.ExecuteNonQuery();
            if (edge.Bidirectional && edge.SourceId != edge.TargetId)
            {
                command.Parameters["$from"].Value = edge.TargetId;
                command.Parameters["$to"].Value = edge.SourceId;
                command.ExecuteNonQuery();
            }
        }
    }

    private static void BindEdge(SqliteCommand command, string from, string to, string type)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(from);
        ArgumentException.ThrowIfNullOrWhiteSpace(to);
        ArgumentNullException.ThrowIfNull(type);
        command.Parameters.Clear();
        command.Parameters.AddWithValue("$from", from);
        command.Parameters.AddWithValue("$to", to);
        command.Parameters.AddWithValue("$type", type);
    }
}
