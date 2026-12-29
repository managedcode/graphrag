using System.Text.Json;
using GraphRag.Graphs;
using Microsoft.Data.Sqlite;

namespace GraphRag.Storage.Sqlite;

public sealed partial class SqliteGraphStore
{
    private const string Nodes = "SELECT id, label, properties FROM graph_nodes ORDER BY id";
    private const string Edges = "SELECT source, target, type, properties FROM graph_edges";
    private const string EdgeOrder = " ORDER BY source, target, type";

    public IAsyncEnumerable<GraphNode> GetNodesAsync(GraphTraversalOptions? options = null,
        CancellationToken cancellationToken = default) =>
        Read(Nodes, Node, options, null, cancellationToken).ToAsyncEnumerable();

    public IAsyncEnumerable<GraphRelationship> GetRelationshipsAsync(GraphTraversalOptions? options = null,
        CancellationToken cancellationToken = default) =>
        Read(Edges + EdgeOrder, Edge, options, null, cancellationToken).ToAsyncEnumerable();

    public IAsyncEnumerable<GraphRelationship> GetOutgoingRelationshipsAsync(string sourceId,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceId);
        return Read(Edges + " WHERE source=$from" + EdgeOrder, Edge, null, sourceId, cancellationToken).ToAsyncEnumerable();
    }

    /// <summary>Read a consistent view of the graph, including pending writes in the supplied transaction.</summary>
    public static GraphSnapshot ReadSnapshot(SqliteTransaction transaction, CancellationToken cancellationToken = default)
    {
        using var nodes = Command(transaction, Nodes);
        using var edges = Command(transaction, Edges + EdgeOrder);
        return new GraphSnapshot(ReadRows(nodes, Node, cancellationToken), ReadRows(edges, Edge, cancellationToken));
    }

    private IEnumerable<T> Read<T>(string sql, Func<SqliteDataReader, T> project, GraphTraversalOptions? options,
        string? source, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        options?.Validate();
        using var db = OpenConnection(_path);
        using var command = db.CreateCommand();
        command.CommandText = sql + " LIMIT $take OFFSET $skip";
        command.Parameters.AddWithValue("$take", options?.Take ?? -1);
        command.Parameters.AddWithValue("$skip", options?.Skip ?? 0);
        if (source is not null)
        {
            command.Parameters.AddWithValue("$from", source);
        }

        foreach (var row in ReadRows(command, project, token))
        {
            yield return row;
        }
    }

    private static IEnumerable<T> ReadRows<T>(SqliteCommand command, Func<SqliteDataReader, T> project, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            token.ThrowIfCancellationRequested();
            yield return project(reader);
        }
    }

    private static GraphNode Node(SqliteDataReader reader) =>
        new(reader.GetString(0), reader.GetString(1), Properties(reader.GetString(2)));

    private static GraphRelationship Edge(SqliteDataReader reader) =>
        new(reader.GetString(0), reader.GetString(1), reader.GetString(2), Properties(reader.GetString(3)));

    private static Dictionary<string, object?> Properties(string json)
    {
        using var document = JsonDocument.Parse(json);
        var values = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach (var item in document.RootElement.EnumerateObject())
        {
            var value = item.Value;
            values[item.Name] = value.ValueKind switch
            {
                JsonValueKind.String => value.GetString(),
                JsonValueKind.Number when value.TryGetInt64(out var number) => number,
                JsonValueKind.Number => value.GetDouble(),
                JsonValueKind.True or JsonValueKind.False => value.GetBoolean(),
                JsonValueKind.Null => null,
                _ => value.Clone()
            };
        }

        return values;
    }
}
