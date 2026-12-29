namespace GraphRag.Graphs;

/// <summary>Nodes and their supporting edges for inclusion in a retrieval prompt.</summary>
public sealed record GraphContext(IReadOnlyList<GraphNode> Nodes, IReadOnlyList<GraphRelationship> Edges);

/// <summary>Vector-free retrieval over a bounded graph. Edges retain their stored orientation.</summary>
public sealed class GraphSnapshot
{
    private readonly Dictionary<string, GraphNode> _nodes;
    private readonly GraphRelationship[] _edges;
    private readonly ILookup<string, GraphRelationship> _incident;

    public GraphSnapshot(IEnumerable<GraphNode> nodes, IEnumerable<GraphRelationship> edges)
    {
        _nodes = nodes.ToDictionary(n => n.Id, StringComparer.Ordinal);
        _edges = edges.ToArray();
        _incident = _edges.SelectMany(e => e.SourceId == e.TargetId
                ? new[] { (e.SourceId, e) }
                : new[] { (e.SourceId, e), (e.TargetId, e) })
            .ToLookup(pair => pair.Item1, pair => pair.e, StringComparer.Ordinal);
    }

    public GraphContext Neighbors(string id) =>
        _nodes.ContainsKey(id) ? Context([id], _incident[id].ToArray()) : new([], []);

    /// <summary>Return matching nodes plus one hop of context and independently matching edges.</summary>
    public GraphContext Search(Func<GraphNode, bool> matchesNode, Func<GraphRelationship, bool> matchesEdge)
    {
        var seeds = _nodes.Values.Where(matchesNode).Select(n => n.Id).ToHashSet(StringComparer.Ordinal);
        var edges = _edges.Where(e => seeds.Contains(e.SourceId) || seeds.Contains(e.TargetId) || matchesEdge(e));
        return Context(seeds, edges.ToArray());
    }

    private GraphContext Context(IEnumerable<string> seeds, GraphRelationship[] edges)
    {
        var ids = seeds.Concat(edges.SelectMany(e => new[] { e.SourceId, e.TargetId })).Distinct(StringComparer.Ordinal);
        return new(ids.Select(id => _nodes[id]).ToArray(), edges);
    }

    /// <summary>Shortest directed path. Only explicitly reversible edges can be traversed backwards.</summary>
    public GraphContext ShortestPath(string from, string to, Func<GraphRelationship, bool>? reversible = null,
        CancellationToken cancellationToken = default)
    {
        if (!_nodes.ContainsKey(from) || !_nodes.ContainsKey(to))
        {
            return new([], []);
        }

        var previous = new Dictionary<string, (string Parent, GraphRelationship Edge)>(StringComparer.Ordinal);
        var pending = new Queue<string>();
        pending.Enqueue(from);
        while (pending.TryDequeue(out var current))
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (current == to)
            {
                var nodes = new Stack<GraphNode>();
                var edges = new Stack<GraphRelationship>();
                nodes.Push(_nodes[current]);
                while (previous.TryGetValue(current, out var step))
                {
                    edges.Push(step.Edge);
                    current = step.Parent;
                    nodes.Push(_nodes[current]);
                }

                return new(nodes.ToArray(), edges.ToArray());
            }

            foreach (var edge in _incident[current])
            {
                var forward = edge.SourceId == current;
                if (!forward && reversible?.Invoke(edge) != true)
                {
                    continue;
                }

                var next = forward ? edge.TargetId : edge.SourceId;
                if (next != from && previous.TryAdd(next, (current, edge)))
                {
                    pending.Enqueue(next);
                }
            }
        }

        return new([], []);
    }
}
