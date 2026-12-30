namespace ManagedCode.GraphRag.Tests.Integration;

internal static class GraphStoreTestProviders
{
    private static readonly (string Key, string Label)[] _providerMap =
    {
        ("postgres", "Chapter"),
        ("sqlite", "Item"),
        ("neo4j", "Person"),
        ("cosmos", "Document"),
        ("janus", "Person")
    };

    internal static bool CosmosEnabled =>
        string.Equals(Environment.GetEnvironmentVariable("GRAPH_RAG_ENABLE_COSMOS"), "true", StringComparison.OrdinalIgnoreCase);

    private static IEnumerable<(string Key, string Label)> EnabledProviders =>
        _providerMap.Where(provider => provider.Key != "cosmos" || CosmosEnabled);

    public static IEnumerable<object[]> ProviderKeys =>
        EnabledProviders.Select(tuple => new object[] { tuple.Key });

    public static IEnumerable<object[]> ProviderKeysAndLabels =>
        EnabledProviders.Select(tuple => new object[] { tuple.Key, tuple.Label });

    public static string GetLabel(string providerKey)
    {
        foreach (var tuple in _providerMap)
        {
            if (string.Equals(tuple.Key, providerKey, StringComparison.OrdinalIgnoreCase))
            {
                return tuple.Label;
            }
        }

        return "Entity";
    }
}

internal sealed class CosmosFactAttribute : FactAttribute
{
    public CosmosFactAttribute()
    {
        if (!GraphStoreTestProviders.CosmosEnabled)
        {
            Skip = "Set GRAPH_RAG_ENABLE_COSMOS=true to run the Cosmos DB emulator.";
        }
    }
}
