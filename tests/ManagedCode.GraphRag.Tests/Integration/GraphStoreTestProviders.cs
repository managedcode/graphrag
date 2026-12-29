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

    public static IEnumerable<object[]> ProviderKeys =>
        _providerMap.Select(tuple => new object[] { tuple.Key });

    public static IEnumerable<object[]> ProviderKeysAndLabels =>
        _providerMap.Select(tuple => new object[] { tuple.Key, tuple.Label });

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
