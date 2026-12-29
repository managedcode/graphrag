using GraphRag.Graphs;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;

namespace GraphRag.Storage.Sqlite;

public sealed class SqliteGraphStoreOptions
{
    public string FilePath { get; set; } = string.Empty;
}

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddSqliteGraphStore(this IServiceCollection services, string key,
        Action<SqliteGraphStoreOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        ArgumentNullException.ThrowIfNull(configure);
        var options = new SqliteGraphStoreOptions();
        configure(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.FilePath);

        services.AddKeyedSingleton(key, options);
        services.AddKeyedSingleton<SqliteGraphStore>(key);
        services.AddKeyedSingleton<IGraphStore>(key, (sp, k) => sp.GetRequiredKeyedService<SqliteGraphStore>(k));
        services.TryAddSingleton(sp => sp.GetRequiredKeyedService<SqliteGraphStore>(key));
        services.TryAddSingleton<IGraphStore>(sp => sp.GetRequiredKeyedService<SqliteGraphStore>(key));
        services.AddSingleton<IHostedService>(sp => new Initializer(sp.GetRequiredKeyedService<SqliteGraphStore>(key)));
        return services;
    }

    private sealed class Initializer(SqliteGraphStore store) : IHostedService
    {
        public Task StartAsync(CancellationToken cancellationToken) => store.InitializeAsync(cancellationToken);
        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}
