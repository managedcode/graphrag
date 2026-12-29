# Embedded SQLite graph

The MIT-licensed adapter uses Microsoft.Data.Sqlite. Both the core and the adapter ship for .NET 10 and 11. Use a local file on a writable volume. SQLite creates the WAL and shared-memory sidecars beside the database. Each operation opens its own connection with foreign keys enabled. Multiple local processes can read while one writer commits. A long-lived reader can delay checkpointing. Do not copy an open database by itself or share it on a network drive.

## Writes and identity

Call `InitializeAsync` before using a standalone store. The DI extension registers an initializer per key. A node is identified by its ordinal ID. A directed edge is identified by (source, target, type). Different types coexist, including the empty string for an unnamed edge. Repeating a key merges its JSON properties using SQLite json_patch. Null removes a property. Aggregate repeated evidence for a key before insertion. Bidirectional upserts write both keys, and deletion of one key leaves the reverse intact. Insert both endpoints first. A missing endpoint rolls back the entire batch. Deleting a node cascades to its incident edges.

## Consistent replacement and retrieval

For a derived index shared with other tables, open the database with `SqliteGraphStore.OpenConnection(path)` and pass its transaction to the adapter. The caller owns commit and rollback.

```csharp
using var db = SqliteGraphStore.OpenConnection(path);
using var tx = db.BeginTransaction();
SqliteGraphStore.ReplaceGraph(tx, nodes, relationships, token);
// Update any application tables in the same transaction.
tx.Commit();

using var read = db.BeginTransaction(deferred: true);
var snapshot = SqliteGraphStore.ReadSnapshot(read, token);
var context = snapshot.Search(
    n => n.Label.Contains(term, StringComparison.OrdinalIgnoreCase),
    e => e.Type.Contains(term, StringComparison.OrdinalIgnoreCase));
```

Replacement owns only graph_nodes, graph_edges and their indexes. Dispose an uncommitted transaction after any failure. A snapshot materializes a bounded graph in memory. Neighbors returns incident edges with their original directions. ShortestPath uses directed breadth-first traversal with an optional predicate for reversible links. Search includes matched nodes, their one-hop neighborhoods, and separately matched edges with endpoints. Supply the returned context with its evidence to a host model or a [DRIFT retriever](DriftSearch.md). Embeddings are optional and disabled by default. For large graphs, use paged enumeration and indexed outgoing lookups instead of a snapshot.

A WAL protects interrupted transactions. It cannot repair arbitrary file damage. On SQLITE_CORRUPT or SQLITE_NOTADB, close all users, preserve an authoritative database for recovery, or discard a derived database and its sidecars and rebuild it from source.

## Tests

```sh
dotnet build GraphRag.slnx -c Release -warnaserror
dotnet test GraphRag.slnx -c Release --no-build --filter FullyQualifiedName~SqliteGraphStoreTests
```

The focused suite uses temporary files, independent connections and a local deterministic chat client for DRIFT. The full suite also runs the shared provider tests with Docker. Set `GRAPH_RAG_OFFLINE=1` to require already cached database images. Missing images fail the fixture.
