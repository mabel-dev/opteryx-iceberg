# opteryx-iceberg

Apache Iceberg `Metastore`/`FileIO` backend for [opteryx-catalog](https://github.com/mabel-dev/opteryx-catalog), letting an Opteryx workspace query tables from an external Iceberg catalog (REST; or SQL, Hive and Glue through [pyiceberg](https://py.iceberg.apache.org/)) side by side with native Firestore/GCS-backed tables.

It reads tables and, when a workspace allows it, writes them: creating, filling, changing, altering and optimizing tables (see [Writing](#writing)). Writes are off by default. Serving Opteryx's own catalog as an Iceberg REST endpoint is separate, later work.

Kept as its own package - not merged into `opteryx-catalog` or `opteryx-core` - because Iceberg support is optional, the same way `opteryx-access` is.

REST catalogs use this package's own client (`opteryx_iceberg.rest`) and need nothing more. SQL, Hive and Glue catalogs go through `pyiceberg`, which is an optional install: `pip install 'opteryx-iceberg[pyiceberg]'`. Opening one without it raises an error saying so. Requests to a REST catalog on AWS are signed by this package (`opteryx_iceberg.sigv4`), with nothing more to install.

Iceberg manifest lists and manifests are read through opteryx-core's own storage clients (`opteryx_iceberg.fileio.IcebergFileIO`), not pyiceberg's `PyArrowFileIO`: one GET per file with no preceding HEAD, over the engine's warm connections, and no `pyarrow` at runtime. Credentials and the S3 endpoint therefore come from opteryx-core's configuration; a catalog whose properties name a different S3 endpoint or access key is refused rather than silently read under another identity. A catalog that vends a GCS token (`gcs.oauth2.token`, as BigLake does in its vended-credentials mode) has the table's `gs://` files, metadata and data, read with that token and never with Opteryx's credentials; the token is renewed by loading the table again. Such a table can be read but not written. This holds whatever FileIO the catalog serves: a REST catalog may name a `py-io-impl` in a table load (Lakekeeper's default names `FsspecFileIO`), which is ignored. A `py-io-impl` passed to `IcebergMetastore` is refused for the same reason. A REST catalog serves the table's metadata in its answer; for the other catalog types pyiceberg reads `metadata.json`, through the same storage clients (`opteryx_iceberg.pyiceberg_catalog.OpteryxFileIO`).

Manifest lists and manifests are decoded by rugo's native Avro reader (bundled in opteryx-core), not pyiceberg: `opteryx_iceberg.manifests` replaces `table.scan().plan_files()`, making the same decisions pyiceberg's local planner makes with no row filter (live entries, sequence-number inheritance, delete-file matching), and is tested against it. Decoded manifests are kept in memory for the life of the process (up to 128 MiB, least recently used out first), so the first query after a commit reads the new manifest list and the manifests that commit added, not the whole table's. Table metadata - snapshots, schemas, partition specs - is parsed by `opteryx_iceberg.metadata`. Planning is always local: a REST catalog configured for server-side scan planning is not asked for a plan.

## Usage

Register a workspace against an external Iceberg catalog using Opteryx's existing connector-registration API:

```python
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx_iceberg import IcebergMetastore

register_workspace(
    "my_iceberg_workspace",
    OpteryxConnector,
    catalog=IcebergMetastore,
    catalog_type="rest",       # IcebergMetastore: "rest" only - see "Catalog properties" below
    uri="https://...",
    warehouse="s3://...",
)
```

Do **not** pass `workspace=` yourself — `OpteryxConnector` injects it automatically (as the registered prefix) when it instantiates `IcebergMetastore`; passing it explicitly raises a duplicate-keyword-argument error.

Native (Firestore/GCS-backed) workspaces are entirely unaffected - this only applies to workspaces explicitly registered with `catalog=IcebergMetastore`.

**Catalog properties are an allow-list.** `IcebergMetastore` is for configuration a *tenant* supplies (a workspace's catalog binding), so it accepts only `catalog_type="rest"` and the properties `uri` (https), `warehouse`, `token`, `credential`, `scope`, `oauth2-server-uri` (https), `header.X-Iceberg-Access-Delegation`, `header.x-goog-user-project`, and `auth={"type": "google", "google": {"scopes": [...]}}` with a `uri` under `https://biglake.googleapis.com/`, and `aws` (below). Anything else raises `ValueError` before anything is sent: Google sign-in presents a token to whatever `uri` says, and pyiceberg would import and call the class an `auth.impl` or `py-*-impl` names. `check_tenant_properties(catalog_type, properties)` is the same check, for a binding writer to refuse a config before storing it. A REST catalog's server cannot widen this either: a `/v1/config` response that changes `uri`, `auth`, `aws`, `ssl`, the token/credential/OAuth keys, or any `header.*`, `rest.*`, `client.*` or `py-*` key is refused, and a table's FileIO is always the metastore's own (`TenantFileIO` here, `OpteryxFileIO` for the operator class) whatever `py-io-impl` the table's properties or load-table config name.

**A tenant's S3 files are read with the tenant's credential.** `IcebergMetastore` never opens an `s3://` file as Opteryx. It uses, in this order:
- a key the catalog supplies when it loads the table (`s3.access-key-id`, `s3.secret-access-key`, `s3.session-token`, with `client.region`), renewed by loading the table again. One in the table's own properties is ignored, since anyone who can write the table can set it, and a served `s3.endpoint` is refused: files are read from AWS only;
- the workspace's own key, for AWS Glue and Amazon S3 Tables: `aws={"region": ..., "access-key-id": ..., "secret-access-key": ...}`. `uri` must then be exactly `https://glue.<region>.amazonaws.com/iceberg` or `https://s3tables.<region>.amazonaws.com/iceberg`, in a commercial region, and the same key signs every request to it.

With neither, the table is refused. Files read this way are never written, and a workspace with `aws` refuses every write, whatever its `access`.

**Google is used as the workspace's own account.** `IcebergMetastore(..., google_service_account="<email>")` names a Google service account made for that workspace alone. Google sign-in to the catalog, and every read, write and delete of a `gs://` file, is made as that account, which the customer grants access. Without one, both are refused; Opteryx's own identity is never used for a tenant. A GCS token the catalog vends is used instead for that table's files, which are then read-only. The process needs `roles/iam.serviceAccountTokenCreator` on the account. The account is an argument, not a catalog property: whoever resolves the workspace must pass it, `None` included, from where it was recorded, never from configuration the tenant wrote.

**Locations are restricted too.** A tenant's catalog could otherwise name the worker's local disk, or data in a bucket Opteryx owns. `IcebergMetastore` reads, writes and hands the engine only `gs://` and `s3://` objects whose bucket is a canonical name (lowercase; no percent-escapes, ports or userinfo) and is not one the deployment reserves. Anything else raises `PermissionError` before storage is touched. The reserved buckets are **required** configuration for a tenant catalog to be read at all - `OPTERYX_ICEBERG_RESERVED_BUCKETS`, a comma-separated list of `gs://<bucket>` / `s3://<bucket>` naming every bucket Opteryx's identity can read that is not a customer's lake (its native catalog's data, query results, scratch). Unset, every tenant read raises `RuntimeError` rather than protecting nothing. `UnrestrictedIcebergMetastore` keeps every location the reader supports, local paths included.

**So are the addresses it connects to.** A tenant's REST catalog would otherwise make the worker an HTTP client inside Opteryx's network. A plain HTTP session follows a redirect wherever it points (https to http included) and resolves the name again for each connection. `IcebergMetastore` hardens its REST client's one session (`opteryx_iceberg.egress`) before the first request, which may be the `oauth2-server-uri` token request:
- each connection goes only to an address that is public (`ipaddress.is_global`, not multicast), and every address the name resolves to must be public;
- it connects to exactly the address that was checked, with no second lookup to rebind, while TLS still verifies the certificate against the hostname;
- a redirect is refused, never followed;
- plain http is refused;
- the process's proxy and CA environment (`HTTPS_PROXY`, `REQUESTS_CA_BUNDLE`, ...) is ignored;
- an answer that is not an Iceberg or OAuth error is reported by its status, not quoted.

`UnrestrictedIcebergMetastore` is not hardened: an operator's catalog may legitimately be a local or VPC service.

`UnrestrictedIcebergMetastore` takes any catalog type (`sql`, `hive`, `glue`, ...) and any property, passed through as given, and is only for configuration the deployment's *operator* writes - a self-hosted box's environment, a script, this repo's tests - never a binding a workspace owner can edit. (Flat `auth_type`/`google_auth_scopes` kwargs, retired when opteryx-core's connector cache stopped hashing registration kwargs, raise a clear `ValueError` on both classes.)

### Google auth (BigLake and other Google-fronted REST catalogs)

```python
register_workspace(
    "tarchia",
    OpteryxConnector,
    catalog=IcebergMetastore,
    catalog_type="rest",
    uri="https://biglake.googleapis.com/iceberg/v1/restcatalog",
    warehouse="bl://projects/<project>/catalogs/<catalog>",
    auth={"type": "google", "google": {"scopes": ["https://www.googleapis.com/auth/cloud-platform"]}},
    google_service_account="<the workspace's own account>",
    **{"header.x-goog-user-project": "<project>"},
)
```

`auth={"type": "google", ...}` signs in as the workspace's own service account (above) and **refreshes the token whenever it is no longer valid** — safe for a long-lived server. `UnrestrictedIcebergMetastore` takes no account: it signs in, and opens `gs://` files, with the process's Application Default Credentials, which is what a self-hosted deployment wants. Stored-credential catalogs need no code at all: pass `token=` or `credential=` the same way. A `credential` is exchanged for a token once, and again when the service says that token has expired. For a REST catalog no other sign-in type is supported.

Requests to a REST catalog time out after 10 seconds without a connection, or 30 seconds without data. The second is long enough for a catalog that starts when it is asked.

This is wired into [`worker.opteryx`](../worker.opteryx/app/worker.py) as the `tarchia` workspace, alongside the native `mabel_data` registration - reads from it go through the exact same query path as any native table (verified with a real `SELECT ... FROM tarchia.interop_ns.people`).

**Published on PyPI**: `worker.opteryx` depends on `opteryx-iceberg>=0.1.2` as a real dependency in its `pyproject.toml`, alongside `opteryx-core`, `opteryx-catalog[kms]` and `opteryx-access` - no `sys.path` sibling-checkout shim, no vendoring. The `tarchia` registration therefore works in a production Cloud Run deploy the same way it works locally. (The `sys.path` convention still applies to this repo's *own* tests, which resolve sibling `opteryx-catalog`/`opteryx-core` checkouts - see [Local development](#local-development).)

### SQL catalogs: the pyiceberg catalog name must equal the workspace prefix

`UnrestrictedIcebergMetastore` passes the Opteryx workspace prefix straight through as pyiceberg's catalog *name*: `load_catalog(workspace, ...)`. For Hive/Glue that name is a local label and nothing on the wire depends on it. **For `catalog_type="sql"` it is part of the data.** pyiceberg's `SqlCatalog` stores its name in the `catalog_name` column of its metadata tables and filters every lookup on it, so a table written under catalog name `warehouse` is simply not there when read back under the name `my_workspace`.

The failure is silent and unhelpful: `load_dataset` gets `NoSuchTableError` and raises a bare `DatasetNotFound`, exactly as if the table had never been created. There is no hint that the metadata row exists under a different catalog name.

So when pointing Opteryx at a local/SQL Iceberg catalog, whoever wrote the tables must have used the same catalog name as the workspace prefix you register:

```python
# writer
SqlCatalog("my_workspace", uri="sqlite:///.../catalog.db", warehouse="file:///...")

# reader - the prefix here becomes the pyiceberg catalog name
register_workspace("my_workspace", OpteryxConnector, catalog=UnrestrictedIcebergMetastore, catalog_type="sql", ...)  # add access="read_write" to allow writes
```

If you already have a SQL catalog written under a different name, either register the Opteryx workspace under that name or rewrite the `catalog_name` values in the catalog's metadata table.

## What's supported

- `SELECT` queries against existing Iceberg tables, including predicate pushdown/pruning via standard Iceberg manifest bounds (`min_values`/`max_values`/`null_counts`).
- Schema introspection (`SHOW COLUMNS`, information_schema).
- Time travel: `VERSION AS OF <snapshot-id>`, `VERSION AS OF PREVIOUS` (walks Iceberg's `parent_snapshot_id`), and `TIMESTAMP AS OF '<ts>'` (point-in-time, resolved against the commit history; a timestamp before the first commit is an error, not an empty result).
- `SHOW MANIFEST FOR <table>` — one row per live data file, with the real decoded Iceberg bounds.
- `SHOW SNAPSHOTS FOR <table>` — the commit history, newest first.
- `information_schema.tables` / `.columns`, and `SHOW COLUMNS`. (`DESCRIBE` is not supported by opteryx-core for any table - it is rejected as an `EXPLAIN TABLE` query.)
- Partitioned tables, including predicates over the partition column.
- Schema evolution: a time-travel read resolves the *historical* schema the snapshot was written under, so a snapshot taken before an `ADD COLUMN` does not report the column that did not exist yet.

### What `SHOW SNAPSHOTS` can and cannot tell you about an Iceberg table

opteryx-core's snapshot output was defined against opteryx-catalog's own commit records, which are richer than Iceberg's. `IcebergSnapshot` (in `dataset.py`) adapts an Iceberg snapshot into that shape; three columns are **always `NULL`** for an Iceberg-backed table, because the Iceberg spec has nowhere to record them:

| Column | Why it is null |
|---|---|
| `author` | Iceberg records no committer identity |
| `commit_message` | Iceberg records no commit message |
| `user_created` | opteryx's user-vs-system commit distinction has no Iceberg equivalent |

`operation_type` is the Iceberg spec's own lowercase name (`append`, `overwrite`, `delete`, `replace`). Note that a row-level **delete is reported as `overwrite`** — that is what pyiceberg commits, not a mistranslation here.

The counter columns come from the snapshot summary, which Iceberg holds as strings and populates *per operation*: an `append` records no `deleted-*` counters at all. Those arrive as `NULL` — meaning "this commit does not report it", not zero, which would claim the commit deleted nothing.

## What's not (yet)

- **Equality delete files.** An Iceberg writer can delete rows by rewriting the data file (copy-on-write) or by recording the deleted rows beside it (merge-on-read), which the reader must subtract. Rows recorded by position are applied, to Parquet data files: version 2's *position delete files* (Parquet ones) and version 3's *deletion vectors*. Equality delete files, which say "every row where `id` is 7", are not: a table with one is **refused** with a `NotImplementedError` naming the cause, rather than read, because reading it without applying them would return deleted rows as live data. So are position deletes on an Avro or ORC data file, and delete files that contradict each other or their manifest.

  **Flink upserts write equality deletes**, on version 2 and version 3 tables. Spark, Trino and Athena record deletes by position, and `pyiceberg` only writes copy-on-write.

  `DELETE`, `UPDATE` and `MERGE` work on a table with position delete files: each data file they change gets a deletion vector that also holds the rows its delete files had deleted, which upgrades a version 2 table to version 3.
- Iceberg views (Iceberg's view spec has no equivalent here yet).
- Opteryx's own sketch-based pruning stats (`min_k_hashes`/histograms) — standard Iceberg manifests don't carry them; queries fall back to standard bounds-based pruning.
- Some nested Iceberg types. A struct, a map with string keys, and a list with a struct or map at the bottom read as JSON text; a list of a plain scalar reads as an ARRAY. A list of lists of a scalar, a map whose keys are not strings, and a list of a scalar with no ARRAY element type are refused by `IcebergDataset.schema()` with the cause named, rather than misrepresented. Note this makes a table with *any* such column unreadable, including for a query that touches only its other columns.
- A column added with a default value for existing rows (`initial-default`, format version 3). The scan would read those rows as NULL, so the table is refused the same way. A snapshot from before the column was added still reads.

## Writing

**A connected catalog is read-only unless the metastore is given `access="read_write"`.** This holds for both `IcebergMetastore` and `UnrestrictedIcebergMetastore`, so a caller that passes no setting cannot write. `access` (`"read"` or `"read_write"`) never reaches the catalog client.

In the hosted product the setting is a property of the workspace, off by default, which an owner changes with:

```sql
ALTER WORKSPACE my_workspace SET writes TO ON
```

The service that opens the catalog reads that property and passes `access`. It is not part of the catalog binding: `check_tenant_properties` refuses a configuration that contains `access`, so there is only one answer.

A read-only workspace refuses every write with `ReadOnlyConnectorError`, whose message gives that statement. opteryx-core calls `IcebergMetastore.require_writes` while it plans, so the statement's query never runs; every write method checks again.

With writes allowed, the service or the storage may still refuse (`opteryx_iceberg/access.py`):

- If the REST service publishes the operations it offers and the write needs one that is missing, the write is refused before any file is written. This says what the service offers, not what the credential may do.
- A 4xx (except 408) or a 501 is a final refusal: `WriteRefused`, with the status and the service's own message. The table is unchanged and the statement's files are removed.
- A 404 or 409 is only reported as "not found", "already exists" or a lost race once the catalog confirms it. Otherwise the service's message is shown.
- A 401 or 403 from storage is a `WriteRefused` naming the bucket. `DROP TABLE` does not touch storage, so a read-only bucket does not prevent it.

`CREATE SCHEMA ws.ns`, `CREATE TABLE ws.ns.t (...)` and `INSERT INTO ws.ns.t SELECT ...` (`opteryx_iceberg/writes.py`):

- Every file is written by rugo: Parquet data files (with the Iceberg field-ids in their schema) under `<table>/data/`, and the Avro manifest and manifest list. The catalog is asked only to create the namespace or table, and for one commit per INSERT.
- An INSERT is an Iceberg fast append: one new manifest of ADDED entries, plus the parent snapshot's manifests carried over. The commit asserts `main` still points at the parent, so a concurrent commit fails the INSERT (`ConcurrentModificationError`), never overwrites.
- A table is written in its own format version, 2 or 3. On a version 3 table every write keeps row lineage: the snapshot claims its rows' ids from the table's `next-row-id`, and the first write after an upgrade from version 2 gives the existing rows theirs. pyiceberg cannot write version 3 metadata, so in a SQL, Hive or Glue catalog a version 3 table is refused.
- Created tables are format-version 2, unpartitioned, unsorted, default properties. Types: BOOLEAN, INTEGER, BIGINT, REAL, DOUBLE, DATE, microsecond TIMESTAMP, VARCHAR, VARBINARY, UUID, DECIMAL(p ≤ 18); anything else is refused at CREATE TABLE.
- Bounds are written for numeric, date, timestamp and decimal columns. String, binary and UUID columns get null and value counts but no bounds: the engine's string statistic is an 8-byte prefix key, from which a valid upper bound cannot be rebuilt.
- Writes go to local files directly and to S3/GCS through opteryx-catalog's FileIO, built with opteryx-core's endpoint and credentials, under the same identity check as reads.
- `CREATE TABLE ... AS SELECT` is a staged create: the catalog says where the table will be, the files are written there, and one commit creates the table with its first snapshot. The table appears with its rows or not at all.
- `CREATE OR REPLACE TABLE ... AS SELECT` is one `overwrite` snapshot: the new files as ADDED entries, the old ones as DELETED entries. The table keeps its schema, so the SELECT must produce the same column names **and types**; a different type is refused before the commit.
- `TRUNCATE` is one `delete` snapshot. An empty table is left as it is.
- `DELETE`, `UPDATE` and `MERGE` are one snapshot each. Removed rows are recorded in deletion vectors, at most one per data file, and an update's new rows are written as new data files. No data file is rewritten; one with no row left is taken out of the table.
- **The first `DELETE`, `UPDATE` or `MERGE` that removes a row upgrades a format-version 2 table to version 3, and that cannot be undone**: Iceberg has no downgrade, and every other engine that uses the table must then be able to read version 3. `CREATE TABLE` makes version 2 tables, and `INSERT`, `CREATE OR REPLACE`, `TRUNCATE` and a `MERGE` that only inserts leave the version alone. The upgrade is part of the statement's own commit, so a statement that fails, or matches no row, leaves the table at version 2. Snapshots from before it still read.
- `DELETE`, `UPDATE` and `MERGE` need a REST catalog: pyiceberg cannot write version 3, so in a SQL, Hive or Glue catalog they are refused.
- An `UPDATE` or a `MERGE` gives the rows it writes new row ids, rather than carrying over the ids they had.
- A `DELETE`, `UPDATE` or `MERGE` fails as a lost race, changing nothing, when any commit since it read the table did more than add rows or rewrite files, or removed one of its data files. A `MERGE` also fails when rows were added, because Iceberg records an insert-only `MERGE` as an append and it may have inserted the same rows. Run it again.
- `OPTIMIZE TABLE` is one `replace` snapshot: small data files become fewer, larger ones, without the rows that had been deleted, and the deletion vectors and position delete files that no remaining data file needs leave the table. The manifests it touches become one. The table keeps its format version. An Iceberg manifest does not record how large a file is in memory, which is what decides whether it is small, so each file's footer is read to work it out. Files of about 500 MB and more in memory are merged in the table's Iceberg sort order, as far as that order names plain columns (`id`, not `day(ts)`) and always ascending; smaller ones are only joined together until they reach that size.
- On a version 3 table the rows keep their row ids and the sequence number of the commit that last changed them: the files written hold both, as the columns `_row_id` and `_last_updated_sequence_number`.
- An `OPTIMIZE` fails as a lost race, changing nothing, when another commit removed one of the files it read or deleted rows from one. Rows added meanwhile, and changes to its other files, are no obstacle. So does an `OPTIMIZE`, `DELETE`, `UPDATE` or `MERGE` when a column it read was dropped, renamed or changed while it ran.
- No replace, truncate or `OPTIMIZE` deletes a data file, so earlier snapshots still read. Replaced files accumulate until their snapshots expire: see [Expiring snapshots](#expiring-snapshots).
- `DROP TABLE` does not request a purge: the table leaves the catalog and its files stay in storage, unless the catalog removes them by its own policy. `DROP SCHEMA` is refused while the namespace holds anything.
- When a commit's outcome is unknown (a 5xx other than 501, a 408, a timeout, a dropped connection), the table is re-read: if it holds the new snapshot, the statement succeeded. Otherwise the statement fails and **no file is deleted**, because the commit may still have landed.
- Refused by name: replacing or changing the rows of a table that has an earlier partition spec or equality delete files, replacing or truncating one that has position delete files, partitioned tables, nested columns, encrypted tables, columns with a `write-default`, version 1 tables, and tables setting `write.data.path`, object-storage layout, or a non-Parquet `write.format.default`.

### Changing a table

`ALTER TABLE` changes the catalog's metadata in one commit. No file is written, and no snapshot is made.

- `ADD COLUMN`, `DROP COLUMN`, `RENAME COLUMN` and `ALTER COLUMN ... TYPE`. A column is known by its Iceberg field id, never by its name: a renamed column keeps its rows, and a column given a dropped one's name does not get the old one's values. Rows written before a column was added read as NULL in it.
- `ADD COLUMN ... DEFAULT <value>` is refused: add the column, then `UPDATE` the table. The types are those of `CREATE TABLE`.
- A type can only be widened, from INT32 to INT64 or from FLOAT32 to FLOAT64.
- A column that the table's partitioning, sort order or identifier uses cannot be dropped, nor can the last one.
- A query reads the table with its columns as they are now, whichever engine changed them. `VERSION AS OF` reads a snapshot with the columns it was written with.
- `CLUSTER BY (a, b)` sets the table's Iceberg sort order, which `OPTIMIZE` sorts by. Files already written stay as they are.
- If another commit gets in first, the change is worked out again on what that commit left.
- `RENAME TO` changes the catalog's name for the table, in the same schema or another. **The files stay where they were**, so a catalog that gives each table a location made from its name may then refuse a new table under the old name (Polaris does). A materialized view, and a table with triggers, cannot be renamed. Views and queries that use the old name are not changed.

### Copying from another workspace

`INSERT ... SELECT` and `CREATE TABLE ... AS SELECT` can read another workspace's tables if that workspace allows it: `ALTER WORKSPACE <source> SET egress_protection TO OFF`, and protection is on unless it is turned off. The setting is read through this workspace's own Opteryx catalog entry, so a copy is refused where there is no such entry.

### Embedding indexes

`CREATE EMBEDDING INDEX name_vec ON t (name)` adds a column that Opteryx fills with a vector of `name` on every write, and that `MATCH` and `COSINE_SIMILARITY` search by. Iceberg has no vector type before format version 4, which is not finished. So:

- The column is stored as a **list of 32-bit floats**, which other engines read as an ordinary list. The table property `opteryx.embedding` records the column's field id, its source's, the number of dimensions and the embedder. In Opteryx the column is a `VECTOR(n)`, and `SELECT *` leaves it out.
- Opteryx holds 16-bit floats, which 32-bit ones store exactly. A vector another engine wrote is rounded to 16 bits when it is read. One with the wrong number of dimensions, a null element, or a value that is not a finite 16-bit float fails the query.
- Rows that were there before the index, or that another engine wrote without a vector, have none until an `UPDATE` sets their source column.
- **Another engine that changes the source text leaves the old vector beside it**, unless it changes that too. `OPTIMIZE` keeps vectors as they are.
- The source column cannot be dropped, and the index's column goes only by `DROP EMBEDDING INDEX`. After that, `VERSION AS OF` an earlier snapshot shows it as the list of floats it is stored as.
- `INSERT INTO t SELECT ... FROM s` over the whole of a table `s` that has an index on the same text, made by the same embedder, copies its vectors and embeds only text that has none. That is how an indexed table moves to Iceberg: create the table and its index, then insert. It holds every vector in memory: about 7 GB at the peak for 456,000 of 1,024 dimensions.
- One index to a table, on Parquet data files only. `CREATE TEXT INDEX` is refused.

### Tasks, triggers and materialized views

An Iceberg catalog has nowhere to keep these, so their definitions, like views and property graphs, are in the workspace's own Opteryx catalog entry; a materialized view's rows are an ordinary Iceberg table. `CREATE MATERIALIZED VIEW`, `CREATE TASK` and `CREATE TRIGGER` are refused where there is no such entry.

- **Only commits made through Opteryx fire triggers.** A commit by Spark or any other engine fires nothing, because nothing watches the catalog for one. Its rows are in the next run that something else fires. For a table other engines write to, use a scheduled task that does not take a window: a windowed schedule runs only when Opteryx has committed to the table since the last run.
- `OPTIMIZE` and a statement that changes no row fire nothing.
- `:parent_version` and `:current_version` are Iceberg snapshot ids. Use them in `VERSION AS OF`, and do not compare them with each other or with a time: the ids are random, where Opteryx's own are milliseconds. Which version is later is decided by sequence number.
- A first window has no earlier version. `:parent_version` is then 1, as it is over Opteryx's own tables, and `VERSION AS OF :parent_version` fails. Make a commit trigger once the table has a commit; a windowed schedule or signal needs a statement that reads only `:current_version`.
- A run whose window starts at an expired snapshot fails and names the snapshot. The task's window stays where it was, so later runs fail too until the task no longer needs that snapshot: drop it and create it again.
- A table dropped and created again under the same name starts a new window, and needs its triggers made again.
- Another engine can drop a materialized view's table. The view is then still defined, and `DROP MATERIALIZED VIEW` removes it.

### Expiring snapshots

Off unless the metastore is given `expire_snapshots=True` with `access="read_write"`. Then each `OPTIMIZE TABLE`, including one that finds nothing to merge, also removes the table's expired snapshots and deletes the files only they used. **This cannot be undone**: an expired snapshot can no longer be queried.

- **What expires** is the Iceberg spec's rule, with the table's own `history.expire.max-snapshot-age-ms`, `history.expire.min-snapshots-to-keep` and `history.expire.max-ref-age-ms`, and each branch's and tag's own settings. Where a table sets none, snapshots over 5 days old go. The current snapshot always stays, and so does every snapshot a remaining tag or branch names. No snapshot under a day old goes, whatever the settings say.
- **What is deleted** is what the expired snapshots used and no remaining one does. Files no snapshot ever used are not looked for.
- Files go only after the catalog has committed the removal and been read again. If a manifest cannot be read or the commit fails, no file is deleted. If another commit gets in first, nothing is removed until the next `OPTIMIZE`. A file that could not be deleted is reported, and stays in storage unused.
- A table with `gc.enabled` set to `false` is left alone.

## Local development

Sibling `opteryx-catalog`/`opteryx-core` checkouts are referenced via `sys.path` insertion in test files (see `tests/`), never `pip install -e` - see those repos' own conventions.

## Testing

```bash
python -m pytest tests/ -v
```

Tests run against pyiceberg's own local `SqlCatalog` (SQLite metadata + local-disk `FileIO`), and against a REST catalog served from one on 127.0.0.1 (`tests/_rest_service.py`) — no Docker required. `tests/test_rest.py` compares the REST client's requests with the ones pyiceberg's sends, and checks that a REST read and write never import pyiceberg.

### Spark (by hand, before a release)

`scripts/spark_row_changes/run.sh <work directory>` checks that Spark agrees with what `DELETE`, `UPDATE` and `MERGE` leave behind: Spark writes tables with version 2 position deletes, Opteryx changes them, Spark reads them back and deletes more, and Opteryx reads that. It needs Docker and downloads about 850 MB the first time.

### Lakekeeper (REST catalog over S3, in CI)

Four modules read through a real Iceberg REST catalog — [Lakekeeper](https://docs.lakekeeper.io), backed by Postgres and Silo (S3) — started by `scripts/lakekeeper.sh`:

- `tests/test_lakekeeper_rest.py`: a basic two-commit table — rows, filters, `information_schema`, time travel, `SHOW SNAPSHOTS` — and that manifests are read through opteryx-core.
- `tests/test_lakekeeper_queries.py`: a query battery. opteryx-core's planets, satellites, missions, TPC-H sf0.01, TPC-DS sf0.01 and `clickbench_tiny` data is loaded into Lakekeeper. Handwritten queries plus core's 22 TPC-H, 99 TPC-DS and 43 ClickBench queries must each give the same outcome as the same query over the original parquet on local disk: the same rows, or the same error. `OPTERYX_CORE_ROOT` names the opteryx-core checkout the data and SQL come from.
- `tests/test_lakekeeper_surface.py`: table shapes and metadata — a partitioned table (identity and day transforms), schema evolution, a copy-on-write delete, a tag, `TIMESTAMP AS OF`, several namespaces, the refusal for a missing table, a nested (list) column, and that data files take the native parquet scan.
- `tests/test_lakekeeper_refusals.py`: the identity check against a catalog that trips it — a warehouse serving a different S3 endpoint string, and one vending STS credentials. Both reads must be refused with the cause named.

CI runs all four as the `lakekeeper` job, and opteryx-core's regression suite runs them against its own build. Locally they need Docker and skip without the stack:

```bash
set -a; source scripts/lakekeeper.env; set +a
scripts/lakekeeper.sh up
OPTERYX_CORE_ROOT=../opteryx-core python -m pytest tests/test_lakekeeper_*.py -v
scripts/lakekeeper.sh down
```

The read tests run against two warehouses: one with STS and remote signing off (Lakekeeper serves only the S3 endpoint) and one on Lakekeeper's default (remote signing on, which also serves `py-io-impl: FsspecFileIO`). The other two warehouses exist for the refusal tests. Test tables' files are always written with pyiceberg's `PyArrowFileIO` and the stack's static key; commits still go through Lakekeeper. Writing through what the default warehouse serves (`FsspecFileIO` behind the remote signer) was intermittently refused by S3. Partitioned writes need `pyiceberg-core`, which the `test` extra includes. See the script header for why the stack runs on the host network.

### Real REST-catalog interop check

Snowflake Open Catalog is closed to new signups as of 2026 (Snowflake now points new customers at Horizon Catalog, which needs a full paid-account trial). Instead, real wire-protocol compatibility is verified against **Google Lakehouse for Apache Iceberg (BigLake)**, reusing the existing `mabeldev` GCP project:

- Catalog: `projects/mabeldev/catalogs/opteryx-iceberg-tier1-test` (type `biglake`, credential-mode `end-user`), storing data under `gs://tarchia/iceberg-tier1-test`.
- Verified manually (not in CI - needs a live GCP access token): `dataset_exists`, `load_dataset`, `schema()` type mapping, `scan()` including real Iceberg bounds-byte decoding (`min_values`/`max_values`/`field_ids`), and `get_relation` for both hit and miss, all through `opteryx_iceberg.IcebergMetastore` against a table (`interop_ns.people`) written independently via plain `pyiceberg.catalog.rest.RestCatalog`.
- Connecting needed `GOOGLE_APPLICATION_CREDENTIALS` set in-process (not just `gcloud auth activate-service-account`) — at the time metadata was read through `PyArrowFileIO`, whose GCS backend otherwise hung trying to reach the GCE metadata server for ADC. Metadata now reads through opteryx-core's GCS client; this check has not been re-run since. Warehouse URI format is `bl://projects/<project>/catalogs/<catalog>` (not a bare `projects/...` path).
- This catalog/table is being kept around (not torn down) for reuse in future Tier 1/Tier 2 verification.
