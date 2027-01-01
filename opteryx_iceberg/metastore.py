"""IcebergMetastore: an Iceberg catalog (REST/SQL/Hive/Glue, whichever
`catalog_type` selects) as an opteryx_catalog Metastore.

Tier 1 reads; Tier 2 writes CREATE / DROP SCHEMA, CREATE TABLE [AS SELECT],
INSERT INTO ... SELECT, CREATE OR REPLACE TABLE ... AS SELECT, TRUNCATE and DROP
TABLE (opteryx_iceberg.writes). Registered per-workspace via the existing
`opteryx.connectors.register_workspace(prefix, OpteryxConnector,
catalog=IcebergMetastore, workspace=..., **iceberg_properties)` seam - no new
routing mechanism needed.

Duck-type surface: OpteryxConnector calls a wider set of catalog methods than
the formal `Metastore` ABC (see opteryx-core/opteryx/connectors/
opteryx_connector.py). `load_dataset`, `get_relation`, `dataset_exists`,
and `list_datasets` are implemented for real, since they sit on the plain-SELECT
read path; `load_view` finds nothing. `create_collection`, `drop_collection`,
`create_dataset`, `create_dataset_with_files` and `drop_dataset` are
implemented; RENAME raises NotImplementedError. Views, tasks,
triggers and the definitions of materialized views are kept by the workspace's own
Opteryx catalog entry, and opteryx-core reads and writes them there.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from urllib.parse import urlsplit

from opteryx_catalog.catalog.metastore import Metastore
from opteryx_catalog.exceptions import DatasetNotFound
from opteryx_catalog.exceptions import TagNotFound
from opteryx_catalog.exceptions import ViewNotFound

from opteryx_iceberg.access import CREATE_NAMESPACE
from opteryx_iceberg.access import CREATE_TABLE
from opteryx_iceberg.access import DROP_NAMESPACE
from opteryx_iceberg.access import DROP_TABLE
from opteryx_iceberg.access import READ
from opteryx_iceberg.access import READ_WRITE
from opteryx_iceberg.access import RENAME_TABLE
from opteryx_iceberg.access import UPDATE_TABLE
from opteryx_iceberg.access import WriteAccess
from opteryx_iceberg.access import check_access
from opteryx_iceberg.access import is_final
from opteryx_iceberg.aws import signing_service
from opteryx_iceberg.dataset import IcebergDataset
from opteryx_iceberg.embeddings import embedding_column
from opteryx_iceberg.errors import NamespaceAlreadyExists
from opteryx_iceberg.errors import NamespaceNotEmpty
from opteryx_iceberg.errors import NoSuchNamespace
from opteryx_iceberg.errors import NoSuchTable
from opteryx_iceberg.errors import TableAlreadyExists
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import IcebergFileIO
from opteryx_iceberg.fileio import TenantLocations
from opteryx_iceberg.fileio import s3_filesystem
from opteryx_iceberg.google_account import WorkspaceGcs
from opteryx_iceberg.metadata import TAG
from opteryx_iceberg.rest import RestCatalog

# The catalog properties IcebergMetastore accepts - everything a workspace's
# catalog binding can carry, decided from what the hosted product offers
# (control.opteryx's catalog-kinds descriptor and the "Connecting an Iceberg
# Catalog" guide): a REST catalog's address and warehouse, a stored bearer
# token or OAuth2 client credential, Polaris' scope and token endpoint, two
# documented headers, Google auth to BigLake, and the customer's AWS key for Glue or
# S3 Tables (opteryx_iceberg.aws). Anything else is REFUSED,
# never dropped: a REST client sends ambient credentials to whatever `uri` says
# (`auth.type`, `rest.sigv4-enabled`) and reads local files (`ssl`), and pyiceberg
# imports and calls classes named in its config (`py-*-impl`).
TENANT_PROPERTIES = frozenset(
    {"uri", "warehouse", "token", "credential", "scope", "oauth2-server-uri", "auth", "aws"}
)
# Header names are case-insensitive, so a `header.<Name>` key is compared lowercased.
TENANT_HEADERS = frozenset({"header.x-iceberg-access-delegation", "header.x-goog-user-project"})
# Google credentials go to this address and nowhere else. A string prefix,
# not a parsed hostname, so no URL-parser differential can move the token.
GOOGLE_AUTH_URI_PREFIX = "https://biglake.googleapis.com/"


def _require_https(name: str, value: str) -> None:
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"opteryx-iceberg: {name!r} must be an https:// address with a host.")


def check_tenant_properties(catalog_type: str, properties: dict) -> None:
    """Raise ValueError unless `properties` are a catalog binding IcebergMetastore accepts.

    Exposed so a binding WRITER can refuse a config before storing it; the
    metastore runs it again on every construction regardless. `access` is refused: it
    is an argument of the metastore, taken from the workspace's `writes` property, and
    a second copy in the binding could disagree with it. So is `google_service_account`,
    which Opteryx records for the workspace.
    """
    if "access" in properties:
        raise ValueError(
            "opteryx-iceberg: 'access' is not a catalog property. Writes are allowed or "
            "refused with ALTER WORKSPACE <workspace> SET writes TO ON|OFF."
        )
    if "google_service_account" in properties:
        raise ValueError(
            "opteryx-iceberg: 'google_service_account' is not a catalog property. Opteryx "
            "makes each workspace's account and keeps it with the workspace."
        )
    if catalog_type != "rest":
        raise ValueError(
            f"opteryx-iceberg: catalog type {catalog_type!r} is not supported - only 'rest'."
        )
    refused = sorted(
        key for key in properties if key not in TENANT_PROPERTIES and key.lower() not in TENANT_HEADERS
    )
    if refused:
        raise ValueError(
            f"opteryx-iceberg: catalog properties {refused} are not allowed "
            f"(allowed: {sorted(TENANT_PROPERTIES | TENANT_HEADERS)})."
        )
    if "uri" not in properties:
        raise ValueError("opteryx-iceberg: a REST catalog binding needs a 'uri'.")
    _require_https("uri", properties["uri"])
    if "oauth2-server-uri" in properties:
        _require_https("oauth2-server-uri", properties["oauth2-server-uri"])
    if "aws" in properties:
        signing_service(properties)
    if "auth" in properties:
        auth = properties["auth"]
        if not ({"type"} <= set(auth) <= {"type", "google"}) or auth["type"] != "google":
            raise ValueError(
                'opteryx-iceberg: the only supported auth is {"type": "google", '
                '"google": {"scopes": [...]}}.'
            )
        if "google" in auth and set(auth["google"]) - {"scopes"}:
            raise ValueError("opteryx-iceberg: Google auth accepts only 'scopes'.")
        if not str(properties["uri"]).startswith(GOOGLE_AUTH_URI_PREFIX):
            raise ValueError(
                f"opteryx-iceberg: Google auth is only sent to {GOOGLE_AUTH_URI_PREFIX} - "
                "no other catalog is given a Google identity."
            )


class IcebergMetastore(Metastore):
    """An Iceberg catalog as an opteryx_catalog Metastore, for configuration a
    TENANT supplies - a workspace's catalog binding. Properties are checked
    against `check_tenant_properties` before the catalog client sees them.

    `UnrestrictedIcebergMetastore` is the same class without that check, for
    configuration only the deployment's operator can write.
    """

    # The workspace's opteryx catalog entry holds only a LISTING of each
    # Iceberg table (name and columns, no snapshot, no files); the table itself
    # is read from Iceberg. Declared explicitly rather than inherited - see
    # `Metastore.serves_catalog_records`.
    serves_catalog_records: bool = False

    # Where a catalog may say its files are. A tenant's may name only
    # `TenantLocations` (opteryx_iceberg.fileio), and none is opened with Opteryx's own
    # identity.
    _locations = TenantLocations

    def __init__(
        self,
        workspace: str,
        catalog_type: str = "rest",
        access: str = READ,
        expire_snapshots: bool = False,
        google_service_account: str | None = None,
        **properties,
    ):
        """`google_service_account` is the email of the account Opteryx made for this
        workspace alone. Whoever resolves the workspace must pass it, None included, from
        where it was recorded and never from the binding's config."""
        check_tenant_properties(catalog_type, properties)
        self._open(
            workspace, catalog_type, access, properties, expire_snapshots, google_service_account
        )

    def _open(
        self,
        workspace: str,
        catalog_type: str,
        access: str,
        properties: dict,
        expire_snapshots: bool,
        google_account: str | None = None,
    ) -> None:
        """
        Args:
            workspace: the Opteryx workspace prefix this instance was
                registered under (via `register_workspace` or a workspace
                resolver). Passed straight through as pyiceberg's catalog
                *name*: `load_catalog(workspace, ...)`.

                A REST catalog has no use for a name, and for Hive/Glue it is
                a local label. For `catalog_type="sql"` it is
                part of the data: pyiceberg's `SqlCatalog` stores its name
                in the `catalog_name` column of its metadata tables and
                filters every lookup on it, so tables written under a
                different catalog name are invisible here - `load_dataset`
                gets `NoSuchTableError` and raises a bare `DatasetNotFound`,
                indistinguishable from the table never having existed.
                Whoever wrote a SQL catalog must therefore have used the
                same catalog name as the Opteryx workspace prefix it is
                registered under.
            catalog_type: "rest", or a type pyiceberg has ("sql", "hive",
                "glue", ...). Only "rest" passes `check_tenant_properties`.
            access: "read" (the default) or "read_write". Read-only refuses
                every write before anything is asked of the catalog
                (opteryx_iceberg.access).
            expire_snapshots: whether OPTIMIZE also removes a table's expired
                snapshots and deletes their files (opteryx_iceberg.expiration).
                Only True does, and only with access="read_write".
            properties: the catalog's own (e.g. `uri`, `warehouse`,
                `token`, `credential`, `auth={...}`), which IcebergMetastore
                has already checked. Values may be nested - pyiceberg's own
                config shapes, such as
                `auth={"type": "google", "google": {"scopes": [...]}}`, are
                used directly. A REST catalog is built as
                `opteryx_iceberg.rest.RestCatalog`: what its server serves cannot
                reconfigure the client or name the table FileIO.

        This class used to accept flat `auth_type`/`google_auth_scopes`
        kwargs and rebuild pyiceberg's nested `auth` dict internally,
        because opteryx-core's connector cache hashed registration kwargs
        and a dict value broke it. That cache is now keyed by workspace
        name (opteryx-core's resolution-first connector layer), nothing
        hashes config any more, and the flattening is retired - the guard
        below turns a stale flat-style config into a clear error instead
        of silently unauthenticated requests.
        """
        for retired in ("auth_type", "google_auth_scopes"):
            if retired in properties:
                raise ValueError(
                    f"opteryx-iceberg: {retired!r} is retired - pass the "
                    'nested form instead, e.g. auth={"type": "google", "google": '
                    '{"scopes": ["https://www.googleapis.com/auth/cloud-platform"]}}.'
                )
        # Iceberg metadata files (manifest lists, manifests, metadata.json) are
        # ALWAYS read through opteryx-core's storage clients - one GET each, no
        # HEAD, warm connections, and the identity check in
        # opteryx_iceberg.fileio - never through another FileIO, so a caller's
        # `py-io-impl` is refused rather than silently ignored.
        if "py-io-impl" in properties:
            raise ValueError(
                "opteryx-iceberg reads all Iceberg metadata through opteryx-core; "
                f"'py-io-impl' is not configurable (got {properties['py-io-impl']!r})."
            )
        self.workspace = workspace
        check_access(access)
        if catalog_type == "rest":
            # A tenant's address is reached only as a public https host (egress): any
            # catalog is a tenant's but one whose locations are unrestricted.
            tenant = self._locations is not AnyLocation
            self._catalog = RestCatalog(properties, tenant, google_account=google_account)
        else:
            try:
                from opteryx_iceberg.pyiceberg_catalog import PyIcebergCatalog
            except ModuleNotFoundError as err:
                raise ModuleNotFoundError(
                    f"Iceberg catalog type {catalog_type!r} needs pyiceberg: "
                    "pip install 'opteryx-iceberg[pyiceberg]'"
                ) from err
            self._catalog = PyIcebergCatalog.load(workspace, catalog_type, properties)
        self._aws = properties.get("aws")
        self._access = WriteAccess(workspace, access, self._catalog, self._aws is not None)
        # Who files are read for, in caches every workspace shares. It lasts as long as the
        # binding, so what an older credential read is not served to a newer one.
        self._reader = object()
        self._google = (
            None if google_account is None else WorkspaceGcs(google_account, access == READ_WRITE)
        )
        self.io = IcebergFileIO(properties, self._locations(), google=self._google)
        self.expires_on_optimize = expire_snapshots is True and access == READ_WRITE

    def require_writes(self) -> None:
        """Raise `ReadOnlyConnectorError` if this workspace is read-only. opteryx-core
        asks while it plans a write, so the statement's query is never run."""
        self._access.require()

    def load_dataset(self, identifier: str, load_history: bool = False) -> IcebergDataset:
        table = self._load_table(identifier)
        # `table.properties` include what the catalog SERVES for that table (a REST
        # load-table `config`, storage credentials). They are what the identity
        # check needs, and the credential the files are read with; which FileIO reads
        # the files is never theirs to choose.
        return IcebergDataset(identifier, table, self._table_io(table), self._access)

    def _table_io(self, table) -> IcebergFileIO:
        def load():
            return table.catalog.load_table(table.identifier)

        locations = self._locations()
        s3 = None
        if not locations.as_opteryx:
            s3 = s3_filesystem(self._aws, table.vended, lambda: load().vended)
        # A table is on one store: with an S3 key for it, it is not on Google's.
        google = self._google if s3 is None else None
        return IcebergFileIO(
            table.properties, locations, self._reader, lambda: load().properties, s3, google
        )

    def load_view(self, identifier: str):
        # Iceberg's own views are not read, and Opteryx's are in the workspace's own
        # catalog entry. "Not found" is what a check that a name is free needs to hear.
        raise ViewNotFound(f"View not found: {identifier}")

    def property_graph_exists(self, identifier) -> bool:
        # Property graphs are native-catalog objects; an Iceberg catalog holds none.
        return False

    def get_relation(self, identifier: str):
        """Single-round-trip relation resolution used during query binding.

        Returns ("dataset", IcebergDataset), or (None, None) - never raises,
        this is called unguarded on the plain-SELECT binding path.
        """
        try:
            return "dataset", self.load_dataset(identifier)
        except DatasetNotFound:
            return None, None

    def dataset_exists(self, identifier: str) -> bool:
        return self._catalog.table_exists(self._to_iceberg_identifier(identifier))

    def collection_exists(self, namespace: str) -> bool:
        return self._catalog.namespace_exists(self._to_iceberg_namespace(namespace))

    def list_datasets(self, namespace: str) -> Iterable[str]:
        """Table names within `namespace`, BARE - not namespace-qualified.

        This matches the native catalog, which returns the dataset document's
        own id (`OpteryxCatalog.list_datasets` -> `doc.id`), and it is what
        information_schema requires: it pairs each name with the collection it
        asked for (`table_schema=collection, table_name=name`), so a qualified
        name here becomes `ns.ns.t` and every lookup built from it fails with
        DatasetNotFound.

        The catalog returns the FULL identifier tuple ("ns", "t") - the namespace
        is the leading part and the table name is the last element, nested
        namespaces included (("a", "b", "t") is table "t" in namespace "a.b").
        """
        tables = self._catalog.list_tables(self._to_iceberg_namespace(namespace))
        return [identifier[-1] for identifier in tables]

    # ------------------------------------------------------------------
    # information_schema's listing surface.
    #
    # opteryx-core's information_schema walks a catalog with six methods:
    # list_collections -> list_datasets -> list_views / list_triggers, plus
    # load_dataset / load_view. Only the first three are answerable from an
    # Iceberg catalog; without them `SELECT ... FROM <ws>.information_schema.
    # tables` died on AttributeError rather than on anything a user could act
    # on.
    #
    # `list_views` and `list_triggers` return EMPTY rather than raising, and
    # that is a real answer, not a stub: an Iceberg catalog has no triggers at
    # all (they are an opteryx concept), and Tier 1 does not read the Iceberg
    # view spec, so there are none of either to report. Raising would take
    # information_schema down over a table listing that is otherwise correct -
    # the datasets are the part anyone is asking for.
    # ------------------------------------------------------------------

    def list_collections(self) -> Iterable[str]:
        """Namespaces, dotted, matching the shape `list_datasets` takes back.

        The catalog hands back tuples ("ns",) / ("a", "b") for nested
        namespaces; opteryx speaks one dotted string.
        """
        return [".".join(namespace) for namespace in self._catalog.list_namespaces()]

    def list_views(self, namespace: str) -> Iterable[str]:
        """Always empty - Tier 1 does not read the Iceberg view spec.

        See the section comment above for why this is empty rather than
        NotImplementedError.
        """
        return []

    def list_triggers(self, identifier: str) -> Iterable[str]:
        """Always empty - triggers are an opteryx concept with no Iceberg
        equivalent, so there is nothing an Iceberg catalog could report. A
        table's triggers are in the workspace's own Opteryx catalog entry."""
        return []

    def list_vector_indexes(self, identifier: str) -> list[dict]:
        """Always empty - a vector index is an opteryx concept with no Iceberg
        equivalent. An engine that has vector indexes (0.10.0 through at least
        0.10.8) asks every catalog for a table's indexes on each INSERT
        (`OpteryxConnector._sync_index_files`), so this has to answer for as
        long as the opteryx-core floor admits one."""
        return []

    # ------------------------------------------------------------------
    # Tags.
    #
    # An Iceberg table keeps its tags in `metadata.refs` - the same map that
    # holds its branches - so both methods below are answered from table
    # metadata already fetched by `load_table`, with no extra round trip
    # beyond that load.
    #
    # BRANCHES ARE DELIBERATELY EXCLUDED. the `tags` column of `SHOW SNAPSHOTS`
    # answers "why is this snapshot still here", and opteryx has no branch
    # concept to show one under; every Iceberg table also carries a `main`
    # branch, which would otherwise appear as a tag on one row of every
    # listing and read as something a user could time travel to by name.
    # ------------------------------------------------------------------

    def list_tags(self, identifier: str) -> list[dict]:
        """Every tag on a table, as the plain dicts opteryx-core expects.

        Same shape as `OpteryxCatalog.list_tags` - `name` and `snapshot-id`,
        ordered by name - because `OpteryxConnector._snapshot_rows` groups on
        `tag["snapshot-id"]` and prints `tag["name"]` without knowing which
        catalog produced them.

        Iceberg carries no per-tag creation time or author, so those keys are
        absent rather than filled with a placeholder: a caller reading them
        off a native-catalog tag would get a real value and here would get an
        invention.
        """
        refs = self._load_table(identifier).metadata.refs
        return sorted(
            (
                {"name": name, "snapshot-id": ref.snapshot_id}
                for name, ref in refs.items()
                if ref.kind == TAG
            ),
            key=lambda tag: tag["name"],
        )

    def resolve_tag(self, identifier: str, name: str) -> int:
        """The snapshot id a tag names, or TagNotFound.

        Matched EXACTLY as spelled. The native catalog lowercases tag names on
        the way in, so `MyTag` and `mytag` are one tag there; an Iceberg ref
        name is whatever the engine that wrote it stored, case included, and
        is not opteryx's to normalize - lowercasing here would fail to
        resolve a `Q1_2025` tag that plainly exists and is listed by
        `SHOW SNAPSHOTS`.

        A branch is not resolvable by this path (see the section comment), so
        a branch name raises TagNotFound like any other name that is not a
        tag: opteryx has no way to express "read this branch", and silently
        answering with a branch head would be a different question answered.
        """
        ref = self._load_table(identifier).metadata.refs.get(name)
        if ref is None or ref.kind != TAG:
            raise TagNotFound(f"Tag not found: {name} on {identifier}")
        return ref.snapshot_id

    def _load_table(self, identifier: str):
        """`load_table`, with the catalog's misses translated at the boundary.

        The same translation `load_dataset` performs - kept in one place so a
        tag lookup against a table that does not exist reports the missing
        TABLE rather than this package's own exception type.
        """
        try:
            return self._catalog.load_table(self._to_iceberg_identifier(identifier))
        except (NoSuchTable, NoSuchNamespace) as exc:
            raise DatasetNotFound(identifier) from exc

    def create_dataset(self, identifier: str, schema, properties=None, author=None, location=None):
        """CREATE TABLE: a format-version 2 (`NEW_TABLE_VERSION`), unpartitioned, unsorted Iceberg
        table with default properties (opteryx_iceberg.writes). Iceberg records
        no author. A `location` belongs to a CTAS, which creates its table through
        `create_dataset_with_files`, so it is refused here rather than ignored."""
        from opteryx_iceberg.writes import NEW_TABLE_VERSION
        from opteryx_iceberg.writes import iceberg_schema

        self._access.require(CREATE_TABLE)
        if location is not None:
            raise NotImplementedError(
                "opteryx-iceberg create_dataset does not take a location - the catalog chooses it."
            )
        if properties:
            raise NotImplementedError(
                f"opteryx-iceberg creates tables with default properties only (got {properties!r})."
            )
        if schema is None:
            raise ValueError(f"opteryx-iceberg: CREATE TABLE {identifier} needs a schema.")
        if embedding_column(schema) is not None:
            raise NotImplementedError(
                "opteryx-iceberg create_dataset does not take an embedding column - "
                "declare_embedding_column adds one, with its embedder."
            )
        with self._creating(identifier):
            self._catalog.create_table(
                self._to_iceberg_identifier(identifier),
                schema=iceberg_schema(schema),
                properties={"format-version": str(NEW_TABLE_VERSION)},
            )
        return self.load_dataset(identifier)

    @contextmanager
    def _creating(self, identifier: str):
        """Around a call that creates `identifier`. "Already exists" and "no such
        namespace" are believed only once the catalog confirms them: a service may
        give either answer for a write it refuses, and then its own message is shown."""
        from opteryx_catalog.exceptions import CollectionNotFound
        from opteryx_catalog.exceptions import DatasetAlreadyExists

        from opteryx_iceberg.writes import table_is_there

        namespace = identifier.rpartition(".")[0]
        with self._access.refusals_explained():
            try:
                yield
            except TableAlreadyExists as exc:
                if not table_is_there(self._catalog, self._to_iceberg_identifier(identifier)):
                    raise
                raise DatasetAlreadyExists(f"Dataset already exists: {identifier}") from exc
            except NoSuchNamespace as exc:
                if self.collection_exists(namespace):
                    raise
                raise CollectionNotFound(f"Collection not found: {namespace}") from exc

    def open_pending_data_file_writer(
        self,
        identifier: str,
        schema,
        sorted_by: str | None = None,
        sorted_descending: bool = False,
        write_options: dict | None = None,
        statistics: bool = True,
        location: str | None = None,
    ):
        """One data file of a CREATE TABLE ... AS SELECT, whose table does not exist
        yet. The catalog stages the create, which says where the table will be and
        creates nothing; the writer reports that as `.location`, and the engine
        passes it back for each later file and to `create_dataset_with_files`."""
        from opteryx_catalog.exceptions import DatasetAlreadyExists

        from opteryx_iceberg.writes import StagedLocation
        from opteryx_iceberg.writes import open_data_file_writer

        self._access.require(CREATE_TABLE, UPDATE_TABLE)
        if self.dataset_exists(identifier):
            raise DatasetAlreadyExists(f"Dataset already exists: {identifier}")
        table = self._stage_create(identifier, schema, location)
        writer = open_data_file_writer(
            table,
            self._table_io(table),
            sorted_by=sorted_by,
            sorted_descending=sorted_descending,
            write_options=write_options,
            statistics=statistics,
        )
        writer.location = StagedLocation(table)
        return writer

    def create_dataset_with_files(
        self,
        identifier: str,
        schema,
        *,
        manifest: bytes,
        author: str | None = None,
        location: str | None = None,
        commit_message: str | None = None,
        read_sources=None,
        produced_by: str | None = None,
        properties: dict | None = None,
    ) -> IcebergDataset:
        """CREATE TABLE ... AS SELECT's commit: the table and its first snapshot in
        ONE catalog commit, so the table appears with its rows or not at all.
        Iceberg records no author, message or provenance. `properties` are those of a
        table with an embedding column: the embedder that made its vectors."""
        from opteryx_iceberg.writes import create_with_files

        properties = dict(properties or {})
        identity = properties.pop("embedding_identity", None)
        properties.pop("embedding_column", None)  # the schema says it
        if properties:
            raise NotImplementedError(
                f"opteryx-iceberg creates tables with default properties only (got {properties!r})."
            )
        self._access.require(CREATE_TABLE, UPDATE_TABLE)
        staged = self._stage_create(identifier, schema, location)
        io = self._table_io(staged)
        with self._access.refusals_explained():
            table = create_with_files(staged, io, manifest, schema, identity)
        return IcebergDataset(identifier, table, io, self._access)

    def _stage_create(self, identifier: str, schema, location: str | None):
        """The table a create will make, staged. A `location` is the StagedLocation
        of the statement's first file: its create is staged already."""
        from opteryx_iceberg.writes import stage_create

        if location is not None:
            return location.table
        with self._creating(identifier):
            return stage_create(self._catalog, self._to_iceberg_identifier(identifier), schema)

    def drop_dataset(self, identifier: str, author: str | None = None) -> None:
        """DROP TABLE: the table leaves the catalog. A purge is NOT requested, so
        its files stay in storage unless the catalog removes them by its own policy."""
        self._access.require(DROP_TABLE)
        with self._access.refusals_explained():
            try:
                self._catalog.drop_table(self._to_iceberg_identifier(identifier))
            except (NoSuchTable, NoSuchNamespace) as exc:
                if self.dataset_exists(identifier):
                    raise  # still there: the service refused, and said "not found"
                raise DatasetNotFound(identifier) from exc

    def claim_maintenance_lease(
        self, identifier: str, holder: str, operation: str, ttl_seconds: int = 0
    ) -> str:
        """OPTIMIZE asks for this before it writes a file. An Iceberg catalog has no
        lease to give, so this holds nothing and keeps no one out: two compactions of a
        table can run at once, and the commit refuses the later one if they rewrote the
        same file (opteryx_iceberg.writes.compact_files). It refuses a table that commit
        would refuse, before the work is done."""
        from opteryx_iceberg.writes import refuse_unwritable

        self._access.require(UPDATE_TABLE)
        refuse_unwritable(self._load_table(identifier))
        return identifier

    def renew_maintenance_lease(self, lease: str, ttl_seconds: int = 0) -> str:
        return lease

    def release_maintenance_lease(self, lease: str) -> bool:
        return True

    def expire_snapshots(self, identifier: str) -> dict[str, int]:
        """Remove the table's expired snapshots and the files only they used; how many files
        of each kind were deleted (opteryx_iceberg.expiration)."""
        from opteryx_iceberg.expiration import expire_snapshots

        self._access.require(UPDATE_TABLE)
        table = self._load_table(identifier)
        with self._access.refusals_explained():
            return expire_snapshots(table, self._table_io(table))

    def drop_view(self, identifier: str, author: str | None = None) -> None:
        raise NotImplementedError(
            "opteryx-iceberg does not support Iceberg views."
        )

    def rename_dataset(self, identifier: str, new_identifier: str, author=None) -> None:
        """ALTER TABLE ... RENAME: the catalog's name for the table changes, and nothing
        else does. Its files stay where they are, under the location it was made with."""
        from opteryx_catalog.exceptions import CollectionNotFound
        from opteryx_catalog.exceptions import DatasetAlreadyExists

        from opteryx_iceberg.writes import table_is_there

        if identifier == new_identifier:
            raise ValueError(f"rename source and target are the same: {identifier}")
        self._access.require(RENAME_TABLE)
        source = self._to_iceberg_identifier(identifier)
        target = self._to_iceberg_identifier(new_identifier)
        with self._access.refusals_explained():
            try:
                self._catalog.rename_table(source, target)
            except TableAlreadyExists as exc:
                if not table_is_there(self._catalog, target):
                    raise
                raise DatasetAlreadyExists(f"Dataset already exists: {new_identifier}") from exc
            except (NoSuchTable, NoSuchNamespace) as exc:
                if not self.dataset_exists(identifier):
                    raise DatasetNotFound(identifier) from exc
                namespace = new_identifier.rpartition(".")[0]
                if not self.collection_exists(namespace):
                    raise CollectionNotFound(f"Collection not found: {namespace}") from exc
                raise  # both are there: the service refused, and said "not found"
            except Exception as exc:
                if is_final(exc) or not self._was_renamed(source, target):
                    raise

    def _was_renamed(self, source: tuple, target: tuple) -> bool:
        """Whether a rename whose answer never came was done."""
        try:
            return self._catalog.table_exists(target) and not self._catalog.table_exists(source)
        except Exception:  # noqa: BLE001 - the rename's own error is the one to report
            return False

    def update_dataset_sort_order(self, identifier: str, columns: list[str], author=None) -> None:
        """ALTER TABLE ... CLUSTER BY: the order OPTIMIZE sorts the table's rows in
        (opteryx_iceberg.alterations.sort_by). Files already written stay as they are."""
        from opteryx_iceberg.alterations import sort_by

        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            sort_by(self._load_table(identifier), columns)

    def list_relationships(self, identifier: str) -> list[dict]:
        """None: Iceberg has nowhere to declare one. A table's are in the workspace's own
        Opteryx catalog entry, like its triggers."""
        return []

    def update_dataset_description(
        self, identifier: str | tuple, description: str | None, describer: str | None = None
    ) -> None:
        """COMMENT ON TABLE: the table's `comment` property, which other engines read and
        write too. Iceberg has nowhere to say who wrote it, so `describer` is not kept."""
        from opteryx_iceberg.alterations import describe

        if not isinstance(identifier, str):
            identifier = ".".join(identifier)
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            describe(self._load_table(identifier), description)

    def declare_embedding_column(
        self,
        identifier: str,
        source_column: str,
        column_name: str,
        column_type,
        identity: str,
        author=None,
    ) -> None:
        """CREATE EMBEDDING INDEX: a column the engine fills with vectors of `source_column`
        made by the embedder `identity` names (opteryx_iceberg.embeddings)."""
        from opteryx_iceberg.alterations import declare_embedding

        dimensions = column_type.logical.dimension
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            declare_embedding(
                self._load_table(identifier), source_column, column_name, dimensions, identity
            )

    def drop_embedding_column(self, identifier: str, column_name: str, author=None) -> None:
        """DROP EMBEDDING INDEX: the column and what was declared of it, in one commit."""
        from opteryx_iceberg.alterations import drop_embedding

        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            drop_embedding(self._load_table(identifier), column_name)

    def create_collection(self, namespace: str, exists_ok: bool = False, author=None) -> None:
        from opteryx_catalog.exceptions import CollectionAlreadyExists

        self._access.require(CREATE_NAMESPACE)
        with self._access.refusals_explained():
            try:
                self._catalog.create_namespace(self._to_iceberg_namespace(namespace))
            except NamespaceAlreadyExists as exc:
                if not self.collection_exists(namespace):
                    raise
                if not exists_ok:
                    raise CollectionAlreadyExists(f"Collection already exists: {namespace}") from exc

    def drop_collection(self, namespace: str, author=None) -> None:
        """DROP SCHEMA: the catalog refuses a namespace that still holds anything."""
        from opteryx_catalog.exceptions import CollectionNotEmpty
        from opteryx_catalog.exceptions import CollectionNotFound

        self._access.require(DROP_NAMESPACE)
        with self._access.refusals_explained():
            try:
                self._catalog.drop_namespace(self._to_iceberg_namespace(namespace))
            except NamespaceNotEmpty as exc:
                if not self._catalog.list_tables(self._to_iceberg_namespace(namespace)):
                    raise  # no table in it: the service's message says what is
                raise CollectionNotEmpty(f"Collection is not empty: {namespace}") from exc
            except NoSuchNamespace as exc:
                if self.collection_exists(namespace):
                    raise
                raise CollectionNotFound(f"Collection not found: {namespace}") from exc

    @staticmethod
    def _to_iceberg_identifier(identifier: str) -> tuple:
        # Opteryx identifiers are "collection.dataset_name"; Iceberg wants
        # a namespace.table tuple - "collection" maps onto "namespace".
        return tuple(identifier.split("."))

    @staticmethod
    def _to_iceberg_namespace(namespace: str) -> tuple:
        return tuple(namespace.split("."))


class UnrestrictedIcebergMetastore(IcebergMetastore):
    """IcebergMetastore without `check_tenant_properties`: any catalog type and
    any property, including ones that load code or present ambient
    credentials. ONLY for configuration the deployment's operator writes (a
    self-hosted box's environment, a script, a test) - never for a binding a
    workspace owner can edit. A REST catalog's
    server still cannot reconfigure the client, and its files may be at any location the reader supports (AnyLocation)."""

    _locations = AnyLocation

    def __init__(
        self,
        workspace: str,
        catalog_type: str = "rest",
        access: str = READ,
        expire_snapshots: bool = False,
        **properties,
    ):
        self._open(workspace, catalog_type, access, properties, expire_snapshots)
