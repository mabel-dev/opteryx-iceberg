"""IcebergDataset: an Iceberg table as an opteryx_catalog Dataset.

Reads (Tier 1), and the write calls of INSERT, DELETE, UPDATE, MERGE, CREATE OR
REPLACE TABLE ... AS SELECT, TRUNCATE and OPTIMIZE (Tier 2): `open_data_file_writer`,
`add_files`, `merge_commit`, `truncate_and_add_files`, `truncate` and
`compaction_commit` (opteryx_iceberg.writes), and ALTER TABLE's `alter_columns`
(opteryx_iceberg.alterations). `append` and other write paths raise NotImplementedError.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from urllib.parse import urlparse

from draken.draken_native import DrakenType
from opteryx_catalog.catalog.dataset import Datafile
from opteryx_catalog.catalog.dataset import RelationSchema
from opteryx_catalog.catalog.dataset import SchemaColumn
from opteryx_catalog.catalog.metastore import Dataset
from opteryx_catalog.catalog.metastore import TableVersion
from opteryx_catalog.exceptions import SnapshotMissingError

from opteryx_iceberg.access import UPDATE_TABLE
from opteryx_iceberg.access import WriteAccess
from opteryx_iceberg.embeddings import embedding_of
from opteryx_iceberg.manifests import ManifestDataFile
from opteryx_iceberg.manifests import partition_values
from opteryx_iceberg.manifests import plan_data_files
from opteryx_iceberg.manifests import read_position_deletes
from opteryx_iceberg.metadata import NESTED_TYPES
from opteryx_iceberg.metadata import DecimalType
from opteryx_iceberg.metadata import FixedType
from opteryx_iceberg.metadata import ListType
from opteryx_iceberg.metadata import MapType
from opteryx_iceberg.metadata import PrimitiveType
from opteryx_iceberg.metadata import StructType

# The purpose opteryx-core knows an embedding column by.
VECTOR_INDEX_PURPOSE = "vector_index"

# Iceberg primitive -> Opteryx display type string, the vocabulary
# opteryx.types.logical_type.try_parse_column_type accepts (see
# opteryx_catalog.catalog.dataset._stored_type_display for the native path's
# equivalent). Nested types (Struct/Map/List) are not in Tier 1's scope -
# _display_type raises rather than silently misrepresenting them as VARCHAR.
# Widths are NOT interchangeable here, even though INTEGER/BIGINT and
# DOUBLE/FLOAT are interchangeable *names* in SQL. The type this returns is what
# opteryx-core binds the column to, and the reader then reads the parquet column
# at the bound type's width: declaring Iceberg's 4-byte IntegerType as INT64, or
# its 4-byte FloatType as FLOAT64, makes the reader take 8 bytes per value from a
# 4-byte column. That is not a rounding difference - the values are garbage, they
# vary run to run, and predicates over the column return an arbitrary and
# unstable number of rows with no error. Map each Iceberg type to the Opteryx
# type of the SAME physical width and let the engine widen if it wants to.
_PRIMITIVE_TYPES = {
    "boolean": "BOOLEAN",
    "int": "INT32",
    "long": "INT64",
    "float": "FLOAT32",
    "double": "FLOAT64",
    "date": "DATE",
    "timestamp": "TIMESTAMP",
    "timestamptz": "TIMESTAMP",
    "string": "VARCHAR",
    # A real type, not text (opteryx-core docs/UUID_TYPE_DESIGN.md): 16 bytes, one meaning in
    # every format. It was VARCHAR before the type existed, which made a table with a uuid
    # column unreadable - the Parquet scan refused a fixed_len_byte_array under a varchar plan.
    "uuid": "UUID",
    # Microseconds since midnight. Parquet is canon: the engine reads a TIME column, and every other
    # format's, as INT64 microseconds, so `time` surfaces as that integer in Parquet, Avro and ORC alike.
    "time": "TIME",
    # Unannotated parquet BYTE_ARRAY (e.g. the canonical ClickBench hits.parquet
    # text columns). VARBINARY is what core's parquet reader types the same
    # column as when it reads the file directly, so a query means the same thing
    # against the Iceberg table as against the file. Bounds are the raw bytes.
    "binary": "VARBINARY",
}


# The element types of a list that surfaces as an ARRAY, spelled as opteryx-core's own Parquet reader
# types the same column (READ_PARQUET binds array<int32> as ARRAY<INT64>, array<float32> as
# ARRAY<FLOAT64>). Any other list of scalars is refused rather than guessed at.
_ARRAY_ELEMENTS = {
    "boolean": "BOOLEAN",
    "int": "INT64",
    "long": "INT64",
    "float": "FLOAT64",
    "double": "FLOAT64",
    "string": "VARCHAR",
}


def _list_bottom(field_type: Any) -> tuple[Any, int]:
    """The element type at the bottom of a list nest, and how many lists deep it is."""
    depth = 0
    while isinstance(field_type, ListType):
        field_type = field_type.element_type
        depth += 1
    return field_type, depth


def _nested_display_type(field_type: Any) -> str:
    """The type a STRUCT / MAP / LIST column binds to (docs/UUID_AND_NESTED_COLUMNS_DESIGN.md §3.1): JSON
    text (NVARCHAR) for a struct, a map with string keys, and a list with a struct or map at the bottom;
    an ARRAY for a list of a plain scalar. Anything else is refused, naming it."""
    if isinstance(field_type, StructType):
        _check_nested(field_type)
        return "NVARCHAR"
    if isinstance(field_type, MapType):
        _check_nested(field_type)
        return "NVARCHAR"
    bottom, depth = _list_bottom(field_type)
    if isinstance(bottom, (StructType, MapType)):
        _check_nested(bottom)
        return "NVARCHAR"
    if isinstance(bottom, PrimitiveType) and bottom.name in _ARRAY_ELEMENTS:
        if depth == 1:
            return f"ARRAY<{_ARRAY_ELEMENTS[bottom.name]}>"
        raise NotImplementedError(
            f"opteryx-iceberg does not support a list of lists of {bottom} yet: the engine's own "
            "Parquet reader declares a nested ARRAY one level short"
        )
    raise NotImplementedError(f"opteryx-iceberg does not support a list of {bottom} yet")


def _check_default(field: Any) -> None:
    """Refuse a column that gives older rows a value: the scan reads a column its file does not
    hold as NULL, which would be a wrong answer."""
    if field.initial_default is not None:
        raise NotImplementedError(
            f"opteryx-iceberg does not support a column added with a default value yet "
            f"({field.name!r}): rows written before it was added would read as NULL"
        )


def _check_nested(field_type: Any) -> None:
    """Refuse, naming it, a nested type the JSON rendering cannot hold: a map whose keys are not strings
    (a JSON object's keys are strings)."""
    if isinstance(field_type, MapType):
        if field_type.key_type != PrimitiveType("string"):
            raise NotImplementedError(
                f"opteryx-iceberg does not support a map with {field_type.key_type} keys: a JSON "
                "object's keys are strings"
            )
        _check_nested(field_type.value_type)
    elif isinstance(field_type, StructType):
        for field in field_type.fields:
            _check_default(field)
            _check_nested(field.field_type)
    elif isinstance(field_type, ListType):
        _check_nested(field_type.element_type)


def _nested_tree(field_id: int, name: str, field_type: Any) -> tuple:
    """The declared shape of a nested column as plain tuples (kind, field id, name, children):
    opteryx-core's NestedField, spelled without importing it. A list's element and a map's key / value
    are named "element" / "key" / "value"; their names are never compared."""
    if isinstance(field_type, StructType):
        return ("struct", field_id, name, tuple(_nested_tree(f.field_id, f.name, f.field_type) for f in field_type.fields))
    if isinstance(field_type, ListType):
        return ("list", field_id, name, (_nested_tree(field_type.element_id, "element", field_type.element_type),))
    if isinstance(field_type, MapType):
        return (
            "map",
            field_id,
            name,
            (
                _nested_tree(field_type.key_id, "key", field_type.key_type),
                _nested_tree(field_type.value_id, "value", field_type.value_type),
            ),
        )
    return ("scalar", field_id, name, ())


@dataclass
class IcebergSchemaColumn(SchemaColumn):
    """A catalog SchemaColumn that also carries the column's declared nested shape (see `_nested_tree`),
    which opteryx-core verifies each data file against."""

    nested: tuple | None = None


def _display_type(field_type: Any) -> str:
    if isinstance(field_type, NESTED_TYPES):
        return _nested_display_type(field_type)
    if isinstance(field_type, DecimalType):
        return f"DECIMAL({field_type.precision}, {field_type.scale})"
    if isinstance(field_type, FixedType):
        # fixed(L): bytes whose length is L. Avro and ORC data files carry the length and the
        # reader checks every value against it; a Parquet fixed_len_byte_array that is neither a
        # decimal nor a uuid is still refused by core's Parquet reader (loudly).
        return "VARBINARY"
    if field_type.name in _PRIMITIVE_TYPES:
        return _PRIMITIVE_TYPES[field_type.name]
    raise NotImplementedError(
        f"opteryx-iceberg (Tier 1, read-only) does not support Iceberg type "
        f"{field_type} - nested/complex types are out of scope."
    )


# ---------------------------------------------------------------------------
# SHOW SNAPSHOTS FOR
#
# opteryx-core normalizes a commit history through
# `opteryx.models.snapshot_history.normalize_snapshot`, which reads its fields
# off the snapshot BY ATTRIBUTE - it was written against opteryx_catalog's own
# `Snapshot` dataclass and takes it straight in. An Iceberg snapshot is not
# that shape: it has snapshot_id/parent_snapshot_id/sequence_number/
# timestamp_ms/schema_id, and no `operation_type`, `author`, `user_created` or
# `commit_message` at all - so handing one over raises AttributeError and the
# statement fails outright.
#
# The adaptation belongs HERE, for the same reason `scan` builds
# opteryx_catalog's `Datafile` rather than teaching opteryx-core about
# Iceberg: the Dataset boundary is where a backend meets the engine's
# vocabulary. normalize_snapshot's own docstring says the connector normalizes
# "so a second connector with a commit log answers the same statement by
# producing the same dicts" - this is that.
#
# Two mappings are NOT identity and are the whole reason this class exists
# rather than a `getattr` default in the engine:
#
# 1. `summary` values are STRINGS in Iceberg ("609"), and every counter column
#    in the output is INT64. Passed through raw they reach a typed vector
#    builder as text. `_summary_int` coerces, and a value that is not an
#    integer becomes None (unknown) rather than 0 - claiming a commit added
#    nothing is a worse answer than admitting the counter is unreadable.
#
# 2. Iceberg spells the deleted-bytes counter `removed-files-size`; opteryx's
#    column is `deleted-files-size`. The other eight counters share a spelling
#    with the Iceberg spec exactly. Mapped explicitly below, because a silent
#    miss here is an all-null column rather than an error.
#
# Fields Iceberg genuinely does not record are None, never invented:
# `author` and `commit_message` have no Iceberg equivalent (the spec has no
# notion of who committed or why), and `user_created` is an opteryx
# distinction between user and system commits that Iceberg does not draw.
# None reads as "unknown" in the output, which is the truth.

# opteryx column name -> Iceberg summary key. Identity for eight of nine; the
# ninth is the removed/deleted spelling difference.
_SUMMARY_KEY_MAP = {
    "added-records": "added-records",
    "added-data-files": "added-data-files",
    "added-files-size": "added-files-size",
    "deleted-records": "deleted-records",
    "deleted-data-files": "deleted-data-files",
    "deleted-files-size": "removed-files-size",
    "total-records": "total-records",
    "total-data-files": "total-data-files",
    "total-files-size": "total-files-size",
}


def _summary_int(value: Any) -> int | None:
    """An Iceberg summary counter as an int, or None if it is not readable."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class IcebergSnapshot:
    """One Iceberg snapshot in the shape opteryx-core reads snapshots in.

    Carries the snapshot's own identity fields through unchanged and
    supplies the four opteryx fields Iceberg has no equivalent for as None.
    `summary` is a plain dict keyed the way opteryx spells the counters, so
    `normalize_snapshot`'s `summary.get(...)` lookups land.
    """

    __slots__ = (
        "author",
        "commit_message",
        "manifest_list",
        "operation_type",
        "parent_snapshot_id",
        "schema_id",
        "sequence_number",
        "snapshot_id",
        "summary",
        "timestamp_ms",
        "user_created",
    )

    def __init__(self, snapshot: Any):
        self.snapshot_id = snapshot.snapshot_id
        self.parent_snapshot_id = snapshot.parent_snapshot_id
        self.sequence_number = snapshot.sequence_number
        self.timestamp_ms = snapshot.timestamp_ms
        # Iceberg's manifest list: written once per snapshot and never rewritten,
        # so it names exactly one manifest - opteryx-core caches the decoded
        # manifest under it (see IcebergDataset.manifest_bytes).
        self.manifest_list = snapshot.manifest_list
        # `schema_id` is an INT in Iceberg and a VARCHAR column in opteryx's
        # output (opteryx_catalog spells its schema ids as strings), so it is
        # stringified here rather than at the vector builder, which would
        # reject the int outright. `IcebergDataset.schema`, the other reader of
        # this attribute, accepts either form.
        self.schema_id = None if snapshot.schema_id is None else str(snapshot.schema_id)

        summary = snapshot.summary
        # the spec's lowercase name ("append", "overwrite", ...)
        self.operation_type = summary.get("operation")

        # No Iceberg equivalent - see the module comment above.
        self.author = None
        self.user_created = None
        self.commit_message = None

        self.summary = {
            column: _summary_int(summary.get(key))
            for column, key in _SUMMARY_KEY_MAP.items()
        }

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"IcebergSnapshot(snapshot_id={self.snapshot_id})"


# The table property that says which column is which in files without field ids.
_NAME_MAPPING = "schema.name-mapping.default"

# merge_commit's `baseline_snapshot_id` when the engine gives none: None means "no snapshot".
_UNSTATED = object()


class IcebergDataset(Dataset):
    # Iceberg's lower/upper bounds are converted to the ordinal int64 keys
    # opteryx-catalog's own stats builder writes (`_ordinal_bound`), so the
    # manifest this serves is the opteryx manifest parquet. See the contract on
    # `Dataset.bounds_are_ordinal` for what mis-declaring this does.
    bounds_are_ordinal = True

    def __init__(self, identifier: str, table, io, access: WriteAccess | None = None):
        """`io` is the FileIO manifests are read through - always the
        metastore's own (see IcebergMetastore.load_dataset). Its `policy` also
        decides which data files may be handed to opteryx-core. `access` decides
        whether the table may be written; without one it may not."""
        self.identifier = identifier
        self._table = table
        self._io = io
        self._access = access or WriteAccess(identifier)

    @property
    def metadata(self) -> Any:
        return self._table.metadata

    def _version(self, snapshot) -> TableVersion:
        """`snapshot` as a place among this table's versions. Its id is random, so what
        orders it is its sequence number, which counts this table's commits and no other's."""
        return TableVersion(
            snapshot.snapshot_id, snapshot.sequence_number, self.metadata.json["table-uuid"]
        )

    def version_of(self, snapshot_id: int) -> tuple[TableVersion | None, TableVersion | None]:
        """The version `snapshot_id` is, and the one it was made from. Either is None where
        the table keeps no such snapshot; a table's first has no parent."""
        snapshot = self.metadata.snapshot_by_id(snapshot_id)
        if snapshot is None:
            return None, None
        parent = None
        if snapshot.parent_snapshot_id is not None:
            parent = self.metadata.snapshot_by_id(snapshot.parent_snapshot_id)
        return self._version(snapshot), None if parent is None else self._version(parent)

    @property
    def current_version(self) -> TableVersion | None:
        snapshot = self.metadata.current_snapshot()
        return None if snapshot is None else self._version(snapshot)

    @property
    def committed_version(self) -> TableVersion | None:
        """The version this object's last commit made, or None if it has made none."""
        made = self._table.committed
        return None if made is None else self._version(made)

    @property
    def committed_parent(self) -> TableVersion | None:
        """The version `committed_version` was made from, or None if it was the table's
        first (or the table no longer keeps that one)."""
        made = self._table.committed
        return None if made is None else self.version_of(made.snapshot_id)[1]

    @property
    def data_filesystem(self) -> Any:
        """What opteryx-core must read this table's data files with: a filesystem
        holding the credential the catalog vended or the workspace gave, or None for
        the engine's own.
        opteryx-core asks for it by this name (`OpteryxTable.filesystem`)."""
        return self._io.data_filesystem

    def check_files(self) -> bool:
        """Read the start of the current snapshot's manifest list, to show that the
        customer's credential opens the table's files. False, with nothing read, for a
        table that has no snapshot or that is read as Opteryx."""
        snapshot = self.metadata.current_snapshot()
        if snapshot is None or not snapshot.manifest_list:
            return False
        self._io.admit(snapshot.manifest_list)
        if self._io.data_filesystem is None:
            return False
        self._io.read_ranges(snapshot.manifest_list, [(0, 4)])
        return True

    @property
    def read_as(self) -> Any:
        """Whose credential reads this table, for opteryx-core's cache of decoded
        manifests; None for Opteryx's own."""
        return self._io.read_as

    def snapshots(self) -> Iterable[Any]:
        """The full commit history, as IcebergSnapshot (see that class).

        Order is the catalog's; opteryx-core sorts newest-first itself, so this
        deliberately does not.
        """
        return [IcebergSnapshot(snap) for snap in self._table.metadata.snapshots()]

    def snapshot(self, snapshot_id: int | None = None) -> Any | None:
        """One snapshot by id, or the current one. Also IcebergSnapshot.

        Wrapped for the same reason `snapshots` is, and so that a caller
        reading `.schema_id` off a targeted lookup and off the history sees one
        type rather than two.

        The current one is read with the table's columns as they are now, which an ALTER
        since it was made may have changed: Iceberg makes no snapshot for that. Named by
        its id, it is a version of the past, with the columns it had.
        """
        if snapshot_id is None:
            snapshot = self._table.metadata.current_snapshot()
            if snapshot is not None:
                snapshot = replace(snapshot, schema_id=self._table.metadata.current_schema_id)
        else:
            snapshot = self._table.metadata.snapshot_by_id(snapshot_id)
        return None if snapshot is None else IcebergSnapshot(snapshot)

    def previous_user_snapshot(self) -> IcebergSnapshot | None:
        """The snapshot `VERSION AS OF PREVIOUS` and the `previous` tag name.

        On Iceberg this is the LITERAL PARENT of the current snapshot. The
        native `SimpleDataset.previous_user_snapshot` walks past maintenance
        commits (compaction, statistics refresh) to the previous version of the
        DATA; this does not. Iceberg carries no `user_created`, so a parent that
        is a `replace` commit (files rewritten, rows unchanged) is returned as
        is, and PREVIOUS then reads the same data as an unqualified read.

        None when the current snapshot has no parent (the first commit) or the
        table has no snapshot. A parent id that names a snapshot the table no
        longer retains (expired) raises, as the native walk does: there IS a
        previous version, it just cannot be read, and None would say otherwise.
        """
        current = self.snapshot()
        if current is None or current.parent_snapshot_id is None:
            return None
        parent = self.snapshot(current.parent_snapshot_id)
        if parent is None:
            raise SnapshotMissingError(
                f"The version before snapshot {current.snapshot_id} of "
                f"{self.identifier} has expired and can no longer be read."
            )
        return parent

    def schema(self, schema_id: str | int | None = None) -> RelationSchema | None:
        """The table's schema, or the historical schema `schema_id` names.

        Resolving `schema_id` matters for TIME TRAVEL and nothing else: reading
        an old snapshot through the CURRENT schema reports columns that did not
        exist yet. `SELECT *` at a pre-`ADD COLUMN` snapshot listed the added
        column, with no error and no way for the caller to tell.

        Iceberg keeps every schema the table has had (`Metadata.schemas`, keyed
        by id) and every snapshot records the id it was written under, so the
        right schema is a lookup. An id that is not in that map falls back to
        the current schema: a snapshot naming a schema the table no longer
        retains is a damaged table, and answering with today's columns is the
        same thing this did for every snapshot before - degraded, not worse.
        """
        iceberg_schema = None
        if schema_id is not None:
            # IcebergSnapshot stringifies schema_id for the VARCHAR output
            # column, so it arrives here as "0" as often as 0.
            try:
                wanted = int(schema_id)
            except (TypeError, ValueError):
                wanted = None
            if wanted is not None:
                iceberg_schema = self._table.metadata.schemas.get(wanted)
        if iceberg_schema is None:
            iceberg_schema = self._table.metadata.schema()
        for field in iceberg_schema.fields:
            _check_default(field)
        embedding = embedding_of(self._table.metadata, iceberg_schema)
        columns = []
        for field in iceberg_schema.fields:
            described = {"name": field.name, "nullable": not field.required, "id": field.field_id}
            if embedding is not None and field.field_id == embedding.field_id:
                purpose = {"type": VECTOR_INDEX_PURPOSE, "describes": embedding.source_name}
                described |= {"type": embedding.type_name, "purpose": purpose}
            else:
                described["type"] = _display_type(field.field_type)
                if isinstance(field.field_type, NESTED_TYPES):
                    described["nested"] = _nested_tree(
                        field.field_id, field.name, field.field_type
                    )
            columns.append(IcebergSchemaColumn(**described))
        return RelationSchema(name=self.identifier, columns=columns)

    @property
    def field_ids_by_file_name(self) -> dict[str, int]:
        """Says that a data file's columns are the table's by field id, whatever either calls
        them; opteryx-core asks for it by this name. It holds {a column's name in a file: its
        field id}, for files written without ids: the table's name mapping, if it has one."""
        mapping = json.loads(self._table.metadata.properties.get(_NAME_MAPPING, "[]"))
        return {
            name: entry["field-id"]
            for entry in mapping
            if "field-id" in entry
            for name in entry["names"]
        }

    def scan(
        self, row_filter=None, snapshot_id: int | None = None, row_limit: int | None = None
    ) -> Iterable[Datafile]:
        for entry in self._manifest_entries(snapshot_id):
            yield Datafile(entry=entry)

    def manifest_bytes(self, snapshot_id: int | None = None) -> bytes | None:
        """The snapshot's files as the opteryx manifest parquet (see
        `Dataset.manifest_bytes`), built from Iceberg's own manifests. Built on
        every call: opteryx-core caches the decoded manifest by the snapshot's
        `manifest_list` (Iceberg's manifest list, written once per snapshot), so
        this runs once per snapshot per process, not once per query. The manifests
        a snapshot shares with one already planned are not read again
        (`opteryx_iceberg.manifests`)."""
        from opteryx_catalog.catalog.manifest import encode_parquet_manifest

        snap = self.snapshot(snapshot_id)
        if snap is None or not snap.manifest_list:
            return None
        return encode_parquet_manifest(list(self._manifest_entries(snap.snapshot_id)))

    def _manifest_entries(self, snapshot_id: int | None) -> Iterable[dict]:
        """One opteryx manifest entry per data file of the snapshot: counts,
        sizes, and per field id the ordinal min/max bound and null count.

        The snapshot's manifest list and manifests are read with rugo's Avro
        reader (`opteryx_iceberg.manifests`)."""
        metadata = self._table.metadata
        snapshot = (
            metadata.current_snapshot()
            if snapshot_id is None
            else metadata.snapshot_by_id(snapshot_id)
        )
        if snapshot is None:
            return
        for data_file in plan_data_files(
            self._io,
            snapshot,
            self.identifier,
            self._ordinal_types(),
            metadata.identity_partitions(),
        ):
            # Data files are read by opteryx-core's scan, not through `self._io`,
            # so the location policy is applied to each one here - under the same
            # identity (`data_filesystem`), a manifest can name any file a metadata
            # read could.
            self._io.admit(data_file.file_path)
            yield {
                "file_path": _reader_path(data_file.file_path),
                "file_format": data_file.file_format,
                "record_count": data_file.record_count,
                "file_size_in_bytes": data_file.file_size_in_bytes,
                "field_ids": data_file.field_ids,
                "min_values": data_file.min_values,
                "max_values": data_file.max_values,
                "null_counts": data_file.null_counts,
                **_deleted_rows(data_file),
                # No min_k_hashes/histogram_counts - Iceberg manifests
                # carry no equivalent sketch stats.
            }

    def _ordinal_types(self) -> dict[int, Any]:
        """{field id: the DrakenType its column is bound to}, for the columns whose bounds
        are read."""
        metadata = self._table.metadata
        iceberg_schema = metadata.schema()
        # A column widened since (int -> long, float -> double) keeps the narrower
        # bounds in files written before the change, which the decoder refuses at
        # the current width - so such a column has no bounds. No pruning on it,
        # never a failed read.
        past_types = [
            {field.field_id: field.field_type for field in schema.fields}
            for schema in metadata.schemas.values()
        ]
        ordinal_types = {}
        for field in iceberg_schema.fields:
            if any(
                types.get(field.field_id, field.field_type) != field.field_type
                for types in past_types
            ):
                continue
            column_type = _column_type(field.field_type)
            if column_type is not None:
                ordinal_types[field.field_id] = column_type.physical
        return ordinal_types

    def partition_values(self, field_id: int, snapshot_id: int) -> dict[str, Any]:
        """{data file, as the engine names it: the value its partition gives the column
        `field_id`}. Iceberg lets a file partitioned by a column's own values leave the
        column out, and this is what its rows then hold. A file is missing when its
        partition spec does not have the column, or has a transform of it.
        opteryx-core asks for it by this name."""
        metadata = self._table.metadata
        identities = metadata.identity_partitions()
        if not any(field_id in held.values() for held in identities.values()):
            return {}
        found = partition_values(
            self._io,
            metadata.snapshot_by_id(snapshot_id),
            self._ordinal_types(),
            identities,
            field_id,
        )
        return {_reader_path(path): value for path, value in found.items()}

    def delete_vectors_for(self, entries: Iterable[Any]) -> dict[str, memoryview]:
        """The deleted row positions of each of `entries` - manifest rows this dataset
        served, each naming a deletion vector by file, offset and size, or its position
        delete files (`_deleted_rows`) - as ascending uint32 (see
        `Dataset.delete_vectors_for`).

        One read per vector, those of a Puffin file together and the files in parallel;
        the footer is not read, since the manifest says where each vector is and a
        vector carries its own length, checksum and (against the manifest) row count."""
        from rugo.puffin import read_deletion_vector

        by_file: dict[str, list] = {}
        in_delete_files = []
        for entry in entries:
            if entry["delete_file_path"].startswith("{"):
                in_delete_files.append(entry)
                continue
            if entry.get("delete_content_offset") is None or entry.get("delete_content_size") is None:
                raise ValueError(
                    f"{entry['file_path']} of {self.identifier} has deleted rows but its "
                    "manifest entry does not say where its deletion vector is."
                )
            by_file.setdefault(entry["delete_file_path"], []).append(entry)

        def read(item) -> list[tuple]:
            location, wanted = item
            blobs = self._io.read_ranges(
                location, [(e["delete_content_offset"], e["delete_content_size"]) for e in wanted]
            )
            return [(e, blob) for e, blob in zip(wanted, blobs, strict=True)]

        positions = self._position_deletes_for(in_delete_files)
        with ThreadPoolExecutor() as pool:
            for found in pool.map(read, by_file.items()):
                for entry, blob in found:
                    try:
                        positions[entry["file_path"]] = read_deletion_vector(
                            blob, entry["deleted_record_count"]
                        )
                    except RuntimeError as err:
                        raise ValueError(
                            f"The deleted rows of {entry['file_path']} in {self.identifier} "
                            f"cannot be read from {entry['delete_file_path']}: {err}"
                        ) from err
        return positions

    def _position_deletes_for(self, entries: list) -> dict[str, memoryview]:
        """`delete_vectors_for`, of the entries that name position delete files."""
        named = [json.loads(entry["delete_file_path"]) for entry in entries]
        found = read_position_deletes(
            self._io, [(deletes["data_file"], deletes["position_deletes"]) for deletes in named]
        )
        positions = {}
        for entry, (rows, _) in zip(entries, found, strict=True):
            if len(rows) != entry["deleted_record_count"]:
                raise ValueError(
                    f"{entry['file_path']} of {self.identifier} was planned with "
                    f"{entry['deleted_record_count']} deleted rows, and its position delete "
                    f"files now hold {len(rows)}."
                )
            positions[entry["file_path"]] = rows
        return positions

    def append(self, table):
        raise NotImplementedError(
            "opteryx-iceberg writes through INSERT INTO ... SELECT (open_data_file_writer + "
            "add_files), not Dataset.append."
        )

    def open_data_file_writer(
        self,
        sorted_by: str | None = None,
        sorted_descending: bool = False,
        write_options: dict | None = None,
        statistics: bool = True,
    ):
        """One streamed Parquet data file under `<table location>/data/`, written by
        rugo with the table's Iceberg field-ids in its schema (opteryx_iceberg.writes)."""
        from opteryx_iceberg.writes import open_data_file_writer

        self._access.require(UPDATE_TABLE)
        return open_data_file_writer(
            self._table,
            self._io,
            sorted_by=sorted_by,
            sorted_descending=sorted_descending,
            write_options=write_options,
            statistics=statistics,
        )

    def add_files(
        self,
        files=None,
        author=None,
        commit_message=None,
        entries=None,
        manifest: bytes | None = None,
        index_files=None,
    ):
        """INSERT's commit: the files the engine wrote, as `manifest` (the engine's
        native statistics, keyed by Iceberg field-id), appended as one new Iceberg
        snapshot (opteryx_iceberg.writes.append_files). Iceberg records no author
        or commit message.

        `index_files` is accepted because an engine that has vector indexes
        (0.10.0 through at least 0.10.8) passes it on every INSERT; it is always
        None here, as `list_vector_indexes` reports no index to build. Anything
        else is refused rather than silently dropped."""
        from opteryx_iceberg.writes import append_files

        if files is not None or entries is not None or manifest is None:
            raise NotImplementedError(
                "opteryx-iceberg add_files takes the engine's `manifest` only - not `files` "
                "or `entries`."
            )
        if index_files:
            raise NotImplementedError("opteryx-iceberg tables carry no vector index files.")
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            self._table = append_files(self._table, self._io, manifest)

    def truncate_and_add_files(
        self,
        files=None,
        author=None,
        commit_message=None,
        entries=None,
        manifest: bytes | None = None,
        produced_by: str | None = None,
    ):
        """CREATE OR REPLACE TABLE ... AS SELECT's commit: the files the engine
        wrote become the table's whole contents in one snapshot
        (opteryx_iceberg.writes.replace_files). Takes the engine's `manifest`
        only, as `add_files` does; Iceberg records no author or message."""
        from opteryx_iceberg.writes import replace_files

        if files is not None or entries is not None or manifest is None:
            raise NotImplementedError(
                "opteryx-iceberg truncate_and_add_files takes the engine's `manifest` only - "
                "not `files` or `entries`."
            )
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            self._table = replace_files(self._table, self._io, manifest)

    def merge_commit(
        self,
        files=None,
        positions: dict[str, list[int]] | None = None,
        author=None,
        commit_message=None,
        operation: str = "merge",
        entries=None,
        manifest: bytes | None = None,
        baseline_snapshot_id=_UNSTATED,
    ):
        """DELETE, UPDATE and MERGE's commit: the files the engine wrote, as `manifest`,
        and the rows to delete, {data file: row positions}, in one snapshot
        (opteryx_iceberg.writes.merge_files). The first one to delete a row of a
        format-version 2 table upgrades it to version 3. Iceberg records no author or
        message, and spells `operation` its own way. `baseline_snapshot_id` is the snapshot
        the engine read (None: there was none); an engine older than it states nothing."""
        from opteryx_iceberg.writes import merge_files
        from opteryx_iceberg.writes import refuse_row_changes_since

        if files is not None or entries is not None or manifest is None:
            raise NotImplementedError(
                "opteryx-iceberg merge_commit takes the engine's `manifest` only - not `files` "
                "or `entries`."
            )
        self._access.require(UPDATE_TABLE)
        if baseline_snapshot_id is not _UNSTATED:
            refuse_row_changes_since(self._table, baseline_snapshot_id, operation.upper())
        with self._access.refusals_explained():
            self._table = merge_files(
                self._table,
                self._io,
                manifest,
                positions or {},
                operation.upper(),
                self.delete_vectors_for,
            )

    def alter_columns(
        self,
        add: list[dict] | None = None,
        drop: list[str] | None = None,
        rename: dict | None = None,
        retype: dict | None = None,
        author=None,
    ) -> None:
        """ALTER TABLE ... ADD / DROP / RENAME / ALTER COLUMN, in one commit that touches
        no file (opteryx_iceberg.alterations.alter_columns)."""
        from opteryx_iceberg.alterations import alter_columns

        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            self._table = alter_columns(self._table, add, drop, rename, retype)

    @property
    def table_properties(self) -> dict[str, str]:
        """The table's properties as the engine knows them: an embedding column's are two of
        its own, which name the column it describes."""
        properties = dict(self._table.metadata.properties)
        embedding = embedding_of(self._table.metadata)
        if embedding is not None:
            properties["embedding_column"] = embedding.source_name
            properties["embedding_identity"] = embedding.identity
        return properties

    def refuse_columns_changed_since(self, schema_id: str, statement: str) -> None:
        """Raise if a column `statement` read under `schema_id` is no longer the table's
        (opteryx_iceberg.writes.refuse_changed_columns)."""
        from opteryx_iceberg.writes import refuse_changed_columns

        refuse_changed_columns(self._table, int(schema_id), statement)

    @property
    def cluster_by_columns(self) -> list[str]:
        """The columns the table's sort order starts with, which OPTIMIZE sorts by: those
        before the first one sorted by a transform (`day(ts)`, `bucket(16, id)`), which a
        list of columns cannot say. OPTIMIZE sorts ascending, whatever the order's
        direction: the files are as narrow on the key either way, and none is recorded in
        the metadata as being in the table's order."""
        metadata = self._table.metadata
        order = next(
            (o for o in metadata.sort_orders if o.order_id == metadata.default_sort_order_id), None
        )
        if order is None:
            return []
        names = {field.field_id: field.name for field in metadata.schema().fields}
        columns = []
        for field in order.fields:
            if field.transform != "identity" or field.source_id not in names:
                break
            columns.append(names[field.source_id])
        return columns

    @property
    def tracks_row_lineage(self) -> bool:
        """Whether rows keep an id when they move to another file (format version 3), so
        that OPTIMIZE carries it."""
        return self._table.metadata.format_version >= 3

    def row_lineage(self, snapshot_id: int | None = None) -> dict[str, tuple[int, int]]:
        """{data file: (first row id, sequence number)} (opteryx_iceberg.writes.row_lineage)."""
        from opteryx_iceberg.writes import row_lineage

        return row_lineage(self._table, self._io, snapshot_id)

    def compaction_commit(
        self,
        files=None,
        retired_files=None,
        author=None,
        baseline_snapshot_id: int | None = None,
        commit_message=None,
        agent: str | None = None,
        entries=None,
        manifest: bytes | None = None,
    ):
        """OPTIMIZE's commit: the files the engine wrote, as `manifest`, in place of the
        data files `retired_files`, in one snapshot (opteryx_iceberg.writes.compact_files).
        Raises, committing nothing, when they do not hold the same number of rows or when
        another commit has changed one of the files replaced. Iceberg records no author,
        message or agent."""
        from opteryx_iceberg.writes import compact_files

        if files is not None or entries is not None or manifest is None:
            raise NotImplementedError(
                "opteryx-iceberg compaction_commit takes the engine's `manifest` only - not "
                "`files` or `entries`."
            )
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            self._table = compact_files(
                self._table, self._io, manifest, list(retired_files or ()), baseline_snapshot_id
            )

    def truncate(self, author=None, commit_message=None, commit_truncation: bool = False):
        """TRUNCATE: one snapshot with no files (opteryx_iceberg.writes.truncate_table).
        Earlier snapshots still read. The native catalog's default is a truncation
        it does not commit, which an Iceberg table cannot hold, so it is refused."""
        from opteryx_iceberg.writes import truncate_table

        if not commit_truncation:
            raise NotImplementedError(
                "opteryx-iceberg truncate always commits: pass commit_truncation=True."
            )
        self._access.require(UPDATE_TABLE)
        with self._access.refusals_explained():
            self._table = truncate_table(self._table, self._io)


def _deleted_rows(data_file: ManifestDataFile) -> dict:
    """The opteryx manifest's columns for `data_file`'s deleted rows, none without any.

    `delete_file_path` is a Puffin file, with the vector's place in it, or, for position
    delete files, JSON: there may be several, and their rows name the data file by the
    location Iceberg has for it, which `file_path` may not be (`_reader_path`)."""
    if data_file.deletion_vector is not None:
        vector = data_file.deletion_vector
        return {
            "delete_file_path": vector.path,
            "deleted_record_count": vector.cardinality,
            "delete_content_offset": vector.offset,
            "delete_content_size": vector.size,
        }
    if data_file.position_deletes is not None:
        deletes = data_file.position_deletes
        return {
            "delete_file_path": json.dumps(
                {"data_file": data_file.file_path, "position_deletes": deletes.paths}
            ),
            "deleted_record_count": deletes.cardinality,
        }
    return {}


def _reader_path(file_path: str) -> str:
    """Iceberg's location -> the form opteryx-core's reader can open.

    Iceberg records every datafile location as a URI, so a local warehouse
    yields "file:///var/.../x.parquet". Opteryx routes on the scheme prefix
    (opteryx/connectors/io_systems/__init__.py maps "gs", "http(s)", "file"
    and "" to a filesystem) but its local filesystem is the plain-OS-path
    branch: MemoryMappedFile mmaps the string as given, and rugo's C++ reader
    raises "RuntimeError: Cannot open file: file:///..." on a path that still
    carries the scheme. Only "file:" is rewritten - "gs://" and "s3://"
    locations are the form their readers want and are passed through
    untouched.

    The path is never percent-decoded: pyiceberg and Hadoop (so Spark) both name
    the folder of a partition value with its escapes, so a "%3A" is in the file's
    name. A "file://host/path" authority other than "localhost" is a remote share
    this reader cannot open, so it is left alone rather than silently
    reinterpreted as a local path.

    Hadoop spells a local file "file:/path", with one slash.
    """
    if not file_path.startswith("file://"):
        return file_path.removeprefix("file:") if file_path.startswith("file:/") else file_path
    parsed = urlparse(file_path)
    if parsed.netloc not in ("", "localhost"):
        return file_path
    return parsed.path


def _column_type(field_type: Any) -> Any:
    """The ColumnType opteryx-core binds an Iceberg column to (or None for a type
    `_display_type` does not map, whose bounds are then left out). Its physical
    type decides how the column's Iceberg bounds are turned into ordinal keys
    (opteryx-core src/cpp/planner/iceberg_bounds.hpp)."""
    from opteryx.types.logical_type import try_parse_column_type

    if isinstance(field_type, (*NESTED_TYPES, FixedType)):
        return None
    if isinstance(field_type, PrimitiveType) and (
        field_type.name in ("uuid", "time") or field_type.name not in _PRIMITIVE_TYPES
    ):
        # No ordinal key for these (UUID: opteryx-core UUID design U14 - no min/max pruning yet;
        # time and fixed: not mapped to an ordinal here): no bound. No statistics is slower,
        # never wrong.
        return None
    column_type = try_parse_column_type(_display_type(field_type))
    if column_type.physical == DrakenType.DECIMAL128:
        # A decimal wider than 18 digits: draken has no ordinal key for
        # DECIMAL128, so its bounds are left out rather than failing the
        # scan - no pruning on the column, never a wrong answer.
        return None
    return column_type
