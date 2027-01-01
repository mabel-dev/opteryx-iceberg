"""Tier 2: CREATE SCHEMA, CREATE TABLE [AS SELECT], INSERT, DELETE, UPDATE, MERGE,
CREATE OR REPLACE TABLE ... AS SELECT, TRUNCATE and OPTIMIZE on an Iceberg table.

Every file is written by rugo: data files by its Parquet writer (through
opteryx_catalog's `open_data_file_writer_at`, with the Iceberg field-ids in
the Parquet schema), manifests and manifest lists by its Avro writer. The catalog
is asked for `create_namespace`, `create_table`, and the one `commit` that adds
the snapshot.

An INSERT is a fast append, as the Iceberg spec defines it: one new manifest
holding the statement's files as ADDED entries, and a manifest list that is
that manifest plus every manifest of the parent snapshot, carried over as it
was. The commit asserts the branch still points at the parent, so a lost race
is a refused commit (`SnapshotRaceError`), never a silent overwrite.

A replace is ONE snapshot: the statement's files as ADDED entries, and every
file the parent held as DELETED entries, which is where other engines look for
what a snapshot removed. A TRUNCATE is the same with nothing added. No data file
is deleted from storage, so earlier snapshots still read.

DELETE, UPDATE and MERGE are one snapshot too (`merge_files`): the rows to remove as
deletion vectors, one per data file, and the rows to write as new data files. A data
file with no row left is removed whole. No data file is rewritten. Deletion vectors
need format-version 3, so a version 2 table is upgraded by the same commit. A vector
replaces everything that deleted rows of its data file before, version 2's position
delete files too, so it holds their rows as well.

A CREATE TABLE ... AS SELECT is a staged create: the catalog says where the
table will be, the files are written there, and the one commit that creates the
table also adds its first snapshot.

A table is written in its own format version, 2 or 3. Version 3 adds row lineage:
every row has an id, which no file records. A snapshot claims a range of ids from
the table's `next-row-id`, the manifest list gives each data manifest the start of
its share, and a reader counts on from there (`_assign_row_ids`). So an ADDED file
is written with no `first_row_id`, and an entry copied from an earlier snapshot is
written with the one it was assigned.

Scope: unpartitioned, unsorted tables with default properties - what CREATE TABLE
here creates, in format-version 2. Anything else is refused by name.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import struct
import time
import uuid
from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

from draken.draken_native import DrakenType

from opteryx_iceberg.access import is_final
from opteryx_iceberg.embeddings import PROPERTY
from opteryx_iceberg.embeddings import embedding_column
from opteryx_iceberg.embeddings import embedding_of
from opteryx_iceberg.embeddings import list_type
from opteryx_iceberg.embeddings import property_value
from opteryx_iceberg.errors import CommitConflict
from opteryx_iceberg.errors import NoSuchTable
from opteryx_iceberg.errors import TableAlreadyExists
from opteryx_iceberg.metadata import MAIN_BRANCH
from opteryx_iceberg.metadata import NESTED_TYPES
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Snapshot
from opteryx_iceberg.metadata import Table

logger = logging.getLogger(__name__)

# The format version CREATE TABLE makes. Existing tables are written in their own.
NEW_TABLE_VERSION = 2

# rugo's Parquet writer option that stamps each column's Iceberg field-id into
# the file's schema - what every Iceberg reader matches columns by.
PARQUET_FIELD_IDS_OPTION = "field_ids"

# The columns a data file holds when its rows had ids before they were moved into it
# (format version 3), and the field ids the Iceberg spec reserves for them.
_ROW_LINEAGE_FIELD_IDS = {"_row_id": 2147483540, "_last_updated_sequence_number": 2147483539}

# Opteryx physical type -> Iceberg type, as the spec spells it, for the types this
# writer maps exactly. Anything else is refused at CREATE TABLE, never written in
# another form.
def _iceberg_type(column_type: Any, name: str) -> str:
    physical = column_type.physical
    simple = {
        DrakenType.BOOL: "boolean",
        DrakenType.INT32: "int",
        DrakenType.INT64: "long",
        DrakenType.FLOAT32: "float",
        DrakenType.FLOAT64: "double",
        DrakenType.DATE32: "date",
        DrakenType.VARCHAR: "string",
        DrakenType.VARBINARY: "binary",
        DrakenType.UUID: "uuid",
    }
    if physical in simple:
        return simple[physical]
    if physical == DrakenType.TIMESTAMP64:
        logical = column_type.logical
        if logical.unit.name != "MICROSECONDS" or logical.offset_minutes != 0:
            raise NotImplementedError(
                f"Iceberg column {name!r}: only microsecond TIMESTAMP without a time zone "
                f"is written (got unit {logical.unit.name}, offset {logical.offset_minutes})."
            )
        return "timestamp"
    if physical == DrakenType.DECIMAL:
        logical = column_type.logical
        return f"decimal({logical.precision}, {logical.scale})"
    raise NotImplementedError(
        f"Iceberg column {name!r}: type {column_type!r} has no exact Iceberg type this "
        "writer maps (BOOLEAN, INTEGER, BIGINT, REAL, DOUBLE, DATE, TIMESTAMP, VARCHAR, "
        "VARBINARY, UUID, DECIMAL(p<=18))."
    )


def iceberg_schema(schema: Any) -> dict:
    """The Iceberg schema, as JSON, for an engine RelationSchema (columns with .name,
    .column_type, .nullable). Field ids are 1..N in column order; the catalog
    may re-assign them, so callers read the created table's schema back. An embedding
    column is the list of floats it is stored as (opteryx_iceberg.embeddings)."""
    vectors = embedding_column(schema)
    return {
        "type": "struct",
        "schema-id": 0,
        "fields": [
            {
                "id": index,
                "name": column.name,
                "type": list_type(len(schema.columns) + 1)
                if column is vectors
                else _iceberg_type(column.column_type, column.name),
                "required": column is not vectors and not column.nullable,
            }
            for index, column in enumerate(schema.columns, start=1)
        ],
    }


# ── bounds: the engine's ordinal keys -> Iceberg single-value bytes ──────────

_SIGN = 0x8000000000000000
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _f64_from_ordinal(key: int) -> float:
    """Invert draken/ops/ordinalize.h `ordinalize_scalar_f64`."""
    bits = key & _MASK64
    if bits & _SIGN:
        bits = _SIGN | (~bits & (_SIGN - 1))
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def _decimal_bytes(unscaled: int) -> bytes:
    """Two's-complement big-endian, minimum bytes (the Iceberg spec's form)."""
    length = max(1, (unscaled + (unscaled < 0)).bit_length() // 8 + 1)
    return unscaled.to_bytes(length, "big", signed=True)


def _bound_bytes(physical, key: int) -> bytes | None:
    """The Iceberg bound for ordinal `key`, or None where none can be written.

    Integers, dates, timestamps and DECIMAL keys ARE the value, and floats
    invert exactly. A NaN is never a bound (Iceberg spec). Strings, binaries
    and UUIDs have no bound: their ordinal key is an 8-byte prefix shifted
    right by one, and a valid upper bound cannot be rebuilt from it.
    """
    if physical in (DrakenType.INT32, DrakenType.DATE32):
        return struct.pack("<i", key)
    if physical in (DrakenType.INT64, DrakenType.TIMESTAMP64):
        return struct.pack("<q", key)
    if physical == DrakenType.BOOL:
        return struct.pack("<B", key)
    if physical == DrakenType.DECIMAL:
        return _decimal_bytes(key)
    if physical in (DrakenType.FLOAT32, DrakenType.FLOAT64):
        value = _f64_from_ordinal(key)
        if value != value:
            return None
        return struct.pack("<f" if physical == DrakenType.FLOAT32 else "<d", value)
    # shortcut: no string/binary/uuid bounds (lossy 8-byte ordinal prefix), so
    # no pruning on them by any reader; upgrade by carrying real string bounds
    # out of FileStats.
    return None


def _map(pairs: list) -> list:
    return [{"key": key, "value": value} for key, value in pairs]


def data_file_json(row: dict, physical_by_field_id: dict) -> dict:
    """One manifest_entry.data_file for an engine manifest row (the files'
    native statistics, keyed by Iceberg field-id)."""
    lower, upper, nulls, values = [], [], [], []
    record_count = row["record_count"]
    field_ids = row.get("field_ids") or []
    mins = row.get("min_values") or [None] * len(field_ids)
    maxs = row.get("max_values") or [None] * len(field_ids)
    null_counts = row.get("null_counts") or [None] * len(field_ids)
    for field_id, low, high, null_count in zip(field_ids, mins, maxs, null_counts, strict=True):
        if field_id in _ROW_LINEAGE_FIELD_IDS.values():
            continue  # not a column of the table
        physical = physical_by_field_id.get(field_id)
        if physical is None:
            raise ValueError(
                f"Iceberg INSERT: file {row['file_path']!r} has statistics for field id "
                f"{field_id}, which is not a column of the table."
            )
        if physical == DrakenType.VECTOR_FP16:
            continue  # Iceberg counts a list's elements, which the engine does not
        values.append((field_id, record_count))
        if null_count is not None:
            nulls.append((field_id, null_count))
        all_null = null_count is not None and null_count == record_count
        if all_null:
            continue
        if low is not None and (encoded := _bound_bytes(physical, low)) is not None:
            lower.append((field_id, base64.b64encode(encoded).decode("ascii")))
        if high is not None and (encoded := _bound_bytes(physical, high)) is not None:
            upper.append((field_id, base64.b64encode(encoded).decode("ascii")))
    return {
        "content": 0,
        "file_path": row["file_path"],
        "file_format": "PARQUET",
        "partition": {},
        "record_count": record_count,
        "file_size_in_bytes": row["file_size_in_bytes"],
        "column_sizes": None,
        "value_counts": _map(values),
        "null_value_counts": _map(nulls),
        "nan_value_counts": None,
        "lower_bounds": _map(lower),
        "upper_bounds": _map(upper),
        "key_metadata": None,
        "split_offsets": None,
        "equality_ids": None,
        "sort_order_id": None,
    }


# ── Avro schemas (Iceberg spec) ───────────────────────────────────────────────


def _int_map(name: str, field_id: int, key_id: int, value_id: int, value_type: str) -> dict:
    return {
        "name": name,
        "type": [
            "null",
            {
                "type": "array",
                "logicalType": "map",
                "items": {
                    "type": "record",
                    "name": f"k{key_id}_v{value_id}",
                    "fields": [
                        {"name": "key", "type": "int", "field-id": key_id},
                        {"name": "value", "type": value_type, "field-id": value_id},
                    ],
                },
            },
        ],
        "default": None,
        "field-id": field_id,
    }


def _optional(name: str, avro_type: Any, field_id: int) -> dict:
    return {"name": name, "type": ["null", avro_type], "default": None, "field-id": field_id}


MANIFEST_ENTRY_SCHEMA = {
    "type": "record",
    "name": "manifest_entry",
    "fields": [
        {"name": "status", "type": "int", "field-id": 0},
        _optional("snapshot_id", "long", 1),
        _optional("sequence_number", "long", 3),
        _optional("file_sequence_number", "long", 4),
        {
            "name": "data_file",
            "field-id": 2,
            "type": {
                "type": "record",
                "name": "r2",
                "fields": [
                    {"name": "content", "type": "int", "field-id": 134},
                    {"name": "file_path", "type": "string", "field-id": 100},
                    {"name": "file_format", "type": "string", "field-id": 101},
                    {
                        "name": "partition",
                        "field-id": 102,
                        "type": {"type": "record", "name": "r102", "fields": []},
                    },
                    {"name": "record_count", "type": "long", "field-id": 103},
                    {"name": "file_size_in_bytes", "type": "long", "field-id": 104},
                    _int_map("column_sizes", 108, 117, 118, "long"),
                    _int_map("value_counts", 109, 119, 120, "long"),
                    _int_map("null_value_counts", 110, 121, 122, "long"),
                    _int_map("nan_value_counts", 137, 138, 139, "long"),
                    _int_map("lower_bounds", 125, 126, 127, "bytes"),
                    _int_map("upper_bounds", 128, 129, 130, "bytes"),
                    _optional("key_metadata", "bytes", 131),
                    _optional(
                        "split_offsets",
                        {"type": "array", "items": "long", "element-id": 133},
                        132,
                    ),
                    _optional(
                        "equality_ids",
                        {"type": "array", "items": "int", "element-id": 136},
                        135,
                    ),
                    _optional("sort_order_id", "int", 140),
                ],
            },
        },
    ],
}

MANIFEST_FILE_SCHEMA = {
    "type": "record",
    "name": "manifest_file",
    "fields": [
        {"name": "manifest_path", "type": "string", "field-id": 500},
        {"name": "manifest_length", "type": "long", "field-id": 501},
        {"name": "partition_spec_id", "type": "int", "field-id": 502},
        {"name": "content", "type": "int", "field-id": 517},
        {"name": "sequence_number", "type": "long", "field-id": 515},
        {"name": "min_sequence_number", "type": "long", "field-id": 516},
        {"name": "added_snapshot_id", "type": "long", "field-id": 503},
        {"name": "added_files_count", "type": "int", "field-id": 504},
        {"name": "existing_files_count", "type": "int", "field-id": 505},
        {"name": "deleted_files_count", "type": "int", "field-id": 506},
        {"name": "added_rows_count", "type": "long", "field-id": 512},
        {"name": "existing_rows_count", "type": "long", "field-id": 513},
        {"name": "deleted_rows_count", "type": "long", "field-id": 514},
        _optional(
            "partitions",
            {
                "type": "array",
                "element-id": 508,
                "items": {
                    "type": "record",
                    "name": "r508",
                    "fields": [
                        {"name": "contains_null", "type": "boolean", "field-id": 509},
                        _optional("contains_nan", "boolean", 518),
                        _optional("lower_bound", "bytes", 510),
                        _optional("upper_bound", "bytes", 511),
                    ],
                },
            },
            507,
        ),
        _optional("key_metadata", "bytes", 519),
    ],
}


def _names(schema: dict) -> list[str]:
    return [field["name"] for field in schema["fields"]]


def _data_file_schema(entry_schema: dict) -> dict:
    return next(f for f in entry_schema["fields"] if f["name"] == "data_file")["type"]


MANIFEST_ENTRY_SCHEMA_V3 = copy.deepcopy(MANIFEST_ENTRY_SCHEMA)
_data_file_schema(MANIFEST_ENTRY_SCHEMA_V3)["fields"] += [
    _optional("first_row_id", "long", 142),
    _optional("referenced_data_file", "string", 143),
    _optional("content_offset", "long", 144),
    _optional("content_size_in_bytes", "long", 145),
]
MANIFEST_FILE_SCHEMA_V3 = {
    **MANIFEST_FILE_SCHEMA,
    "fields": [*MANIFEST_FILE_SCHEMA["fields"], _optional("first_row_id", "long", 520)],
}
# By format version. Version 2's files must stay as they are: its readers know no other.
_ENTRY_SCHEMAS = {2: MANIFEST_ENTRY_SCHEMA, 3: MANIFEST_ENTRY_SCHEMA_V3}
_MANIFEST_FILE_SCHEMAS = {2: MANIFEST_FILE_SCHEMA, 3: MANIFEST_FILE_SCHEMA_V3}


def new_snapshot_id() -> int:
    """A positive 63-bit id from a random UUID."""
    return uuid.uuid4().int & ((1 << 63) - 1)


def now_ms() -> int:
    return int(time.time() * 1000)


def table_schema_json(table) -> str:
    return json.dumps(table.metadata.schema().json)


def partition_spec_json(table) -> str:
    return json.dumps(table.metadata.partition_spec()["fields"])


# ── refusals ──────────────────────────────────────────────────────────────────

# Table properties that move or reshape data files; this writer honours none of
# them, so a table that sets one is refused rather than written somewhere else.
_REFUSED_PROPERTIES = ("write.data.path", "write.object-storage.enabled", "write.object-storage.path")


def refuse_unwritable(table) -> None:
    name = table.name
    metadata = table.metadata
    written = table.catalog.written_format_versions
    if metadata.format_version not in written:
        raise NotImplementedError(
            f"opteryx-iceberg writes format-version {' and '.join(map(str, written))} tables only "
            f"in this kind of catalog; {name} is format-version {metadata.format_version}."
        )
    if metadata.format_version >= 3 and metadata.next_row_id is None:
        raise ValueError(
            f"Iceberg table metadata: {name} is format-version {metadata.format_version} but has no "
            "next-row-id, so its new rows cannot be given ids."
        )
    if metadata.json.get("encryption-keys") or "encryption.key-id" in metadata.properties:
        raise NotImplementedError(f"opteryx-iceberg does not write encrypted tables ({name}).")
    # The engine fills a column an INSERT leaves out with NULL, and hands over no
    # sign that it did.
    defaulted = [
        f["name"] for f in metadata.schema().json["fields"] if f.get("write-default") is not None
    ]
    if defaulted:
        raise NotImplementedError(
            f"opteryx-iceberg does not write tables whose columns have a default value ({name}: "
            f"{defaulted})."
        )
    if metadata.partition_spec()["fields"]:
        raise NotImplementedError(f"opteryx-iceberg does not write partitioned tables ({name}).")
    present = [key for key in _REFUSED_PROPERTIES if key in metadata.properties]
    file_format = metadata.properties.get("write.format.default", "parquet").lower()
    if present or file_format != "parquet":
        raise NotImplementedError(
            f"opteryx-iceberg writes Parquet data files at the default location only; {name} "
            f"sets {present or ['write.format.default=' + file_format]}."
        )
    embedding = embedding_of(metadata)
    nested = [
        f.name
        for f in metadata.schema().fields
        if isinstance(f.field_type, NESTED_TYPES)
        and (embedding is None or f.field_id != embedding.field_id)
    ]
    if nested:
        raise NotImplementedError(f"opteryx-iceberg does not write nested columns ({name}: {nested}).")


def _location(table) -> str:
    return table.metadata.location.rstrip("/")


# ── data files ────────────────────────────────────────────────────────────────


def open_data_file_writer(
    table,
    io,
    sorted_by=None,
    sorted_descending: bool = False,
    write_options: dict | None = None,
    statistics: bool = True,
):
    from opteryx_catalog.catalog.dataset import open_data_file_writer_at
    from opteryx_catalog.iops.fileio import WRITE_PARQUET_OPTIONS

    from opteryx_iceberg.fileio import IcebergFileIO

    refuse_unwritable(table)
    field_id_by_name = {field.name: field.field_id for field in table.metadata.schema().fields}
    if table.metadata.format_version >= 3:
        field_id_by_name = _ROW_LINEAGE_FIELD_IDS | field_id_by_name
    options = dict(WRITE_PARQUET_OPTIONS if write_options is None else write_options)
    # Other engines read these files, and few of them read ALP, which OPTIMIZE's options
    # turn on for floats.
    options["alp"] = False
    embedding = embedding_of(table.metadata)

    def open_with(names: set[str]):
        field_ids = {name: i for name, i in field_id_by_name.items() if name in names}
        ids_in_file: dict = field_ids
        written = options
        if embedding is not None and embedding.name in names:
            ids_in_file = field_ids | {embedding.name: (embedding.field_id, embedding.element_id)}
            written = options | {"vectors_as_lists": True}
        return open_data_file_writer_at(
            IcebergFileIO(io.properties, io.policy),
            _location(table),
            field_ids,
            sorted_by=sorted_by,
            sorted_descending=sorted_descending,
            write_options={**written, PARQUET_FIELD_IDS_OPTION: ids_in_file},
            statistics=statistics,
        )

    return _TypeCheckedWriter(open_with, table)


class _TypeCheckedWriter:
    """A data file writer that refuses a row group whose column types are not the
    table's. CREATE OR REPLACE ... AS SELECT keeps the table's schema and the
    engine compares column NAMES only, so without this a changed type commits a
    file the table's schema does not describe, which no reader can read.

    The file is opened, by `open_with(column names)`, when the first rows come: the
    Parquet writer takes the field ids of the file's columns and no others, and only the
    rows say which those are. A compaction's carry row ids, and lack a column added to
    the table while it ran."""

    def __init__(self, open_with, table):
        self._writer = None
        self._open_with = open_with
        self.location = _location(table)
        self._name = table.name
        self._types = _column_types(table)
        self._required = {f.name for f in table.metadata.schema().fields if f.required}

    def __getattr__(self, attribute):
        if self._writer is None:
            raise AttributeError(f"{attribute}: no rows written yet")
        return getattr(self._writer, attribute)

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.abort()

    def _open(self, names: set[str]) -> None:
        unknown = names - self._types.keys() - _ROW_LINEAGE_FIELD_IDS.keys()
        if unknown:
            raise ValueError(
                f"Iceberg table {self._name}: the rows to write have {sorted(unknown)}, which the "
                "table does not. If its columns were changed meanwhile, run the statement again."
            )
        missing = self._required - names
        if missing:
            raise ValueError(
                f"Iceberg table {self._name}: the rows to write have no {sorted(missing)}, which "
                "the table requires."
            )
        self._types = {name: wanted for name, wanted in self._types.items() if name in names}
        self._writer = self._open_with(names)

    def write_row_group(self, morsel) -> None:
        if self._writer is None:
            self._open({name.decode() for name in morsel.column_names})
        for name, wanted in self._types.items():
            column = morsel._cxx_column(name)
            if not _same_type(column, wanted):
                raise ValueError(
                    f"Iceberg table {self._name}: column {name!r} is {wanted}, but the rows to "
                    f"write have {column.type_name}. CAST it to the table's type, or DROP the "
                    "table and create it again to change the type."
                )
        self._writer.write_row_group(morsel)


def _same_type(column, wanted) -> bool:
    from opteryx.types.logical_type import parse_column_type

    if column.type != wanted.physical:
        return False
    if wanted.physical not in (
        DrakenType.DECIMAL,
        DrakenType.TIMESTAMP64,
        DrakenType.VECTOR_FP16,
    ):
        return True
    # The physical type does not say a decimal's scale, a timestamp's unit or a vector's length.
    return parse_column_type(column.type_name).logical == wanted.logical


# ── the append commit ─────────────────────────────────────────────────────────


def _column_types(table) -> dict:
    """The table's columns as the engine types them, by name."""
    from opteryx.types.logical_type import parse_column_type

    from opteryx_iceberg.dataset import _display_type

    embedding = embedding_of(table.metadata)
    return {
        field.name: parse_column_type(
            embedding.type_name
            if embedding is not None and field.field_id == embedding.field_id
            else _display_type(field.field_type)
        )
        for field in table.metadata.schema().fields
    }


def _physical_by_field_id(table) -> dict:
    types = _column_types(table)
    return {field.field_id: types[field.name].physical for field in table.metadata.schema().fields}


def _parent_manifest_files(table, parent, io) -> list[dict]:
    """The parent snapshot's manifest-list rows that still hold a live file. A
    manifest of DELETED entries only describes the snapshot that wrote it, so it
    is not carried into the next one."""
    if parent is None:
        return []
    rows = _listed_manifests(table.metadata.format_version, parent, io)
    return [row for row in rows if row["added_files_count"] or row["existing_files_count"]]


def _listed_manifests(format_version: int, snapshot, io) -> list[dict]:
    """Every row of the snapshot's manifest list."""
    from rugo.avro import read_avro

    from opteryx_iceberg.fileio import _ObjectReader

    rows = []
    schema = _MANIFEST_FILE_SCHEMAS[format_version]
    names = _names(schema)
    data = _ObjectReader(io.properties, io.policy).read(snapshot.manifest_list)
    with read_avro(data, columns=names, reader_schema=schema, max_threads=1) as reader:
        for morsel in reader:
            columns = [morsel.column(name).to_pylist() for name in names]
            rows.extend(dict(zip(names, row)) for row in zip(*columns))
    return rows


# manifest entry status
_EXISTING = 0
_ADDED = 1
_DELETED = 2
# what a manifest lists
_DATA = 0
_DELETES = 1


@dataclass(frozen=True, slots=True)
class _Entry:
    """A manifest entry. The snapshot id and sequence numbers of one read from a
    manifest are filled in; an ADDED one to be written leaves the numbers None, for
    readers to inherit from the manifest."""

    status: int
    data_file: dict
    snapshot_id: int | None = None
    sequence_number: int | None = None
    file_sequence_number: int | None = None


def _live_entries(
    table, manifests: list[dict], io, position_deletes: bool = False
) -> list[list[_Entry]]:
    """The live entries of each of `manifests`, as EXISTING ones, for a commit that
    removes some or all of them. `position_deletes` is whether that commit can be made
    to a table with version 2 position delete files."""
    name = table.name
    if any(manifest["partition_spec_id"] != table.metadata.default_spec_id for manifest in manifests):
        raise NotImplementedError(
            f"opteryx-iceberg cannot replace the contents of {name}: it holds files written "
            "under an earlier partition spec."
        )
    if not manifests:
        return []
    with ThreadPoolExecutor() as pool:
        return list(
            pool.map(lambda manifest: _entries_of(table, manifest, io, position_deletes), manifests)
        )


def _entries_of(table, manifest: dict, io, position_deletes: bool) -> list[_Entry]:
    from rugo.avro import read_avro

    from opteryx_iceberg.fileio import _ObjectReader
    from opteryx_iceberg.manifests import _CONTENT_POSITION_DELETES
    from opteryx_iceberg.manifests import _reader_schema

    fields = _names(_data_file_schema(_ENTRY_SCHEMAS[table.metadata.format_version]))
    columns = ["status", "snapshot_id", "sequence_number", "file_sequence_number", "data_file"]
    data = _ObjectReader(io.properties, io.policy).read(manifest["manifest_path"])
    schema = _reader_schema(data)
    if not any(field["name"] == "file_sequence_number" for field in schema["fields"]):
        # a v1 manifest, in a table since upgraded to v2
        schema["fields"].append(_optional("file_sequence_number", "long", 4))
    next_row_id = manifest.get("first_row_id")
    live = []
    with read_avro(data, columns=columns, reader_schema=schema, max_threads=1) as reader:
        for morsel in reader:
            values = [morsel.column(column).to_pylist() for column in columns]
            for status, snapshot_id, sequence, file_sequence, text in zip(*values):
                if status == _DELETED:
                    continue
                # Null means inherited from the manifest, for an ADDED entry.
                if snapshot_id is None:
                    snapshot_id = manifest["added_snapshot_id"]
                if status == _ADDED or manifest["sequence_number"] == 0:
                    inherited = manifest["sequence_number"]
                    sequence = inherited if sequence is None else sequence
                    file_sequence = inherited if file_sequence is None else file_sequence
                data_file = json.loads(text)
                data_file = {key: data_file.get(key) for key in fields}
                if manifest["content"] != _DATA:
                    allowed = position_deletes and data_file["content"] == _CONTENT_POSITION_DELETES
                    equality = "" if data_file["content"] == _CONTENT_POSITION_DELETES else "equality "
                    if not (allowed or _is_vector(data_file)):
                        raise NotImplementedError(
                            f"opteryx-iceberg cannot replace or change the rows of {table.name}: it "
                            f"has merge-on-read {equality}delete files that are not deletion vectors."
                        )
                elif next_row_id is not None and data_file["first_row_id"] is None:
                    # inherited, and to be written down once the entry is not ADDED
                    data_file["first_row_id"] = next_row_id
                    next_row_id += data_file["record_count"]
                live.append(_Entry(_EXISTING, data_file, snapshot_id, sequence, file_sequence))
    return live


def _is_vector(data_file: dict) -> bool:
    return data_file["file_format"].lower() == "puffin"


def _deletes_from(data_file: dict) -> str | None:
    """The one data file the delete file `data_file` has rows of; None when it is a
    position delete file that may have rows of several."""
    from opteryx_iceberg.manifests import _PATH_FIELD_ID

    if data_file["referenced_data_file"]:
        return data_file["referenced_data_file"]
    lower, upper = (
        next((b["value"] for b in data_file[bounds] or () if b["key"] == _PATH_FIELD_ID), None)
        for bounds in ("lower_bounds", "upper_bounds")
    )
    return base64.b64decode(lower).decode() if lower and lower == upper else None


def _assign_row_ids(manifests: list[dict], next_row_id: int) -> int:
    """Give each data manifest without a `first_row_id` one, from `next_row_id` on;
    returns the first id still free. A manifest keeps the one it has. One carried
    from before the table was upgraded to version 3 has none, so the first commit
    after the upgrade is what gives its rows ids. Delete manifests never have one."""
    for manifest in manifests:
        if manifest["content"] == _DATA and manifest["first_row_id"] is None:
            manifest["first_row_id"] = next_row_id
            next_row_id += manifest["added_rows_count"] + manifest["existing_rows_count"]
    return next_row_id


def _summary(parent, manifests: list[tuple[int, list[_Entry]]], replaces: bool, other_deletes: bool) -> dict:
    """The snapshot summary of a commit that writes `manifests`, (content, entries).
    `other_deletes` is whether the table keeps delete files this commit does not touch."""

    def tally(content, status):
        files = [
            entry.data_file
            for held, entries in manifests
            for entry in entries
            if held == content and entry.status == status
        ]
        # a vector is counted by its own size, not that of the file it is in
        sizes = [
            f["content_size_in_bytes" if _is_vector(f) else "file_size_in_bytes"] for f in files
        ]
        return len(files), sum(f["record_count"] for f in files), sum(sizes)

    added, gone = tally(_DATA, _ADDED), tally(_DATA, _DELETED)
    vectors, gone_vectors = tally(_DELETES, _ADDED), tally(_DELETES, _DELETED)
    counters = {}
    if added[0] or not (gone[0] or vectors[0] or gone_vectors[0]):
        counters |= {"added-data-files": added[0], "added-records": added[1]}
    if gone[0]:
        counters |= {"deleted-data-files": gone[0], "deleted-records": gone[1]}
    if vectors[0]:
        counters |= {"added-delete-files": vectors[0], "added-dvs": vectors[0]}
        counters["added-position-deletes"] = vectors[1]
    if gone_vectors[0]:
        counters["removed-delete-files"] = gone_vectors[0]
        dvs = sum(
            entry.status == _DELETED and _is_vector(entry.data_file)
            for content, entries in manifests
            if content == _DELETES
            for entry in entries
        )
        if dvs:
            counters["removed-dvs"] = dvs
        if gone_vectors[0] > dvs:
            counters["removed-position-delete-files"] = gone_vectors[0] - dvs
        counters["removed-position-deletes"] = gone_vectors[1]
    if "added-data-files" in counters or vectors[0]:
        counters["added-files-size"] = added[2] + vectors[2]
    if gone[0] or gone_vectors[0]:
        counters["removed-files-size"] = gone[2] + gone_vectors[2]

    previous = {} if parent is None else parent.summary
    for total, written, change in (
        ("total-data-files", added[0], added[0] - gone[0]),
        ("total-records", added[1], added[1] - gone[1]),
        ("total-files-size", added[2] + vectors[2], added[2] + vectors[2] - gone[2] - gone_vectors[2]),
        ("total-delete-files", vectors[0], vectors[0] - gone_vectors[0]),
        ("total-position-deletes", vectors[1], vectors[1] - gone_vectors[1]),
        ("total-equality-deletes", 0, 0),
    ):
        of_deletes = "delete" in total
        if parent is None or replaces or (of_deletes and total not in previous and not other_deletes):
            count = written  # nothing but what this commit writes
        elif total in previous:
            count = int(previous[total]) + change
        else:
            continue  # an earlier writer left it out: not known
        if count or total in previous or not of_deletes:
            counters[total] = count

    operation = "append"
    if gone[0] or vectors[0] or gone_vectors[0]:
        operation = "overwrite" if added[0] else "delete"
    return {"operation": operation, **{key: str(value) for key, value in counters.items()}}


def _manifest_rows(table, manifest: bytes, statement: str) -> list[dict]:
    """The engine's manifest as rows, every file checked to be under the table."""
    from opteryx_catalog.catalog.manifest import read_manifest_rows

    rows = read_manifest_rows(manifest)
    location = _location(table)
    for row in rows:
        if not row["file_path"].startswith(f"{location}/data/"):
            raise ValueError(
                f"Iceberg {statement}: refusing to register {row['file_path']!r} - it is not "
                f"under {location}/data/."
            )
    return rows


class _StagedSnapshot:
    """One snapshot's metadata files, written to storage but not yet committed."""

    def __init__(self, table, io):
        self._table = table
        self._writer = _object_writer(io)
        self._location = _location(table)
        self._token = uuid.uuid4()
        self.snapshot_id = new_snapshot_id()
        self.sequence_number = table.metadata.last_sequence_number + 1
        self.written: list[str] = []
        self.snapshot = None

    def _write(self, path: str, data: bytes) -> None:
        stream = self._writer.open(path)
        stream.write(data)
        stream.close()
        self.written.append(path)

    def write_vectors(self, positions: dict[str, array]) -> list[_Entry]:
        """Write one Puffin file of deletion vectors, {data file: deleted positions};
        returns the entries that add them."""
        from opteryx_iceberg.puffin import deletion_vector_file

        data, places = deletion_vector_file(positions)
        path = f"{self._location}/data/{self._token}-deletes.puffin"
        self._write(path, data)
        return [
            _Entry(
                _ADDED,
                dict.fromkeys(_names(_data_file_schema(MANIFEST_ENTRY_SCHEMA_V3)))
                | {
                    "content": 1,  # position deletes
                    "file_path": path,
                    "file_format": "PUFFIN",
                    "partition": {},
                    "record_count": len(positions[location]),
                    "file_size_in_bytes": len(data),
                    "referenced_data_file": location,
                    "content_offset": offset,
                    "content_size_in_bytes": size,
                },
            )
            for location, (offset, size) in places.items()
        ]

    def _write_manifest(self, content: int, entries: list[_Entry]) -> dict:
        """Write one manifest of `entries`; returns its manifest-list row."""
        table = self._table
        version = table.metadata.format_version
        path = f"{self._location}/metadata/{self._token}-m{len(self.written)}.avro"
        data = write_avro_file(
            _ENTRY_SCHEMAS[version],
            {
                "schema": table_schema_json(table),
                "schema-id": str(table.metadata.current_schema_id),
                "partition-spec": partition_spec_json(table),
                "partition-spec-id": str(table.metadata.default_spec_id),
                "format-version": str(version),
                "content": "data" if content == _DATA else "deletes",
            },
            {
                "status": (DrakenType.INT32, [entry.status for entry in entries]),
                # the snapshot that added the file, or that removed it
                "snapshot_id": (
                    DrakenType.INT64,
                    [e.snapshot_id if e.status == _EXISTING else self.snapshot_id for e in entries],
                ),
                "sequence_number": (DrakenType.INT64, [entry.sequence_number for entry in entries]),
                "file_sequence_number": (
                    DrakenType.INT64,
                    [entry.file_sequence_number for entry in entries],
                ),
                "data_file": (None, [json.dumps(entry.data_file) for entry in entries]),
            },
        )
        self._write(path, data)
        files = {
            status: [e.data_file["record_count"] for e in entries if e.status == status]
            for status in (_ADDED, _EXISTING, _DELETED)
        }
        kept = [entry.sequence_number for entry in entries if entry.status == _EXISTING]
        return {
            "manifest_path": path,
            "manifest_length": len(data),
            "partition_spec_id": table.metadata.default_spec_id,
            "content": content,
            "sequence_number": self.sequence_number,
            "min_sequence_number": min([self.sequence_number, *kept]),
            "added_snapshot_id": self.snapshot_id,
            "added_files_count": len(files[_ADDED]),
            "existing_files_count": len(files[_EXISTING]),
            "deleted_files_count": len(files[_DELETED]),
            "added_rows_count": sum(files[_ADDED]),
            "existing_rows_count": sum(files[_EXISTING]),
            "deleted_rows_count": sum(files[_DELETED]),
            "partitions": "[]",
            "key_metadata": None,
            "first_row_id": None,
        }

    def write(self, parent, new: list[tuple[int, list[_Entry]]], carried: list[dict], summary: dict):
        """Write the manifests `new`, (content, entries), and the manifest list naming
        them and `carried`, the parent's manifests kept as they are."""
        metadata = self._table.metadata
        manifests = [self._write_manifest(content, entries) for content, entries in new]
        manifests += carried
        first_row_id = added_rows = None
        if metadata.format_version >= 3:
            first_row_id = metadata.next_row_id
            added_rows = _assign_row_ids(manifests, first_row_id) - first_row_id
        schema = _MANIFEST_FILE_SCHEMAS[metadata.format_version]
        list_path = f"{self._location}/metadata/snap-{self.snapshot_id}-1-{self._token}.avro"
        parent_id = None if parent is None else parent.snapshot_id
        self._write(
            list_path,
            write_avro_file(
                schema,
                {
                    "snapshot-id": str(self.snapshot_id),
                    "parent-snapshot-id": "null" if parent_id is None else str(parent_id),
                    "sequence-number": str(self.sequence_number),
                    "format-version": str(metadata.format_version),
                },
                {
                    name: (_MANIFEST_FILE_TYPES[name], [row[name] for row in manifests])
                    for name in _names(schema)
                },
            ),
        )
        self.snapshot = Snapshot(
            snapshot_id=self.snapshot_id,
            parent_snapshot_id=parent_id,
            sequence_number=self.sequence_number,
            timestamp_ms=now_ms(),
            manifest_list=list_path,
            summary=summary,
            schema_id=metadata.current_schema_id,
            first_row_id=first_row_id,
            added_rows=added_rows,
        )

    def updates(self) -> list[dict]:
        return [
            {"action": "add-snapshot", "snapshot": self.snapshot.to_json()},
            {
                "action": "set-snapshot-ref",
                "ref-name": MAIN_BRANCH,
                "type": "branch",
                "snapshot-id": self.snapshot_id,
            },
        ]

    def discard(self) -> None:
        """Remove what was written. Never raises: the caller is already raising
        the reason, and an identity that may create but not delete is common."""
        for path in self.written:
            try:
                self._writer.delete(path)
            except Exception:  # see above
                logger.warning("Could not remove uncommitted Iceberg file %s", path, exc_info=True)


def _object_writer(io):
    from opteryx_iceberg.fileio import _ObjectWriter

    return _ObjectWriter(io.properties, io.policy)


def _publish(table, staged: _StagedSnapshot, data_files: list[str], commit):
    """Run `commit`, the one catalog call that makes `staged` visible; returns the
    table as the catalog then holds it.

    A refusal (`access.is_final`) removes the staged metadata and is raised. Any
    other failure (a 5xx, a dropped connection) does not say whether the commit landed, so the
    table is asked: if it holds the snapshot, the commit succeeded. Otherwise the
    error is raised and NOTHING is deleted - the engine removes a failed
    statement's data files, and a table whose commit did land would be left
    naming files that are gone. Orphaned files are the cheaper mistake.
    """
    from opteryx_iceberg.fileio import keep_files

    try:
        commit()
    except BaseException as exc:
        if is_final(exc):
            staged.discard()
            raise
        keep_files(data_files)
        try:
            current = table.catalog.load_table(table.identifier)
        except Exception:  # noqa: BLE001 - the commit's own error is the one to report
            current = None
        if current is None or current.metadata.snapshot_by_id(staged.snapshot_id) is None:
            raise
        return replace(current, committed=staged.snapshot)
    try:
        current = table.catalog.load_table(table.identifier)
    except Exception:  # the commit landed: raising would have its files deleted
        logger.warning("Could not re-read Iceberg table %s after its commit", table.name, exc_info=True)
        current = table
    return replace(current, committed=staged.snapshot)


def _added(table, rows: list[dict]) -> list[_Entry]:
    """The entries that add the engine's written files."""
    physical = _physical_by_field_id(table)
    return [_Entry(_ADDED, data_file_json(row, physical)) for row in rows]


def _commit_snapshot(table, io, rows: list[dict], statement: str, replaces: bool):
    """One snapshot on `main`: `rows` added to the parent's files, or in place of
    them when `replaces`."""
    parent = table.metadata.current_snapshot()
    carried = _parent_manifest_files(table, parent, io)
    new = []
    if replaces:
        held = {_DATA: [], _DELETES: []}
        for manifest, entries in zip(carried, _live_entries(table, carried, io), strict=True):
            held[manifest["content"]] += [replace(entry, status=_DELETED) for entry in entries]
        new = [(content, entries) for content, entries in held.items() if entries]
        carried = []
        if not rows and not new:
            return table  # already empty
    if rows or not new:
        new.insert(0, (_DATA, _added(table, rows)))
    keeps_deletes = any(manifest["content"] == _DELETES for manifest in carried)
    summary = _summary(parent, new, replaces, keeps_deletes)
    staged = _StagedSnapshot(table, io)
    return _commit_staged(table, staged, parent, new, carried, summary, rows, statement)


def _commit_staged(
    table,
    staged: _StagedSnapshot,
    parent,
    new: list[tuple[int, list[_Entry]]],
    carried: list[dict],
    summary: dict,
    rows: list[dict],
    statement: str,
    first: tuple[dict, ...] = (),
):
    """Write `staged`'s metadata and commit it to `main`, after the updates `first`;
    returns the table after the commit."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    try:
        staged.write(parent, new, carried, summary)
    except BaseException:
        staged.discard()
        raise
    expected = {
        "type": "assert-ref-snapshot-id",
        "ref": MAIN_BRANCH,
        "snapshot-id": None if parent is None else parent.snapshot_id,
    }
    try:
        return _publish(
            table,
            staged,
            [row["file_path"] for row in rows],
            lambda: table.catalog.commit(table, [expected], [*first, *staged.updates()]),
        )
    except CommitConflict as exc:
        # A 409 is a lost race only if the branch moved. Otherwise the service
        # refused for a reason of its own, which its message gives.
        if exc.status_code is not None and not _branch_moved(table, parent):
            raise
        raise SnapshotRaceError(
            f"Iceberg table {table.name} moved on during this {statement}: {exc}"
        ) from exc


def _branch_moved(table, parent) -> bool:
    """Whether `main` is no longer at `parent`; True when that cannot be read."""
    try:
        current = table.catalog.load_table(table.identifier).metadata.current_snapshot()
    except Exception:  # noqa: BLE001 - see docstring
        return True
    return (current and current.snapshot_id) != (parent and parent.snapshot_id)


def table_is_there(catalog, identifier: tuple) -> bool:
    """Whether the catalog holds `identifier`; True when that cannot be read. Asked
    after a refusal that may mean "exists" / "missing", to tell it from one that
    does not."""
    try:
        catalog.load_table(identifier)
    except NoSuchTable:
        return False
    except Exception:  # noqa: BLE001 - see docstring
        return True
    return True


def append_files(table, io, manifest: bytes):
    """Commit the engine's written files as one fast-append snapshot; returns
    the table as the catalog holds it after the commit. `io` is the dataset's
    FileIO: its properties and its location policy govern every write."""
    refuse_unwritable(table)
    rows = _manifest_rows(table, manifest, "INSERT")
    return _commit_snapshot(table, io, rows, "INSERT", replaces=False)


def replace_files(table, io, manifest: bytes):
    """Commit the engine's written files as the table's whole contents, in one
    snapshot; returns the table after the commit."""
    refuse_unwritable(table)
    rows = _manifest_rows(table, manifest, "CREATE OR REPLACE TABLE")
    return _commit_snapshot(table, io, rows, "CREATE OR REPLACE TABLE", replaces=True)


def truncate_table(table, io):
    """Commit a snapshot with no files; returns the table after the commit. A
    table that is already empty is left as it is."""
    refuse_unwritable(table)
    return _commit_snapshot(table, io, [], "TRUNCATE", replaces=True)


# ── DELETE, UPDATE and MERGE ──────────────────────────────────────────────────

# The format version deletion vectors came in with.
_VECTORS_VERSION = 3


def _with_vectors(table) -> tuple[Table, tuple[dict, ...]]:
    """`table` as it must be to hold deletion vectors, and the updates that make it so:
    a version 2 table is upgraded, which its existing files and snapshots need no
    change for."""
    metadata = table.metadata
    if _VECTORS_VERSION not in table.catalog.written_format_versions:
        raise NotImplementedError(
            f"opteryx-iceberg cannot DELETE, UPDATE or MERGE rows of {table.name}: that needs a "
            f"format-version {_VECTORS_VERSION} table, which it writes through a REST catalog only."
        )
    if metadata.format_version >= _VECTORS_VERSION:
        return table, ()
    upgraded = Metadata({**metadata.json, "format-version": _VECTORS_VERSION, "next-row-id": 0})
    update = {"action": "upgrade-format-version", "format-version": _VECTORS_VERSION}
    return replace(table, metadata=upgraded), (update,)


def refuse_row_changes_since(table, baseline: int | None, statement: str) -> None:
    """Raise a lost race unless every snapshot since `baseline`, the one the engine read
    (None: the table had none), added rows or only rewrote files. Any other may have
    changed the rows this statement read. Added rows are not safe for a MERGE: an
    insert-only MERGE is recorded as an "append" like any INSERT, and it may have
    inserted the very rows this one is about to."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    safe_operations = ("replace",) if statement == "MERGE" else ("append", "replace")
    snapshot = table.metadata.current_snapshot()
    while (None if snapshot is None else snapshot.snapshot_id) != baseline:
        parent = None
        safe = snapshot is not None and snapshot.summary.get("operation") in safe_operations
        if safe and snapshot.parent_snapshot_id is not None:
            parent = table.metadata.snapshot_by_id(snapshot.parent_snapshot_id)
            safe = parent is not None  # expired: what it did cannot be known
        if not safe:
            raise SnapshotRaceError(
                f"Iceberg table {table.name} moved on during this {statement}: a commit since "
                f"snapshot {baseline} may have changed the rows it read."
            )
        snapshot = parent


def merge_files(
    table,
    io,
    manifest: bytes,
    positions: dict[str, list[int]],
    statement: str,
    read_vectors: Callable[[list[dict]], dict],
):
    """Commit, as one snapshot, the engine's written files and the removal of the rows
    at `positions`, {data file: row positions}; returns the table after the commit.
    Data files are named as the engine reads them. `read_vectors` reads the deleted rows of the
    manifest rows it is given (`IcebergDataset.delete_vectors_for`).

    A position delete file of the parent that only has rows of the changed data files'
    is removed; one that may have rows of others is kept, and readers use the vector of
    a data file that has one instead.

    The engine read the table before this one was loaded, so what it read may no longer
    be there. It only names rows that were live, in files that were there: a file that
    has gone, or a row already deleted, means another commit won, and committing would
    leave the row that one wrote beside the row this one did. Both are a lost race."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    from opteryx_iceberg.dataset import _deleted_rows
    from opteryx_iceberg.dataset import _reader_path
    from opteryx_iceberg.manifests import plan_data_files

    refuse_unwritable(table)
    rows = _manifest_rows(table, manifest, statement)
    positions = {path: found for path, found in positions.items() if len(found)}
    if not positions:
        # rows to add and none to remove needs no deletion vector
        return _commit_snapshot(table, io, rows, statement, replaces=False)
    table, upgrade = _with_vectors(table)
    parent = table.metadata.current_snapshot()
    listed = _parent_manifest_files(table, parent, io)
    entries_held = _live_entries(table, listed, io, position_deletes=True)
    held = list(zip(listed, entries_held, strict=True))

    files, vectors, has_delete_files = {}, {}, False
    for listing, entries in held:
        for entry in entries:
            data_file = entry.data_file
            if listing["content"] == _DATA:
                files[data_file["file_path"]] = data_file
            elif not _is_vector(data_file):
                has_delete_files = True
            elif vectors.setdefault(data_file["referenced_data_file"], data_file) is not data_file:
                raise ValueError(
                    f"Iceberg table {table.name} has two deletion vectors for "
                    f"{data_file['referenced_data_file']}, so which rows are deleted is not known."
                )
    locations = {_reader_path(location): location for location in files}
    gone = [path for path in positions if path not in locations]
    if gone:
        raise SnapshotRaceError(
            f"Iceberg table {table.name} moved on during this {statement}: {gone[0]} is no longer "
            "one of its files."
        )
    positions = {locations[path]: found for path, found in positions.items()}
    for location in positions:
        if files[location]["file_format"].lower() != "parquet":
            raise NotImplementedError(
                f"opteryx-iceberg cannot {statement} rows of {table.name}: {location} is not a "
                "Parquet file, and deleted rows are only read from those."
            )

    if has_delete_files:
        # which of them apply to a data file is the planner's to say
        planned = {f.file_path: _deleted_rows(f) for f in plan_data_files(io, parent, table.name, {})}
        deleted_before = {location: planned[location] for location in positions if planned[location]}
    else:
        deleted_before = {
            location: {
                "delete_file_path": vectors[location]["file_path"],
                "delete_content_offset": vectors[location]["content_offset"],
                "delete_content_size": vectors[location]["content_size_in_bytes"],
                "deleted_record_count": vectors[location]["record_count"],
            }
            for location in positions
            if location in vectors
        }
    before = read_vectors(
        [{"file_path": location, **where} for location, where in deleted_before.items()]
    )
    emptied, deleted = set(), {}
    for location, found in positions.items():
        new, old = set(found), set(before.get(location, ()))
        count = files[location]["record_count"]
        if min(new) < 0 or max(new) >= count:
            raise ValueError(
                f"Iceberg {statement}: a row position is outside {location}, which has {count} rows."
            )
        if new & old:
            raise SnapshotRaceError(
                f"Iceberg table {table.name} moved on during this {statement}: another commit "
                f"changed {len(new & old)} of the same rows."
            )
        if len(new) + len(old) == count:
            emptied.add(location)
        else:
            deleted[location] = array("I", sorted(new | old))

    staged = _StagedSnapshot(table, io)
    try:
        new_vectors = staged.write_vectors(deleted) if deleted else []
    except BaseException:
        staged.discard()
        raise
    new, carried, keeps_deletes = [], [], False
    if rows:
        new.append((_DATA, _added(table, rows)))
    if new_vectors:
        new.append((_DELETES, new_vectors))
    for listing, entries in held:
        # A manifest that names a removed file, or deletes this commit replaces or no
        # longer needs, is written again without it; any other is carried as it is.
        content = listing["content"]
        after = [
            replace(entry, status=_DELETED)
            if (
                entry.data_file["file_path"] in emptied
                if content == _DATA
                else _deletes_from(entry.data_file) in positions
            )
            else entry
            for entry in entries
        ]
        if after == entries:
            carried.append(listing)
        else:
            new.append((content, after))
        keeps_deletes |= content == _DELETES and any(entry.status == _EXISTING for entry in after)
    summary = _summary(parent, new, False, keeps_deletes)
    return _commit_staged(table, staged, parent, new, carried, summary, rows, statement, upgrade)


# ── OPTIMIZE ──────────────────────────────────────────────────────────────────

def row_lineage(table, io, snapshot_id: int | None) -> dict[str, tuple[int, int]]:
    """{data file, as the engine names it: (its first row id, its sequence number)} for the
    files of a version 3 snapshot. A row whose file does not state them has the id
    `first row id + position in the file` and was last changed by that commit. The first
    row id is -1 for a file whose rows have no ids yet: the table was upgraded to version 3
    and nothing has been committed since."""
    from opteryx_iceberg.dataset import _reader_path

    snapshot = None if snapshot_id is None else table.metadata.snapshot_by_id(snapshot_id)
    listed = _parent_manifest_files(table, snapshot, io)
    data = [listing for listing in listed if listing["content"] == _DATA]
    with ThreadPoolExecutor() as pool:
        listed = pool.map(lambda manifest: _entries_of(table, manifest, io, True), data)
        return {
            _reader_path(entry.data_file["file_path"]): (
                -1 if entry.data_file["first_row_id"] is None else entry.data_file["first_row_id"],
                entry.sequence_number,
            )
            for entries in listed
            for entry in entries
        }


# How often a compaction is committed: again once, on the new head, after a lost race.
_COMPACTION_ATTEMPTS = 2


def compact_files(table, io, manifest: bytes, retired: list[str], baseline: int | None):
    """Commit, as one "replace" snapshot, the engine's written files in place of the data
    files `retired`, whose live rows they hold; returns the table after the commit.
    `retired` are named as the engine reads them, in the snapshot `baseline` it read.

    A commit since then is no obstacle unless it touched one of those files: each must
    still be in the table with the same rows deleted. So a table taking a steady stream of
    appends can still be compacted. The rows are counted, and a difference is refused: a
    compaction changes no row, so one means rows were lost or made up on the way."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    for attempt in range(1, _COMPACTION_ATTEMPTS + 1):
        try:
            return _compact_once(table, io, manifest, set(retired), baseline)
        except SnapshotRaceError:
            if attempt == _COMPACTION_ATTEMPTS:
                raise
            head = table.metadata.current_snapshot()
            table = table.catalog.load_table(table.identifier)
            if table.metadata.current_snapshot() == head:
                raise  # not a commit that got in first: trying again changes nothing


def _compact_once(table, io, manifest: bytes, retired: set[str], baseline: int | None):
    from opteryx_catalog.exceptions import CompactionInvariantError
    from opteryx_catalog.exceptions import SnapshotRaceError

    from opteryx_iceberg.dataset import _deleted_rows
    from opteryx_iceberg.dataset import _reader_path
    from opteryx_iceberg.manifests import plan_data_files

    refuse_unwritable(table)
    if not retired:
        raise ValueError("Iceberg OPTIMIZE: no file to replace.")
    rows = _manifest_rows(table, manifest, "OPTIMIZE")
    parent = table.metadata.current_snapshot()
    read = None if baseline is None else table.metadata.snapshot_by_id(baseline)
    if parent is None or read is None:
        raise SnapshotRaceError(
            f"Iceberg table {table.name} moved on during this OPTIMIZE: snapshot {baseline}, which "
            "it read, is no longer there."
        )

    def planned(snapshot):
        return {_reader_path(f.file_path): f for f in plan_data_files(io, snapshot, table.name, {})}

    now = planned(parent)
    then = now if read.snapshot_id == parent.snapshot_id else planned(read)
    for path in retired:
        if path not in then:
            raise ValueError(f"Iceberg OPTIMIZE: {path} is not a file of snapshot {baseline}.")
        if path not in now or _deleted_rows(now[path]) != _deleted_rows(then[path]):
            raise SnapshotRaceError(
                f"Iceberg table {table.name} moved on during this OPTIMIZE: another commit "
                f"changed or removed {path}."
            )
    live = sum(
        now[path].record_count - _deleted_rows(now[path]).get("deleted_record_count", 0)
        for path in retired
    )
    written = sum(row["record_count"] for row in rows)
    if written != live:
        raise CompactionInvariantError(
            f"Iceberg OPTIMIZE of {table.name}: {len(retired)} files hold {live} rows and the "
            f"files written in their place hold {written}. Nothing was committed."
        )

    # A position delete file goes with the last data file it has rows of.
    still_applied = {
        path
        for name, data_file in now.items()
        if name not in retired and data_file.position_deletes is not None
        for path in data_file.position_deletes.paths
    }
    spent = {
        path
        for name in retired
        if now[name].position_deletes is not None
        for path in now[name].position_deletes.paths
    } - still_applied

    def goes(content, data_file) -> bool:
        if content == _DATA:
            return _reader_path(data_file["file_path"]) in retired
        if _is_vector(data_file):
            return _reader_path(data_file["referenced_data_file"]) in retired
        return data_file["file_path"] in spent

    listed = _parent_manifest_files(table, parent, io)
    # Every manifest that names a file which goes is written again, all of them as one, so
    # compacting the files of many small commits leaves one manifest and not one of each.
    merged = {_DATA: _added(table, rows), _DELETES: []}
    carried, keeps_deletes = [], False
    held = _live_entries(table, listed, io, position_deletes=True)
    for listing, entries in zip(listed, held, strict=True):
        content = listing["content"]
        after = [
            replace(entry, status=_DELETED) if goes(content, entry.data_file) else entry
            for entry in entries
        ]
        if after == entries:
            carried.append(listing)
        else:
            merged[content] += after
        keeps_deletes |= content == _DELETES and any(entry.status == _EXISTING for entry in after)
    new = [(content, entries) for content, entries in merged.items() if entries]
    summary = _summary(parent, new, False, keeps_deletes) | {"operation": "replace"}
    staged = _StagedSnapshot(table, io)
    return _commit_staged(table, staged, parent, new, carried, summary, rows, "OPTIMIZE")


def refuse_changed_columns(table, schema_id: int, statement: str) -> None:
    """Refuse a statement that moves rows it read under the schema `schema_id` when one of
    those columns is no longer the table's. A written column is given the id its NAME has
    now, so the values of one dropped since would come back as another's. A column added
    since is no obstacle: the files lack it, as the ones they replace do."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    metadata = table.metadata
    current = {f.field_id: (f.name, f.field_type) for f in metadata.schema().fields}
    read = metadata.schemas.get(schema_id)
    if read is None or any(
        current.get(f.field_id) != (f.name, f.field_type) for f in read.fields
    ):
        raise SnapshotRaceError(
            f"Iceberg table {table.name} moved on during this {statement}: columns it read were "
            "dropped, renamed or changed."
        )


# ── CREATE TABLE ... AS SELECT ────────────────────────────────────────────────


class StagedLocation(str):
    """Where a staged create puts its table, with that table.

    The engine hands a statement's location back for each later file and for the
    commit. The create must not be staged again then: a catalog may refuse a
    location that already has files (Lakekeeper does)."""

    def __new__(cls, table: Table):
        staged = super().__new__(cls, _location(table))
        staged.table = table
        return staged


def stage_create(catalog, identifier: tuple, schema: Any) -> Table:
    """The table a create of `identifier` will make. Nothing exists until its
    commit; the catalog has only said where the table will be.

    An embedding column is declared in the metadata returned, so that its files are
    written as its table's are, but without its embedder: `create_with_files` is told it."""
    table = catalog.create_table(
        identifier,
        iceberg_schema(schema),
        {"format-version": str(NEW_TABLE_VERSION)},
        stage=True,
    )
    column = embedding_column(schema)
    if column is not None:
        table = _declared(table, column, identity="")
    refuse_unwritable(table)
    return table


def _declared(table: Table, column: Any, identity: str) -> Table:
    """The staged `table` with the property that says what `column`, an embedding
    column of the schema it was staged from, is."""
    fields = {field.name: field.field_id for field in table.metadata.schema().fields}
    value = property_value(
        fields[column.name],
        fields[column.purpose["describes"]],
        column.column_type.logical.dimension,
        identity,
    )
    properties = {**table.metadata.properties, PROPERTY: value}
    return replace(table, metadata=Metadata({**table.metadata.json, "properties": properties}))


def _create_updates(metadata: Metadata) -> list[dict]:
    """The updates that make a staged table: everything the catalog staged, put
    back to it. -1 is the protocol's "the one just added". CREATE TABLE here makes
    unpartitioned, unsorted tables only."""
    return [
        {"action": "assign-uuid", "uuid": metadata.json["table-uuid"]},
        {"action": "upgrade-format-version", "format-version": metadata.format_version},
        {"action": "add-schema", "schema": metadata.schema().json},
        {"action": "set-current-schema", "schema-id": -1},
        {"action": "add-spec", "spec": {"spec-id": 0, "fields": []}},
        {"action": "set-default-spec", "spec-id": -1},
        {"action": "add-sort-order", "sort-order": {"order-id": 0, "fields": []}},
        {"action": "set-default-sort-order", "sort-order-id": -1},
        {"action": "set-location", "location": metadata.location},
        {"action": "set-properties", "updates": metadata.properties},
    ]


def create_with_files(
    table: Table, io, manifest: bytes, schema: Any = None, identity: str | None = None
) -> Table:
    """Commit a staged create with the engine's written files as the table's
    first snapshot, in one catalog commit; returns the created table. `identity` names
    the embedder of the embedding column of `schema`, if it has one."""
    from opteryx_catalog.exceptions import DatasetAlreadyExists

    column = embedding_column(schema)
    if (column is None) != (not identity):
        raise ValueError(
            f"Iceberg table {table.name}: an embedding column and its embedder are declared "
            "together, or not at all."
        )
    if column is not None:
        table = _declared(table, column, identity)
    rows = _manifest_rows(table, manifest, "CREATE TABLE AS")
    staged = _StagedSnapshot(table, io)
    updates = _create_updates(table.metadata)
    try:
        if rows:
            new = [(_DATA, _added(table, rows))]
            staged.write(None, new, [], _summary(None, new, False, False))
            updates += staged.updates()
    except BaseException:
        staged.discard()
        raise
    try:
        return _publish(
            table,
            staged,
            [row["file_path"] for row in rows],
            lambda: table.catalog.commit(table, [{"type": "assert-create"}], updates),
        )
    except (CommitConflict, TableAlreadyExists) as exc:
        if exc.status_code is not None and not table_is_there(table.catalog, table.identifier):
            raise
        raise DatasetAlreadyExists(f"Dataset already exists: {table.name}") from exc


# Manifest-list column -> DrakenType of its plain column; None = JSON text
# encoded against the schema field (the nested `partitions`).
_MANIFEST_FILE_TYPES = {
    "manifest_path": DrakenType.VARCHAR,
    "manifest_length": DrakenType.INT64,
    "partition_spec_id": DrakenType.INT32,
    "content": DrakenType.INT32,
    "sequence_number": DrakenType.INT64,
    "min_sequence_number": DrakenType.INT64,
    "added_snapshot_id": DrakenType.INT64,
    "added_files_count": DrakenType.INT32,
    "existing_files_count": DrakenType.INT32,
    "deleted_files_count": DrakenType.INT32,
    "added_rows_count": DrakenType.INT64,
    "existing_rows_count": DrakenType.INT64,
    "deleted_rows_count": DrakenType.INT64,
    "partitions": None,
    "key_metadata": DrakenType.VARBINARY,
    "first_row_id": DrakenType.INT64,
}


def write_avro_file(schema: dict, metadata: dict, columns: dict) -> bytes:
    """One Avro container, written by rugo to `schema` with header `metadata`.
    `columns` maps a field name to (DrakenType, values) for a plain column, or
    (None, JSON texts) for a nested one (bytes in base64)."""
    from draken.interop.vector_sequence import vector_from_sequence
    from draken.morsels.morsel import Morsel
    from rugo.avro import write_avro

    names = list(columns)
    vectors = [
        vector_from_sequence(values, DrakenType.VARCHAR if dtype is None else dtype)
        for dtype, values in columns.values()
    ]
    return write_avro(
        Morsel.from_vectors(names, vectors),
        schema=schema,
        metadata=metadata,
        json_columns=[name for name, (dtype, _) in columns.items() if dtype is None],
        json_bytes="base64",
    )
