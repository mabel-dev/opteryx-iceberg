"""Tier 2: CREATE SCHEMA, CREATE TABLE [AS SELECT], INSERT, CREATE OR REPLACE
TABLE ... AS SELECT and TRUNCATE on an Iceberg table.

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

A CREATE TABLE ... AS SELECT is a staged create: the catalog says where the
table will be, the files are written there, and the one commit that creates the
table also adds its first snapshot.

Scope: format-version 2, unpartitioned, unsorted tables with default
properties - what CREATE TABLE here creates. Anything else is refused by name.
"""

from __future__ import annotations

import base64
import json
import logging
import struct
import time
import uuid
from typing import Any

from draken.draken_native import DrakenType

from opteryx_iceberg.access import is_final
from opteryx_iceberg.errors import CommitConflict
from opteryx_iceberg.errors import NoSuchTable
from opteryx_iceberg.errors import TableAlreadyExists
from opteryx_iceberg.metadata import MAIN_BRANCH
from opteryx_iceberg.metadata import NESTED_TYPES
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Snapshot
from opteryx_iceberg.metadata import Table

logger = logging.getLogger(__name__)

FORMAT_VERSION = 2

# rugo's Parquet writer option that stamps each column's Iceberg field-id into
# the file's schema - what every Iceberg reader matches columns by.
PARQUET_FIELD_IDS_OPTION = "field_ids"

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
    may re-assign them, so callers read the created table's schema back."""
    return {
        "type": "struct",
        "schema-id": 0,
        "fields": [
            {
                "id": index,
                "name": column.name,
                "type": _iceberg_type(column.column_type, column.name),
                "required": not column.nullable,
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
        physical = physical_by_field_id.get(field_id)
        if physical is None:
            raise ValueError(
                f"Iceberg INSERT: file {row['file_path']!r} has statistics for field id "
                f"{field_id}, which is not a column of the table."
            )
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


# ── Avro schemas (Iceberg spec, format-version 2) ────────────────────────────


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

# The manifest-list columns carried over verbatim from the parent snapshot's
# list; `partitions` is the one nested column.
MANIFEST_FILE_COLUMNS = [field["name"] for field in MANIFEST_FILE_SCHEMA["fields"]]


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
    if metadata.format_version != FORMAT_VERSION:
        raise NotImplementedError(
            f"opteryx-iceberg writes format-version {FORMAT_VERSION} tables only; "
            f"{name} is format-version {metadata.format_version}."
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
    nested = [f.name for f in metadata.schema().fields if isinstance(f.field_type, NESTED_TYPES)]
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
    options = dict(WRITE_PARQUET_OPTIONS if write_options is None else write_options)
    options[PARQUET_FIELD_IDS_OPTION] = field_id_by_name
    writer = open_data_file_writer_at(
        IcebergFileIO(io.properties, io.policy),
        _location(table),
        field_id_by_name,
        sorted_by=sorted_by,
        sorted_descending=sorted_descending,
        write_options=options,
        statistics=statistics,
    )
    return _TypeCheckedWriter(writer, table)


class _TypeCheckedWriter:
    """A data file writer that refuses a row group whose column types are not the
    table's. CREATE OR REPLACE ... AS SELECT keeps the table's schema and the
    engine compares column NAMES only, so without this a changed type commits a
    file the table's schema does not describe, which no reader can read."""

    def __init__(self, writer, table):
        self._writer = writer
        self._name = table.name
        self._types = _column_types(table)

    def __getattr__(self, attribute):
        return getattr(self._writer, attribute)

    def write_row_group(self, morsel) -> None:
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
    if wanted.physical not in (DrakenType.DECIMAL, DrakenType.TIMESTAMP64):
        return True
    # The physical type does not say a decimal's scale or a timestamp's unit.
    return parse_column_type(column.type_name).logical == wanted.logical


# ── the append commit ─────────────────────────────────────────────────────────


def _column_types(table) -> dict:
    """The table's columns as the engine types them, by name."""
    from opteryx.types.logical_type import parse_column_type

    from opteryx_iceberg.dataset import _display_type

    return {
        field.name: parse_column_type(_display_type(field.field_type))
        for field in table.metadata.schema().fields
    }


def _physical_by_field_id(table) -> dict:
    types = _column_types(table)
    return {field.field_id: types[field.name].physical for field in table.metadata.schema().fields}


def _parent_manifest_files(table, parent, io) -> list[dict]:
    """The parent snapshot's manifest-list rows that still hold a live file. A
    manifest of DELETED entries only describes the snapshot that wrote it, so it
    is not carried into the next one."""
    from rugo.avro import read_avro

    from opteryx_iceberg.fileio import _ObjectReader

    if parent is None:
        return []
    rows = []
    data = _ObjectReader(io.properties, io.policy).read(parent.manifest_list)
    with read_avro(data, columns=MANIFEST_FILE_COLUMNS, reader_schema=MANIFEST_FILE_SCHEMA, max_threads=1) as reader:
        for morsel in reader:
            columns = [morsel.column(name).to_pylist() for name in MANIFEST_FILE_COLUMNS]
            rows.extend(dict(zip(MANIFEST_FILE_COLUMNS, row)) for row in zip(*columns))
    return [row for row in rows if row["added_files_count"] or row["existing_files_count"]]


_DATA_FILE_FIELDS = [
    field["name"]
    for field in next(f for f in MANIFEST_ENTRY_SCHEMA["fields"] if f["name"] == "data_file")["type"]["fields"]
]


def _live_entries(table, manifests: list[dict], io) -> list[tuple]:
    """(sequence number, file sequence number, data_file) of every live data file
    in `manifests`, for a commit that removes them all."""
    from rugo.avro import read_avro

    from opteryx_iceberg.fileio import _ObjectReader
    from opteryx_iceberg.manifests import _reader_schema

    name = table.name
    if any(manifest["content"] != 0 for manifest in manifests):
        raise NotImplementedError(
            f"opteryx-iceberg cannot replace the contents of {name}: it has merge-on-read delete files."
        )
    if any(manifest["partition_spec_id"] != table.metadata.default_spec_id for manifest in manifests):
        raise NotImplementedError(
            f"opteryx-iceberg cannot replace the contents of {name}: it holds files written "
            "under an earlier partition spec."
        )
    reader = _ObjectReader(io.properties, io.policy)
    columns = ["status", "sequence_number", "file_sequence_number", "data_file"]
    live = []
    for manifest in manifests:
        data = reader.read(manifest["manifest_path"])
        schema = _reader_schema(data)
        if not any(field["name"] == "file_sequence_number" for field in schema["fields"]):
            # a v1 manifest, in a table since upgraded to v2
            schema["fields"].append(_optional("file_sequence_number", "long", 4))
        with read_avro(data, columns=columns, reader_schema=schema, max_threads=1) as entries:
            for morsel in entries:
                values = [morsel.column(column).to_pylist() for column in columns]
                for status, sequence, file_sequence, text in zip(*values):
                    if status == _DELETED:
                        continue
                    # Null means inherited from the manifest, for an ADDED entry.
                    if status == _ADDED or manifest["sequence_number"] == 0:
                        inherited = manifest["sequence_number"]
                        sequence = inherited if sequence is None else sequence
                        file_sequence = inherited if file_sequence is None else file_sequence
                    data_file = json.loads(text)
                    live.append(
                        (sequence, file_sequence, {key: data_file.get(key) for key in _DATA_FILE_FIELDS})
                    )
    return live


_ADDED = 1
_DELETED = 2


def _summary(parent, added: list[dict], removed: list[dict], replaces: bool) -> dict:
    """`added` / `removed` are the data_file records the snapshot adds / removes."""
    def tally(data_files):
        return (
            len(data_files),
            sum(data_file["record_count"] for data_file in data_files),
            sum(data_file["file_size_in_bytes"] for data_file in data_files),
        )

    files, records, size = tally(added)
    counters = {}
    if added or not removed:
        counters |= {"added-data-files": files, "added-records": records, "added-files-size": size}
    if removed:
        gone_files, gone_records, gone_size = tally(removed)
        counters |= {
            "deleted-data-files": gone_files,
            "deleted-records": gone_records,
            "removed-files-size": gone_size,
        }
    previous = {} if parent is None else parent.summary
    for total, count in (
        ("total-data-files", files),
        ("total-records", records),
        ("total-files-size", size),
    ):
        if parent is None or replaces:
            counters[total] = count
        elif total in previous:
            counters[total] = int(previous[total]) + count
    operation = "append"
    if removed:
        operation = "overwrite" if added else "delete"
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

    def _write_manifest(self, status: int, entries: list[tuple]) -> dict:
        """Write one data manifest of `entries` (as `_live_entries` returns them),
        all with `status`; returns its manifest-list row."""
        table = self._table
        path = f"{self._location}/metadata/{self._token}-m{len(self.written)}.avro"
        data = write_avro_file(
            MANIFEST_ENTRY_SCHEMA,
            {
                "schema": table_schema_json(table),
                "schema-id": str(table.metadata.current_schema_id),
                "partition-spec": partition_spec_json(table),
                "partition-spec-id": str(table.metadata.default_spec_id),
                "format-version": str(FORMAT_VERSION),
                "content": "data",
            },
            {
                "status": (DrakenType.INT32, [status] * len(entries)),
                "snapshot_id": (DrakenType.INT64, [self.snapshot_id] * len(entries)),
                "sequence_number": (DrakenType.INT64, [entry[0] for entry in entries]),
                "file_sequence_number": (DrakenType.INT64, [entry[1] for entry in entries]),
                "data_file": (None, [json.dumps(entry[2]) for entry in entries]),
            },
        )
        self._write(path, data)
        files, rows = len(entries), sum(entry[2]["record_count"] for entry in entries)
        added = status == _ADDED
        return {
            "manifest_path": path,
            "manifest_length": len(data),
            "partition_spec_id": table.metadata.default_spec_id,
            "content": 0,
            "sequence_number": self.sequence_number,
            "min_sequence_number": self.sequence_number,
            "added_snapshot_id": self.snapshot_id,
            "added_files_count": files if added else 0,
            "existing_files_count": 0,
            "deleted_files_count": 0 if added else files,
            "added_rows_count": rows if added else 0,
            "existing_rows_count": 0,
            "deleted_rows_count": 0 if added else rows,
            "partitions": "[]",
            "key_metadata": None,
        }

    def write(self, parent, added: list[dict], removed: list[tuple], carried: list[dict], replaces: bool):
        manifests = []
        if added or not removed:
            manifests.append(self._write_manifest(_ADDED, [(None, None, row) for row in added]))
        if removed:
            manifests.append(self._write_manifest(_DELETED, removed))
        manifests.extend(carried)
        list_path = f"{self._location}/metadata/snap-{self.snapshot_id}-1-{self._token}.avro"
        parent_id = None if parent is None else parent.snapshot_id
        self._write(
            list_path,
            write_avro_file(
                MANIFEST_FILE_SCHEMA,
                {
                    "snapshot-id": str(self.snapshot_id),
                    "parent-snapshot-id": "null" if parent_id is None else str(parent_id),
                    "sequence-number": str(self.sequence_number),
                    "format-version": str(FORMAT_VERSION),
                },
                {
                    name: (_MANIFEST_FILE_TYPES[name], [row[name] for row in manifests])
                    for name in MANIFEST_FILE_COLUMNS
                },
            ),
        )
        self.snapshot = Snapshot(
            snapshot_id=self.snapshot_id,
            parent_snapshot_id=parent_id,
            sequence_number=self.sequence_number,
            timestamp_ms=now_ms(),
            manifest_list=list_path,
            summary=_summary(parent, added, [entry[2] for entry in removed], replaces),
            schema_id=self._table.metadata.current_schema_id,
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


def refuse_materialized_view(produced_by: str | None) -> None:
    """Refuse a commit that would fill a materialized view, BEFORE it is made. The
    engine registers a view only after its rows are committed, so refusing the
    registration instead would leave a plain table under the view's name."""
    if produced_by is not None and produced_by.startswith("view:"):
        raise NotImplementedError(
            "opteryx-iceberg does not support materialized views: an Iceberg catalog has no "
            "triggers to refresh one."
        )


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
        return current
    try:
        return table.catalog.load_table(table.identifier)
    except Exception:  # the commit landed: raising would have its files deleted
        logger.warning("Could not re-read Iceberg table %s after its commit", table.name, exc_info=True)
        return table


def _commit_snapshot(table, io, rows: list[dict], statement: str, replaces: bool):
    """One snapshot on `main`: `rows` added to the parent's files, or in place of
    them when `replaces`."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    parent = table.metadata.current_snapshot()
    carried = _parent_manifest_files(table, parent, io)
    removed = []
    if replaces:
        removed, carried = _live_entries(table, carried, io), []
        if not rows and not removed:
            return table  # already empty
    physical = _physical_by_field_id(table)
    staged = _StagedSnapshot(table, io)
    try:
        staged.write(parent, [data_file_json(row, physical) for row in rows], removed, carried, replaces)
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
            lambda: table.catalog.commit(table, [expected], staged.updates()),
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
    commit; the catalog has only said where the table will be."""
    table = catalog.create_table(
        identifier,
        iceberg_schema(schema),
        {"format-version": str(FORMAT_VERSION)},
        stage=True,
    )
    refuse_unwritable(table)
    return table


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


def create_with_files(table: Table, io, manifest: bytes) -> Table:
    """Commit a staged create with the engine's written files as the table's
    first snapshot, in one catalog commit; returns the created table."""
    from opteryx_catalog.exceptions import DatasetAlreadyExists

    rows = _manifest_rows(table, manifest, "CREATE TABLE AS")
    physical = _physical_by_field_id(table)
    staged = _StagedSnapshot(table, io)
    updates = _create_updates(table.metadata)
    try:
        if rows:
            staged.write(None, [data_file_json(row, physical) for row in rows], [], [], False)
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
