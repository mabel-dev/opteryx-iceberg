"""A snapshot's live data files, read from Iceberg's manifest list and manifests
with rugo's Avro reader - in place of pyiceberg's `table.scan().plan_files()`.

The catalog client supplies the table's metadata (snapshots, schemas); only
the Avro side of planning moves here (opteryx-core docs/AVRO_READER_DESIGN.md §9,
D4 "Python in the backend for starters"). The decisions are pyiceberg's local
`plan_files()` with no row filter, made the same way:

- manifest list -> manifests. A DELETES manifest whose sequence number is below
  the smallest data sequence number is not opened (its deletes predate the data).
- entries with status DELETED are dropped, as are files with record_count 0
  (pyiceberg's metrics evaluator excludes empty files by default).
- sequence numbers are inherited from the manifest list entry when null and the
  entry is ADDED (or the manifest's own sequence number is 0, v1).
- a v3 deletion vector (a position delete whose file format is PUFFIN) applies to
  the one data file it names, with sequence number >= the data file's. The data
  file carries where the vector is, and the reader subtracts it
  (`IcebergDataset.delete_vectors_for`). Position delete files that also match the
  data file are superseded by it, as the spec says, and are not read.
- a delete state that contradicts itself is refused, not resolved: two vectors on
  one data file, or a vector filed under another partition than its data file's.
- v2 position delete files are matched to data files by exact referenced path, or by
  partition (spec id + partition value) with sequence number >= the data file's
  and the delete's file_path bounds covering the data file's path. Those files are
  read here, not only named: one may hold rows of several data files, or none of
  this one's, and a data file's count of deleted rows has to be exact.
- any live equality delete is refused.

A data file's bounds come out as the opteryx manifest's lists - field ids,
ordinal min/max keys, null counts - decoded natively
(`opteryx.compiled.planner.native_manifest.iceberg_bounds`). A position delete
file's `file_path` bounds stay bytes, read in Python: only delete manifests
carry them, and they are only compared.

v1 and v2 manifests are read through one reader schema each: the file's own
schema, with the v2-only fields added as defaults where the file lacks them
(`content` 0 = DATA, sequence numbers 0 in the list, null in the entry) -
what the Iceberg spec says those fields are in v1.

An identity partition value is the value of every row of its file, so a data file may
leave the column out: `partition_values` gives the engine what to read in its place.

Decoded manifests are cached for the life of the process (`_ManifestCache`): a
manifest is written once and carried from snapshot to snapshot, so planning the
snapshot after a commit reads its manifest list and the manifests it added.

Manifest lists are always planned here, locally. A REST catalog configured for
server-side scan planning is not consulted for a plan.
"""

from __future__ import annotations

import base64
import json
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from sys import getsizeof
from typing import Any

from draken.draken_native import DrakenType
from opteryx.compiled.planner.native_manifest import iceberg_bounds
from opteryx.compiled.planner.native_manifest import iceberg_position_deletes
from rugo.avro import read_avro
from rugo.avro import read_metadata
from rugo.parquet import read_parquet

# Iceberg's reserved field id for a position delete file's `file_path` column.
_PATH_FIELD_ID = 2147483546

_STATUS_DELETED = 2
_STATUS_ADDED = 1
_CONTENT_DATA = 0
_CONTENT_POSITION_DELETES = 1
_CONTENT_EQUALITY_DELETES = 2
_MANIFEST_CONTENT_DELETES = 1
_DATA_FILE_FORMATS = ("parquet", "avro", "orc")
# The file format that makes a position delete entry a deletion vector (v3).
_DELETION_VECTOR_FORMAT = "puffin"

_LIST_COLUMNS = [
    "manifest_path",
    "partition_spec_id",
    "content",
    "sequence_number",
    "min_sequence_number",
]
# v2 manifest-list fields a v1 list does not carry, by field id.
_LIST_DEFAULTS = [
    {"name": "content", "type": "int", "default": 0, "field-id": 517},
    {"name": "sequence_number", "type": "long", "default": 0, "field-id": 515},
    {"name": "min_sequence_number", "type": "long", "default": 0, "field-id": 516},
]

_ENTRY_COLUMNS = [
    "status",
    "sequence_number",
    "data_file.content",
    "data_file.file_path",
    "data_file.file_format",
    "data_file.record_count",
    "data_file.file_size_in_bytes",
]
_REFERENCED = "data_file.referenced_data_file"
_BLOB_OFFSET = "data_file.content_offset"
_BLOB_SIZE = "data_file.content_size_in_bytes"
_LOWER = "data_file.lower_bounds"
_UPPER = "data_file.upper_bounds"
_NULLS = "data_file.null_value_counts"
_NANS = "data_file.nan_value_counts"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_PARTITION_COLUMN = "data_file.partition"
_ENTRY_DEFAULTS = [
    {"name": "sequence_number", "type": ["null", "long"], "default": None, "field-id": 3},
]
_COUNT = {
    "type": "record",
    "name": "k138_v139",
    "fields": [
        {"name": "key", "type": "int", "field-id": 138},
        {"name": "value", "type": "long", "field-id": 139},
    ],
}
_DATA_FILE_DEFAULTS = [
    {"name": "content", "type": "int", "default": 0, "field-id": 134},
    {
        "name": "nan_value_counts",
        "type": ["null", {"type": "array", "items": _COUNT, "logicalType": "map"}],
        "default": None,
        "field-id": 137,
    },
]
# Where a deletion vector is; read from delete manifests only.
_DELETE_FILE_DEFAULTS = [
    {"name": "referenced_data_file", "type": ["null", "string"], "default": None, "field-id": 143},
    {"name": "content_offset", "type": ["null", "long"], "default": None, "field-id": 144},
    {"name": "content_size_in_bytes", "type": ["null", "long"], "default": None, "field-id": 145},
]


class DeletionVector:
    """Where one data file's deleted rows are: a blob of a Puffin file."""

    __slots__ = ("cardinality", "offset", "path", "size")

    def __init__(self, path: str, offset: int, size: int, cardinality: int):
        self.path = path
        self.offset = offset
        self.size = size
        self.cardinality = cardinality


class PositionDeletes:
    """Where one data file's deleted rows are: among the rows of the v2 position delete
    files `paths`. `cardinality` is how many distinct rows of the data file they delete."""

    __slots__ = ("cardinality", "paths")

    def __init__(self, paths: list[str], cardinality: int):
        self.paths = paths
        self.cardinality = cardinality


class ManifestDataFile:
    """One live data file of a snapshot - the fields the opteryx manifest needs.

    `field_ids` is the sorted union of the field ids with a lower or upper bound;
    `min_values` / `max_values` are their ordinal keys and `null_counts` their
    null counts, aligned with `field_ids`, None where absent.

    `record_count` is the rows in the file; `deletion_vector` or `position_deletes`
    names those deleted since, both None when there are none."""

    __slots__ = (
        "deletion_vector",
        "field_ids",
        "file_format",
        "file_path",
        "file_size_in_bytes",
        "max_values",
        "min_values",
        "null_counts",
        "position_deletes",
        "record_count",
    )

    def __init__(self, file_path, file_format, record_count, file_size_in_bytes, bounds):
        self.file_path = file_path
        self.file_format = file_format
        self.record_count = record_count
        self.file_size_in_bytes = file_size_in_bytes
        self.deletion_vector: DeletionVector | None = None
        self.position_deletes: PositionDeletes | None = None
        self.field_ids, self.min_values, self.max_values, self.null_counts = bounds


def _with_defaults(fields: list, defaults: list) -> None:
    """Append each default field the record does not already carry (by field id)."""
    present = {f.get("field-id") for f in fields}
    for field in defaults:
        if field["field-id"] not in present:
            fields.append(dict(field))


def _reader_schema(data: bytes, extra_defaults: list = ()) -> dict:
    """The file's own schema with the v2-only entry fields defaulted, and the
    `data_file` fields of `extra_defaults`."""
    schema = read_metadata(data).schema
    _with_defaults(schema["fields"], _ENTRY_DEFAULTS)
    data_file = next(f for f in schema["fields"] if f["name"] == "data_file")["type"]
    _with_defaults(data_file["fields"], [*_DATA_FILE_DEFAULTS, *extra_defaults])
    return schema


def _kv(text: str | None) -> dict | None:
    """An Iceberg map<int, binary> - on disk array<record{key, value}>, which the
    reader renders as JSON text, values base64 - as a dict."""
    if text is None:
        return None
    return {e["key"]: base64.b64decode(e["value"]) for e in json.loads(text)}


class _Manifest:
    __slots__ = ("content", "min_sequence_number", "path", "sequence_number", "spec_id")

    def __init__(self, path, spec_id, content, sequence_number, min_sequence_number):
        self.path = path
        self.spec_id = spec_id
        self.content = content
        self.sequence_number = sequence_number
        self.min_sequence_number = min_sequence_number


def _manifest_list(data: bytes) -> list[_Manifest]:
    schema = read_metadata(data).schema
    _with_defaults(schema["fields"], _LIST_DEFAULTS)
    cols = {name: [] for name in _LIST_COLUMNS}
    with read_avro(data, columns=_LIST_COLUMNS, reader_schema=schema, max_threads=1) as reader:
        for morsel in reader:
            for name in _LIST_COLUMNS:
                cols[name].extend(morsel.column(name).to_pylist())
    return [
        _Manifest(*row)
        for row in zip(
            cols["manifest_path"],
            cols["partition_spec_id"],
            cols["content"],
            cols["sequence_number"],
            cols["min_sequence_number"],
        )
    ]


def _partition_paths(schema: dict, identities: dict[int, int]) -> dict[str, int]:
    """{the path of a partition value in a manifest entry: its column's field id}, for
    the partition fields `identities`. A partition field is known by its field id: its
    name in the manifest is made to fit Avro's rules."""
    data_file = next(f for f in schema["fields"] if f["name"] == "data_file")["type"]
    partition = next(f for f in data_file["fields"] if f["name"] == "partition")["type"]
    names = {f.get("field-id"): f["name"] for f in partition["fields"]}
    missing = identities.keys() - names.keys()
    if missing:
        raise ValueError(
            f"Iceberg manifest: it has no partition field {min(missing)}, which its "
            "partition spec has."
        )
    return {f"{_PARTITION_COLUMN}.{names[at]}": source for at, source in identities.items()}


def _data_entries(
    data: bytes, with_partition: bool, ordinal_types: dict, identities: dict[int, int]
) -> dict:
    """A data manifest's entries; `bounds` holds one (field_ids, min_values,
    max_values, null_counts) per entry, decoded natively. The values of the partition
    fields `identities` ({partition field id: column}) are under (`_PARTITION_COLUMN`, column)."""
    scalars = _ENTRY_COLUMNS + [_PARTITION_COLUMN] if with_partition else _ENTRY_COLUMNS
    schema = _reader_schema(data)
    cols = {name: [] for name in scalars}
    cols["bounds"] = []
    if identities:
        # A read of their own: one read does not give a record both whole and by field.
        paths = _partition_paths(schema, identities)
        for source in paths.values():
            cols[_PARTITION_COLUMN, source] = []
        with read_avro(data, columns=list(paths), reader_schema=schema, max_threads=1) as reader:
            for morsel in reader:
                for path, source in paths.items():
                    cols[_PARTITION_COLUMN, source].extend(morsel.column(path).to_pylist())
    with read_avro(
        data, columns=[*scalars, _LOWER, _UPPER, _NULLS, _NANS], reader_schema=schema,
        max_threads=1,
    ) as reader:
        for morsel in reader:
            for name in scalars:
                cols[name].extend(morsel.column(name).to_pylist())
            cols["bounds"].extend(
                iceberg_bounds(
                    morsel.num_rows,
                    morsel.column(_LOWER),
                    morsel.column(_UPPER),
                    morsel.column(_NULLS),
                    morsel.column(_NANS),
                    ordinal_types,
                )
            )
    for source in identities.values():
        if source in ordinal_types:
            _bound_by_partition(cols, source, ordinal_types[source])
    return cols


def _bound_by_partition(cols: dict, column: int, ordinal_type: Any) -> None:
    """Give `column` bounds in each file that has none: every row holds the file's
    partition value, so that is its min and its max, or the file is all NULL."""
    rows = cols["data_file.record_count"]
    for i, value in enumerate(cols[_PARTITION_COLUMN, column]):
        field_ids, min_values, max_values, null_counts = cols["bounds"][i]
        if column in field_ids:
            continue
        if value is None:
            key = None
        elif ordinal_type == DrakenType.TIMESTAMP64:  # its key is the value, which `ordinalize` does not take
            key = (value - _EPOCH) // _MICROSECOND
        else:
            key = ordinal_type.ordinalize(value)
        field_ids.append(column)
        min_values.append(key)
        max_values.append(key)
        null_counts.append(rows[i] if value is None else 0)


def _delete_entries(data: bytes) -> dict:
    """A delete manifest's entries, with partitions, raw lower/upper bounds and
    where a deletion vector is."""
    columns = [
        *_ENTRY_COLUMNS, _PARTITION_COLUMN, _LOWER, _UPPER, _REFERENCED, _BLOB_OFFSET, _BLOB_SIZE
    ]
    cols = {name: [] for name in columns}
    schema = _reader_schema(data, _DELETE_FILE_DEFAULTS)
    with read_avro(data, columns=columns, reader_schema=schema, max_threads=1) as reader:
        for morsel in reader:
            for name in columns:
                cols[name].extend(morsel.column(name).to_pylist())
    cols[_LOWER] = [_kv(text) for text in cols[_LOWER]]
    cols[_UPPER] = [_kv(text) for text in cols[_UPPER]]
    return cols


def _resident_bytes(cols: dict) -> int:
    """About what a decoded manifest holds in memory. The elements of a bounds list are
    counted at an int's size, not visited: there is one per file, column and bound."""
    total = 0
    for name, values in cols.items():
        total += getsizeof(values)
        if name == "bounds":
            for lists in values:
                total += getsizeof(lists) + sum(getsizeof(x) + 32 * len(x) for x in lists)
        elif name in (_LOWER, _UPPER):  # a delete manifest's, {field id: bytes} or None
            for bounds in values:
                total += getsizeof(bounds)
                total += sum(getsizeof(b) for b in (bounds or {}).values())
        else:
            total += sum(map(getsizeof, values))
    return total


class _ManifestCache:
    """Decoded manifests, and position delete files as they are stored, least recently
    used out first, within `budget` bytes.

    Shared by every table and workspace of the process, so what it returns is only
    ever read, and the caller checks that the table may open the location BEFORE
    asking: a hit must not reach a file a read would have been refused. That check
    cannot say what a vended token opens, so what one read is keyed by its workspace
    (`IcebergFileIO.read_as`)."""

    def __init__(self, budget: int):
        self._budget = budget
        self._entries: OrderedDict = OrderedDict()  # key -> (columns, bytes)
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            found = self._entries.get(key)
            if found is None:
                return None
            self._entries.move_to_end(key)
            return found[0]

    def put(self, key: tuple, cols: dict) -> None:
        size = _resident_bytes(cols)
        if size > self._budget:
            return  # served, never cached: one manifest would evict all the others
        with self._lock:
            if key in self._entries:
                return  # another query decoded it meanwhile
            self._entries[key] = (cols, size)
            self._bytes += size
            while self._bytes > self._budget:
                _, (_, evicted) = self._entries.popitem(last=False)
                self._bytes -= evicted


# The budget opteryx-core gives its own decoded manifests.
_decoded_manifests = _ManifestCache(128 * 1024 * 1024)


class _Entry:
    """A live entry: a data file (`data_file`), a deletion vector (`vector`) or a
    position delete file (`delete_file`, its location, and `path_bounds`, its
    file_path column's (lower, upper) bounds or None)."""

    __slots__ = (
        "data_file",
        "delete_file",
        "partition",
        "path_bounds",
        "sequence_number",
        "spec_id",
        "vector",
    )

    def __init__(
        self,
        sequence_number,
        spec_id,
        partition,
        data_file=None,
        path_bounds=None,
        vector=None,
        delete_file=None,
    ):
        self.sequence_number = sequence_number
        self.spec_id = spec_id
        self.partition = partition
        self.data_file = data_file
        self.path_bounds = path_bounds
        self.vector = vector
        self.delete_file = delete_file


def _path_bounds(lower: dict | None, upper: dict | None) -> tuple[bytes, bytes] | None:
    if not lower or not upper or _PATH_FIELD_ID not in lower or _PATH_FIELD_ID not in upper:
        return None
    return lower[_PATH_FIELD_ID], upper[_PATH_FIELD_ID]


class _DeleteIndex:
    """Position delete files by referenced path and by (spec id, partition)."""

    def __init__(self) -> None:
        self._by_partition: dict[tuple, list[_Entry]] = {}
        self._by_path: dict[bytes, list[_Entry]] = {}

    def add(self, entry: _Entry) -> None:
        # The one data file a delete names (UTF-8), when its path bounds agree.
        bounds = entry.path_bounds
        if bounds is not None and bounds[0] and bounds[0] == bounds[1]:
            self._by_path.setdefault(bounds[0], []).append(entry)
        else:
            self._by_partition.setdefault((entry.spec_id, entry.partition), []).append(entry)

    def files_for(self, entry: _Entry) -> tuple[list[str], list[str]]:
        """The delete files that apply to the data file `entry`: those that may hold rows
        of it, and those whose path bounds say they hold rows of it and no other."""
        path = entry.data_file.file_path.encode("utf-8")
        possible, certain = [], []
        for delete in self._by_partition.get((entry.spec_id, entry.partition), ()):
            if delete.sequence_number < entry.sequence_number:
                continue
            bounds = delete.path_bounds
            if bounds is None or bounds[0] <= path <= bounds[1]:
                possible.append(delete.delete_file)
        for delete in self._by_path.get(path, ()):
            if delete.sequence_number >= entry.sequence_number:
                certain.append(delete.delete_file)
        return possible, certain


def read_position_deletes(io: Any, wanted: list[tuple[str, list[str]]]) -> list[tuple]:
    """The deleted rows of each data file of `wanted`, (location, the position delete
    files that apply to it): one (row positions, delete files that hold them) each, the
    positions ascending and distinct as a uint32 memoryview."""
    in_force: dict[str, list[int]] = {}
    for index, (_, delete_files) in enumerate(wanted):
        for location in delete_files:
            in_force.setdefault(location, []).append(index)

    def load(location: str) -> list:
        io.check(location)
        # Kept, because the rows are read twice: counted for the manifest, then resolved.
        key = (location, "position deletes", io.read_as)
        cols = _decoded_manifests.get(key)
        if cols is None:
            with io.new_input(location).open() as stream:
                cols = {"file": [stream.read()]}
            _decoded_manifests.put(key, cols)
        with read_parquet(cols["file"][0], columns=["file_path", "pos"], threads=1) as reader:
            return list(reader)

    with ThreadPoolExecutor() as pool:
        return iceberg_position_deletes(
            [path for path, _ in wanted],
            zip(in_force, in_force.values(), pool.map(load, in_force)),
        )


def _deletion_vector(identifier: str, manifest_path: str, cols: dict, i: int) -> DeletionVector:
    """The deletion vector entry `i` of a delete manifest describes."""
    offset, size = cols[_BLOB_OFFSET][i], cols[_BLOB_SIZE][i]
    cardinality = cols["data_file.record_count"][i]
    if (
        not cols[_REFERENCED][i]
        or offset is None
        or offset < 0
        or size is None
        or size <= 0
    ):
        raise ValueError(
            f"opteryx-iceberg cannot read {identifier!r}: delete manifest {manifest_path!r} "
            "holds a deletion vector that does not say which data file it is for, or where "
            f"it is (data file {cols[_REFERENCED][i]!r}, offset {offset}, size {size}, "
            f"rows {cardinality})."
        )
    return DeletionVector(cols["data_file.file_path"][i], offset, size, cardinality)


def _applicable_vector(identifier: str, entry: _Entry, vectors: list[_Entry]) -> DeletionVector | None:
    """The one of `vectors`, all naming the data file `entry`, that applies to it."""
    applicable = [v for v in vectors if v.sequence_number >= entry.sequence_number]
    if not applicable:
        return None
    path = entry.data_file.file_path
    if len(applicable) > 1:
        raise ValueError(
            f"opteryx-iceberg cannot read {identifier!r}: data file {path!r} has "
            f"{len(applicable)} deletion vectors in one snapshot, and the Iceberg spec "
            "allows one. Which rows are deleted is not known."
        )
    (found,) = applicable
    if (found.spec_id, found.partition) != (entry.spec_id, entry.partition):
        raise ValueError(
            f"opteryx-iceberg cannot read {identifier!r}: data file {path!r} has a deletion "
            "vector filed under a different partition. Whether its rows are deleted is not known."
        )
    if found.vector.cardinality > entry.data_file.record_count:
        raise ValueError(
            f"opteryx-iceberg cannot read {identifier!r}: data file {path!r} has "
            f"{entry.data_file.record_count} rows, and its deletion vector "
            f"{found.vector.cardinality}."
        )
    _check_deletable(identifier, entry.data_file)
    return found.vector


def _check_deletable(identifier: str, data_file: ManifestDataFile) -> None:
    """Raise when the scan cannot leave out `data_file`'s deleted rows."""
    if data_file.file_format != "parquet":
        raise NotImplementedError(
            f"opteryx-iceberg cannot read {identifier!r}: it has deleted rows in an "
            f"{data_file.file_format.upper()} data file, and they are only applied to "
            "Parquet data files."
        )


def _apply_position_deletes(io: Any, identifier: str, matched: list[tuple]) -> None:
    """Read the delete files of `matched`, (data file, *`_DeleteIndex.files_for` it), and
    give each data file those that delete its rows."""
    found = read_position_deletes(io, [(f.file_path, maybe + sure) for f, maybe, sure in matched])
    for (data_file, _, certain), (positions, names) in zip(matched, found, strict=True):
        silent = set(certain).difference(names)
        if silent:
            raise ValueError(
                f"opteryx-iceberg cannot read {identifier!r}: its manifest says position delete "
                f"file {min(silent)!r} deletes rows of {data_file.file_path!r}, and the file "
                "names no row of it. Which rows are deleted is not known."
            )
        if not names:
            continue
        _check_deletable(identifier, data_file)
        if positions[-1] >= data_file.record_count:
            raise ValueError(
                f"opteryx-iceberg cannot read {identifier!r}: data file {data_file.file_path!r} "
                f"has {data_file.record_count} rows, and row {positions[-1]} of it is deleted."
            )
        data_file.position_deletes = PositionDeletes(names, len(positions))


def _refuse_equality_deletes(identifier: str) -> None:
    raise NotImplementedError(
        f"opteryx-iceberg cannot read {identifier!r}: it "
        "has merge-on-read equality delete files, and reading it without "
        "applying them would return deleted rows as live data. Copy-on-write "
        "tables, position delete files and v3 deletion vectors are supported."
    )


def _data_file_format(identifier: str, file_path: str, file_format: str | None) -> str:
    """The format a data file's manifest entry declares, as the lower-case name the
    opteryx manifest carries. The Iceberg spec allows exactly these three; an
    entry that names anything else (or nothing) is a corrupt manifest."""
    name = (file_format or "").lower()
    if name not in _DATA_FILE_FORMATS:
        raise ValueError(
            f"opteryx-iceberg cannot read {identifier!r}: data file {file_path!r} "
            f"declares file format {file_format!r}; the Iceberg spec allows "
            "PARQUET, AVRO and ORC."
        )
    return name


def _read_manifests(
    io: Any, snapshot: Any, ordinal_types: dict, identities: dict[int, dict[int, int]]
) -> tuple[list[_Manifest], list[dict], bool]:
    """The manifests of `snapshot` that are in force, the decoded entries of each, and
    whether those include the partitions."""

    def fetch(location: str) -> bytes:
        with io.new_input(location).open() as stream:
            return stream.read()

    manifests = _manifest_list(fetch(snapshot.manifest_list))
    data_seqs = [m.min_sequence_number for m in manifests if m.content != _MANIFEST_CONTENT_DELETES]
    min_sequence_number = min(data_seqs) if data_seqs else 0
    manifests = [
        m
        for m in manifests
        if m.content != _MANIFEST_CONTENT_DELETES or m.sequence_number >= min_sequence_number
    ]
    # Whole partitions are read only to match position deletes to data files, so only
    # when a delete manifest is open.
    with_partition = any(m.content == _MANIFEST_CONTENT_DELETES for m in manifests)
    ordinals = tuple(sorted(ordinal_types.items()))

    def load(manifest: _Manifest) -> dict:
        io.check(manifest.path)
        is_delete_manifest = manifest.content == _MANIFEST_CONTENT_DELETES
        held = identities.get(manifest.spec_id, {})
        # What a data manifest's decoding depends on besides its bytes.
        decoded_as = (with_partition, ordinals, tuple(sorted(held.items())))
        key = (manifest.path, None if is_delete_manifest else decoded_as, io.read_as)
        cols = _decoded_manifests.get(key)
        if cols is None:
            data = fetch(manifest.path)
            if is_delete_manifest:
                cols = _delete_entries(data)
            else:
                cols = _data_entries(data, with_partition, ordinal_types, held)
            _decoded_manifests.put(key, cols)
        return cols

    with ThreadPoolExecutor() as pool:
        return manifests, list(pool.map(load, manifests)), with_partition


def partition_values(
    io: Any, snapshot: Any, ordinal_types: dict, identities: dict[int, dict[int, int]], column: int
) -> dict[str, Any]:
    """{data file: the value its partition gives `column`, a field id}, for the files of
    `snapshot` whose partition spec has that column unchanged. The other arguments are
    what `plan_data_files` is given, so the manifests it read are not read again."""
    io.check(snapshot.manifest_list)
    key = (snapshot.manifest_list, "partition values", column, io.read_as)
    cols = _decoded_manifests.get(key)
    if cols is None:
        cols = {"file_path": [], "value": []}
        manifests, decoded, _ = _read_manifests(io, snapshot, ordinal_types, identities)
        for manifest, entries in zip(manifests, decoded):
            values = entries.get((_PARTITION_COLUMN, column))
            if values is None:
                continue
            for path, status, value in zip(
                entries["data_file.file_path"], entries["status"], values
            ):
                if status != _STATUS_DELETED:
                    cols["file_path"].append(path)
                    cols["value"].append(value)
        _decoded_manifests.put(key, cols)
    return dict(zip(cols["file_path"], cols["value"]))


def plan_data_files(
    io: Any,
    snapshot: Any,
    identifier: str,
    ordinal_types: dict,
    identities: dict[int, dict[int, int]] | None = None,
) -> list[ManifestDataFile]:
    """The live data files of `snapshot` (an `opteryx_iceberg.metadata.Snapshot`), read
    through `io` (the table's IcebergFileIO). `ordinal_types` maps a field id to the
    DrakenType its column is bound to; bounds of other field ids are None.
    `identities` is the table's `Metadata.identity_partitions()`.
    A data file with deleted rows carries its deletion vector or position deletes;
    raises NotImplementedError on an equality delete - see the module docstring."""
    manifests, decoded, with_partition = _read_manifests(
        io, snapshot, ordinal_types, identities or {}
    )

    data_entries: list[_Entry] = []
    deletes = _DeleteIndex()
    vectors: dict[str, list[_Entry]] = {}   # by the data file they name
    for manifest, cols in zip(manifests, decoded):
        is_delete_manifest = manifest.content == _MANIFEST_CONTENT_DELETES
        partitions = cols[_PARTITION_COLUMN] if with_partition else None
        for i, status in enumerate(cols["status"]):
            if status == _STATUS_DELETED:
                continue
            record_count = cols["data_file.record_count"][i]
            if record_count == 0:
                continue
            sequence_number = cols["sequence_number"][i]
            if sequence_number is None and (
                manifest.sequence_number == 0 or status == _STATUS_ADDED
            ):
                sequence_number = manifest.sequence_number
            partition = None if partitions is None else partitions[i]
            content = cols["data_file.content"][i]
            if content == _CONTENT_DATA and not is_delete_manifest:
                data_file = ManifestDataFile(
                    cols["data_file.file_path"][i],
                    _data_file_format(
                        identifier, cols["data_file.file_path"][i], cols["data_file.file_format"][i]
                    ),
                    record_count,
                    cols["data_file.file_size_in_bytes"][i],
                    cols["bounds"][i],
                )
                data_entries.append(
                    _Entry(sequence_number or 0, manifest.spec_id, partition, data_file)
                )
            elif (
                content == _CONTENT_POSITION_DELETES
                and is_delete_manifest
                and (cols["data_file.file_format"][i] or "").lower() == _DELETION_VECTOR_FORMAT
            ):
                vector = _deletion_vector(identifier, manifest.path, cols, i)
                vectors.setdefault(cols[_REFERENCED][i], []).append(
                    _Entry(sequence_number or 0, manifest.spec_id, partition, vector=vector)
                )
            elif content == _CONTENT_POSITION_DELETES and is_delete_manifest:
                location = cols["data_file.file_path"][i]
                delete_format = cols["data_file.file_format"][i]
                if (delete_format or "").lower() != "parquet":
                    raise NotImplementedError(
                        f"opteryx-iceberg cannot read {identifier!r}: position delete file "
                        f"{location!r} is {delete_format}, and only Parquet ones are read."
                    )
                deletes.add(
                    _Entry(
                        sequence_number or 0,
                        manifest.spec_id,
                        partition,
                        path_bounds=_path_bounds(cols[_LOWER][i], cols[_UPPER][i]),
                        delete_file=location,
                    )
                )
            elif content == _CONTENT_EQUALITY_DELETES and is_delete_manifest:
                _refuse_equality_deletes(identifier)
            else:
                raise ValueError(
                    f"opteryx-iceberg cannot read {identifier!r}: "
                    f"{'delete' if is_delete_manifest else 'data'} manifest "
                    f"{manifest.path!r} holds a file of content type {content}."
                )

    matched = []
    for entry in data_entries:
        named = vectors.get(entry.data_file.file_path)
        if named is not None:
            entry.data_file.deletion_vector = _applicable_vector(identifier, entry, named)
            if entry.data_file.deletion_vector is not None:
                continue
        possible, certain = deletes.files_for(entry)
        if possible or certain:
            matched.append((entry.data_file, possible, certain))
    if matched:
        _apply_position_deletes(io, identifier, matched)
    return [entry.data_file for entry in data_entries]
