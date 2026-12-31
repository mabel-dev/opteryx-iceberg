"""Merge-on-read snapshots for tests.

pyiceberg has no merge-on-read write path, so these write a DELETES manifest with
pyiceberg's own manifest writer and a manifest list that adds it to the table's
current data manifests - the shape Spark/Flink/Trino commit. `commit` makes the
snapshot the table's current one through the catalog.
"""

import json
import struct
import time
import uuid
import zlib

import pyarrow as pa
import pyarrow.parquet as pq
import pyroaring
from pyiceberg.avro.file import AvroOutputFile
from pyiceberg.manifest import DataFile
from pyiceberg.manifest import DataFileContent
from pyiceberg.manifest import FileFormat
from pyiceberg.manifest import ManifestContent
from pyiceberg.manifest import ManifestEntry
from pyiceberg.manifest import ManifestEntryStatus
from pyiceberg.manifest import ManifestWriterV2
from pyiceberg.manifest import write_manifest_list
from pyiceberg.table.snapshots import Operation
from pyiceberg.table.snapshots import Snapshot
from pyiceberg.table.snapshots import Summary
from pyiceberg.table.update import AddSnapshotUpdate
from pyiceberg.table.update import SetSnapshotRefUpdate
from pyiceberg.typedef import Record

# Iceberg's reserved field id for a position delete file's `file_path` column.
PATH_FIELD_ID = 2147483546


class _DeleteManifestWriter(ManifestWriterV2):
    def content(self):
        return ManifestContent.DELETES

    @property
    def _meta(self):
        return {**super()._meta, "content": "deletes"}


class _DeleteManifestWriterV3(_DeleteManifestWriter):
    """A v3 delete manifest: pyiceberg knows the schema but has no writer for it."""

    @property
    def version(self):
        return 3

    def new_writer(self):
        schema = self._with_partition(3)
        return AvroOutputFile(
            output_file=self._output_file,
            file_schema=schema,
            record_schema=schema,
            schema_name="manifest_entry",
            metadata=self._meta,
        )


def dv_blob(positions):
    """A deletion-vector-v1 blob (Puffin spec) of `positions`, the bitmap CRoaring's."""
    bitmap = pyroaring.BitMap(positions)
    bitmap.run_optimize()
    body = bytes([0xD1, 0xD3, 0x39, 0x64]) + struct.pack("<QI", 1, 0) + bitmap.serialize()
    return struct.pack(">I", len(body)) + body + struct.pack(">I", zlib.crc32(body))


def write_deletion_vectors(table, positions_by_path):
    """One Puffin file under the table holding a vector per data file. Returns
    {data file path: (puffin path, offset, size, cardinality)}."""
    path = f"{table.metadata.location}/data/{uuid.uuid4()}-deletes.puffin"
    out, blobs, found = bytearray(b"PFA1"), [], {}
    for data_path, positions in positions_by_path.items():
        blob = dv_blob(positions)
        found[data_path] = (path, len(out), len(blob), len(set(positions)))
        blobs.append(
            {
                "type": "deletion-vector-v1",
                "fields": [2147483545],
                "snapshot-id": -1,
                "sequence-number": -1,
                "offset": len(out),
                "length": len(blob),
                "properties": {
                    "referenced-data-file": data_path,
                    "cardinality": str(len(set(positions))),
                },
            }
        )
        out += blob
    footer = json.dumps({"blobs": blobs}).encode()
    out += b"PFA1" + footer + struct.pack("<iI", len(footer), 0) + b"PFA1"
    with table.io.new_output(path).create() as stream:
        stream.write(bytes(out))
    return found


def deletion_vector(where, data_path, partition=(), **overrides):
    """A v3 deletion vector entry for `data_path`; `where` is its
    (puffin path, offset, size, cardinality)."""
    path, offset, size, cardinality = where
    args = {
        "content": DataFileContent.POSITION_DELETES,
        "file_path": path,
        "file_format": FileFormat.PUFFIN,
        "partition": Record(*partition),
        "record_count": cardinality,
        "file_size_in_bytes": 100,
        "referenced_data_file": data_path,
        "content_offset": offset,
        "content_size_in_bytes": size,
        **overrides,
    }
    return DataFile.from_args(_table_format_version=3, **args)


def delete_file(
    path,
    partition,
    content=DataFileContent.POSITION_DELETES,
    record_count=1,
    path_bounds=None,
    version=2,
    file_format=FileFormat.PARQUET,
):
    """A delete file entry. `partition` is the tuple of partition values;
    `path_bounds` (lower, upper) are the file_path column's bounds."""
    args = {
        "content": content,
        "file_path": path,
        "file_format": file_format,
        "partition": Record(*partition),
        "record_count": record_count,
        "file_size_in_bytes": 100,
    }
    if path_bounds is not None:
        args["lower_bounds"] = {PATH_FIELD_ID: path_bounds[0].encode()}
        args["upper_bounds"] = {PATH_FIELD_ID: path_bounds[1].encode()}
    if content == DataFileContent.EQUALITY_DELETES:
        args["equality_ids"] = [1]
    return DataFile.from_args(_table_format_version=version, **args)


def write_position_deletes(table, rows, partition=(), path_bounds=None, version=2):
    """A v2 position delete file under the table, `rows` its (data file path, position)
    pairs as given; returns its delete file entry."""
    path = f"{table.metadata.location}/data/{uuid.uuid4()}-deletes.parquet"
    paths, positions = zip(*rows, strict=True)
    data = pa.table(
        {
            "file_path": pa.array(paths, pa.string()),
            "pos": pa.array(positions, pa.int64()),
        }
    )
    pq.write_table(data, path.removeprefix("file:"))
    return delete_file(
        path, partition, record_count=len(rows), path_bounds=path_bounds, version=version
    )


def snapshot_with_deletes(table, deletes, manifest_sequence_number=None, version=2):
    """A snapshot (not committed) of the table's current data manifests plus one
    DELETES manifest holding `deletes`, a list of (DataFile, entry sequence
    number or None to inherit). `manifest_sequence_number` pins the delete
    manifest's sequence numbers instead of the new snapshot's. `version` 3 writes a
    v3 delete manifest, which `deletion_vector` entries need."""
    meta = table.metadata
    parent = meta.current_snapshot()
    snapshot_id = uuid.uuid4().int >> 66
    sequence_number = meta.last_sequence_number + 1
    folder = f"{meta.location}/metadata"

    writer = (_DeleteManifestWriterV3 if version == 3 else _DeleteManifestWriter)(
        meta.spec(),
        meta.schema(),
        table.io.new_output(f"{folder}/{uuid.uuid4()}-deletes.avro"),
        snapshot_id,
        "deflate",
    )
    with writer:
        for data_file, entry_sequence_number in deletes:
            writer.add_entry(
                ManifestEntry.from_args(
                    _table_format_version=version,
                    status=ManifestEntryStatus.ADDED,
                    snapshot_id=snapshot_id,
                    sequence_number=entry_sequence_number,
                    file_sequence_number=entry_sequence_number,
                    data_file=data_file,
                )
            )
    delete_manifest = writer.to_manifest_file()
    if manifest_sequence_number is not None:
        delete_manifest.sequence_number = manifest_sequence_number
        delete_manifest.min_sequence_number = manifest_sequence_number

    list_path = f"{folder}/snap-{snapshot_id}-{uuid.uuid4()}.avro"
    with write_manifest_list(
        2, table.io.new_output(list_path), snapshot_id, parent.snapshot_id, sequence_number, "deflate"
    ) as list_writer:
        list_writer.add_manifests(parent.manifests(table.io) + [delete_manifest])

    return Snapshot(
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent.snapshot_id,
        sequence_number=sequence_number,
        timestamp_ms=int(time.time() * 1000),
        manifest_list=list_path,
        summary=Summary(Operation.OVERWRITE),
        schema_id=meta.current_schema_id,
    )


def commit(table, snapshot):
    """Make `snapshot` the table's current snapshot."""
    table._do_commit(
        updates=(
            AddSnapshotUpdate(snapshot=snapshot),
            SetSnapshotRefUpdate(
                ref_name="main", type="branch", snapshot_id=snapshot.snapshot_id
            ),
        ),
        requirements=(),
    )


def make_v3(table):
    """Rewrite the table's current metadata file as format-version 3 (pyiceberg does not
    write v3 metadata)."""
    path = table.metadata_location.removeprefix("file://")
    with open(path) as handle:
        metadata = json.load(handle)
    metadata["format-version"] = 3
    metadata["next-row-id"] = 0
    with open(path, "w") as handle:
        json.dump(metadata, handle)
