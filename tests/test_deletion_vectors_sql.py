"""Iceberg v3 deletion vectors through SQL: a format-version 3 table whose data files
have Puffin deletion vectors, read by opteryx-core.

Every expected answer is worked out here from the rows written and the positions
deleted; pyiceberg reads the same table as the second opinion."""

import os
import random
import re

import opteryx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from _synthetic_deletes import commit
from _synthetic_deletes import deletion_vector
from _synthetic_deletes import make_v3
from _synthetic_deletes import snapshot_with_deletes
from _synthetic_deletes import write_deletion_vectors
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.catalog.sql import SqlCatalog

from opteryx_iceberg import UnrestrictedIcebergMetastore

ROWS = 5_000
FILES = 3
GROUP = 1_000


def _batch(k):
    ids = [k * ROWS + i for i in range(ROWS)]
    return pa.table(
        {
            "id": pa.array(ids, pa.int64()),
            "grp": pa.array([i % 7 for i in ids], pa.int32()),
            "name": pa.array([None if i % 13 == 0 else f"n{i}" for i in ids]),
        }
    )


class Case:
    """The table, its rows by data file, and the positions deleted from each."""

    def __init__(self, tmp_path):
        self.workspace = f"dv{random.randrange(10**9)}"
        properties = {"uri": f"sqlite:///{tmp_path}/c.db", "warehouse": f"file://{tmp_path}/wh"}
        self.catalog = SqlCatalog(self.workspace, **properties)
        self.catalog.create_namespace("ns")
        self.table = self.catalog.create_table(
            "ns.t",
            schema=_batch(0).schema,
            properties={
                "format-version": "2",
                "write.parquet.row-group-limit": str(GROUP),
            },
        )
        for k in range(FILES):
            self.table.append(_batch(k))
        self.before = self.table.current_snapshot().snapshot_id
        self.ids = {}
        for task in self.table.scan().plan_files():
            path = task.file.file_path
            self.ids[path] = pq.read_table(path.removeprefix("file://"))["id"].to_pylist()
        register_workspace(
            self.workspace,
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="sql",
            **properties,
        )

    def file_of(self, k):
        return next(p for p, ids in self.ids.items() if ids[0] == k * ROWS)

    def delete(self, positions):
        """Commit a snapshot deleting `positions`, {data file: positions}, as v3."""
        where = write_deletion_vectors(self.table, positions)
        entries = [(deletion_vector(where[p], p), None) for p in positions]
        self.table = self.catalog.load_table("ns.t")
        commit(self.table, snapshot_with_deletes(self.table, entries, version=3))
        self.table = self.catalog.load_table("ns.t")
        make_v3(self.table)
        self.table = self.catalog.load_table("ns.t")
        assert self.table.metadata.format_version == 3

    def live(self, positions):
        return sorted(
            i
            for path, ids in self.ids.items()
            for at, i in enumerate(ids)
            if at not in set(positions.get(path, ()))
        )

    def sql(self, text):
        session = opteryx.session(user="tests")
        rows = []
        for morsel in session.execute_to_morsels(text.replace("$T", f"{self.workspace}.ns.t")):
            rows += zip(*(morsel.column(name).to_pylist() for name in morsel.column_names))
        return rows


@pytest.fixture
def case(tmp_path):
    return Case(tmp_path)


def _check(case, positions):
    live = case.live(positions)
    assert [i for (i,) in case.sql("SELECT id FROM $T ORDER BY id")] == live
    assert case.sql("SELECT COUNT(*) FROM $T") == [(len(live),)]
    assert case.sql("SELECT MIN(id), MAX(id), SUM(id), COUNT(name) FROM $T") == [
        (min(live), max(live), sum(live), sum(1 for i in live if i % 13))
    ]
    groups = {}
    for i in live:
        groups[i % 7] = groups.get(i % 7, 0) + 1
    assert sorted(case.sql("SELECT grp, COUNT(*) FROM $T GROUP BY grp")) == sorted(groups.items())
    middle = live[len(live) // 2]
    assert case.sql(f"SELECT COUNT(*) FROM $T WHERE id >= {middle}") == [
        (sum(1 for i in live if i >= middle),)
    ]
    assert [i for (i,) in case.sql("SELECT id FROM $T ORDER BY id DESC LIMIT 5")] == live[:-6:-1]
    assert [i for (i,) in case.sql("SELECT id FROM $T WHERE grp = 3 ORDER BY id LIMIT 5")] == [
        i for i in live if i % 7 == 3
    ][:5]
    return live


def test_deleted_rows_are_gone_from_every_kind_of_query(case):
    rng = random.Random(1)
    positions = {
        # scattered; first and last row; and a whole row group
        case.file_of(0): sorted({0, ROWS - 1, *rng.sample(range(ROWS), 700)}),
        case.file_of(1): list(range(GROUP, 2 * GROUP)),
    }
    case.delete(positions)
    live = _check(case, positions)
    assert sorted(case.table.scan().to_arrow()["id"].to_pylist()) == live


def test_min_and_max_do_not_come_from_statistics_that_count_deleted_rows(case):
    positions = {case.file_of(0): [0, 1, 2], case.file_of(2): [ROWS - 1]}
    case.delete(positions)
    assert case.sql("SELECT MIN(id), MAX(id) FROM $T") == [(3, FILES * ROWS - 2)]


def test_a_file_whose_every_row_is_deleted(case):
    positions = {case.file_of(1): list(range(ROWS))}
    case.delete(positions)
    _check(case, positions)


def test_a_limit_is_filled_from_live_rows(case):
    # Every file nearly empty: LIMIT must not drop files counting on their physical rows.
    positions = {case.file_of(k): list(range(10, ROWS)) for k in range(FILES)}
    case.delete(positions)
    assert len(case.sql("SELECT id FROM $T LIMIT 25")) == 25
    assert len(case.sql("SELECT id FROM $T LIMIT 100")) == 30


def test_time_travel_and_a_self_join_across_two_vectors_of_one_file(case):
    """One data file, a different vector in each snapshot - what a map kept beside the
    manifest, rather than in it, gets wrong."""
    path = case.file_of(0)
    first, second = {path: [1, 2, 3]}, {path: [1, 2, 3, 4, 5, 6, 7]}
    case.delete(first)
    one = case.table.current_snapshot().snapshot_id
    # Replace the vector: the second snapshot's delete manifest holds the new one only.
    where = write_deletion_vectors(case.table, second)
    parent = case.table.snapshot_by_id(case.before)
    snap = snapshot_with_deletes(
        _At(case.table, parent), [(deletion_vector(where[path], path), None)], version=3
    )
    _append_snapshot(case, snap)
    count = "SELECT COUNT(*) FROM $T"
    assert case.sql(count) == [(FILES * ROWS - 7,)]
    assert case.sql(f"{count} VERSION AS OF {one}") == [(FILES * ROWS - 3,)]
    assert case.sql(f"{count} VERSION AS OF {case.before}") == [(FILES * ROWS,)]
    assert sorted(
        case.sql(
            f"SELECT a.id FROM $T VERSION AS OF {one} AS a "
            "LEFT JOIN $T AS b ON a.id = b.id WHERE b.id IS NULL"
        )
    ) == [(4,), (5,), (6,), (7,)]


def test_a_damaged_vector_fails_the_query(case):
    path = case.file_of(0)
    where = write_deletion_vectors(case.table, {path: [1, 2]})
    puffin = where[path][0].removeprefix("file://")
    data = bytearray(open(puffin, "rb").read())
    data[4 + 20] ^= 1
    with open(puffin, "wb") as handle:
        handle.write(data)
    commit(
        case.table,
        snapshot_with_deletes(case.table, [(deletion_vector(where[path], path), None)], version=3),
    )
    with pytest.raises(Exception, match="CRC-32 mismatch"):
        case.sql("SELECT COUNT(*) FROM $T")
    os.unlink(puffin)
    with pytest.raises(Exception, match=re.escape(os.path.basename(puffin))):
        case.sql("SELECT id FROM $T")


class _At:
    """`table` with an earlier snapshot as its current one, for `snapshot_with_deletes`."""

    def __init__(self, table, snapshot):
        self.io = table.io
        self.metadata = _Metadata(table.metadata, snapshot)


class _Metadata:
    def __init__(self, metadata, snapshot):
        self._metadata = metadata
        self._snapshot = snapshot

    def __getattr__(self, name):
        return getattr(self._metadata, name)

    def current_snapshot(self):
        return self._snapshot


def _append_snapshot(case, snapshot):
    """Add `snapshot` to the metadata file as the current one (pyiceberg does not commit
    to v3 tables)."""
    import json

    path = case.table.metadata_location.removeprefix("file://")
    with open(path) as handle:
        metadata = json.load(handle)
    metadata["snapshots"].append(json.loads(snapshot.model_dump_json(by_alias=True)))
    metadata["current-snapshot-id"] = snapshot.snapshot_id
    metadata["refs"]["main"]["snapshot-id"] = snapshot.snapshot_id
    metadata["last-sequence-number"] = snapshot.sequence_number
    with open(path, "w") as handle:
        json.dump(metadata, handle)
