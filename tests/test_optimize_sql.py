"""OPTIMIZE TABLE on an Iceberg table, over a REST catalog: the same rows in fewer files,
as one "replace" snapshot, each row keeping its id; and what stops one.

`lineage` works each row's id and last change out as the Iceberg spec tells a reader to,
with pyarrow and pyiceberg's Avro reader, so it shares no code with the writer."""

import glob
import json
import os
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from _synthetic_deletes import commit
from _synthetic_deletes import snapshot_with_deletes
from _synthetic_deletes import write_position_deletes
from _v3_lake import DELETED
from _v3_lake import EXISTING
from _v3_lake import entries
from _v3_lake import lake  # noqa: F401
from _v3_lake import manifests
from opteryx.exceptions import ConcurrentModificationError
from opteryx_catalog.exceptions import CompactionInvariantError
from test_row_changes_sql import named
from test_row_changes_sql import rows
from test_row_changes_sql import vectors

from opteryx_iceberg.dataset import IcebergDataset
from opteryx_iceberg.metadata import Metadata

OPTIMIZE = "OPTIMIZE TABLE {ws}.ns.t"
ROW_ID, LAST_UPDATED = 2147483540, 2147483539


def lineage(table):
    """{id: (row id, last updated sequence number)} of the table's live rows."""
    deleted = vectors(table)
    found = {}
    for manifest in manifests(table)[0]:
        if manifest["content"] != 0:
            continue
        following = manifest["first_row_id"]
        for entry in entries(table, manifest)[0]:
            if entry["status"] == DELETED:
                continue
            f = entry["data_file"]
            first = f["first_row_id"]
            if first is None:
                first, following = following, following + f["record_count"]
            sequence = entry["sequence_number"]
            if sequence is None:
                sequence = manifest["sequence_number"]
            held = pq.read_table(f["file_path"].removeprefix("file://"))
            by_field = {
                int(field.metadata[b"PARQUET:field_id"]): held[field.name].to_pylist()
                for field in held.schema
            }
            nothing = [None] * held.num_rows
            gone = set(deleted.get(f["file_path"], ()))
            for at, (key, row_id, updated) in enumerate(
                zip(
                    by_field[1],
                    by_field.get(ROW_ID, nothing),
                    by_field.get(LAST_UPDATED, nothing),
                    strict=True,
                )
            ):
                if at not in gone:
                    assert key not in found
                    found[key] = (
                        first + at if row_id is None else row_id,
                        sequence if updated is None else updated,
                    )
    ids = [row_id for row_id, _ in found.values()]
    assert len(set(ids)) == len(ids)
    assert all(row_id < table.metadata.next_row_id for row_id in ids)
    return found


def summary(lake):
    found = lake.table().current_snapshot().summary
    return found.operation.value, found.additional_properties


def head(lake):
    return lake.table().current_snapshot().snapshot_id


def data_files(lake):
    """The data files in storage, whether or not the table names them."""
    location = lake.table().metadata.location.removeprefix("file://")
    return set(glob.glob(os.path.join(location, "data", "*.parquet")))


@pytest.fixture(params=[2, 3])
def small_files(lake, request):
    lake.create(version=request.param)
    for i in range(4):
        lake.insert(i, i + 10)
    return lake


# ── what it does ──────────────────────────────────────────────────────────────


def test_small_files_become_one(small_files):
    lake = small_files
    version, before = lake.table().format_version, rows(lake)
    lake.run(OPTIMIZE)
    assert rows(lake) == before
    operation, counted = summary(lake)
    assert operation == "replace"
    assert (counted["added-data-files"], counted["deleted-data-files"]) == ("1", "4")
    assert (counted["added-records"], counted["deleted-records"]) == ("8", "8")
    assert (counted["total-data-files"], counted["total-records"]) == ("1", "8")
    assert lake.table().format_version == version


def test_the_manifests_become_one_too(small_files):
    lake = small_files
    assert len(manifests(lake.table())[0]) == 4
    lake.run(OPTIMIZE)
    table = lake.table()
    (manifest,) = manifests(table)[0]
    assert (manifest["added_files_count"], manifest["deleted_files_count"]) == (1, 4)
    gone = [e for e in entries(table, manifest)[0] if e["status"] == DELETED]
    assert all(e["snapshot_id"] == table.metadata.current_snapshot_id for e in gone)
    # what the next commit carries has no trace of the retired files
    lake.insert(99)
    assert lake.ids()[-1] == 99


def test_earlier_snapshots_still_read(small_files):
    lake = small_files
    before, snapshot = rows(lake), head(lake)
    lake.run(OPTIMIZE)
    lake.insert(50)
    then = lake.run(f"SELECT id, name FROM {{ws}}.ns.t VERSION AS OF {snapshot}")
    assert sorted(then) == before


def test_a_second_pass_has_nothing_to_do(small_files):
    lake = small_files
    lake.run(OPTIMIZE)
    done = head(lake)
    lake.run(OPTIMIZE)
    assert head(lake) == done


def test_an_empty_table(lake):
    lake.create(version=2)
    lake.run(OPTIMIZE)
    assert lake.table().current_snapshot() is None


def test_files_at_the_target_size_are_left_alone(small_files, monkeypatch):
    """Iceberg records no uncompressed size, and a size read as 0 is a small file for ever:
    every pass would rewrite the whole table."""
    lake = small_files
    monkeypatch.setattr("opteryx.planner.compaction.selection.SMALL_FILE_BYTES", 10)
    monkeypatch.setattr("opteryx.planner.compaction.selection.MIN_FILE_SIZE_BYTES", 10)
    before = head(lake)
    lake.run(OPTIMIZE)
    assert head(lake) == before


def test_final(small_files):
    lake = small_files
    before = rows(lake)
    lake.run(OPTIMIZE + " FINAL")
    assert rows(lake) == before
    assert summary(lake)[1]["total-data-files"] == "1"


# ── deleted rows ──────────────────────────────────────────────────────────────


def test_deleted_rows_and_their_vectors_go(small_files):
    lake = small_files
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 1 OR id = 12")
    before = rows(lake)
    lake.run(OPTIMIZE)
    assert rows(lake) == before == named(0, 2, 3, 10, 11, 13)
    assert vectors(lake.table()) == {}
    operation, counted = summary(lake)
    assert operation == "replace"
    assert (counted["added-records"], counted["deleted-records"]) == ("6", "8")
    assert (counted["removed-dvs"], counted["removed-position-deletes"]) == ("2", "2")
    assert counted["total-records"] == "6"
    assert counted["total-delete-files"] == counted["total-position-deletes"] == "0"


def _two_files_with_position_deletes(lake):
    """Two data files and one version 2 position delete file with a row of each."""
    lake.create(version=2)
    lake.insert(1, 2, 3)
    lake.insert(4, 5, 6)
    table = lake.table()
    paths = {
        pq.read_table(t.file.file_path.removeprefix("file://"))["id"][0].as_py(): t.file.file_path
        for t in table.scan().plan_files()
    }
    deletes = write_position_deletes(table, sorted([(paths[1], 0), (paths[4], 2)]))
    commit(table, snapshot_with_deletes(table, [(deletes, None)]))
    return paths


def test_position_delete_files_go_with_their_last_data_file(lake):
    _two_files_with_position_deletes(lake)
    assert lake.ids() == [2, 3, 4, 5]
    lake.run(OPTIMIZE)
    assert lake.ids() == [2, 3, 4, 5]
    assert summary(lake)[1]["removed-position-delete-files"] == "1"
    assert lake.table().format_version == 2
    table = lake.table()
    deletes = [m for m in manifests(table)[0] if m["content"] == 1]
    assert all(e["status"] == DELETED for m in deletes for e in entries(table, m)[0])


def test_a_position_delete_file_another_data_file_needs_stays(lake, monkeypatch):
    from opteryx.planner.compaction import selection

    _two_files_with_position_deletes(lake)
    # one file at a time: each has a third of its rows deleted
    monkeypatch.setattr(
        selection,
        "_select_combine_small",
        lambda entries: selection._select_delete_debt(entries, None),
    )
    lake.run(OPTIMIZE)
    assert lake.ids() == [2, 3, 4, 5]
    assert summary(lake)[1]["deleted-data-files"] == "1"
    assert "removed-delete-files" not in summary(lake)[1]
    lake.run(OPTIMIZE)
    assert lake.ids() == [2, 3, 4, 5]
    assert summary(lake)[1]["removed-position-delete-files"] == "1"


# ── row ids ───────────────────────────────────────────────────────────────────


def test_rows_keep_their_ids(lake):
    lake.create(version=3)
    for i in range(3):
        lake.insert(i, i + 10)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 1")
    lake.run("UPDATE {ws}.ns.t SET name = 'new' WHERE id = 12")
    before = lineage(lake.table())
    assert len(before) == 5
    lake.run(OPTIMIZE)
    assert lineage(lake.table()) == before
    # and again, when some files state the ids and others do not
    lake.insert(20, 21)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 10")
    mixed = lineage(lake.table())
    lake.run(OPTIMIZE)
    assert summary(lake)[1]["total-data-files"] == "1"
    assert lineage(lake.table()) == mixed
    assert {k: v for k, v in mixed.items() if k in before} == {
        k: v for k, v in before.items() if k != 10
    }


def test_rows_of_an_upgraded_table_keep_their_ids(lake):
    lake.create(version=2)
    lake.insert(1, 2)
    lake.insert(3, 4)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    before = lineage(lake.table())
    lake.run(OPTIMIZE)
    assert lineage(lake.table()) == before


def test_rows_with_no_ids_yet_get_the_new_files(lake):
    """A table another engine upgraded, with no commit since: its rows have no ids."""
    lake.create(version=2)
    lake.insert(1, 2)
    lake.insert(3)
    lake.edit(lambda m: m.update({"format-version": 3, "next-row-id": 0}))
    lake.run(OPTIMIZE)
    assert rows(lake) == named(1, 2, 3)
    table = lake.table()
    given = lineage(table)
    assert sorted(row_id for row_id, _ in given.values()) == [0, 1, 2]
    assert {s for _, s in given.values()} == {table.current_snapshot().sequence_number}
    lake.insert(4)
    lake.run(OPTIMIZE)
    after = lineage(lake.table())
    assert {k: v for k, v in after.items() if k != 4} == given


def test_the_id_columns_are_not_the_tables(lake):
    lake.create(version=3)
    lake.insert(1)
    lake.insert(2)
    lake.run(OPTIMIZE)
    (path,) = [
        e["data_file"]["file_path"]
        for e in entries(lake.table(), manifests(lake.table())[0][0])[0]
        if e["status"] != DELETED
    ]
    assert pq.read_schema(path.removeprefix("file://")).names == [
        "id",
        "name",
        "_row_id",
        "_last_updated_sequence_number",
    ]
    assert sorted(lake.run("SELECT * FROM {ws}.ns.t")) == named(1, 2)
    with pytest.raises(Exception, match="_row_id"):
        lake.run("SELECT _row_id FROM {ws}.ns.t")
    lake.run("UPDATE {ws}.ns.t SET name = 'x' WHERE id = 2")
    assert rows(lake) == [(1, "n1"), (2, "x")]
    lineage(lake.table())


def test_a_version_2_file_has_no_id_columns(lake):
    lake.create(version=2)
    lake.insert(1)
    lake.insert(2)
    lake.run(OPTIMIZE)
    (task,) = lake.table().scan().plan_files()
    assert pq.read_schema(task.file.file_path.removeprefix("file://")).names == ["id", "name"]


# ── sort order ────────────────────────────────────────────────────────────────


def _sort_by(lake, *fields):
    """Make (column id, transform, direction) the table's order."""
    fields = [
        {"source-id": i, "transform": t, "direction": d, "null-order": "nulls-first"}
        for i, t, d in fields
    ]
    lake.edit(
        lambda m: m.update(
            {
                "default-sort-order-id": 1,
                "sort-orders": [{"order-id": 0, "fields": []}, {"order-id": 1, "fields": fields}],
            }
        )
    )


@pytest.fixture
def no_small_files(monkeypatch):
    """Every file counts as large enough to be worth sorting."""
    from opteryx.planner.compaction import selection

    monkeypatch.setattr(selection, "MIN_FILE_SIZE_BYTES", 1)
    monkeypatch.setattr(selection, "SORT_AWARE_FLOOR_BYTES", 1)


def _stored(lake, column):
    (task,) = lake.table().scan().plan_files()
    return pq.read_table(task.file.file_path.removeprefix("file://"))[column].to_pylist()


@pytest.mark.parametrize("final", ["", " FINAL"])
@pytest.mark.parametrize("version", [2, 3])
def test_a_sorted_table_is_sorted(lake, no_small_files, version, final):
    lake.create(version=version)
    for ids in ([5, 1, 9], [2, 8, 4], [7, 3, 6]):
        lake.insert(*ids)
    _sort_by(lake, (1, "identity", "asc"))
    before = lineage(lake.table()) if version == 3 else None
    lake.run(OPTIMIZE + final)
    assert _stored(lake, "id") == list(range(1, 10))
    if version == 3:
        assert lineage(lake.table()) == before
    done = head(lake)
    lake.run(OPTIMIZE + final)
    assert head(lake) == done


@pytest.mark.parametrize("final", ["", " FINAL"])
def test_a_table_sorted_by_text(lake, no_small_files, final):
    """Files written here have no bounds for text, so which of them overlap is unknown."""
    lake.create(version=2)
    for ids in ([5, 1], [2, 8], [7, 3]):
        lake.insert(*ids)
    _sort_by(lake, (2, "identity", "desc"), (1, "identity", "asc"))
    lake.run(OPTIMIZE + final)
    assert _stored(lake, "name") == ["n1", "n2", "n3", "n5", "n7", "n8"]


@pytest.mark.parametrize(
    "fields, columns",
    [
        ([(1, "identity", "asc"), (2, "identity", "desc")], ["id", "name"]),
        ([(1, "identity", "asc"), (2, "truncate[2]", "asc")], ["id"]),
        ([(1, "bucket[16]", "asc"), (2, "identity", "asc")], []),
        ([], []),
    ],
)
def test_the_columns_an_order_starts_with(small_files, fields, columns):
    lake = small_files
    _sort_by(lake, *fields)
    dataset = IcebergDataset.__new__(IcebergDataset)
    dataset._table = SimpleNamespace(metadata=Metadata(json.loads(lake.table().metadata.model_dump_json())))
    assert dataset.cluster_by_columns == columns
    before = rows(lake)
    lake.run(OPTIMIZE)
    assert rows(lake) == before


def test_an_order_the_table_no_longer_has_is_not_used(small_files):
    lake = small_files
    _sort_by(lake, (1, "identity", "asc"))
    lake.edit(lambda m: m.update({"default-sort-order-id": 0}))
    dataset = IcebergDataset.__new__(IcebergDataset)
    dataset._table = SimpleNamespace(
        metadata=Metadata(json.loads(lake.table().metadata.model_dump_json()))
    )
    assert dataset.cluster_by_columns == []


def test_deleted_rows_go_from_one_full_file_of_a_sorted_table(lake, monkeypatch):
    from opteryx.planner.compaction import selection

    lake.create(version=3)
    lake.insert(1, 2, 3)
    lake.insert(4, 5, 6)
    _sort_by(lake, (1, "identity", "asc"))
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    for name in ("MIN_FILE_SIZE_BYTES", "SMALL_FILE_BYTES", "MIN_SIZE_BYTES"):
        monkeypatch.setattr(selection, name, 1)
    before = lineage(lake.table())
    lake.run(OPTIMIZE)
    assert (summary(lake)[1]["deleted-data-files"], vectors(lake.table())) == ("1", {})
    assert lineage(lake.table()) == before


# ── other commits ─────────────────────────────────────────────────────────────


@pytest.fixture
def before_commit(monkeypatch):
    """Run a function after the compaction's files are written and before its commit."""

    def arrange(act):
        committed = IcebergDataset.compaction_commit
        acted = []

        def first(self, *args, **kwargs):
            if not acted:
                acted.append(True)
                act()
            return committed(self, *args, **kwargs)

        monkeypatch.setattr(IcebergDataset, "compaction_commit", first)

    return arrange


def test_rows_added_meanwhile_are_kept(small_files, before_commit):
    lake = small_files
    before = rows(lake)
    before_commit(lambda: lake.insert(77))
    lake.run(OPTIMIZE)
    assert rows(lake) == sorted(before + named(77))
    assert summary(lake)[1]["total-data-files"] == "2"
    if lake.table().format_version == 3:
        lineage(lake.table())


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM {ws}.ns.t WHERE id = 2",
        "UPDATE {ws}.ns.t SET name = 'new' WHERE id = 2",
        "TRUNCATE TABLE {ws}.ns.t",
        OPTIMIZE,
    ],
)
def test_a_change_to_its_files_meanwhile_wins(small_files, before_commit, statement):
    lake = small_files
    left = {}

    def act():
        lake.run(statement)
        left.update(rows=rows(lake), head=head(lake), files=data_files(lake))

    before_commit(act)
    with pytest.raises(ConcurrentModificationError) as caught:
        lake.run(OPTIMIZE)
    assert "moved on during this OPTIMIZE" in str(caught.value.__cause__)
    assert rows(lake) == left["rows"]
    assert head(lake) == left["head"]
    assert len(data_files(lake)) == len(left["files"]) - 1  # its own output is removed


def test_rows_deleted_from_another_file_meanwhile_stay_deleted(lake, before_commit, monkeypatch):
    """A delete in a file the pass leaves alone is no obstacle."""
    from opteryx.planner.compaction import selection

    lake.create(version=3)
    lake.insert(*range(100, 300))
    lake.insert(1)
    lake.insert(2)
    monkeypatch.setattr(selection, "SMALL_FILE_BYTES", 2000)
    before_commit(lambda: lake.run("DELETE FROM {ws}.ns.t WHERE id = 150"))
    lake.run(OPTIMIZE)
    assert summary(lake)[1]["total-data-files"] == "2"
    assert lake.ids() == [1, 2, *(i for i in range(100, 300) if i != 150)]


# ── refusals ──────────────────────────────────────────────────────────────────


def test_a_lost_row_is_refused(small_files, monkeypatch):
    lake = small_files
    before, snapshot, files = rows(lake), head(lake), data_files(lake)
    from opteryx_iceberg import writes

    read = writes._manifest_rows

    def one_short(table, manifest, statement):
        return [
            {**row, "record_count": row["record_count"] - 1}
            for row in read(table, manifest, statement)
        ]

    monkeypatch.setattr(writes, "_manifest_rows", one_short)
    with pytest.raises(CompactionInvariantError, match="hold 8 rows .* hold 7"):
        lake.run(OPTIMIZE)
    monkeypatch.undo()
    assert (rows(lake), head(lake), data_files(lake)) == (before, snapshot, files)


def _rename_column(metadata):
    schema = {**metadata["schemas"][0], "schema-id": 1}
    schema["fields"] = [dict(f) for f in schema["fields"]]
    schema["fields"][1]["name"] = "label"
    metadata.update({"schemas": [*metadata["schemas"], schema], "current-schema-id": 1})


def _add_column(metadata):
    schema = {**metadata["schemas"][0], "schema-id": 1}
    schema["fields"] = [
        *schema["fields"],
        {"id": 3, "name": "extra", "type": "long", "required": False},
    ]
    metadata.update(
        {"schemas": [*metadata["schemas"], schema], "current-schema-id": 1, "last-column-id": 3}
    )


def test_a_column_renamed_since_the_last_commit(small_files):
    lake = small_files
    lake.edit(_rename_column)
    snapshot, files = head(lake), data_files(lake)
    with pytest.raises(NotImplementedError, match="cannot OPTIMIZE"):
        lake.run(OPTIMIZE)
    assert (head(lake), data_files(lake)) == (snapshot, files)


def test_a_column_added_since_the_last_commit(small_files):
    lake = small_files
    before = rows(lake)
    lake.edit(_add_column)
    lake.run(OPTIMIZE)
    assert rows(lake) == before
    lake.run("INSERT INTO {ws}.ns.t (id, name, extra) VALUES (99, 'x', 1)")
    assert lake.run("SELECT id FROM {ws}.ns.t WHERE extra = 1") == [(99,)]


def test_a_partitioned_table_is_refused(small_files):
    lake = small_files
    field = {"source-id": 1, "field-id": 1000, "name": "id", "transform": "identity"}
    lake.edit(
        lambda m: m.update(
            {
                "partition-specs": [*m["partition-specs"], {"spec-id": 1, "fields": [field]}],
                "default-spec-id": 1,
                "last-partition-id": 1000,
            }
        )
    )
    files = data_files(lake)
    with pytest.raises(NotImplementedError, match="partitioned"):
        lake.run(OPTIMIZE)
    assert data_files(lake) == files
