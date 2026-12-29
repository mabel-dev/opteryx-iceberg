"""Writes to format-version 3 tables, over a REST catalog: row lineage (see `_v3_lake`),
deletion vectors under INSERT, CREATE OR REPLACE and TRUNCATE, and what is refused."""

import json
from types import SimpleNamespace

import pytest
from _synthetic_deletes import make_v3
from _v3_lake import ADDED
from _v3_lake import DELETED
from _v3_lake import check_lineage
from _v3_lake import entries
from _v3_lake import manifests
from _v3_lake import row_ids

from opteryx_iceberg import writes
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Table

# ── appends ───────────────────────────────────────────────────────────────────


def test_inserts_assign_row_ids(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    assert lake.ids() == [1, 2, 3, 4, 5]

    table = lake.table()
    assert table.metadata.format_version == 3
    assert table.metadata.next_row_id == 5
    assert [(s.first_row_id, s.added_rows) for s in table.snapshots()] == [(0, 3), (3, 2)]
    assert check_lineage(table) == [0, 1, 2, 3, 4]
    first = row_ids(table, table.snapshots()[0])
    assert first.items() <= row_ids(table).items()  # an id never changes

    listed, header = manifests(table)
    assert header["format-version"] == "3"
    for manifest in listed:
        written, header = entries(table, manifest)
        assert (header["format-version"], header["content"]) == ("3", "data")
        # an added file's id is left for the reader to work out
        assert [(e["status"], e["data_file"]["first_row_id"]) for e in written] == [(ADDED, None)]


def test_an_independent_reader_reads_the_rows(lake):
    lake.create()
    lake.insert(1, 2)
    assert lake.table().scan().to_arrow().sort_by("id").to_pylist() == [
        {"id": 1, "name": "n1"},
        {"id": 2, "name": "n2"},
    ]


def test_create_table_as(lake, monkeypatch):
    monkeypatch.setattr(writes, "NEW_TABLE_VERSION", 3)
    lake.run("CREATE TABLE {ws}.ns.made AS SELECT 7 AS id UNION ALL SELECT 8 AS id")
    table = lake.table("made")
    assert table.metadata.format_version == 3
    assert check_lineage(table) == [0, 1]
    assert table.metadata.next_row_id == 2
    assert sorted(lake.run("SELECT id FROM {ws}.ns.made")) == [(7,), (8,)]


# ── a table upgraded from version 2 ───────────────────────────────────────────


def test_the_first_write_after_an_upgrade_gives_old_rows_ids(lake):
    lake.create(version=2)
    lake.insert(1, 2, 3)
    lake.insert(4)
    make_v3(lake.table())
    old = lake.table().current_snapshot()
    lake.insert(5, 6)

    table = lake.table()
    assert lake.ids() == [1, 2, 3, 4, 5, 6]
    assert check_lineage(table) == [0, 1, 2, 3, 4, 5]
    assert table.metadata.next_row_id == 6
    snapshot = table.current_snapshot()
    assert (snapshot.first_row_id, snapshot.added_rows) == (0, 6)
    # the snapshots from before keep having none
    assert table.snapshot_by_id(old.snapshot_id).first_row_id is None

    before = row_ids(table)
    lake.insert(7)
    assert before.items() <= row_ids(lake.table()).items()
    assert check_lineage(lake.table()) == [0, 1, 2, 3, 4, 5, 6]


def test_replacing_right_after_an_upgrade(lake):
    lake.create(version=2)
    lake.insert(1, 2, 3)
    make_v3(lake.table())
    lake.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 9 AS id, 'nine' AS name")
    assert lake.ids() == [9]
    assert check_lineage(lake.table()) == [0]


# ── replacing the contents ────────────────────────────────────────────────────


def test_removed_files_keep_the_ids_they_had(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    had = row_ids(lake.table())
    lake.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 9 AS id, 'nine' AS name")

    table = lake.table()
    assert lake.ids() == [9]
    assert check_lineage(table) == [5]  # the new row's id was never another's
    assert table.metadata.next_row_id == 6
    removed = {
        e["data_file"]["file_path"]: (e["data_file"]["first_row_id"], e["data_file"]["record_count"])
        for manifest in manifests(table)[0]
        for e in entries(table, manifest)[0]
        if e["status"] == DELETED
    }
    assert removed == had


def test_removed_files_of_one_manifest_are_numbered_in_turn(lake):
    """The second file's ids start where the first's end."""
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    lake.list_in_one_manifest()
    assert lake.ids() == [1, 2, 3, 4, 5]
    had = row_ids(lake.table())
    assert sorted(had.values()) in ([(5, 3), (8, 2)], [(5, 2), (7, 3)])

    lake.run("TRUNCATE TABLE {ws}.ns.t")
    table = lake.table()
    (manifest,) = manifests(table)[0]
    removed = {
        e["data_file"]["file_path"]: (e["data_file"]["first_row_id"], e["data_file"]["record_count"])
        for e in entries(table, manifest)[0]
    }
    assert removed == had


def test_truncate(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.run("TRUNCATE TABLE {ws}.ns.t")
    table = lake.table()
    assert lake.ids() == []
    snapshot = table.current_snapshot()
    assert (snapshot.first_row_id, snapshot.added_rows) == (3, 0)
    assert table.metadata.next_row_id == 3
    lake.insert(4)
    assert check_lineage(lake.table()) == [3]


# ── deletion vectors ──────────────────────────────────────────────────────────


def _with_deleted_rows(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    by_rows = {rows: path for path, (_, rows) in row_ids(lake.table()).items()}
    lake.delete_rows({by_rows[3]: [1], by_rows[2]: [0]})
    assert lake.ids() == [1, 3, 5]


def test_an_insert_keeps_deleted_rows_deleted(lake):
    _with_deleted_rows(lake)
    lake.insert(6)
    assert lake.ids() == [1, 3, 5, 6]
    assert check_lineage(lake.table()) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("replace", [True, False])
def test_replacing_a_table_with_deletion_vectors(lake, replace):
    _with_deleted_rows(lake)
    before = lake.table().current_snapshot().snapshot_id
    if replace:
        lake.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 9 AS id, 'nine' AS name")
    else:
        lake.run("TRUNCATE TABLE {ws}.ns.t")
    assert lake.ids() == ([9] if replace else [])

    table = lake.table()
    (vectors,) = [m for m in manifests(table)[0] if m["content"] == 1]
    assert (vectors["deleted_files_count"], vectors["deleted_rows_count"]) == (2, 2)
    written, header = entries(table, vectors)
    assert header["content"] == "deletes"
    for entry in written:
        data_file = entry["data_file"]
        assert entry["status"] == DELETED
        assert entry["sequence_number"] == 3
        assert data_file["first_row_id"] is None
        assert data_file["referenced_data_file"]
        assert data_file["content_offset"] >= 4
        assert data_file["content_size_in_bytes"] > 0
    summary = table.current_snapshot().summary
    assert summary.operation.value == ("overwrite" if replace else "delete")
    assert (summary["removed-dvs"], summary["removed-delete-files"]) == ("2", "2")
    assert summary["removed-position-deletes"] == "2"

    # what is written next is not touched by the vectors that went
    lake.insert(10, 11)
    assert lake.ids() == ([9, 10, 11] if replace else [10, 11])
    # and the earlier snapshot still has its deleted rows deleted
    old = lake.run(f"SELECT id FROM {{ws}}.ns.t VERSION AS OF {before}")
    assert sorted(old) == [(1,), (3,), (5,)]


# ── version 2 is written as it was ────────────────────────────────────────────


def test_version_2_gains_nothing(lake):
    lake.create(version=2)
    lake.insert(1)
    lake.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 9 AS id, 'nine' AS name")
    table = lake.table()
    listed, header = manifests(table)
    assert header["format-version"] == "2"
    assert "first_row_id" not in header["avro.schema"]
    for manifest in listed:
        header = entries(table, manifest)[1]
        assert header["format-version"] == "2"
        for name in ("first_row_id", "referenced_data_file", "content_offset"):
            assert name not in header["avro.schema"]
    sent = [json.loads(r.body) for r in lake.service.requests if r.method == "POST" and r.body]
    snapshots = [
        u["snapshot"] for b in sent for u in b.get("updates", ()) if u["action"] == "add-snapshot"
    ]
    assert len(snapshots) == 2
    assert not any("first-row-id" in s or "added-rows" in s for s in snapshots)


# ── refusals ──────────────────────────────────────────────────────────────────


def _default(metadata):
    metadata["schemas"][0]["fields"][1]["write-default"] = "none"


def _encrypted(metadata):
    metadata["properties"]["encryption.key-id"] = "k"


@pytest.mark.parametrize(
    ("change", "message"), [(_default, "default value"), (_encrypted, "encrypted")]
)
def test_what_would_be_written_wrongly_is_refused(lake, change, message):
    lake.create()
    lake.edit(change)
    with pytest.raises(Exception, match=message):
        lake.insert(1)
    assert lake.table().current_snapshot() is None


def test_a_table_without_next_row_id_is_refused():
    table = _table({"format-version": 3}, versions=(2, 3))
    with pytest.raises(ValueError, match="next-row-id"):
        writes.refuse_unwritable(table)


def test_a_catalog_that_cannot_write_version_3():
    table = _table({"format-version": 3, "next-row-id": 0}, versions=(2,))
    with pytest.raises(NotImplementedError, match="format-version 2 tables only"):
        writes.refuse_unwritable(table)


def _table(changes, versions):
    metadata = {
        "location": "file:///t",
        "current-schema-id": 0,
        "schemas": [{"type": "struct", "schema-id": 0, "fields": []}],
        **changes,
    }
    catalog = SimpleNamespace(written_format_versions=versions)
    return Table(("ns", "t"), Metadata(metadata), {}, catalog)
