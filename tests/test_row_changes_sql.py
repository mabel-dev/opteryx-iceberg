"""DELETE, UPDATE and MERGE on Iceberg tables, over a REST catalog: the rows left, the
upgrade a version 2 table gets, the files the spec asks for, and lost races."""

import json
import random

import opteryx
import pyarrow.parquet as pq
import pyroaring
import pytest
from _synthetic_deletes import commit
from _synthetic_deletes import deletion_vector
from _synthetic_deletes import snapshot_with_deletes
from _synthetic_deletes import write_deletion_vectors
from _synthetic_deletes import write_position_deletes
from _v3_lake import DELETED
from _v3_lake import EXISTING
from _v3_lake import check_lineage
from _v3_lake import entries
from _v3_lake import manifests
from _v3_lake import row_ids
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx_catalog.catalog.manifest import encode_parquet_manifest
from opteryx_catalog.exceptions import SnapshotRaceError

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import rest


def rows(lake):
    return sorted(lake.run("SELECT id, name FROM {ws}.ns.t"))


def named(*ids):
    return [(i, f"n{i}") for i in ids]


def vectors(table):
    """{data file: deleted positions} of the current snapshot, the vectors read with
    CRoaring from the places the manifests give."""
    found = {}
    for manifest in manifests(table)[0]:
        if manifest["content"] != 1:
            continue
        for entry in entries(table, manifest)[0]:
            if entry["status"] == DELETED:
                continue
            f = entry["data_file"]
            if f["content_offset"] is None:
                continue  # a version 2 delete file
            with open(f["file_path"].removeprefix("file://"), "rb") as handle:
                data = handle.read()
            assert len(data) == f["file_size_in_bytes"]
            blob = data[f["content_offset"] :][: f["content_size_in_bytes"]]
            deleted = list(pyroaring.BitMap.deserialize(blob[20:-4]))
            assert len(deleted) == f["record_count"]
            assert f["referenced_data_file"] not in found  # one vector per data file
            found[f["referenced_data_file"]] = deleted
    return found


def updates(lake):
    """The actions of the last commit the service was sent."""
    sent = [json.loads(r.body) for r in lake.service.requests if r.method == "POST" and r.body]
    return [u["action"] for u in [b for b in sent if b.get("updates")][-1]["updates"]]


# ── the statements ────────────────────────────────────────────────────────────


@pytest.fixture(params=[2, 3])
def filled(lake, request):
    lake.create(version=request.param)
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    return lake


def test_delete(filled):
    lake = filled
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2 OR id = 5")
    assert rows(lake) == named(1, 3, 4)
    assert lake.run("SELECT COUNT(*) FROM {ws}.ns.t") == [(3,)]
    table = lake.table()
    assert sorted(vectors(table).values()) == [[1], [1]]
    assert table.metadata.format_version == 3
    summary = table.current_snapshot().summary
    assert summary.operation.value == "delete"
    assert (summary["added-dvs"], summary["added-position-deletes"]) == ("2", "2")
    assert (summary["total-delete-files"], summary["total-position-deletes"]) == ("2", "2")
    assert summary["total-records"] == "5"
    check_lineage(table)


def test_update(filled):
    lake = filled
    lake.run("UPDATE {ws}.ns.t SET name = 'new' WHERE id >= 3 AND id < 5")
    assert rows(lake) == [(1, "n1"), (2, "n2"), (3, "new"), (4, "new"), (5, "n5")]
    table = lake.table()
    summary = table.current_snapshot().summary
    assert summary.operation.value == "overwrite"
    assert (summary["added-records"], summary["added-position-deletes"]) == ("2", "2")
    check_lineage(table)


def test_merge(filled):
    lake = filled
    lake.run(
        "MERGE INTO {ws}.ns.t AS t USING (SELECT * FROM (VALUES (2, 'two'), (4, 'gone'), (9, 'nine')) "
        "AS v(id, name)) AS s ON t.id = s.id "
        "WHEN MATCHED AND s.name = 'gone' THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET name = s.name "
        "WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
    )
    assert rows(lake) == [(1, "n1"), (2, "two"), (3, "n3"), (5, "n5"), (9, "nine")]
    assert len(lake.table().snapshots()) == 3  # one snapshot for all of it
    check_lineage(lake.table())


def test_a_second_delete_adds_to_the_vector(filled):
    lake = filled
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 1")
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 3 OR id = 4")
    assert rows(lake) == named(2, 5)
    table = lake.table()
    assert sorted(vectors(table).values()) == [[0], [0, 2]]
    summary = table.current_snapshot().summary
    assert (summary["added-dvs"], summary["removed-dvs"]) == ("2", "1")
    assert (summary["total-delete-files"], summary["total-position-deletes"]) == ("2", "3")
    # the vector it replaced is recorded as removed
    removed = [
        e for m in manifests(table)[0] if m["content"] == 1
        for e in entries(table, m)[0] if e["status"] == DELETED
    ]
    assert [e["data_file"]["record_count"] for e in removed] == [1]
    assert removed[0]["snapshot_id"] == table.current_snapshot().snapshot_id


def test_an_untouched_vector_is_kept_as_it_was(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5, 6)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 1 OR id = 4")  # one manifest, two vectors
    first = lake.table().current_snapshot()
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    assert rows(lake) == named(3, 5, 6)
    table = lake.table()
    listed = [m for m in manifests(table)[0] if m["content"] == 1]
    kept = [
        (m, e) for m in listed for e in entries(table, m)[0] if e["status"] == EXISTING
    ]
    ((manifest, entry),) = kept
    assert (entry["snapshot_id"], entry["sequence_number"]) == (
        first.snapshot_id,
        first.sequence_number,
    )
    assert manifest["min_sequence_number"] == first.sequence_number
    assert manifest["sequence_number"] == table.current_snapshot().sequence_number


# ── whole files ───────────────────────────────────────────────────────────────


def test_a_file_with_no_row_left_is_removed(filled):
    lake = filled
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 4")
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 5")
    assert rows(lake) == named(1, 2, 3)
    table = lake.table()
    assert vectors(table) == {}  # nor its vector
    assert [rows for _, rows in row_ids(table).values()] == [3]
    summary = table.current_snapshot().summary
    assert (summary["deleted-data-files"], summary["total-data-files"]) == ("1", "1")
    assert summary["total-delete-files"] == "0"


def test_delete_everything_then_insert(filled):
    lake = filled
    lake.run("DELETE FROM {ws}.ns.t WHERE id > 0")
    assert rows(lake) == []
    assert row_ids(lake.table()) == {}
    lake.insert(7)
    assert rows(lake) == named(7)
    check_lineage(lake.table())


def test_the_other_files_of_a_manifest_keep_their_history(lake):
    lake.create()
    lake.insert(1, 2, 3)
    lake.insert(4, 5)
    lake.list_in_one_manifest()
    before = row_ids(lake.table())
    source = lake.table().current_snapshot()
    lake.run("DELETE FROM {ws}.ns.t WHERE id >= 4")
    assert rows(lake) == named(1, 2, 3)
    table = lake.table()
    ((path, ids),) = row_ids(table).items()
    assert before[path] == ids  # a rewritten manifest does not renumber its rows
    (manifest,) = [m for m in manifests(table)[0] if m["content"] == 0]
    kept = {e["status"]: e for e in entries(table, manifest)[0]}
    assert kept[EXISTING]["snapshot_id"] == source.snapshot_id
    assert kept[EXISTING]["sequence_number"] == source.sequence_number
    assert (manifest["existing_files_count"], manifest["deleted_files_count"]) == (1, 1)
    assert (manifest["existing_rows_count"], manifest["deleted_rows_count"]) == (3, 2)


# ── the upgrade ───────────────────────────────────────────────────────────────


def test_only_removing_a_row_upgrades_a_table(lake):
    lake.create(version=2)
    lake.insert(1, 2)
    insert_only = (
        "MERGE INTO {ws}.ns.t AS t USING (SELECT * FROM (VALUES (1, 'x'), (3, 'n3')) AS v(id, name)) "
        "AS s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
    )
    lake.run(insert_only)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 99")  # nothing to delete, nothing committed
    assert lake.table().metadata.format_version == 2
    assert len(lake.table().snapshots()) == 2

    lake.run("DELETE FROM {ws}.ns.t WHERE id = 1")
    assert updates(lake) == ["upgrade-format-version", "add-snapshot", "set-snapshot-ref"]
    table = lake.table()
    assert table.metadata.format_version == 3
    assert rows(lake) == named(2, 3)
    check_lineage(table)
    old = table.snapshots()[0].snapshot_id
    assert sorted(lake.run(f"SELECT id FROM {{ws}}.ns.t VERSION AS OF {old}")) == [(1,), (2,)]

    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    assert updates(lake) == ["add-snapshot", "set-snapshot-ref"]
    assert rows(lake) == named(3)


def test_a_failed_change_leaves_the_table_and_no_files(lake):
    lake.create(version=2)
    lake.insert(1, 2, 3)
    before = sorted(p for p in lake.service.root.rglob("*") if p.is_file())
    lake.service.fail("POST", "/tables/t", status=403, body=b'{"error": {"message": "no"}}')
    with pytest.raises(Exception, match="refused this write"):
        lake.run("UPDATE {ws}.ns.t SET name = 'x' WHERE id = 2")
    assert lake.table().metadata.format_version == 2
    assert rows(lake) == named(1, 2, 3)
    assert sorted(p for p in lake.service.root.rglob("*") if p.is_file()) == before


# ── version 2 delete files ────────────────────────────────────────────────────


def delete_files(table):
    """The position delete files of the current snapshot, {path: status}."""
    return {
        e["data_file"]["file_path"]: e["status"]
        for m in manifests(table)[0]
        if m["content"] == 1
        for e in entries(table, m)[0]
        if e["data_file"]["file_format"] == "PARQUET"
    }


@pytest.fixture
def with_delete_files(lake):
    """Rows 1-3 and 4-6 in two files; row 1 deleted by a delete file of the first data
    file only, rows 2 and 5 by one of both. Returns (lake, the two delete files)."""
    lake.create(version=2)
    lake.insert(1, 2, 3)
    lake.insert(4, 5, 6)
    table = lake.table()
    first, second = sorted(row_paths(table), key=row_paths(table).get)
    own = write_position_deletes(table, [(first, 0)], path_bounds=(first, first))
    both = write_position_deletes(table, [(first, 1), (second, 1)])
    commit(table, snapshot_with_deletes(table, [(own, None), (both, None)]))
    assert rows(lake) == named(3, 4, 6)
    return lake, own.file_path, both.file_path


def row_paths(table):
    """{data file: its first id}"""
    paths = [task.file.file_path for task in table.scan().plan_files()]
    return {p: pq.read_table(p.removeprefix("file://"))["id"][0].as_py() for p in paths}


def test_position_deletes_are_carried_into_the_vector(with_delete_files):
    lake, own, both = with_delete_files
    lake.run("UPDATE {ws}.ns.t SET name = 'new' WHERE id = 3")
    # the first data file has no row left: it goes, and with it the delete file of it alone
    assert rows(lake) == [(3, "new"), *named(4, 6)]
    assert updates(lake)[0] == "upgrade-format-version"
    assert vectors(lake.table()) == {}
    assert delete_files(lake.table()) == {own: DELETED, both: EXISTING}

    lake.run("DELETE FROM {ws}.ns.t WHERE id = 6")
    assert rows(lake) == [(3, "new"), *named(4)]
    table = lake.table()
    assert list(vectors(table).values()) == [[1, 2]]  # row 5, from the delete file, and row 6
    assert delete_files(table)[both] == EXISTING  # it may have rows of another data file
    check_lineage(table)

    lake.run("DELETE FROM {ws}.ns.t WHERE id = 4")
    assert rows(lake) == [(3, "new")]
    assert lake.run("SELECT COUNT(*) FROM {ws}.ns.t") == [(1,)]


def test_files_spelled_as_hadoop_spells_them(lake):
    """Spark names a local file file:/x, also in a table whose location is file:///x."""
    lake.create(version=2)
    location = lake.table().metadata.location
    assert location.startswith("file:///")
    lake.edit(lambda metadata: metadata.update(location=location.replace("file://", "file:")))
    lake.insert(*range(10))
    lake.insert(*range(10, 20))
    table = lake.table()
    files = sorted(task.file.file_path for task in table.scan().plan_files())
    assert len(files) == 2 and all(f.startswith("file:/") and "//" not in f for f in files)
    commit(
        table,
        snapshot_with_deletes(
            table, [(write_position_deletes(table, [(f, 0) for f in files]), None)]
        ),
    )
    assert lake.ids() == [*range(1, 10), *range(11, 20)]

    lake.edit(lambda metadata: metadata.update(location=location))
    lake.run("DELETE FROM {ws}.ns.t WHERE id IN (3, 14)")
    lake.run("UPDATE {ws}.ns.t SET name = 'x' WHERE id = 5")
    kept = [i for i in range(20) if i not in (0, 3, 10, 14)]
    assert rows(lake) == [(i, "x" if i == 5 else f"n{i}") for i in kept]
    # the vectors name the data files exactly as the manifests do
    assert sorted(vectors(lake.table())) == files


def test_a_delete_file_of_one_data_file_is_replaced_by_its_vector(lake):
    lake.create(version=2)
    lake.insert(1, 2, 3)
    lake.insert(4, 5, 6)
    table = lake.table()
    first, second = sorted(row_paths(table), key=row_paths(table).get)
    one, other = (write_position_deletes(table, [(p, 0)], path_bounds=(p, p)) for p in (first, second))
    commit(table, snapshot_with_deletes(table, [(one, None), (other, None)]))
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    assert rows(lake) == named(3, 5, 6)
    table = lake.table()
    assert vectors(table) == {first: [0, 1]}
    assert delete_files(table) == {one.file_path: DELETED, other.file_path: EXISTING}
    summary = table.current_snapshot().summary
    assert (summary["removed-delete-files"], summary["removed-position-delete-files"]) == ("1", "1")
    assert (summary["added-dvs"], summary["removed-position-deletes"]) == ("1", "1")
    assert summary.additional_properties.get("removed-dvs") is None

    lake.run("DELETE FROM {ws}.ns.t WHERE id = 5")
    assert rows(lake) == named(3, 6)
    assert vectors(lake.table()) == {first: [0, 1], second: [0, 1]}


def test_merge_over_position_deletes(with_delete_files):
    lake, _, _ = with_delete_files
    lake.run(
        "MERGE INTO {ws}.ns.t AS t USING (SELECT * FROM (VALUES (1, 'back'), (4, 'gone'), (6, 'six')) "
        "AS v(id, name)) AS s ON t.id = s.id "
        "WHEN MATCHED AND s.name = 'gone' THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET name = s.name "
        "WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
    )
    assert rows(lake) == [(1, "back"), (3, "n3"), (6, "six")]
    check_lineage(lake.table())


def test_a_row_a_delete_file_already_deleted_is_a_lost_race(with_delete_files):
    lake, _, _ = with_delete_files
    first = min(row_paths(lake.table()).items(), key=lambda item: item[1])[0]
    metastore = UnrestrictedIcebergMetastore(
        lake.name, catalog_type="rest", uri=lake.service.uri, warehouse="w", access="read_write"
    )
    with pytest.raises(SnapshotRaceError, match="changed 1 of the same rows"):
        metastore.load_dataset("ns.t").merge_commit(
            manifest=encode_parquet_manifest([]),
            positions={first.removeprefix("file://"): [1, 2]},
        )
    assert rows(lake) == named(3, 4, 6)


def test_the_contents_of_a_table_with_position_deletes_are_not_replaced(with_delete_files):
    lake, _, _ = with_delete_files
    with pytest.raises(Exception, match="delete files that are not deletion vectors"):
        lake.run("TRUNCATE TABLE {ws}.ns.t")
    assert rows(lake) == named(3, 4, 6)


def test_a_table_it_cannot_make_sense_of_is_not_changed(lake):
    lake.create()
    lake.insert(1, 2, 3)
    table = lake.table()
    (path,) = row_ids(table)
    local = path.removeprefix("file://")

    def remove(position):
        metastore = UnrestrictedIcebergMetastore(
            lake.name,
            catalog_type="rest",
            uri=lake.service.uri,
            warehouse="w",
            access="read_write",
        )
        metastore.load_dataset("ns.t").merge_commit(
            manifest=encode_parquet_manifest([]), positions={local: [position]}
        )

    for position in (-1, 3):
        with pytest.raises(ValueError, match="outside"):
            remove(position)
    where = write_deletion_vectors(table, {path: [0]})[path]
    twice = [(deletion_vector(where, path), 9), (deletion_vector(where, path), 9)]
    snapshot = snapshot_with_deletes(table, twice, version=3)
    lineage = {"first_row_id": table.metadata.next_row_id, "added_rows": 0}
    commit(table, snapshot.model_copy(update=lineage))
    with pytest.raises(ValueError, match="two deletion vectors"):
        remove(1)


def test_a_catalog_that_cannot_hold_version_3(tmp_path):
    (tmp_path / "wh").mkdir()
    name = f"sql{random.randrange(10**9)}"
    register_workspace(
        name,
        OpteryxConnector,
        catalog=UnrestrictedIcebergMetastore,
        catalog_type="sql",
        access="read_write",
        uri=f"sqlite:///{tmp_path}/c.db",
        warehouse=f"file://{tmp_path}/wh",
    )
    session = opteryx.session(user="tests")

    def run(sql):
        return [i for m in session.execute_to_morsels(sql) for i in m.column(m.column_names[0]).to_pylist()]

    run(f"CREATE SCHEMA {name}.ns")
    run(f"CREATE TABLE {name}.ns.t AS SELECT 1 AS id")
    with pytest.raises(Exception, match="REST catalog only"):
        run(f"DELETE FROM {name}.ns.t WHERE id = 1")
    assert run(f"SELECT id FROM {name}.ns.t") == [1]


# ── lost races ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("other", "after"),
    [
        ("UPDATE {ws}.ns.t SET name = 'theirs' WHERE id = 2", [(1, "n1"), (2, "theirs"), (3, "n3")]),
        ("DELETE FROM {ws}.ns.t WHERE id = 2", named(1, 3)),
        ("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 2 AS id, 'theirs' AS name", [(2, "theirs")]),
    ],
)
def test_a_change_to_the_same_rows_is_a_lost_race(lake, monkeypatch, other, after):
    """The other statement lands after this one has read the table, and before the
    table is loaded for its commit."""
    lake.create()
    lake.insert(1, 2, 3)
    _before_the_commit(lake, monkeypatch, other)
    with pytest.raises(Exception, match="Another writer committed"):
        lake.run("UPDATE {ws}.ns.t SET name = 'ours' WHERE id = 2")
    assert rows(lake) == after


def _commit_having_read(lake, baseline, operation, positions=None):
    """The engine's commit for a statement that read snapshot `baseline`, made directly: an
    opteryx-core released before `baseline_snapshot_id` does not send it."""
    metastore = UnrestrictedIcebergMetastore(
        lake.name, catalog_type="rest", uri=lake.service.uri, warehouse="w", access="read_write"
    )
    metastore.load_dataset("ns.t").merge_commit(
        manifest=encode_parquet_manifest([]),
        positions=positions,
        operation=operation,
        baseline_snapshot_id=baseline,
    )


UPSERT = (
    "MERGE INTO {ws}.ns.t AS t USING (SELECT * FROM (VALUES (9, 'new')) AS v(id, name)) AS s "
    "ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
)
INSERT = "INSERT INTO {ws}.ns.t VALUES (9, 'new')"
OTHER_ROW = "UPDATE {ws}.ns.t SET name = 'theirs' WHERE id = 1"


@pytest.mark.parametrize(
    ("operation", "since"),
    [
        ("update", [OTHER_ROW]),
        ("delete", [OTHER_ROW, INSERT]),
        ("merge", [OTHER_ROW]),
        ("merge", [UPSERT]),  # Iceberg records these two alike, as an "append"
        ("merge", [INSERT]),
    ],
)
def test_a_commit_that_may_have_changed_rows_is_a_lost_race(lake, operation, since):
    lake.create()
    lake.insert(1, 2)
    baseline = lake.table().current_snapshot().snapshot_id
    for statement in since:
        lake.run(statement)
    head, before = lake.table().current_snapshot().snapshot_id, rows(lake)
    with pytest.raises(SnapshotRaceError, match="may have changed the rows it read"):
        _commit_having_read(lake, baseline, operation)
    assert lake.table().current_snapshot().snapshot_id == head
    assert rows(lake) == before


@pytest.mark.parametrize("since", [[], [INSERT]])
def test_a_commit_that_only_adds_rows_is_not(lake, since):
    lake.create()
    lake.insert(1, 2)
    baseline = lake.table().current_snapshot().snapshot_id
    (path,) = row_ids(lake.table())
    for statement in since:
        lake.run(statement)
    _commit_having_read(lake, baseline, "delete", {path.removeprefix("file://"): [0]})
    assert rows(lake) == named(2) + [(9, "new")] * len(since)


def test_rows_added_meanwhile_are_not_a_lost_race(lake, monkeypatch):
    lake.create()
    lake.insert(1, 2)
    _before_the_commit(lake, monkeypatch, "INSERT INTO {ws}.ns.t VALUES (3, 'theirs')")
    lake.run("UPDATE {ws}.ns.t SET name = 'ours' WHERE id = 2")
    assert rows(lake) == [(1, "n1"), (2, "ours"), (3, "theirs")]


def test_a_commit_between_the_load_and_ours_is_a_lost_race(lake, monkeypatch):
    lake.create()
    lake.insert(1, 2, 3)
    _before_the_commit(lake, monkeypatch, "DELETE FROM {ws}.ns.t WHERE id = 1", at="commit")
    with pytest.raises(Exception, match="Another writer committed"):
        lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    assert rows(lake) == named(2, 3)


def _before_the_commit(lake, monkeypatch, statement, at="load"):
    if at == "commit":
        owner, name = rest.RestCatalog, "commit"
    else:
        owner, name = OpteryxConnector, "merge_commit"
    original = getattr(owner, name)

    def interrupted(self, *args, **kwargs):
        monkeypatch.setattr(owner, name, original)
        lake.run(statement)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(owner, name, interrupted)


# ── against a model ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(6))
def test_random_statements(lake, seed):
    """Any run of statements leaves the rows a dict of them would hold."""
    rng = random.Random(seed)
    lake.create(version=rng.choice([2, 3]))
    model, following = {}, 0
    for step in range(25):
        kind = rng.choice(["insert", "insert", "delete", "delete", "update", "merge"])
        low = rng.randrange(following + 1)
        high = low + rng.choice([1, 3, 40])
        if kind == "insert" or not model:
            ids = range(following, following := following + rng.choice([1, 5, 60]))
            lake.insert(*ids)
            model |= {i: f"n{i}" for i in ids}
        elif kind == "delete":
            lake.run(f"DELETE FROM {{ws}}.ns.t WHERE id >= {low} AND id < {high}")
            model = {i: n for i, n in model.items() if not low <= i < high}
        elif kind == "update":
            lake.run(f"UPDATE {{ws}}.ns.t SET name = 'u{step}' WHERE id >= {low} AND id < {high}")
            model |= {i: f"u{step}" for i in model if low <= i < high}
        else:
            source = ", ".join(f"({i}, 'm{step}')" for i in range(low, high))
            lake.run(
                f"MERGE INTO {{ws}}.ns.t AS t USING (SELECT * FROM (VALUES {source}) AS v(id, name)) "
                "AS s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = s.name "
                "WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
            )
            model |= {i: f"m{step}" for i in range(low, high)}
            following = max(following, high)
        assert rows(lake) == sorted(model.items())
    table = lake.table()
    check_lineage(table)
    held, deleted = row_ids(table), vectors(table)
    assert deleted.keys() <= held.keys()
    live = sum(rows for _, rows in held.values()) - sum(map(len, deleted.values()))
    assert live == len(model)
    summary = table.current_snapshot().summary
    assert int(summary["total-data-files"]) == len(held)
    assert int(summary["total-records"]) == sum(rows for _, rows in held.values())
    if deleted:
        assert int(summary["total-delete-files"]) == len(deleted)
        assert int(summary["total-position-deletes"]) == sum(map(len, deleted.values()))


def test_many_rows(lake):
    """Past one Roaring container, and rows of several row groups."""
    lake.create()
    lake.run(
        "INSERT INTO {ws}.ns.t SELECT g AS id, CAST(g AS VARCHAR) AS name "
        "FROM generate_series(1, 300000) AS g"
    )
    lake.run("DELETE FROM {ws}.ns.t WHERE id % 3 = 0")
    lake.run("DELETE FROM {ws}.ns.t WHERE id > 150000 AND id <= 200000")
    want = [i for i in range(1, 300001) if i % 3 and not 150000 < i <= 200000]
    assert lake.run("SELECT COUNT(*), SUM(id), MIN(id), MAX(id) FROM {ws}.ns.t") == [
        (len(want), sum(want), want[0], want[-1])
    ]
