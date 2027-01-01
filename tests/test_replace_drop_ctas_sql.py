"""Tier 2 writes - CREATE OR REPLACE TABLE ... AS SELECT, TRUNCATE, CREATE TABLE
... AS SELECT, DROP TABLE and DROP SCHEMA - over a local SqlCatalog, checked by
opteryx and by plain pyiceberg (an independent Iceberg reader), and what each
leaves behind when its commit is refused, lost, or of unknown outcome.
"""

import pathlib
import uuid

import pytest
from opteryx_catalog.exceptions import SnapshotRaceError
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.exceptions import CommitStateUnknownException
from pyiceberg.exceptions import NoSuchTableError

import opteryx
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx.exceptions import UnsupportedSyntaxError

from opteryx_iceberg import UnrestrictedIcebergMetastore

ROWS = "SELECT * FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) AS v(id, name)"
OTHER = "SELECT * FROM (VALUES (9, 'z')) AS v(id, name)"


class Lake:
    def __init__(self, root):
        self.workspace = f"ice_{uuid.uuid4().hex[:8]}"
        self.warehouse = root / "warehouse"
        self.warehouse.mkdir()
        properties = {"uri": f"sqlite:///{root / 'catalog.db'}", "warehouse": f"file://{self.warehouse}"}
        register_workspace(
            self.workspace, OpteryxConnector, catalog=UnrestrictedIcebergMetastore, catalog_type="sql", access="read_write", **properties
        )
        self.session = opteryx.session(user="tests")
        self.catalog = SqlCatalog(self.workspace, **properties)
        self.run("CREATE SCHEMA {ws}.ns")

    def run(self, sql):
        return list(self.session.execute_to_morsels(sql.format(ws=self.workspace)))

    def rows(self, sql):
        out = []
        for morsel in self.run(sql):
            out.extend(zip(*[morsel.column(name).to_pylist() for name in morsel.column_names]))
        return out

    def table(self, name="ns.t"):
        return self.catalog.load_table(name)

    def files(self, suffix):
        return {str(path) for path in pathlib.Path(self.warehouse).rglob(f"*{suffix}")}


@pytest.fixture
def lake(tmp_path):
    return Lake(tmp_path)


@pytest.fixture
def filled(lake):
    lake.run("CREATE TABLE {ws}.ns.t (id BIGINT, name VARCHAR)")
    lake.run("INSERT INTO {ws}.ns.t " + ROWS)
    lake.run("INSERT INTO {ws}.ns.t SELECT * FROM (VALUES (4, 'd')) AS v(id, name)")
    return lake


def entries(table, snapshot):
    """(status, record_count, data sequence number) of every manifest entry."""
    return sorted(
        (entry.status.value, entry.data_file.record_count, entry.sequence_number)
        for manifest in snapshot.manifests(table.io)
        for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=False)
    )


# ── replace ───────────────────────────────────────────────────────────────────


def test_replace_is_one_overwrite_snapshot(filled):
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS " + OTHER)
    assert filled.rows("SELECT id, name FROM {ws}.ns.t") == [(9, "z")]
    table = filled.table()
    assert table.scan().to_arrow().to_pylist() == [{"id": 9, "name": "z"}]
    assert len(table.snapshots()) == 3
    snapshot = table.current_snapshot()
    assert snapshot.parent_snapshot_id == table.snapshots()[1].snapshot_id
    assert snapshot.summary.operation.value == "overwrite"
    summary = snapshot.summary.additional_properties
    assert {key: summary[key] for key in summary if "size" not in key} == {
        "added-data-files": "1",
        "added-records": "1",
        "deleted-data-files": "2",
        "deleted-records": "4",
        "total-data-files": "1",
        "total-records": "1",
    }
    # the removed files are DELETED entries that keep their own sequence numbers
    assert entries(table, snapshot) == [(1, 1, 3), (2, 1, 2), (2, 3, 1)]


def test_the_replaced_version_still_reads(filled):
    before = filled.table().current_snapshot().snapshot_id
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS " + OTHER)
    assert filled.rows(f"SELECT COUNT(*) FROM {{ws}}.ns.t VERSION AS OF {before}") == [(4,)]
    assert filled.table().scan(snapshot_id=before).to_arrow().num_rows == 4


def test_deleted_entries_are_not_carried_forward(filled):
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS " + OTHER)
    filled.run("INSERT INTO {ws}.ns.t " + ROWS)
    table = filled.table()
    assert entries(table, table.current_snapshot()) == [(1, 1, 3), (1, 3, 4)]
    assert table.current_snapshot().summary["total-records"] == "4"
    assert filled.rows("SELECT SUM(id) FROM {ws}.ns.t") == [(15,)]


def test_replace_of_files_another_writer_added(filled):
    """Entries written by pyiceberg, not by this package, are carried as DELETED."""
    import pyarrow as pa

    table = filled.table()
    table.append(pa.table({"id": [7], "name": ["p"]}))
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS " + OTHER)
    table = filled.table()
    assert entries(table, table.current_snapshot()) == [(1, 1, 4), (2, 1, 2), (2, 1, 3), (2, 3, 1)]


def test_replace_with_no_rows(filled):
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT id, name FROM {ws}.ns.t WHERE id > 100")
    assert filled.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(0,)]


@pytest.mark.parametrize(
    "select",
    [
        "SELECT CAST(id AS VARCHAR) AS id, name FROM (" + ROWS + ") AS s",
        "SELECT CAST(id AS FLOAT64) AS id, name FROM (" + ROWS + ") AS s",
    ],
)
def test_replace_with_another_type_is_refused(filled, select):
    """Committed, the table would not read."""
    before = filled.files(".parquet")
    with pytest.raises(Exception, match="column [`']id[`'] is"):
        filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS " + select)
    assert filled.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(4,)]
    assert filled.files(".parquet") == before


def test_replace_writes_the_declared_decimal_scale(lake):
    """The engine casts to the table's type, as an INSERT does, and refuses a value that
    does not fit it."""
    lake.run("CREATE TABLE {ws}.ns.d AS SELECT CAST(1.5 AS DECIMAL(9,2)) AS d")
    lake.run("INSERT INTO {ws}.ns.d SELECT CAST(2.5 AS DECIMAL(12,4)) AS d")
    with pytest.raises(Exception):
        lake.run("CREATE OR REPLACE TABLE {ws}.ns.d AS SELECT CAST(1.2345 AS DECIMAL(12,4)) AS d")
    assert [str(value) for (value,) in lake.rows("SELECT d FROM {ws}.ns.d ORDER BY d")] == ["1.50", "2.50"]
    lake.run("CREATE OR REPLACE TABLE {ws}.ns.d AS SELECT CAST(3.5 AS DECIMAL(12,4)) AS d")
    assert [str(value) for (value,) in lake.rows("SELECT d FROM {ws}.ns.d")] == ["3.50"]


def test_replace_matches_columns_by_name(filled):
    filled.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT name, id FROM (" + OTHER + ") AS s")
    assert filled.rows("SELECT id, name FROM {ws}.ns.t") == [(9, "z")]
    assert filled.table().scan().to_arrow().to_pylist() == [{"id": 9, "name": "z"}]


# ── truncate ──────────────────────────────────────────────────────────────────


def test_truncate(filled):
    before = filled.table().current_snapshot().snapshot_id
    filled.run("TRUNCATE TABLE {ws}.ns.t")
    assert filled.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(0,)]
    table = filled.table()
    assert table.scan().to_arrow().num_rows == 0
    snapshot = table.current_snapshot()
    assert snapshot.summary.operation.value == "delete"
    assert snapshot.summary["total-records"] == "0"
    assert snapshot.summary["deleted-records"] == "4"
    assert filled.rows(f"SELECT COUNT(*) FROM {{ws}}.ns.t VERSION AS OF {before}") == [(4,)]
    filled.run("INSERT INTO {ws}.ns.t " + OTHER)
    assert filled.rows("SELECT id FROM {ws}.ns.t") == [(9,)]


def test_truncate_of_an_empty_table_commits_nothing(lake):
    lake.run("CREATE TABLE {ws}.ns.t (id BIGINT, name VARCHAR)")
    lake.run("TRUNCATE TABLE {ws}.ns.t")
    assert lake.table().snapshots() == []


# ── CREATE TABLE ... AS SELECT ────────────────────────────────────────────────


def test_ctas(lake):
    lake.run("CREATE TABLE {ws}.ns.c AS " + ROWS)
    assert lake.rows("SELECT id, name FROM {ws}.ns.c ORDER BY id") == [(1, "a"), (2, "b"), (3, "c")]
    table = lake.table("ns.c")
    assert table.metadata.format_version == 2
    assert [s.summary.operation.value for s in table.snapshots()] == ["append"]
    assert sorted(table.scan().to_arrow().column("name").to_pylist()) == ["a", "b", "c"]


def test_ctas_with_no_rows_creates_an_empty_table(lake):
    lake.run("CREATE TABLE {ws}.ns.c AS SELECT * FROM (" + ROWS + ") AS s WHERE id > 100")
    assert lake.rows("SELECT COUNT(*) FROM {ws}.ns.c") == [(0,)]


def test_ctas_of_several_files_shares_one_location(lake, monkeypatch):
    from opteryx.planner.compaction import constants

    monkeypatch.setattr(constants, "TARGET_SIZE_BYTES", 1)
    lake.run("SET write_coalesce_rows = 1000")
    lake.run("CREATE TABLE {ws}.ns.c AS SELECT g AS id FROM GENERATE_SERIES(1, 5000) AS g")
    table = lake.table("ns.c")
    paths = [task.file.file_path for task in table.scan().plan_files()]
    assert len(paths) > 1
    assert all(path.startswith(f"{table.metadata.location}/data/") for path in paths)
    assert lake.rows("SELECT COUNT(*), SUM(id) FROM {ws}.ns.c") == [(5000, 12502500)]


def test_ctas_stages_its_create_once(lake, monkeypatch):
    """Lakekeeper refuses to stage a create at a location that already has files,
    so the create staged for the first file is the one the statement commits."""
    from opteryx.planner.compaction import constants

    stage, locations = SqlCatalog.create_table_transaction, []

    def staged(self, *args, location=None, **kwargs):
        locations.append(location)
        return stage(self, *args, location=location, **kwargs)

    monkeypatch.setattr(SqlCatalog, "create_table_transaction", staged)
    monkeypatch.setattr(constants, "TARGET_SIZE_BYTES", 1)
    lake.run("SET write_coalesce_rows = 1000")
    lake.run("CREATE TABLE {ws}.ns.c AS SELECT g AS id FROM GENERATE_SERIES(1, 5000) AS g")
    assert locations == [None]
    assert len(list(lake.table("ns.c").scan().plan_files())) > 1
    assert lake.rows("SELECT COUNT(*) FROM {ws}.ns.c") == [(5000,)]


def test_ctas_onto_an_existing_name_is_refused(filled):
    with pytest.raises(Exception, match="already exists"):
        filled.run("CREATE TABLE {ws}.ns.t AS " + OTHER)
    assert filled.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(4,)]


def test_ctas_that_loses_the_name_leaves_nothing(lake, monkeypatch):
    """The name is taken after the files are written and before the commit."""
    import pyarrow as pa

    commit = SqlCatalog.commit_table

    def taken(self, table, requirements, updates):
        monkeypatch.setattr(SqlCatalog, "commit_table", commit)
        lake.catalog.create_table("ns.c", schema=pa.schema([("x", pa.int64())]))
        return commit(self, table, requirements, updates)

    monkeypatch.setattr(SqlCatalog, "commit_table", taken)
    with pytest.raises(Exception, match="already exists"):
        lake.run("CREATE TABLE {ws}.ns.c AS " + ROWS)
    assert [field.name for field in lake.table("ns.c").schema().fields] == ["x"]
    assert lake.files(".parquet") == set()
    assert lake.files(".avro") == set()


def test_a_materialized_view_needs_an_opteryx_catalog_to_be_defined_in(filled):
    """This workspace has none beside it; `test_definitions_sql.py` covers one that does."""
    data = filled.files(".parquet")
    for statement in (
        "CREATE MATERIALIZED VIEW {ws}.ns.mv AS SELECT id FROM {ws}.ns.t",
        "CREATE OR REPLACE MATERIALIZED VIEW {ws}.ns.t AS SELECT id, name FROM {ws}.ns.t",
    ):
        with pytest.raises(UnsupportedSyntaxError, match="needs an Opteryx catalog"):
            filled.run(statement)
    with pytest.raises(NoSuchTableError):
        filled.table("ns.mv")
    assert filled.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(4,)]
    assert filled.files(".parquet") == data


# ── drop ──────────────────────────────────────────────────────────────────────


def test_drop_table_keeps_the_files(filled):
    data = filled.files(".parquet")
    filled.run("DROP TABLE {ws}.ns.t")
    with pytest.raises(NoSuchTableError):
        filled.table()
    assert data and filled.files(".parquet") == data
    filled.run("DROP TABLE IF EXISTS {ws}.ns.t")
    with pytest.raises(Exception, match="ns.t"):
        filled.run("DROP TABLE {ws}.ns.t")


def test_a_dropped_name_can_be_used_again(filled):
    filled.run("DROP TABLE {ws}.ns.t")
    filled.run("CREATE TABLE {ws}.ns.t AS " + OTHER)
    assert filled.rows("SELECT id, name FROM {ws}.ns.t") == [(9, "z")]


def test_drop_schema(filled):
    with pytest.raises(Exception, match="(?i)not empty|still contains|contains"):
        filled.run("DROP SCHEMA {ws}.ns")
    filled.run("DROP TABLE {ws}.ns.t")
    filled.run("DROP SCHEMA {ws}.ns")
    assert filled.catalog.list_namespaces() == []


# ── commits that fail ─────────────────────────────────────────────────────────

STATEMENTS = {
    "insert": "INSERT INTO {ws}.ns.t " + OTHER,
    "replace": "CREATE OR REPLACE TABLE {ws}.ns.t AS " + OTHER,
    "ctas": "CREATE TABLE {ws}.ns.c AS " + OTHER,
}


@pytest.mark.parametrize("statement", ["insert", "replace"])
def test_a_concurrent_commit_wins(filled, monkeypatch, statement):
    """Another writer lands between this statement's load and its commit."""
    import pyarrow as pa

    commit = SqlCatalog.commit_table

    def beaten(self, table, requirements, updates):
        monkeypatch.setattr(SqlCatalog, "commit_table", commit)
        filled.table().append(pa.table({"id": [50], "name": ["rival"]}))
        return commit(self, table, requirements, updates)

    before = filled.files(".parquet")
    monkeypatch.setattr(SqlCatalog, "commit_table", beaten)
    with pytest.raises(Exception) as caught:
        filled.run(STATEMENTS[statement])
    assert isinstance(caught.value.__cause__, SnapshotRaceError)
    assert filled.rows("SELECT COUNT(*), MAX(id) FROM {ws}.ns.t") == [(5, 50)]
    assert len(filled.files(".parquet") - before) == 1  # the rival's file only


@pytest.mark.parametrize("statement", sorted(STATEMENTS))
def test_a_commit_that_landed_but_reported_failure_succeeds(filled, monkeypatch, statement):
    """A 5xx after the catalog applied the commit: the rows are there, so the
    statement succeeded, and its files must not be deleted."""
    commit = SqlCatalog.commit_table

    def lost_reply(self, *args):
        commit(self, *args)
        raise CommitStateUnknownException("gateway timeout")

    monkeypatch.setattr(SqlCatalog, "commit_table", lost_reply)
    filled.run(STATEMENTS[statement])
    name = "c" if statement == "ctas" else "t"
    assert (9, "z") in filled.rows(f"SELECT id, name FROM {{ws}}.ns.{name}")


@pytest.mark.parametrize("statement", sorted(STATEMENTS))
def test_an_unknown_outcome_deletes_no_file(filled, monkeypatch, statement):
    """The commit landed, but neither its reply nor the check afterwards got
    through: the statement fails, and the table it changed must still read."""
    commit, load = SqlCatalog.commit_table, SqlCatalog.load_table

    def unreachable(self, *args):
        raise ConnectionError("catalog unreachable")

    def lost_reply(self, *args):
        commit(self, *args)
        monkeypatch.setattr(SqlCatalog, "load_table", unreachable)
        raise CommitStateUnknownException("gateway timeout")

    monkeypatch.setattr(SqlCatalog, "commit_table", lost_reply)
    with pytest.raises(Exception, match="gateway timeout"):
        filled.run(STATEMENTS[statement])
    monkeypatch.setattr(SqlCatalog, "load_table", load)
    name = "c" if statement == "ctas" else "t"
    assert (9, "z") in filled.rows(f"SELECT id, name FROM {{ws}}.ns.{name}")


@pytest.mark.parametrize("statement", sorted(STATEMENTS))
def test_a_refused_commit_leaves_no_file(filled, monkeypatch, statement):
    data, metadata = filled.files(".parquet"), filled.files(".avro")

    def refuse(self, *args):
        raise CommitFailedException("requirement failed")

    monkeypatch.setattr(SqlCatalog, "commit_table", refuse)
    with pytest.raises(Exception):
        filled.run(STATEMENTS[statement])
    assert filled.files(".parquet") == data
    assert filled.files(".avro") == metadata


# ── OPTIMIZE, where pyiceberg makes the commit (test_optimize_sql.py has the rest) ────


def test_optimize(filled):
    before = sorted(filled.rows("SELECT id, name FROM {ws}.ns.t"))
    filled.run("OPTIMIZE TABLE {ws}.ns.t")
    assert sorted(filled.rows("SELECT id, name FROM {ws}.ns.t")) == before
    table = filled.table()
    assert len(list(table.scan().plan_files())) == 1
    assert table.current_snapshot().summary.operation.value == "replace"
    read = table.scan().to_arrow().to_pylist()
    assert sorted((row["id"], row["name"]) for row in read) == before


def test_a_refused_optimize_leaves_no_file(filled, monkeypatch):
    data, metadata = filled.files(".parquet"), filled.files(".avro")

    def refuse(self, *args):
        raise CommitFailedException("requirement failed")

    monkeypatch.setattr(SqlCatalog, "commit_table", refuse)
    with pytest.raises(Exception, match="requirement failed|Another writer"):
        filled.run("OPTIMIZE TABLE {ws}.ns.t")
    assert filled.files(".parquet") == data
    assert filled.files(".avro") == metadata
