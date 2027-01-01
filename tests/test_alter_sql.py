"""ALTER TABLE on an Iceberg table, over a REST catalog: its columns, its sort order and
its name, each one commit that touches no file; and what stops one.

What a table holds after an ALTER is asked of Opteryx and of pyiceberg, whose reader
finds a file's columns by field id and shares no code with either package here."""

import glob
import json
import os
import uuid

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from _catalog_entry import BoundWorkspace
from _v3_lake import lake  # noqa: F401
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx.connectors.opteryx_connector import OpteryxTable
from opteryx.exceptions import ConcurrentModificationError
from opteryx_catalog.exceptions import CollectionNotFound
from opteryx_catalog.exceptions import DatasetAlreadyExists
from opteryx_catalog.exceptions import DatasetNotFound
from opteryx_catalog.exceptions import MaterializedViewError
from opteryx_catalog.exceptions import NameInUse
from test_optimize_sql import no_small_files  # noqa: F401

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg.access import WriteRefused
from opteryx_iceberg.dataset import IcebergDataset

T = "ALTER TABLE {ws}.ns.t "
TABLE = "/namespaces/ns/tables/t"


@pytest.fixture(params=[2, 3])
def table(lake, request):
    lake.create(version=request.param)
    lake.insert(1, 2)
    return lake


def files(lake):
    """Every file of the table's, but its metadata's."""
    location = lake.table().metadata.location.removeprefix("file://")
    found = glob.glob(os.path.join(location, "**", "*"), recursive=True)
    return {path for path in found if not path.endswith(".metadata.json")}


def alter(lake, *changes):
    """Run each change of the table, none of which may write a file or make a snapshot."""
    before = files(lake), lake.table().current_snapshot()
    for change in changes:
        lake.run(T + change)
    assert (files(lake), lake.table().current_snapshot()) == before


def everything(lake, name="t"):
    """(columns, rows) as Opteryx has them, and pyiceberg agrees."""
    columns, rows = [], []
    for morsel in lake.session.execute_to_morsels(f"SELECT * FROM {lake.name}.ns.{name}"):
        columns = [c.decode() if isinstance(c, bytes) else c for c in morsel.column_names]
        rows += zip(*(morsel.column(c).to_pylist() for c in morsel.column_names), strict=True)
    rows.sort(key=repr)
    if lake.table(name).format_version < 3:
        theirs = lake.table(name).scan().to_arrow()
        assert theirs.column_names == columns
        assert sorted(zip(*(c.to_pylist() for c in theirs.columns), strict=True), key=repr) == rows
    return columns, rows


def committed(lake):
    """The commits the service was asked for."""
    return [r for r in lake.service.seen("POST") if r.endswith(TABLE)]


# ── columns ───────────────────────────────────────────────────────────────────


def test_an_added_column_is_null_until_it_is_written(table):
    alter(table, "ADD COLUMN seen TIMESTAMP")
    assert everything(table) == (["id", "name", "seen"], [(1, "n1", None), (2, "n2", None)])
    assert table.run("SELECT COUNT(*) FROM {ws}.ns.t WHERE seen IS NULL") == [(2,)]
    table.run("INSERT INTO {ws}.ns.t (id, name, seen) VALUES (3, 'n3', '2026-01-02'::TIMESTAMP)")
    assert table.run("SELECT id FROM {ws}.ns.t WHERE seen > '2026-01-01'::TIMESTAMP") == [(3,)]
    assert [f.field_id for f in table.table().schema().fields] == [1, 2, 3]


def test_a_renamed_column_keeps_its_rows(table):
    alter(table, "RENAME COLUMN name TO label")
    assert everything(table) == (["id", "label"], [(1, "n1"), (2, "n2")])
    table.run("INSERT INTO {ws}.ns.t (id, label) VALUES (3, 'n3')")
    assert everything(table) == (["id", "label"], [(1, "n1"), (2, "n2"), (3, "n3")])
    assert table.run("SELECT id FROM {ws}.ns.t WHERE label = 'n1'") == [(1,)]
    assert table.run("SELECT id FROM {ws}.ns.t WHERE label LIKE '%2'") == [(2,)]
    assert table.run("SELECT MAX(label), COUNT(label) FROM {ws}.ns.t") == [("n3", 3)]
    assert table.run("SELECT id, label FROM {ws}.ns.t ORDER BY label DESC LIMIT 1") == [(3, "n3")]
    assert table.run("SELECT label FROM {ws}.ns.t WHERE id = 1") == [("n1",)]
    with pytest.raises(Exception, match="name"):
        table.run("SELECT name FROM {ws}.ns.t")


def test_a_dropped_column_does_not_come_back_with_its_name(table):
    alter(table, "DROP COLUMN name")
    assert everything(table) == (["id"], [(1,), (2,)])
    alter(table, "ADD COLUMN name VARCHAR")
    assert everything(table) == (["id", "name"], [(1, None), (2, None)])
    assert table.run("SELECT id FROM {ws}.ns.t WHERE name = 'n1'") == []
    assert table.run("SELECT COUNT(name) FROM {ws}.ns.t") == [(0,)]
    table.run("INSERT INTO {ws}.ns.t (id, name) VALUES (3, 'new')")
    assert everything(table) == (["id", "name"], [(1, None), (2, None), (3, "new")])
    assert [f.field_id for f in table.table().schema().fields] == [1, 3]


def test_two_columns_can_swap_names(lake):
    lake.run("CREATE TABLE {ws}.ns.t AS SELECT 1 AS a, 10 AS b")
    alter(lake, "RENAME COLUMN a TO x", "RENAME COLUMN b TO a", "RENAME COLUMN x TO b")
    assert everything(lake) == (["b", "a"], [(1, 10)])
    assert lake.run("SELECT a FROM {ws}.ns.t WHERE a = 10 AND b = 1") == [(10,)]
    assert lake.run("SELECT MAX(a), MIN(b), SUM(a) FROM {ws}.ns.t") == [(10, 1, 10)]
    lake.run("INSERT INTO {ws}.ns.t (b, a) VALUES (2, 20)")
    assert everything(lake) == (["b", "a"], [(1, 10), (2, 20)])


def test_a_scan_that_reads_the_rest_of_the_row_later(lake):
    """A filter, an order and a limit: the other columns are read in a second pass, for
    the rows that are left."""
    lake.run(
        "CREATE TABLE {ws}.ns.t AS SELECT i AS a, 10000 - i AS b, i * 2 AS c, i * 3 AS d "
        "FROM GENERATE_SERIES(1, 5000) AS i"
    )
    alter(
        lake,
        "RENAME COLUMN a TO x",
        "RENAME COLUMN b TO a",
        "RENAME COLUMN x TO b",
        "RENAME COLUMN c TO y",
        "RENAME COLUMN d TO c",
        "RENAME COLUMN y TO d",
    )
    found = lake.run("SELECT a, b, c, d FROM {ws}.ns.t WHERE b = 4990 ORDER BY a LIMIT 1")
    assert found == [(5010, 4990, 14970, 9980)]


def test_the_bounds_of_a_files_rows_are_those_of_the_column(lake):
    """What GROUP BY ... LIMIT plans with, read from the files' footers."""
    lake.run("CREATE TABLE {ws}.ns.t AS SELECT * FROM (VALUES (1, 10), (2, 20)) AS v(a, b)")
    alter(lake, "RENAME COLUMN a TO x", "RENAME COLUMN b TO a")
    metastore = UnrestrictedIcebergMetastore("w", uri=lake.service.uri, warehouse="w")
    engine = OpteryxTable("ns.t", catalog=metastore, workspace="w")
    _, manifest = engine.get_dataset_metadata()
    (path,), (size,) = manifest.get_file_paths(), manifest.file_sizes()
    of_a, of_x = (engine.row_group_key_bounds(c, [path], [size])[0][0] for c in ("a", "x"))
    assert (10 in of_a, 20 in of_a, 1 in of_x, 2 in of_x) == (True,) * 4


@pytest.mark.parametrize("narrow, wide, value", [("INT32", "INT64", 7), ("FLOAT32", "FLOAT64", 1.5)])
def test_a_widened_column(lake, narrow, wide, value):
    lake.run(f"CREATE TABLE {{ws}}.ns.t AS SELECT 1 AS id, CAST({value} AS {narrow}) AS v")
    alter(lake, f"ALTER COLUMN v TYPE {wide}")
    lake.run(f"INSERT INTO {{ws}}.ns.t SELECT 2 AS id, CAST({value} AS {wide}) + 4294967296 AS v")
    assert everything(lake) == (["id", "v"], [(1, value), (2, value + 4294967296)])
    assert lake.run(f"SELECT id FROM {{ws}}.ns.t WHERE v = {value}") == [(1,)]
    assert lake.run("SELECT id FROM {ws}.ns.t WHERE v > 4294967296") == [(2,)]


def test_the_past_keeps_its_columns(table):
    before = table.table().current_snapshot().snapshot_id
    alter(table, "RENAME COLUMN name TO label", "ADD COLUMN extra BIGINT")
    table.run("INSERT INTO {ws}.ns.t (id, label, extra) VALUES (3, 'n3', 1)")
    old = table.run(f"SELECT id, name FROM {{ws}}.ns.t VERSION AS OF {before}")
    assert sorted(old) == [(1, "n1"), (2, "n2")]


def test_rows_change_under_the_new_columns(table):
    alter(table, "RENAME COLUMN name TO label", "ADD COLUMN name VARCHAR")
    table.run("UPDATE {ws}.ns.t SET name = 'x' WHERE label = 'n1'")
    table.run("DELETE FROM {ws}.ns.t WHERE label = 'n2'")
    assert sorted(table.run("SELECT id, label, name FROM {ws}.ns.t")) == [(1, "n1", "x")]
    table.run(
        "MERGE INTO {ws}.ns.t AS t USING (SELECT 1 AS id, 'm' AS v) AS s ON t.id = s.id "
        "WHEN MATCHED THEN UPDATE SET label = s.v"
    )
    assert table.run("SELECT id, label, name FROM {ws}.ns.t") == [(1, "m", "x")]


def test_optimize_after_columns_changed(table):
    """A rewritten row keeps its values, under the ids they always had."""
    table.insert(3)
    alter(
        table,
        "RENAME COLUMN name TO label",
        "ADD COLUMN name VARCHAR",
        "ADD COLUMN gone BIGINT",
        "DROP COLUMN gone",
    )
    table.run("OPTIMIZE TABLE {ws}.ns.t")
    assert table.table().current_snapshot().summary.operation.value == "replace"
    assert everything(table) == (
        ["id", "label", "name"],
        [(1, "n1", None), (2, "n2", None), (3, "n3", None)],
    )
    (task,) = table.table().scan().plan_files() if table.table().format_version < 3 else [None]
    if task is not None:
        held = pq.read_schema(task.file.file_path.removeprefix("file://"))
        ids = {f.name: int(f.metadata[b"PARQUET:field_id"]) for f in held}
        assert (ids["id"], ids["label"]) == (1, 2)


def test_a_file_without_field_ids_goes_by_the_tables_name_mapping(lake, tmp_path):
    """Files taken in from elsewhere: the mapping says what they call each column, and
    stays right when the table's name for it changes."""
    lake.create(version=2)
    path = str(tmp_path / "theirs.parquet")
    pq.write_table(pa.table({"id": [1], "name": ["a"]}), path)
    lake.table().add_files([path])
    assert dataset(lake).field_ids_by_file_name == {"id": 1, "name": 2}
    alter(lake, "RENAME COLUMN name TO label", "ADD COLUMN name VARCHAR")
    assert everything(lake) == (["id", "label", "name"], [(1, "a", None)])
    assert lake.run("SELECT id FROM {ws}.ns.t WHERE label = 'a' AND name IS NULL") == [(1,)]
    alter(lake, "DROP COLUMN label")
    assert everything(lake) == (["id", "name"], [(1, None)])


def test_a_nested_column_can_be_renamed(lake):
    """The shape inside it is found through the column's new name."""
    lake.create(version=2)
    kind = pa.struct([("x", pa.int64()), ("y", pa.list_(pa.string()))])
    their = lake.table()
    with their.update_schema() as update:
        from pyiceberg.io.pyarrow import _ConvertToIcebergWithoutIDs, visit_pyarrow

        update.add_column("s", visit_pyarrow(kind, _ConvertToIcebergWithoutIDs()))
    lake.table().append(
        pa.table(
            {
                "id": [1],
                "name": ["a"],
                "s": pa.array([{"x": 5, "y": ["p", "q"]}], kind),
            }
        )
    )
    before = lake.run("SELECT s FROM {ws}.ns.t")
    assert json.loads(before[0][0]) == {"x": 5, "y": ["p", "q"]}
    alter(lake, "RENAME COLUMN s TO shape", "ADD COLUMN s BIGINT")
    assert lake.run("SELECT shape, s FROM {ws}.ns.t") == [(before[0][0], None)]


# ── what a change of columns is refused for ───────────────────────────────────


@pytest.mark.parametrize(
    "change, error, said",
    [
        ("ADD COLUMN n BIGINT DEFAULT 0", NotImplementedError, "UPDATE the table to fill it"),
        ("ADD COLUMN v INT8", NotImplementedError, "no exact Iceberg type"),
        ("ALTER COLUMN id TYPE DOUBLE", Exception, "id"),
    ],
)
def test_refused_changes(table, change, error, said):
    before = committed(table)
    with pytest.raises(error, match=said):
        table.run(T + change)
    assert committed(table) == before


def dataset(lake) -> IcebergDataset:
    metastore = UnrestrictedIcebergMetastore(
        "w", uri=lake.service.uri, warehouse="w", access="read_write"
    )
    return metastore.load_dataset("ns.t")


def test_names_are_checked_against_the_table_as_it_is(table):
    """The engine checks these first; another commit may have come since."""
    stale = dataset(table)
    for changes, said in [
        ({"drop": ["nope"]}, "no column 'nope'"),
        ({"rename": {"nope": "x"}}, "no column 'nope'"),
        ({"rename": {"id": "name"}}, "already has a column 'name'"),
        ({"drop": ["id", "name"]}, "last column"),
    ]:
        with pytest.raises(ValueError, match=said):
            stale.alter_columns(**changes)
    with pytest.raises(NotImplementedError, match="no index columns"):
        stale.alter_columns(add=[{"name": "i", "column_type": None, "purpose": "text"}])
    assert everything(table)[0] == ["id", "name"]


def test_a_column_the_table_is_laid_out_by_is_not_dropped(table):
    alter(table, "CLUSTER BY (name)")
    with pytest.raises(ValueError, match="its sort order needs it"):
        table.run(T + "DROP COLUMN name")

    def identified(metadata):
        for schema in metadata["schemas"]:
            schema["identifier-field-ids"] = [1]
            schema["fields"][0]["required"] = True

    table.edit(identified)
    with pytest.raises(ValueError, match="its identifier needs it"):
        table.run(T + "DROP COLUMN id")


def test_a_partition_column_is_not_dropped_and_another_is(table):
    field = {"source-id": 1, "field-id": 1000, "name": "id", "transform": "identity"}
    table.edit(
        lambda m: m.update(
            {
                "partition-specs": [*m["partition-specs"], {"spec-id": 1, "fields": [field]}],
                "default-spec-id": 1,
                "last-partition-id": 1000,
            }
        )
    )
    with pytest.raises(ValueError, match="its partitioning needs it"):
        table.run(T + "DROP COLUMN id")
    alter(table, "DROP COLUMN name")
    assert table.run("SELECT * FROM {ws}.ns.t ORDER BY id") == [(1,), (2,)]


# ── commits ───────────────────────────────────────────────────────────────────


def test_a_change_is_worked_out_again_on_what_it_lost_to(table):
    stale, other = dataset(table), dataset(table)
    other.alter_columns(rename={"name": "label"})
    stale.alter_columns(add=[{"name": "n", "column_type": _type("BIGINT")}])
    assert [(f.field_id, f.name) for f in table.table().schema().fields] == [
        (1, "id"),
        (2, "label"),
        (3, "n"),
    ]


def test_two_added_columns_get_ids_of_their_own(table):
    first, second = dataset(table), dataset(table)
    first.alter_columns(add=[{"name": "a", "column_type": _type("BIGINT")}])
    second.alter_columns(add=[{"name": "b", "column_type": _type("VARCHAR")}])
    assert [(f.field_id, f.name) for f in table.table().schema().fields][2:] == [(3, "a"), (4, "b")]


def _type(name):
    from opteryx.types.logical_type import parse_column_type

    return parse_column_type(name)


def test_a_refused_change_says_so(table):
    table.service.fail("POST", TABLE, 409, b'{"error": {"message": "frozen", "code": 409}}')
    with pytest.raises(WriteRefused, match="frozen"):
        table.run(T + "ADD COLUMN n BIGINT")
    assert everything(table)[0] == ["id", "name"]


@pytest.mark.parametrize("change", ["ADD COLUMN n BIGINT", "DROP COLUMN name", "CLUSTER BY (id)"])
@pytest.mark.parametrize("landed", [True, False])
def test_a_change_whose_answer_never_came(table, change, landed):
    before = table.table().metadata
    table.service.fail("POST", TABLE, 503, after=landed)
    if landed:
        table.run(T + change)
        assert table.table().metadata != before
    else:
        with pytest.raises(Exception, match="503"):
            table.run(T + change)
        assert table.table().metadata == before


def test_going_back_to_columns_the_table_had(table):
    alter(table, "RENAME COLUMN name TO label", "RENAME COLUMN label TO name")
    metadata = table.table().metadata
    assert len(metadata.schemas) == 2
    assert metadata.current_schema_id == 0
    assert everything(table) == (["id", "name"], [(1, "n1"), (2, "n2")])


# ── a change while another statement runs ─────────────────────────────────────


@pytest.fixture
def meanwhile(monkeypatch):
    """Run something just before a commit of `call` is made."""

    def arrange(call, act, of=IcebergDataset):
        real = getattr(of, call)

        def wrapped(self, *args, **kwargs):
            monkeypatch.setattr(of, call, real)
            act()
            return real(self, *args, **kwargs)

        monkeypatch.setattr(of, call, wrapped)

    return arrange


@pytest.mark.parametrize(
    "statement",
    ["OPTIMIZE TABLE {ws}.ns.t", "UPDATE {ws}.ns.t SET id = 9 WHERE id = 1"],
)
def test_rows_are_not_written_into_columns_that_changed_names(lake, meanwhile, statement):
    """The names are all still there, and mean something else."""
    lake.run("CREATE TABLE {ws}.ns.t AS SELECT 1 AS id, 'a' AS a, 'b' AS b")
    lake.run("INSERT INTO {ws}.ns.t VALUES (2, 'aa', 'bb')")

    def swap():
        dataset(lake).alter_columns(rename={"a": "x"})
        dataset(lake).alter_columns(rename={"b": "a"})
        dataset(lake).alter_columns(rename={"x": "b"})

    meanwhile("open_data_file_writer", swap)
    with pytest.raises(ConcurrentModificationError):
        lake.run(statement)
    assert sorted(lake.run("SELECT id, a, b FROM {ws}.ns.t")) == [(1, "b", "a"), (2, "bb", "aa")]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO {ws}.ns.t SELECT 3 AS id, 'n3' AS name",
        "UPDATE {ws}.ns.t SET id = 9 WHERE id = 1",
    ],
)
def test_no_value_is_lost_to_a_column_that_went(table, meanwhile, statement):
    """The rows have a column that the table, as it is by the time they are written, has
    not: a file could hold it, and no reader would find it there."""
    meanwhile(
        "open_data_file_writer",
        lambda: dataset(table).alter_columns(rename={"name": "x"}),
        of=OpteryxConnector,
    )
    with pytest.raises(ValueError, match="run the statement again"):
        table.run(statement)
    assert everything(table) == (["id", "x"], [(1, "n1"), (2, "n2")])


def test_an_added_column_does_not_stop_a_running_statement(table, meanwhile):
    def add():
        dataset(table).alter_columns(add=[{"name": "n", "column_type": _type("BIGINT")}])

    meanwhile("merge_commit", add)
    table.run("UPDATE {ws}.ns.t SET name = 'u' WHERE id = 1")
    assert everything(table) == (["id", "name", "n"], [(1, "u", None), (2, "n2", None)])


# ── the sort order ────────────────────────────────────────────────────────────


def test_cluster_by_is_what_optimize_sorts_by(table, no_small_files):
    table.run("INSERT INTO {ws}.ns.t SELECT * FROM (VALUES (9, 'a'), (8, 'z')) AS v(id, name)")
    alter(table, "CLUSTER BY (name, id)")
    order = table.table().sort_order()
    assert [(f.source_id, f.direction.value, str(f.transform)) for f in order.fields] == [
        (2, "asc", "identity"),
        (1, "asc", "identity"),
    ]
    table.run("OPTIMIZE TABLE {ws}.ns.t")
    assert table.run("SELECT name FROM {ws}.ns.t") == [("a",), ("n1",), ("n2",), ("z",)]
    alter(table, "RENAME COLUMN name TO label")
    assert dataset(table).cluster_by_columns == ["label", "id"]


def test_an_order_the_table_had_is_not_listed_twice(table):
    alter(table, "CLUSTER BY (id)", "CLUSTER BY (name)", "CLUSTER BY (id)")
    before = len(committed(table))
    alter(table, "CLUSTER BY (id)")
    assert len(committed(table)) == before
    assert len(table.table().metadata.sort_orders) == 3  # unsorted, by id, by name
    assert dataset(table).cluster_by_columns == ["id"]


def test_an_order_needs_columns_the_table_has(table):
    metastore = UnrestrictedIcebergMetastore(
        "w", uri=table.service.uri, warehouse="w", access="read_write"
    )
    with pytest.raises(ValueError, match="nope"):
        metastore.update_dataset_sort_order("ns.t", ["id", "nope"])
    with pytest.raises(ValueError, match="at least one"):
        metastore.update_dataset_sort_order("ns.t", [])


# ── the name ──────────────────────────────────────────────────────────────────


def test_a_renamed_table_is_the_same_table(table):
    before, held = table.table(), files(table)
    table.run(T + "RENAME TO {ws}.ns.u")
    assert everything(table, "u") == (["id", "name"], [(1, "n1"), (2, "n2")])
    after = table.table("u")
    assert after.metadata == before.metadata
    assert {p for p in held} == files_of(after)
    with pytest.raises(Exception, match="ns.t"):
        table.run("SELECT * FROM {ws}.ns.t")
    table.run("INSERT INTO {ws}.ns.u VALUES (3, 'n3')")
    assert everything(table, "u")[1] == [(1, "n1"), (2, "n2"), (3, "n3")]


def files_of(table):
    location = table.metadata.location.removeprefix("file://")
    found = glob.glob(os.path.join(location, "**", "*"), recursive=True)
    return {path for path in found if not path.endswith(".metadata.json")}


def test_a_table_can_be_moved_to_another_schema(table):
    table.run("CREATE SCHEMA {ws}.other")
    table.run(T + "RENAME TO {ws}.other.t")
    assert table.run("SELECT COUNT(*) FROM {ws}.other.t") == [(2,)]


def test_the_old_name_can_be_used_again(table):
    table.run(T + "RENAME TO {ws}.ns.u")
    table.run("CREATE TABLE {ws}.ns.t AS SELECT 7 AS n")
    assert everything(table) == (["n"], [(7,)])
    table.run("DROP TABLE {ws}.ns.t")
    assert everything(table, "u")[1] == [(1, "n1"), (2, "n2")]


def test_renames_that_are_refused(table):
    metastore = UnrestrictedIcebergMetastore(
        "w", uri=table.service.uri, warehouse="w", access="read_write"
    )
    table.run("CREATE TABLE {ws}.ns.taken AS SELECT 1 AS n")
    for source, target, error in [
        ("ns.t", "ns.t", ValueError),
        ("ns.nope", "ns.u", DatasetNotFound),
        ("ns.t", "ns.taken", DatasetAlreadyExists),
        ("ns.t", "nowhere.t", CollectionNotFound),
    ]:
        with pytest.raises(error):
            metastore.rename_dataset(source, target)
    assert sorted(metastore.list_datasets("ns")) == ["t", "taken"]


def test_a_service_that_does_not_rename(table):
    table.service.config["endpoints"] = ["POST /v1/{prefix}/namespaces/{namespace}/tables/{table}"]
    metastore = UnrestrictedIcebergMetastore(
        "w", uri=table.service.uri, warehouse="w", access="read_write"
    )
    with pytest.raises(WriteRefused, match="tables/rename"):
        metastore.rename_dataset("ns.t", "ns.u")


@pytest.mark.parametrize("landed", [True, False])
def test_a_rename_whose_answer_never_came(table, landed):
    table.service.fail("POST", "/tables/rename", None, after=landed)
    if landed:
        table.run(T + "RENAME TO {ws}.ns.u")
        assert table.run("SELECT COUNT(*) FROM {ws}.ns.u") == [(2,)]
    else:
        with pytest.raises(Exception):  # noqa: B017 - the connection's own error
            table.run(T + "RENAME TO {ws}.ns.u")
        assert table.run("SELECT COUNT(*) FROM {ws}.ns.t") == [(2,)]


# ── the catalog entry ─────────────────────────────────────────────────────────


@pytest.fixture
def bound(table):
    with BoundWorkspace(
        f"bound_{uuid.uuid4().hex[:8]}",
        UnrestrictedIcebergMetastore,
        catalog_type="rest",
        uri=table.service.uri,
        warehouse="w",
        access="read_write",
    ) as workspace:
        yield workspace


RENAME = "ALTER TABLE {ws}.ns.t RENAME TO {ws}.ns.u"


def test_a_table_something_names_keeps_its_name(bound):
    bound.run("CREATE MATERIALIZED VIEW {ws}.ns.mv AS SELECT id FROM {ws}.ns.t")
    bound.work()
    with pytest.raises(MaterializedViewError, match="triggers"):
        bound.run(RENAME)
    with pytest.raises(Exception, match="(?i)materialized view"):
        bound.run("ALTER TABLE {ws}.ns.mv RENAME TO {ws}.ns.mv2")
    assert bound.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(2,)]
    bound.run("DROP MATERIALIZED VIEW {ws}.ns.mv")
    bound.run(RENAME)
    assert bound.rows("SELECT COUNT(*) FROM {ws}.ns.u") == [(2,)]
    records = bound.entry._external_tables_collection("ns")
    assert not records.document("t").get().exists


def test_a_table_does_not_take_a_views_name(bound):
    bound.run("CREATE VIEW {ws}.ns.u AS SELECT id FROM {ws}.ns.t")
    with pytest.raises(NameInUse, match="view"):
        bound.run(RENAME)
    assert bound.rows("SELECT COUNT(*) FROM {ws}.ns.t") == [(2,)]


def test_a_materialized_view_keeps_its_columns(bound):
    bound.run("CREATE MATERIALIZED VIEW {ws}.ns.mv AS SELECT id FROM {ws}.ns.t")
    bound.work()
    with pytest.raises(Exception, match="(?i)materialized view"):
        bound.run("ALTER TABLE {ws}.ns.mv ADD COLUMN n BIGINT")


# ── COMMENT ON TABLE ──────────────────────────────────────────────────────────


def test_a_comment_is_written_over_another_change(table):
    from opteryx_iceberg.alterations import describe

    stale = dataset(table)._table
    dataset(table).alter_columns(rename={"name": "label"})
    describe(stale, "People")
    metadata = table.table().metadata
    assert metadata.properties["comment"] == "People"
    assert [field.name for field in metadata.schema().fields] == ["id", "label"]


@pytest.mark.parametrize("landed", [True, False])
def test_a_comment_whose_answer_never_came(table, landed):
    from opteryx_iceberg.alterations import describe

    table.service.fail("POST", TABLE, 503, after=landed)
    if landed:
        describe(dataset(table)._table, "People")
    else:
        with pytest.raises(Exception, match="503"):
            describe(dataset(table)._table, "People")
    assert table.table().metadata.properties.get("comment") == ("People" if landed else None)


def test_the_same_comment_again_commits_nothing(table):
    from opteryx_iceberg.alterations import describe

    describe(dataset(table)._table, "People")
    described = table.table().metadata
    describe(dataset(table)._table, "People")
    assert table.table().metadata == described
    describe(dataset(table)._table, None)
    assert "comment" not in table.table().metadata.properties
