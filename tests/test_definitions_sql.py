"""Tasks, triggers, materialized views and graphs in a workspace bound to an Iceberg catalog.

Their definitions are in the workspace's own Opteryx catalog entry, their rows in Iceberg.
The tables are read back with plain pyiceberg, whose own commits stand for another engine's.
"""

import re
import uuid

import pyarrow as pa
import pytest
from _catalog_entry import BoundWorkspace
from opteryx_catalog.trigger_firing import fire_trigger
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchTableError

from opteryx.connectors import connector_factory
from opteryx.exceptions import DatasetNotFoundError
from opteryx.exceptions import DatasetReadError
from opteryx_iceberg import UnrestrictedIcebergMetastore

VIEW = "CREATE MATERIALIZED VIEW {ws}.ns.mv AS SELECT name, COUNT(*) AS n FROM {ws}.ns.src GROUP BY name"
CONSUME = (
    "INSERT INTO {ws}.ns.out SELECT id, name FROM {ws}.ns.src VERSION AS OF :current_version "
    "EXCEPT SELECT id, name FROM {ws}.ns.src VERSION AS OF :parent_version"
)
COPY = "INSERT INTO {ws}.ns.out SELECT id, name FROM {ws}.ns.src VERSION AS OF :current_version"


@pytest.fixture
def lake(tmp_path):
    warehouse = tmp_path / "warehouse"
    warehouse.mkdir()
    properties = {"uri": f"sqlite:///{tmp_path / 'catalog.db'}", "warehouse": f"file://{warehouse}"}
    name = f"ice_{uuid.uuid4().hex[:8]}"
    with BoundWorkspace(
        name, UnrestrictedIcebergMetastore, catalog_type="sql", access="read_write", **properties
    ) as lake:
        lake.catalog = SqlCatalog(name, **properties)
        lake.run("CREATE SCHEMA {ws}.ns")
        lake.run("CREATE TABLE {ws}.ns.src (id BIGINT, name VARCHAR)")
        lake.run("CREATE TABLE {ws}.ns.out (id BIGINT, name VARCHAR)")
        add(lake, (1, "a"), (2, "b"))
        yield lake


def add(lake, *rows):
    lake.run(
        f"INSERT INTO {{ws}}.ns.src SELECT * FROM (VALUES {', '.join(map(str, rows))}) AS v(id, name)"
    )


def without_floor(lake, holder="src", task=None):
    for trigger in lake.entry.list_triggers(f"ns.{holder}", *(["task"] if task else [])):
        lake.entry.set_trigger_minimum_interval(f"ns.{holder}", trigger["name"], 0, author="tests")


def stored(lake, name):
    return lake.catalog.load_table(f"ns.{name}").scan().to_arrow().to_pylist()


def windows(jobs):
    return [
        tuple(int(n) for n in re.findall(r"(\d+) AS (?:parent|current)_version", sql))
        for sql in jobs
    ]


# ── materialized views ────────────────────────────────────────────────────────


def test_a_view_is_stored_in_iceberg_and_refreshed_by_a_commit(lake):
    lake.run(VIEW)
    without_floor(lake)
    assert sorted(lake.rows("SELECT name, n FROM {ws}.ns.mv")) == [("a", 1), ("b", 1)]
    assert len(stored(lake, "mv")) == 2
    assert lake.jobs == []

    add(lake, (3, "a"))
    assert lake.work() == [f"REFRESH MATERIALIZED VIEW {lake.workspace}.ns.mv"]
    assert sorted(lake.rows("SELECT name, n FROM {ws}.ns.mv")) == [("a", 2), ("b", 1)]
    record = lake.entry.get_materialized_view("ns.mv")
    assert record["last-refresh-status"] == "succeeded"


def test_every_kind_of_commit_fires_and_optimize_does_not(lake):
    lake.run(VIEW)
    without_floor(lake)
    for statement in (
        "CREATE OR REPLACE TABLE {ws}.ns.src AS SELECT * FROM (VALUES (7, 'z')) AS v(id, name)",
        "TRUNCATE TABLE {ws}.ns.src",
    ):
        lake.run(statement)
        assert len(lake.jobs) == 1, statement
        lake.work()
    assert lake.rows("SELECT * FROM {ws}.ns.mv") == []

    lake.run("TRUNCATE TABLE {ws}.ns.src")
    assert lake.jobs == [], "an empty table is left as it is, so nothing was committed"


def test_a_view_over_a_view_refreshes_after_it(lake):
    lake.run(VIEW)
    lake.run("CREATE MATERIALIZED VIEW {ws}.ns.top AS SELECT MAX(n) AS most FROM {ws}.ns.mv")
    without_floor(lake)
    without_floor(lake, "mv")
    add(lake, (3, "a"))
    assert [sql.rsplit(".", 1)[1] for sql in lake.work()] == ["mv", "top"]
    assert lake.rows("SELECT most FROM {ws}.ns.top") == [(2,)]


def test_a_view_is_not_a_table_to_write_to(lake):
    lake.run(VIEW)
    for statement in (
        "INSERT INTO {ws}.ns.mv SELECT 'q' AS name, 1 AS n",
        "TRUNCATE TABLE {ws}.ns.mv",
        "DROP TABLE {ws}.ns.mv",
    ):
        with pytest.raises(Exception, match="materialized view"):
            lake.run(statement)
    assert len(stored(lake, "mv")) == 2


def test_a_view_can_be_shown_replaced_and_dropped(lake):
    lake.run(VIEW)
    [(_, shown)] = lake.rows("SHOW CREATE MATERIALIZED VIEW {ws}.ns.mv")
    assert "GROUP BY name" in shown
    lake.run(
        "CREATE OR REPLACE MATERIALIZED VIEW {ws}.ns.mv AS SELECT name, 5 AS n FROM {ws}.ns.src WHERE id = 1"
    )
    assert lake.rows("SELECT * FROM {ws}.ns.mv") == [("a", 5)]

    with pytest.raises(Exception, match="mv"):
        lake.run("DROP TABLE {ws}.ns.src")
    lake.catalog.load_table("ns.src")

    lake.run("DROP MATERIALIZED VIEW {ws}.ns.mv")
    with pytest.raises(NoSuchTableError):
        lake.catalog.load_table("ns.mv")
    add(lake, (4, "d"))
    assert lake.jobs == []
    lake.run("DROP TABLE {ws}.ns.src")


def test_a_view_whose_table_another_engine_dropped_can_still_be_dropped(lake):
    lake.run(VIEW)
    lake.catalog.drop_table("ns.mv")
    lake.run("DROP MATERIALIZED VIEW {ws}.ns.mv")
    add(lake, (4, "d"))
    assert lake.jobs == []
    lake.run("DROP MATERIALIZED VIEW IF EXISTS {ws}.ns.mv")
    with pytest.raises(DatasetNotFoundError):
        lake.run("DROP MATERIALIZED VIEW {ws}.ns.mv")


def test_a_table_is_not_dropped_as_a_view(lake):
    with pytest.raises(ValueError, match="not a materialized view"):
        lake.run("DROP MATERIALIZED VIEW {ws}.ns.src")
    assert len(stored(lake, "src")) == 2


# ── tasks ─────────────────────────────────────────────────────────────────────


def on_commit(lake, statement=CONSUME):
    lake.run("CREATE TASK {ws}.ns.consume ON {ws}.ns.src AS " + statement)
    without_floor(lake)


def test_a_task_consumes_each_commit_once(lake):
    on_commit(lake)
    for row in ((3, "c"), (4, "d"), (5, "e")):
        add(lake, row)
    ids = [
        s.snapshot_id
        for s in sorted(
            lake.catalog.load_table("ns.src").snapshots(), key=lambda s: s.sequence_number
        )
    ]
    assert windows(lake.jobs) == list(zip(ids, ids[1:]))
    lake.work()
    assert sorted(row["id"] for row in stored(lake, "out")) == [3, 4, 5]
    assert lake.entry.get_task("ns.consume")["last-window-to"] == ids[-1]


def test_a_failed_run_is_covered_by_the_next(lake):
    on_commit(lake)
    add(lake, (3, "c"))
    lake.work()
    add(lake, (4, "d"))
    lake.jobs.clear()
    lake.entry.mark_task_fired("ns.consume", "failed")
    add(lake, (5, "e"))
    lake.work()
    assert sorted(row["id"] for row in stored(lake, "out")) == [3, 4, 5]


def test_another_engines_commit_fires_nothing_and_is_in_the_next_run_by_hand(lake):
    on_commit(lake, COPY)
    lake.catalog.load_table("ns.src").append(
        pa.table({"id": pa.array([8], pa.int64()), "name": ["spark"]})
    )
    assert lake.jobs == []
    add(lake, (9, "i"))
    lake.work()
    assert {row["id"] for row in stored(lake, "out")} == {1, 2, 8, 9}
    trigger = lake.entry.list_triggers("ns.src")[0]["name"]
    assert fire_trigger(lake.entry, "ns.src", trigger, "tests")["status"] == "superseded"


def test_a_run_reads_the_commit_that_fired_it_and_no_later_one(lake, monkeypatch):
    """Another engine can commit between ours and the read of the table that follows it."""
    on_commit(lake)
    spark = pa.table({"id": pa.array([8], pa.int64()), "name": ["spark"]})
    commit = SqlCatalog.commit_table

    def overtaken(catalog, table, requirements, updates):
        monkeypatch.setattr(SqlCatalog, "commit_table", commit)
        response = commit(catalog, table, requirements, updates)
        lake.catalog.load_table("ns.src").append(spark)
        return response

    monkeypatch.setattr(SqlCatalog, "commit_table", overtaken)
    add(lake, (3, "c"))
    lake.work()
    assert stored(lake, "out") == [{"id": 3, "name": "c"}]


def test_a_first_window_has_no_earlier_version_to_read(lake):
    """The same as over Opteryx's own tables: 1 stands for "before everything"."""
    lake.run("CREATE TABLE {ws}.ns.fresh (id BIGINT, name VARCHAR)")
    lake.run(
        "CREATE TASK {ws}.ns.consume ON {ws}.ns.fresh AS " + CONSUME.replace("ns.src", "ns.fresh")
    )
    lake.run("INSERT INTO {ws}.ns.fresh SELECT 1 AS id, 'a' AS name")
    assert windows(lake.jobs)[0][0] == 1
    with pytest.raises(DatasetReadError, match="No snapshot 1 "):
        lake.work()


def test_a_task_is_run_by_hand_over_the_last_commit(lake):
    lake.run("CREATE TASK {ws}.ns.consume AS " + CONSUME)
    add(lake, (3, "c"))
    lake.run("EXECUTE {ws}.ns.consume USING PREVIOUS AS parent_version, CURRENT AS current_version")
    assert stored(lake, "out") == [{"id": 3, "name": "c"}]


def test_a_window_whose_start_has_expired_fails_and_says_so(lake):
    on_commit(lake)
    add(lake, (3, "c"))
    parent = windows(lake.jobs)[0][0]
    lake.catalog.load_table("ns.src").maintenance.expire_snapshots().by_id(parent).commit()
    with pytest.raises(Exception, match=str(parent)):
        lake.work()
    assert stored(lake, "out") == []
    assert lake.entry.get_task("ns.consume")["last-window-to"] is None


def test_a_table_made_again_starts_a_new_window(lake):
    on_commit(lake, COPY)
    add(lake, (3, "c"))
    add(lake, (4, "d"))
    lake.work()
    lake.run("DROP TABLE {ws}.ns.src")
    lake.run("CREATE TABLE {ws}.ns.src (id BIGINT, name VARCHAR)")
    lake.run("CREATE TRIGGER again ON {ws}.ns.src EXECUTE {ws}.ns.consume")
    without_floor(lake)
    lake.run("TRUNCATE TABLE {ws}.ns.out")
    add(lake, (50, "y"))
    assert len(lake.work()) == 1
    assert [row["id"] for row in stored(lake, "out")] == [50]


def test_a_schedule_starts_from_a_table_nothing_has_committed_to_since(lake):
    lake.run("CREATE TASK {ws}.ns.consume AS " + COPY)
    lake.run(
        "CREATE TRIGGER hourly ON SCHEDULE '0 * * * *' OVER {ws}.ns.src EXECUTE {ws}.ns.consume"
    )
    head = lake.catalog.load_table("ns.src").current_snapshot()
    assert lake.entry.head_version("ns.src")[:2] == (head.snapshot_id, head.sequence_number)


def test_a_task_is_shown_altered_and_dropped(lake):
    on_commit(lake)
    [(_, shown)] = lake.rows("SHOW CREATE TASK {ws}.ns.consume")
    assert ":parent_version" in shown
    lake.run("ALTER TASK {ws}.ns.consume AS " + COPY)
    assert "EXCEPT" not in lake.rows("SHOW CREATE TASK {ws}.ns.consume")[0][1]
    lake.run("DROP TASK {ws}.ns.consume")
    add(lake, (3, "c"))
    assert lake.jobs == []


def test_a_task_cannot_take_a_tables_name(lake):
    with pytest.raises(ValueError, match="already the name of a table"):
        lake.run("CREATE TASK {ws}.ns.src AS " + COPY)


# ── what is listed ────────────────────────────────────────────────────────────


def test_information_schema_lists_the_definitions(lake):
    lake.run(VIEW)
    on_commit(lake)
    lake.run("CREATE VIEW {ws}.ns.v AS SELECT id FROM {ws}.ns.src")
    lake.run("LISTEN TO {ws}.ns.mv")

    def listed(table, column):
        return sorted(
            row[0] for row in lake.rows(f"SELECT {column} FROM {{ws}}.information_schema.{table}")
        )

    assert listed("tasks", "task_name") == ["consume"]
    assert listed("triggers", "trigger_holder") == ["ns.src", "ns.src"]
    assert listed("views", "table_name") == ["v"]
    assert len(listed("listeners", "*")) == 1
    lake.run("UNLISTEN {ws}.ns.mv")
    assert lake.entry.list_listeners("ns.mv") == []


def test_a_schema_holding_a_task_is_not_empty(lake):
    lake.run("CREATE SCHEMA {ws}.other")
    lake.run("CREATE TASK {ws}.other.consume AS " + COPY)
    with pytest.raises(Exception, match="(?i)not empty|contains"):
        lake.run("DROP SCHEMA {ws}.other")
    lake.run("DROP TASK {ws}.other.consume")
    lake.run("DROP SCHEMA {ws}.other")


# ── graphs ────────────────────────────────────────────────────────────────────


def test_a_graph_is_found_where_it_was_saved(lake):
    lake.run(
        "CREATE TABLE {ws}.ns.people AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name)"
    )
    lake.run("CREATE TABLE {ws}.ns.knows AS SELECT * FROM (VALUES (1, 1, 2)) AS v(k, a, b)")
    lake.run(
        "CREATE PROPERTY GRAPH {ws}.ns.g "
        "VERTEX TABLES ({ws}.ns.people KEY (id) LABEL person PROPERTIES (id, name)) "
        "EDGE TABLES ({ws}.ns.knows KEY (k) SOURCE KEY (a) REFERENCES people (id) "
        "DESTINATION KEY (b) REFERENCES people (id) LABEL knows)"
    )
    found = lake.rows(
        "SELECT * FROM GRAPH_TABLE ({ws}.ns.g MATCH (x:person)-[e:knows]->(y:person) "
        "COLUMNS (x.name AS x, y.name AS y))"
    )
    assert found == [("a", "b")]
    assert "people" in lake.rows("SHOW CREATE PROPERTY GRAPH {ws}.ns.g")[0][1]
    lake.run("DROP PROPERTY GRAPH {ws}.ns.g")


def test_a_version_is_found_by_its_snapshot_with_the_one_before_it(lake):
    """What a commit found after the fact is reported with (upload.opteryx's retries)."""
    add(lake, (3, "c"))
    connector = connector_factory(f"{lake.workspace}.ns.src", telemetry=None)
    table = connector._get_catalog(lake.workspace).load_dataset("ns.src")
    second = table.metadata.current_snapshot()
    (two, one) = table.version_of(second.snapshot_id)
    assert two == table.current_version and one.snapshot_id == second.parent_snapshot_id
    assert one.order < two.order and one.sequence == two.sequence
    assert table.version_of(one.snapshot_id) == (one, None)
    assert table.version_of(12345) == (None, None)


# ── relationships and descriptions ────────────────────────────────────────────

LINK = (
    "ALTER TABLE {ws}.ns.out ADD CONSTRAINT to_src FOREIGN KEY (id) "
    "REFERENCES {ws}.ns.src (id) NOT ENFORCED"
)
LINKS = (
    "SELECT constraint_name, table_name, column_name, referenced_table_name, "
    "referenced_column_name, status FROM {ws}.information_schema.column_relationships"
)


def test_a_relationship_is_declared_listed_and_dropped(lake):
    lake.run(LINK)
    assert lake.rows(LINKS) == [("to_src", "ns.out", "id", "ns.src", "id", "active")]
    assert lake.rows(LINKS + " WHERE table_name = 'ns.src'") == []
    ((_, shown),) = lake.rows("SHOW CREATE TABLE {ws}.ns.out")
    assert "to_src" in shown and f"{lake.workspace}.ns.src" in shown

    with pytest.raises(Exception, match="already exists"):
        lake.run(LINK)
    with pytest.raises(Exception, match="to_src"):
        lake.run("ALTER TABLE {ws}.ns.out DROP COLUMN id")
    lake.run("ALTER TABLE {ws}.ns.out DROP CONSTRAINT to_src")
    assert lake.rows(LINKS) == []
    with pytest.raises(ValueError, match="does not exist"):
        lake.run("ALTER TABLE {ws}.ns.out DROP CONSTRAINT to_src")
    lake.run("ALTER TABLE {ws}.ns.out DROP CONSTRAINT IF EXISTS to_src")


def test_a_relationship_needs_both_tables_and_columns(lake):
    for wrong in (
        LINK.replace("ns.src", "ns.nowhere"),
        LINK.replace("ns.src (id)", "ns.src (nothing)"),
        LINK.replace("KEY (id)", "KEY (nothing)"),
    ):
        with pytest.raises(Exception, match="no"):
            lake.run(wrong)
    assert lake.rows(LINKS) == []


def test_a_table_is_created_with_its_relationship(lake):
    lake.run(
        "CREATE TABLE {ws}.ns.made (id BIGINT, CONSTRAINT made_src FOREIGN KEY (id) "
        "REFERENCES {ws}.ns.src (id) NOT ENFORCED)"
    )
    assert [row[0] for row in lake.rows(LINKS)] == ["made_src"]


def test_relationships_follow_a_rename_and_break_with_a_drop(lake):
    lake.run(LINK)
    lake.run("ALTER TABLE {ws}.ns.out RENAME TO {ws}.ns.near")
    lake.run("ALTER TABLE {ws}.ns.src RENAME TO {ws}.ns.far")
    assert lake.rows(LINKS) == [("to_src", "ns.near", "id", "ns.far", "id", "active")]
    lake.run("ALTER TABLE {ws}.ns.far DROP COLUMN id")
    assert [row[-1] for row in lake.rows(LINKS)] == ["broken"]
    lake.run("DROP TABLE {ws}.ns.near")
    assert lake.rows(LINKS) == []


def test_a_dropped_table_breaks_the_relationships_to_it(lake):
    lake.run(LINK)
    lake.run("DROP TABLE {ws}.ns.src")
    assert [row[-1] for row in lake.rows(LINKS)] == ["broken"]
    ((_, shown),) = lake.rows("SHOW CREATE TABLE {ws}.ns.out")
    assert "to_src" not in shown


KEY = "ALTER TABLE {ws}.ns.out ADD CONSTRAINT out_uk UNIQUE (id) NOT ENFORCED"
KEYS = "SELECT constraint_name, table_name, column_name FROM {ws}.information_schema.unique_keys"


def cardinality(lake):
    return lake.rows("SELECT cardinality FROM {ws}.information_schema.column_relationships")


@pytest.mark.parametrize(("first", "second"), [(KEY, LINK), (LINK, KEY)])
def test_a_foreign_key_on_a_unique_column_is_one_to_one(lake, first, second):
    lake.run(first)
    lake.run(second)
    assert lake.rows(KEYS) == [("out_uk", "ns.out", "id")]
    assert lake.rows(KEYS + " WHERE table_name = 'ns.src'") == []
    assert cardinality(lake) == [("one_to_one",)]
    with pytest.raises(Exception, match="out_uk"):
        lake.run("ALTER TABLE {ws}.ns.out DROP COLUMN id")

    lake.run("ALTER TABLE {ws}.ns.out RENAME COLUMN id TO number")
    lake.run("ALTER TABLE {ws}.ns.out RENAME TO {ws}.ns.near")
    lake.run("ALTER TABLE {ws}.ns.src RENAME COLUMN id TO code")
    assert lake.rows(KEYS) == [("out_uk", "ns.near", "number")]
    assert lake.rows(LINKS) == [("to_src", "ns.near", "number", "ns.src", "code", "active")]
    assert cardinality(lake) == [("one_to_one",)]

    lake.run("ALTER TABLE {ws}.ns.near DROP CONSTRAINT out_uk")
    assert (lake.rows(KEYS), cardinality(lake)) == ([], [("many_to_one",)])


def test_a_table_is_recreated_with_its_unique_key(lake):
    lake.run(KEY)
    lake.run(LINK)
    ((_, shown),) = lake.rows("SHOW CREATE TABLE {ws}.ns.out")
    lake.run("DROP TABLE {ws}.ns.out")
    assert lake.rows(KEYS) == []
    lake.run(shown.rstrip(";"))
    assert lake.rows("SHOW CREATE TABLE {ws}.ns.out")[0][1] == shown
    assert (lake.rows(KEYS), cardinality(lake)) == (
        [("out_uk", "ns.out", "id")],
        [("one_to_one",)],
    )


def test_a_unique_key_is_not_enforced_and_must_say_so(lake):
    with pytest.raises(Exception, match="NOT ENFORCED"):
        lake.run(KEY.replace(" NOT ENFORCED", ""))
    lake.run(KEY)
    lake.run("INSERT INTO {ws}.ns.out VALUES (1, 'a'), (1, 'b')")
    assert len(stored(lake, "out")) == 2


def comment(lake, name="src"):
    return lake.catalog.load_table(f"ns.{name}").properties.get("comment")


def test_a_description_is_the_tables_own_comment(lake):
    listing = lake.entry._dataset_doc_ref("ns", "src")
    listing.set({"name": "src", "external-catalog": True})
    before = lake.rows("SHOW CREATE TABLE {ws}.ns.src")
    lake.run("COMMENT ON TABLE {ws}.ns.src IS 'Where it''s from'")
    assert comment(lake) == "Where it's from"
    assert listing.get().to_dict()["description"] == "Where it's from"
    assert lake.rows("SHOW CREATE TABLE {ws}.ns.src") == before
    assert len(lake.catalog.load_table("ns.src").snapshots()) == 1, "no new version of the data"

    lake.run("CREATE OR REPLACE TABLE {ws}.ns.src AS SELECT * FROM {ws}.ns.src")
    lake.run("ALTER TABLE {ws}.ns.src RENAME TO {ws}.ns.moved")
    assert comment(lake, "moved") == "Where it's from"
    lake.run("COMMENT ON TABLE {ws}.ns.moved IS ''")
    assert comment(lake, "moved") is None


def test_a_comment_another_engine_wrote_is_the_description(lake):
    metastore = connector_factory(f"{lake.workspace}.ns.src", telemetry=None)._get_catalog(
        lake.workspace
    )
    assert metastore.load_dataset("ns.src").metadata.description is None
    with lake.catalog.load_table("ns.src").transaction() as change:
        change.set_properties(comment="From Spark")
    assert metastore.load_dataset("ns.src").metadata.description == "From Spark"
