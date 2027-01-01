"""An embedding column on an Iceberg table: a list of floats to every other engine, a
vector to this one. What the files hold is asked of pyarrow, which shares no code with
either package here."""

import glob
import json
import os
import uuid

import numpy as np
import opteryx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from _avro_data_files import avro_field
from _catalog_entry import BoundWorkspace
from _v3_lake import entries
from _v3_lake import lake  # noqa: F401
from _v3_lake import manifests
from draken.ops.kernels._kernel_registry import lookup_kernel
from opteryx.compiled.vector_ops import vector_ops
from opteryx.connectors import register_workspace
from opteryx.connectors.local_store_connector import LocalStoreConnector
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx.exceptions import EgressRestrictedError
from opteryx.types.vectors.embedding_capability import CORE_EMBEDDING_IDENTITY
from opteryx.types.vectors.embedding_capability import register_embedding_capability
from pyiceberg.schema import Schema
from pyiceberg.types import FloatType
from pyiceberg.types import ListType
from pyiceberg.types import LongType
from pyiceberg.types import NestedField
from pyiceberg.types import StringType
from test_alter_sql import dataset
from test_alter_sql import meanwhile  # noqa: F401
from test_nested_orc_data_files import Env
from test_optimize_sql import no_small_files  # noqa: F401

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg.embeddings import PROPERTY
from opteryx_iceberg.embeddings import property_value

IDENTITY = "test-hash:256"
VECTORS = "SELECT id, name_vec FROM {ws}.ns.t ORDER BY id"


def install(identity):
    register_embedding_capability(
        "test" if identity == IDENTITY else "static-hash",
        256,
        lookup_kernel("draken_embed")[0],
        identity,
        query_kernel_ptr=lookup_kernel("draken_embed_query")[0],
    )


@pytest.fixture(autouse=True)
def embedder():
    install(IDENTITY)
    yield
    install(CORE_EMBEDDING_IDENTITY)


@pytest.fixture(params=[2, 3])
def table(lake, request):
    """Rows 1 and 2 were there before the index, 3 and 4 came after; 4 has no text."""
    lake.create(version=request.param)
    lake.insert(1, 2)
    lake.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
    lake.run("INSERT INTO {ws}.ns.t VALUES (3, 'red planet'), (4, NULL)")
    return lake


def vectors(lake, sql=VECTORS):
    return {key: None if v is None else list(v) for key, v in lake.run(sql)}


def data_files(lake):
    location = lake.table().metadata.location.removeprefix("file://")
    return sorted(glob.glob(os.path.join(location, "data", "*.parquet")), key=os.path.getmtime)


def declared(lake):
    return json.loads(lake.table().metadata.properties[PROPERTY])


# ── what is stored ────────────────────────────────────────────────────────────


def test_the_index_is_a_list_of_floats_and_a_property(table):
    column = table.table().schema().find_field("name_vec")
    assert str(column.field_type) == "list<float>"
    assert column.field_type.element_required and not column.required
    assert declared(table) == {
        "column-id": column.field_id,
        "source-id": 2,
        "dimensions": 256,
        "identity": IDENTITY,
    }


def test_other_readers_get_the_same_numbers(table):
    ours = vectors(table)
    assert ours[1] is None and ours[2] is None and ours[4] is None and len(ours[3]) == 256
    written = pq.read_table(data_files(table)[-1])
    kind = written.schema.field("name_vec").type
    assert pa.types.is_list(kind) and kind.value_type == pa.float32()
    assert not kind.value_field.nullable
    theirs = dict(zip(written["id"].to_pylist(), written["name_vec"].to_pylist(), strict=True))
    assert theirs == {3: ours[3], 4: None}
    column = table.table().schema().find_field("name_vec")
    root = pq.ParquetFile(data_files(table)[-1]).schema_arrow.field("name_vec")
    assert int(root.metadata[b"PARQUET:field_id"]) == column.field_id
    assert int(root.type.value_field.metadata[b"PARQUET:field_id"]) == column.field_type.element_id
    if table.table().format_version == 2:
        scanned = table.table().scan().to_arrow()
        found = zip(scanned["id"].to_pylist(), scanned["name_vec"].to_pylist(), strict=True)
        assert dict(found) == ours


def test_star_leaves_it_out(table):
    assert [len(row) for row in table.run("SELECT * FROM {ws}.ns.t")] == [2, 2, 2, 2]


def test_many_row_groups_and_a_filter(lake):
    lake.create()
    lake.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
    lake.run(
        "INSERT INTO {ws}.ns.t SELECT i, CASE WHEN i % 7 = 0 THEN NULL ELSE 'word' || i::VARCHAR END "
        "FROM GENERATE_SERIES(1, 3000) AS i"
    )
    every = vectors(lake)
    assert [k for k, v in every.items() if v is None] == list(range(7, 3001, 7))
    some = vectors(lake, "SELECT id, name_vec FROM {ws}.ns.t WHERE id % 5 = 0")
    assert some == {k: v for k, v in every.items() if k % 5 == 0}


# ── search ────────────────────────────────────────────────────────────────────


def test_search_reads_the_stored_vectors(table):
    found = table.run(
        "SELECT id FROM {ws}.ns.t WHERE name_vec IS NOT NULL "
        "ORDER BY COSINE_SIMILARITY(name, 'red planet') DESC LIMIT 1"
    )
    assert found == [(3,)]


def test_match_reads_them_too(table):
    assert table.run("SELECT id FROM {ws}.ns.t WHERE MATCH (name) AGAINST ('red planet')") == [(3,)]


def test_a_text_index_is_refused(lake):
    lake.create()
    with pytest.raises(Exception, match="(?i)index"):
        lake.run("CREATE TEXT INDEX words ON {ws}.ns.t (name)")
    assert [field.name for field in lake.table().schema().fields] == ["id", "name"]


def test_a_write_under_another_embedder_is_refused(table):
    install(CORE_EMBEDDING_IDENTITY)
    with pytest.raises(Exception, match=IDENTITY):
        table.run("INSERT INTO {ws}.ns.t VALUES (5, 'x')")


# ── writes ────────────────────────────────────────────────────────────────────


def test_update_merge_and_delete_keep_it_right(table):
    before = vectors(table)
    table.run("UPDATE {ws}.ns.t SET name = 'blue moon' WHERE id = 3")
    table.run("UPDATE {ws}.ns.t SET name = name WHERE id = 1")
    table.run(
        "MERGE INTO {ws}.ns.t AS t USING (SELECT * FROM (VALUES (2, 'red planet'), (9, 'new'))"
        " AS v(id, name)) AS s ON t.id = s.id"
        " WHEN MATCHED THEN UPDATE SET name = s.name"
        " WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
    )
    table.run("DELETE FROM {ws}.ns.t WHERE id = 4")
    after = vectors(table)
    assert sorted(after) == [1, 2, 3, 9]
    assert None not in after.values()
    assert after[2] == before[3] and after[3] != before[3]


@pytest.fixture
def move(lake, tmp_path):
    """The Iceberg workspace with its catalog entry, and `native.t`, a table to copy there."""
    binding = {"uri": lake.service.uri, "warehouse": "w", "access": "read_write"}
    lake.create(version=2)
    with BoundWorkspace(
        f"move_{uuid.uuid4().hex[:8]}", UnrestrictedIcebergMetastore, catalog_type="rest", **binding
    ) as bound:
        bound.service = lake.service
        bound.beside("native", tmp_path / "native")
        bound.session = opteryx.session(
            user="mover", access_policies=[{"pattern": "*", "role": "owner"}]
        )
        bound.run("CREATE TABLE native.t (id BIGINT, name VARCHAR)")
        bound.run("INSERT INTO native.t VALUES (1, 'before')")
        bound.run("CREATE EMBEDDING INDEX v ON native.t (name)")
        bound.run("INSERT INTO native.t VALUES (2, 'red planet'), (3, 'blue moon'), (4, NULL)")
        bound.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
        yield bound


def protect(bound, workspace, on):
    """What ALTER WORKSPACE ... SET egress_protection stores."""
    store = bound.entry.firestore_client.collection(workspace)
    store.document("$properties").set({"egress_protection": on})


def test_a_table_moves_to_iceberg_with_its_vectors(move, monkeypatch):
    """Its texts are not embedded again, but for the one that had no vector."""
    made = []

    class Recorded(vector_ops.EmbeddingFill):
        def __init__(self, *_):
            made.append(self)

    monkeypatch.setattr(vector_ops, "EmbeddingFill", Recorded)
    protect(move, "native", on=False)
    move.run("INSERT INTO {ws}.ns.t SELECT * FROM native.t")
    assert [fill.embedded for fill in made] == [1]
    theirs, ours = dict(move.rows("SELECT id, v FROM native.t")), dict(move.rows(VECTORS))
    assert theirs.pop(1) is None and len(ours.pop(1)) == 256
    assert ours == theirs
    assert ours[2] is not None and ours[4] is None


@pytest.mark.parametrize("rows", ["some", "none"])
def test_a_table_created_as_a_copy_keeps_its_index_and_vectors(move, monkeypatch, rows):
    """CREATE TABLE ... AS SELECT: the index is part of the one commit that makes the table."""
    made = []

    class Recorded(vector_ops.EmbeddingFill):
        def __init__(self, *_):
            made.append(self)

    if rows == "none":
        move.run("TRUNCATE TABLE native.t")
    monkeypatch.setattr(vector_ops, "EmbeddingFill", Recorded)
    protect(move, "native", on=False)
    move.run("CREATE TABLE {ws}.ns.new AS SELECT * FROM native.t")
    assert [fill.embedded for fill in made] == [1 if rows == "some" else 0]
    theirs = dict(move.rows("SELECT id, v FROM native.t"))
    ours = dict(move.rows("SELECT id, v FROM {ws}.ns.new"))
    if rows == "some":
        assert theirs.pop(1) is None and len(ours.pop(1)) == 256
        assert ours[2] is not None and ours[4] is None
    assert ours == theirs
    move.run("INSERT INTO {ws}.ns.new VALUES (9, 'red planet')")
    found = move.rows("SELECT id FROM {ws}.ns.new WHERE MATCH (name) AGAINST ('red planet')")
    assert (9,) in [tuple(row) for row in found]


def test_a_copied_index_is_declared_as_any_other(table):
    table.run("CREATE TABLE {ws}.ns.copy AS SELECT * FROM {ws}.ns.t")
    ours = table.table("copy")
    column = ours.schema().find_field("name_vec")
    assert str(column.field_type) == "list<float>" and not column.required
    assert json.loads(ours.metadata.properties[PROPERTY]) == {
        "column-id": column.field_id,
        "source-id": ours.schema().find_field("name").field_id,
        "dimensions": 256,
        "identity": IDENTITY,
    }


def test_a_create_that_fails_leaves_no_table(move):
    """The index is not a second commit: there is never a table with rows and no index."""
    protect(move, "native", on=False)
    move.service.fail("POST", "/namespaces/ns/tables/new", 400)
    with pytest.raises(Exception, match="400"):
        move.run("CREATE TABLE {ws}.ns.new AS SELECT * FROM native.t")
    with pytest.raises(Exception, match="(?i)not.*found|cannot be found"):
        move.run("SELECT * FROM {ws}.ns.new")


def test_an_embedding_column_and_its_embedder_go_together(lake):
    from types import SimpleNamespace

    from opteryx.types.logical_type import parse_column_type

    column = SimpleNamespace(
        name="v", column_type=parse_column_type("VECTOR(4)"), nullable=True,
        purpose={"type": "vector_index", "describes": "name"},
    )
    text = SimpleNamespace(
        name="name", column_type=parse_column_type("VARCHAR"), nullable=True, purpose=None
    )
    store = UnrestrictedIcebergMetastore(
        "w", catalog_type="rest", uri=lake.service.uri, warehouse="w", access="read_write"
    )
    schema = SimpleNamespace(columns=[text, column])
    with pytest.raises(NotImplementedError, match="declare_embedding_column"):
        store.create_dataset("ns.a", schema)
    with pytest.raises(ValueError, match="together"):
        store.create_dataset_with_files("ns.a", schema, manifest=b"")
    with pytest.raises(NotImplementedError, match="default properties"):
        store.create_dataset_with_files("ns.a", schema, manifest=b"", properties={"x": "y"})
    assert not store.dataset_exists("ns.a")


@pytest.mark.parametrize("protected", [True, None], ids=["on", "never set"])
def test_a_workspace_that_protects_its_data_is_not_copied(move, protected):
    if protected is not None:
        protect(move, "native", on=protected)
    for write in ("INSERT INTO {ws}.ns.t SELECT", "CREATE TABLE {ws}.ns.new AS SELECT"):
        with pytest.raises(EgressRestrictedError, match="ALTER WORKSPACE native"):
            move.run(write + " * FROM native.t")
    assert move.rows("SELECT id FROM {ws}.ns.t") == []


def test_nothing_is_copied_where_nobody_can_say(lake, tmp_path):
    """No catalog entry, so nowhere to read what the other workspace allows."""
    register_workspace("native", LocalStoreConnector, store_root=str(tmp_path / "native"))
    lake.create()
    lake.session = opteryx.session(user="m", access_policies=[{"pattern": "*", "role": "owner"}])
    lake.run("CREATE TABLE native.t AS SELECT 1 AS id, 'a' AS name")
    with pytest.raises(EgressRestrictedError, match="cannot evaluate egress protection"):
        lake.run("INSERT INTO {ws}.ns.t SELECT * FROM native.t")


def test_replace_fills_it(table):
    before = vectors(table)
    table.run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT id, name FROM {ws}.ns.t")
    after = vectors(table)
    assert after[3] == before[3] and after[1] is not None and after[4] is None


def test_optimize_carries_it(table, no_small_files):
    table.run("INSERT INTO {ws}.ns.t VALUES (5, 'five')")
    before = vectors(table)
    table.run("ALTER TABLE {ws}.ns.t CLUSTER BY (id)")
    table.run("OPTIMIZE TABLE {ws}.ns.t")
    assert vectors(table) == before
    assert len(pq.read_table(data_files(table)[-1])) == 5


def test_optimize_writes_floats_other_engines_read(lake, no_small_files):
    """rugo's storage profile stores floats in ALP, which few readers know."""
    lake.run("CREATE TABLE {ws}.ns.t AS SELECT i AS id, i / 8.0 AS f FROM GENERATE_SERIES(1, 3000) AS i")
    lake.run("INSERT INTO {ws}.ns.t SELECT i AS id, i / 8.0 AS f FROM GENERATE_SERIES(3001, 6000) AS i")
    lake.run("OPTIMIZE TABLE {ws}.ns.t")
    written = pq.read_table(data_files(lake)[-1])
    assert sorted(map(float, written["f"].to_pylist())) == [i / 8.0 for i in range(1, 6001)]
    assert sum(1 for _ in data_files(lake)) == 3
    footer = pq.ParquetFile(data_files(lake)[-1]).metadata
    assert "UNKNOWN" not in footer.row_group(0).column(1).encodings  # as pyarrow says ALP


# ── files another engine wrote ────────────────────────────────────────────────


def append_theirs(lake, values, **options):
    """Rows as pyiceberg writes them: its own encodings, and the schema's ids."""
    schema = lake.table().schema().as_arrow()
    rows = pa.table(
        {"id": pa.array([10 + i for i in range(len(values))], pa.int64()),
         "name": pa.array(["theirs"] * len(values), pa.large_string()),
         "name_vec": pa.array(values, pa.list_(pa.field("element", pa.float32(), False)))},
    ).cast(schema)
    lake.table().append(rows)


@pytest.fixture
def v2(lake):
    lake.create(version=2)
    lake.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
    return lake


@pytest.mark.parametrize("repeated", [True, False], ids=["dictionary", "plain"])
def test_their_vectors_read(v2, repeated):
    rng = np.random.default_rng(1)
    values = [None] + [
        (np.full(256, 0.5) if repeated else rng.normal(size=256)).astype("float32").tolist()
        for _ in range(500)
    ]
    append_theirs(v2, values)
    ours = vectors(v2)
    for i, value in enumerate(values):
        wanted = None if value is None else np.array(value, "float32").astype("float16").tolist()
        assert ours[10 + i] == wanted


@pytest.mark.parametrize(
    "bad", [[0.5] * 255, [0.5] * 257, [], [float("nan")] * 256, [1e9] * 256],
    ids=["short", "long", "empty", "nan", "too large"],
)
def test_what_is_not_a_vector_is_an_error(v2, bad):
    append_theirs(v2, [[0.5] * 256, bad])
    with pytest.raises(Exception, match="(?i)vector"):
        vectors(v2)
    assert len(v2.run("SELECT id FROM {ws}.ns.t")) == 2


# ── the table's life ──────────────────────────────────────────────────────────


def test_it_outlives_a_rename_by_another_engine(table):
    before = vectors(table)
    theirs = table.table()
    if theirs.format_version == 3:
        pytest.skip("pyiceberg does not write version 3 metadata")
    with theirs.update_schema() as change:
        change.rename_column("name", "label")
        change.rename_column("name_vec", "v")
    assert vectors(table, "SELECT id, v FROM {ws}.ns.t") == before
    table.run("INSERT INTO {ws}.ns.t VALUES (5, 'red planet')")
    assert vectors(table, "SELECT id, v FROM {ws}.ns.t")[5] == before[3]


def test_a_version_from_before_a_rename_is_searched_by_its_own_names(v2):
    v2.run("INSERT INTO {ws}.ns.t VALUES (1, 'red planet'), (2, 'blue moon')")
    old = v2.table().current_snapshot().snapshot_id
    with v2.table().update_schema() as change:
        change.rename_column("name", "label")
    v2.run("INSERT INTO {ws}.ns.t VALUES (3, 'red planet')")
    now = "SELECT id FROM {ws}.ns.t WHERE MATCH (label) AGAINST ('red planet')"
    assert sorted(v2.run(now)) == [(1,), (3,)]
    then = f"FROM {{ws}}.ns.t VERSION AS OF {old} WHERE MATCH (name) AGAINST ('red planet')"
    assert v2.run("SELECT id " + then) == [(1,)]


def test_an_index_whose_source_another_engine_dropped_is_a_list(v2):
    v2.run("INSERT INTO {ws}.ns.t VALUES (1, 'red planet')")
    before = vectors(v2)
    with v2.table().update_schema(allow_incompatible_changes=True) as change:
        change.delete_column("name")
    assert [(k, list(v)) for k, v in v2.run("SELECT * FROM {ws}.ns.t")] == list(before.items())


def test_the_column_it_describes_need_not_be_the_second(lake):
    lake.run("CREATE TABLE {ws}.ns.t AS SELECT 1 AS id, 'a' AS other, 'b' AS name")
    lake.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
    lake.run("INSERT INTO {ws}.ns.t VALUES (2, 'blue moon', 'red planet')")
    assert lake.run("SELECT id FROM {ws}.ns.t WHERE MATCH (name) AGAINST ('red planet')") == [(2,)]
    with pytest.raises(Exception, match="needs a search index on `other`"):
        lake.run("SELECT id FROM {ws}.ns.t WHERE MATCH (other) AGAINST ('red planet')")


@pytest.mark.parametrize("name", ["name", "name_vec"])
def test_a_drop_the_engine_did_not_check_is_refused(table, name):
    with pytest.raises(ValueError, match="its embedding index needs it"):
        dataset(table).alter_columns(drop=[name])


def test_another_length_while_a_statement_runs(table, meanwhile):
    def shorten():
        value = json.dumps(declared(table) | {"dimensions": 128})
        table.edit(lambda metadata: metadata["properties"].update({PROPERTY: value}))

    meanwhile("open_data_file_writer", shorten, of=OpteryxConnector)
    with pytest.raises(ValueError, match="VECTOR"):
        table.run("INSERT INTO {ws}.ns.t VALUES (5, 'five')")


@pytest.mark.parametrize("drop", [True, False], ids=["drop", "create"])
@pytest.mark.parametrize("landed", [True, False])
def test_a_commit_whose_answer_never_came(table, drop, landed):
    create = "CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)"
    remove = "DROP EMBEDDING INDEX name_vec ON {ws}.ns.t"
    if not drop:
        table.run(remove)
    before = table.table().metadata
    table.service.fail("POST", "/namespaces/ns/tables/t", 503, after=landed)
    if landed:
        table.run(remove if drop else create)
        assert (PROPERTY in table.table().metadata.properties) is not drop
    else:
        with pytest.raises(Exception, match="503"):
            table.run(remove if drop else create)
        assert table.table().metadata == before


def test_manifests_claim_nothing_of_the_list_s_elements(table):
    """A reader takes metrics by field id, and a list's belong to its elements."""
    column = table.table().schema().find_field("name_vec")
    for manifest in manifests(table.table())[0]:
        for entry in entries(table.table(), manifest)[0]:
            for metric in ("value_counts", "null_value_counts", "lower_bounds", "upper_bounds"):
                assert column.field_id not in (entry["data_file"][metric] or {})


def test_a_dropped_index_leaves_an_ordinary_table(table):
    old = table.table().current_snapshot().snapshot_id
    before = vectors(table)
    table.run("DROP EMBEDDING INDEX name_vec ON {ws}.ns.t")
    assert PROPERTY not in table.table().metadata.properties
    assert table.run("SELECT * FROM {ws}.ns.t WHERE id = 3") == [(3, "red planet")]
    # A version from before it still has the column: the list of floats it is stored as.
    past = table.run(f"SELECT name_vec FROM {{ws}}.ns.t VERSION AS OF {old} WHERE id = 3")
    assert list(past[0][0]) == before[3]
    # Its name can be used again, and none of the old vectors comes back.
    table.run("CREATE EMBEDDING INDEX name_vec ON {ws}.ns.t (name)")
    assert set(vectors(table).values()) == {None}


@pytest.mark.parametrize(
    "statement",
    [
        "ALTER TABLE {ws}.ns.t DROP COLUMN name",
        "ALTER TABLE {ws}.ns.t DROP COLUMN name_vec",
        "ALTER TABLE {ws}.ns.t RENAME COLUMN name_vec TO v",
        "CREATE EMBEDDING INDEX other ON {ws}.ns.t (name)",
    ],
)
def test_what_would_break_it_is_refused(table, statement):
    before = table.table().metadata
    with pytest.raises(Exception, match="(?i)embedding index"):
        table.run(statement)
    assert table.table().metadata == before


def test_show_create_says_the_index(table):
    [row] = table.run("SHOW CREATE TABLE {ws}.ns.t")
    statement = row[-1]
    assert "CREATE EMBEDDING INDEX name_vec" in statement
    assert PROPERTY not in statement and "ARRAY" not in statement


def test_a_column_another_engine_took_away_is_no_index(v2):
    v2.run("INSERT INTO {ws}.ns.t VALUES (1, 'a')")
    with v2.table().update_schema(allow_incompatible_changes=True) as change:
        change.delete_column("name_vec")
    v2.run("INSERT INTO {ws}.ns.t VALUES (2, 'b')")
    assert sorted(v2.run("SELECT * FROM {ws}.ns.t")) == [(1, "a"), (2, "b")]


# ── what another engine may have written, or declared ─────────────────────────


def test_search_goes_by_the_vector_not_the_text(v2):
    v2.run("INSERT INTO {ws}.ns.t VALUES (1, 'red planet')")
    append_theirs(v2, [vectors(v2)[1], [0.5] * 256])
    v2.run("DELETE FROM {ws}.ns.t WHERE id = 1")
    found = v2.run(
        "SELECT id, name FROM {ws}.ns.t ORDER BY COSINE_SIMILARITY(name, 'red planet') DESC LIMIT 1"
    )
    assert found == [(10, "theirs")]


@pytest.fixture
def optional(lake):
    """A table whose list may hold nulls, as most engines would declare it."""
    schema = {
        "type": "struct",
        "schema-id": 0,
        "fields": [
            {"id": 1, "name": "id", "type": "long", "required": False},
            {"id": 2, "name": "name", "type": "string", "required": False},
            {
                "id": 3,
                "name": "name_vec",
                "required": False,
                "type": {
                    "type": "list",
                    "element-id": 4,
                    "element": "float",
                    "element-required": False,
                },
            },
        ],
    }
    properties = {"format-version": "2", PROPERTY: property_value(3, 2, 256, IDENTITY)}
    lake.service.backing.create_table(("ns", "t"), schema, properties)
    return lake


def test_a_list_whose_elements_may_be_null(optional):
    values = [np.random.default_rng(2).normal(size=256).astype("float16").tolist(), None, [0.5] * 256]
    append_theirs(optional, values)
    assert list(vectors(optional).values()) == values
    optional.run("INSERT INTO {ws}.ns.t VALUES (99, 'red planet')")
    assert len(vectors(optional)[99]) == 256


def test_a_null_element_is_an_error(optional):
    append_theirs(optional, [[None] + [0.5] * 255])
    with pytest.raises(Exception, match="(?i)vector"):
        vectors(optional)


@pytest.mark.parametrize("value", ["not json", "{}", '{"column-id": "x"}'])
def test_a_property_that_says_nothing_is_an_error(v2, value):
    with v2.table().transaction() as change:
        change.set_properties({PROPERTY: value})
    with pytest.raises(Exception, match="does not describe an embedding"):
        v2.run("SELECT id FROM {ws}.ns.t")


@pytest.mark.parametrize("kind", ["avro", "orc"])
def test_vectors_in_other_formats_are_refused_not_misread(tmp_path, kind):
    schema = Schema(
        NestedField(1, "id", LongType(), required=False),
        NestedField(2, "name", StringType(), required=False),
        NestedField(3, "v", ListType(4, FloatType(), element_required=True), required=False),
    )
    env = Env(tmp_path, schema=schema)
    with env.table.transaction() as change:
        change.set_properties({PROPERTY: property_value(3, 2, 4, IDENTITY)})
    if kind == "avro":
        fields = [avro_field("id", 1, "long"), avro_field("name", 2, "string")]
        env.add(env.avro_file("a.avro", fields, [{"id": 1, "name": "x"}]))
    else:
        rows = pa.table({"id": [1], "name": ["x"], "v": pa.array([[0.5] * 4], pa.list_(pa.float32()))})
        env.add(env.orc_file("a.orc", rows))
    assert env.rows(f"SELECT id, name FROM {env.name}") == [(1, "x")]
    with pytest.raises(Exception, match="primitive columns only"):
        env.rows(f"SELECT v FROM {env.name}")
