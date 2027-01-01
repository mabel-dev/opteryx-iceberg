"""Data files that leave out a column their table is partitioned by, read through SQL.

Iceberg lets a data file omit an identity-partitioned column: the value is the file's
partition value, in the manifest. Tables migrated from Hive are usually like this.
pyiceberg reads the same table as the second opinion."""

import datetime
import decimal
import itertools
import uuid

import opteryx
import pyarrow as pa
import pyarrow.orc as po
import pyarrow.parquet as pq
import pytest
from _avro_data_files import FileFormat
from _avro_data_files import add_files
from _avro_data_files import avro_field
from _avro_data_files import write_avro_data_file
from _orc_data_files import with_iceberg_ids
from _synthetic_deletes import commit
from _synthetic_deletes import delete_file
from _synthetic_deletes import snapshot_with_deletes
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.manifest import DataFile
from pyiceberg.manifest import DataFileContent
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.transforms import TruncateTransform
from pyiceberg.typedef import Record
from pyiceberg.types import LongType
from pyiceberg.types import NestedField
from pyiceberg.types import UUIDType
from rugo.parquet import read_parquet
from rugo.parquet import write_parquet

from opteryx_iceberg import UnrestrictedIcebergMetastore

_workspaces = itertools.count()


class Env:
    def __init__(self, tmp_path):
        self.root = tmp_path
        self.workspace = f"absent{next(_workspaces)}"
        (tmp_path / "data").mkdir()
        properties = {"uri": f"sqlite:///{tmp_path}/c.db", "warehouse": f"file://{tmp_path}/wh"}
        self.catalog = SqlCatalog(self.workspace, **properties)
        self.catalog.create_namespace("ns")
        register_workspace(
            self.workspace,
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="sql",
            access="read_write",
            **properties,
        )

    def create(self, schema, *partitions):
        self.table = self.catalog.create_table("ns.t", schema=schema)
        with self.table.update_spec() as update:
            for name, transform in partitions:
                update.add_field(name, transform, f"{name}_p")

    def append(self, rows, *absent):
        """Append `rows`, then take the columns `absent` out of the files it wrote."""
        before = self.files()
        self.table.append(rows)
        for path in self.files() - before:
            ids = {f.name: f.field_id for f in self.table.schema().fields if f.name not in absent}
            (held,) = read_parquet(path, columns=list(ids))
            with open(path, "wb") as file:
                file.write(write_parquet(held, field_ids=ids))

    def files(self):
        return {f.file.file_path.removeprefix("file://") for f in self.table.scan().plan_files()}

    def sql(self, text):
        rows = []
        for morsel in opteryx.session(user="tests").execute_to_morsels(
            text.replace("$T", f"{self.workspace}.ns.t").replace("$W", self.workspace)
        ):
            rows += zip(*(morsel.column(name).to_pylist() for name in morsel.column_names))
        return sorted(rows, key=repr)

    def pyiceberg(self, *columns, **scan):
        found = self.table.scan(selected_fields=columns, **scan).to_arrow()
        return sorted(zip(*(found[name].to_pylist() for name in columns)), key=repr)


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


@pytest.fixture
def hive(env):
    env.create(
        pa.schema([("id", pa.int64()), ("region", pa.string()), ("yr", pa.int64())]),
        ("region", IdentityTransform()),
        ("yr", IdentityTransform()),
    )
    env.append(
        pa.table(
            {
                "id": [1, 2, 3, 4, 5],
                "region": ["us", "us", "eu", None, "a region longer than an inlined string"],
                "yr": [2024, 2025, 2025, 2026, None],
            }
        ),
        "region",
        "yr",
    )
    return env


def test_values_are_the_files_partition_values(hive):
    want = hive.pyiceberg("id", "region", "yr")
    assert (1, "us", 2024) in want and (4, None, 2026) in want
    assert hive.sql("SELECT id, region, yr FROM $T") == want
    assert hive.sql("SELECT region FROM $T") == hive.pyiceberg("region")


@pytest.mark.parametrize(
    "where, ids",
    [
        ("region = 'us'", [1, 2]),
        ("region <> 'us'", [3, 5]),
        ("region IN ('eu', 'a region longer than an inlined string')", [3, 5]),
        ("region LIKE 'a region%'", [5]),
        ("region IS NULL", [4]),
        ("region IS NOT NULL", [1, 2, 3, 5]),
        ("yr >= 2025", [2, 3, 4]),
        ("yr IS NULL", [5]),
        ("yr = 2025 AND region = 'us'", [2]),
        ("yr = 2024 OR id = 3", [1, 3]),
        ("id > 1 AND region = 'us'", [2]),
        ("yr = 1999", []),
    ],
)
def test_filters(hive, where, ids):
    assert hive.sql(f"SELECT id FROM $T WHERE {where}") == [(i,) for i in ids]
    assert hive.sql(f"SELECT COUNT(*) FROM $T WHERE {where}") == [(len(ids),)]


def test_aggregates_and_metadata_answers(hive):
    assert hive.sql("SELECT region, COUNT(*) FROM $T GROUP BY region") == sorted(
        [("us", 2), ("eu", 1), (None, 1), ("a region longer than an inlined string", 1)], key=repr
    )
    assert hive.sql("SELECT SUM(yr) FROM $T") == [(8100,)]
    assert hive.sql("SELECT MIN(yr), MAX(yr), COUNT(yr), COUNT(*) FROM $T") == [(2024, 2026, 4, 5)]
    assert hive.sql("SELECT MIN(yr), MAX(yr), SUM(yr), COUNT(region) FROM $T") == [(2024, 2026, 8100, 4)]
    assert hive.sql("SELECT COUNT(DISTINCT yr) FROM $T") == [(3,)]
    assert hive.sql("SELECT yr, SUM(id) FROM $T WHERE yr > 2000 GROUP BY yr") == [
        (2024, 1), (2025, 5), (2026, 4)
    ]


def test_joins_sorts_and_copies(hive):
    assert hive.sql("SELECT a.id, b.id FROM $T AS a INNER JOIN $T AS b ON a.region = b.region") == [
        (1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (5, 5)
    ]
    assert hive.sql("SELECT id FROM $T ORDER BY yr DESC NULLS LAST, id LIMIT 1") == [(4,)]
    assert hive.sql("SELECT id, region FROM $T WHERE yr = 2025 ORDER BY id LIMIT 1") == [(2, "us")]
    hive.sql("CREATE TABLE $W.ns.copy AS SELECT * FROM $T")
    assert hive.sql("SELECT * FROM $W.ns.copy") == hive.pyiceberg("id", "region", "yr")


def test_a_file_that_holds_the_column_keeps_its_own_values(hive):
    """Even where they are not the partition's."""
    before = hive.files()
    hive.table.append(pa.table({"id": [6], "region": ["us"], "yr": [2030]}))
    (path,) = hive.files() - before
    pq.write_table(pa.table({"id": [6], "region": ["held"]}), path)
    assert (6, "held", 2030) in hive.sql("SELECT id, region, yr FROM $T")


def test_changed_partition_spec_and_time_travel(env):
    """A file is read by the spec it was written under, and a renamed column by its id."""
    env.create(
        pa.schema([("id", pa.int64()), ("a", pa.string()), ("b", pa.string())]),
        ("a", IdentityTransform()),
    )
    env.append(pa.table({"id": [1], "a": ["a1"], "b": ["b1"]}), "a")
    first = env.table.current_snapshot().snapshot_id
    with env.table.update_spec() as update:
        update.remove_field("a_p")
        update.add_field("b", IdentityTransform(), "b_p")
    env.append(pa.table({"id": [2], "a": ["a2"], "b": ["b2"]}), "b")
    with env.table.update_schema() as update:
        update.rename_column("a", "was_a")
    assert env.sql("SELECT id, was_a, b FROM $T") == [(1, "a1", "b1"), (2, "a2", "b2")]
    assert env.sql("SELECT id FROM $T WHERE was_a = 'a1'") == [(1,)]
    assert env.sql(f"SELECT id, a, b FROM $T VERSION AS OF {first}") == [(1, "a1", "b1")]


def test_another_transform_gives_no_value(env):
    """A truncated partition value is not the column's; the column is NULL, as pyiceberg reads it."""
    env.create(pa.schema([("id", pa.int64()), ("s", pa.string())]), ("s", TruncateTransform(2)))
    env.append(pa.table({"id": [1], "s": ["abcdef"]}), "s")
    assert env.sql("SELECT id, s FROM $T") == [(1, None)] == env.pyiceberg("id", "s")


TYPED = {
    "i": (pa.int32(), -7),
    "l": (pa.int64(), 2**40),
    "f": (pa.float32(), 1.5),
    "x": (pa.float64(), -2.25),
    "ok": (pa.bool_(), True),
    "d": (pa.date32(), datetime.date(2026, 2, 3)),
    "ts": (pa.timestamp("us"), datetime.datetime(2026, 2, 3, 4, 5, 6, 789, datetime.UTC)),
    "n": (pa.decimal128(9, 2), decimal.Decimal("-12.34")),
    "big": (pa.decimal128(30, 3), decimal.Decimal("123456789012345678901.234")),
    "t": (pa.time64("us"), datetime.time(4, 5, 6, 789)),
    "b": (pa.binary(), b"\x00\xff"),
    "s": (pa.string(), 'quo"te \\ é'),
}


@pytest.mark.parametrize("name", TYPED)
def test_every_partition_type(env, name):
    arrow_type, value = TYPED[name]
    env.create(pa.schema([("id", pa.int64()), (name, arrow_type)]), (name, IdentityTransform()))
    env.append(
        pa.table({"id": [1, 2], name: pa.array([value, None], arrow_type)}), name
    )
    assert env.sql(f"SELECT id, {name} FROM $T") == [(1, value), (2, None)]


def test_a_widened_partition_column(env):
    env.create(pa.schema([("id", pa.int64()), ("k", pa.int32())]), ("k", IdentityTransform()))
    env.append(pa.table({"id": [1], "k": pa.array([7], pa.int32())}), "k")
    with env.table.update_schema() as update:
        update.update_column("k", field_type=LongType())
    assert env.sql("SELECT id, k FROM $T WHERE k = 7") == [(1, 7)]


def test_with_position_deletes(hive):
    """Deleted rows stay deleted, and the live ones keep their partition value."""
    hive.append(pa.table({"id": [10, 11, 12], "region": ["jp"] * 3, "yr": [2024] * 3}), "region", "yr")
    path = next(
        task.file.file_path
        for task in hive.table.scan().plan_files()
        if task.file.record_count == 3
    )
    deletes = hive.root / "data" / "deletes.parquet"
    pq.write_table(pa.table({"file_path": [path], "pos": pa.array([1], pa.int64())}), deletes)
    entry = delete_file(f"file://{deletes}", ("jp", 2024), path_bounds=(path, path))
    commit(hive.table, snapshot_with_deletes(hive.table, [(entry, None)]))
    assert hive.sql("SELECT id, region FROM $T WHERE yr = 2024") == [(1, "us"), (10, "jp"), (12, "jp")]
    assert hive.sql("SELECT COUNT(*), COUNT(region) FROM $T WHERE region = 'jp'") == [(2, 2)]
    assert hive.sql("SELECT region FROM $T WHERE region = 'jp'") == [("jp",), ("jp",)]


def _stored(value):
    """A partition value as pyiceberg's Record takes it."""
    if isinstance(value, datetime.datetime):
        return (value - datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)) // datetime.timedelta(microseconds=1)
    if isinstance(value, datetime.date):
        return value.toordinal() - datetime.date(1970, 1, 1).toordinal()
    if isinstance(value, datetime.time):
        return ((value.hour * 60 + value.minute) * 60 + value.second) * 1_000_000 + value.microsecond
    return value


@pytest.mark.parametrize("name", [*TYPED, "nan"])
def test_partition_values_stand_in_for_missing_bounds(env, name):
    """A manifest without statistics still lets a file be skipped by its partition."""
    arrow_type, value = (pa.float64(), float("nan")) if name == "nan" else TYPED[name]
    env.create(pa.schema([("id", pa.int64()), ("k", arrow_type)]), ("k", IdentityTransform()))
    files = []
    for n, held in enumerate([value, None]):
        path = env.root / "data" / f"{n}.avro"
        _avro(path, [n])
        files.append(_declared(path, FileFormat.AVRO, 1, (_stored(held),)))
    add_files(env.table, files)
    assert env.sql("SELECT id FROM $T WHERE k IS NULL") == [(1,)]
    assert env.sql("SELECT id FROM $T WHERE k IS NOT NULL") == [(0,)]
    assert env.sql("SELECT COUNT(k), COUNT(*) FROM $T") == [(1, 2)]
    assert env.sql("SELECT a.id FROM $T AS a INNER JOIN $T AS b ON a.k = b.k") == [(0,)]
    assert repr(env.sql("SELECT k FROM $T WHERE k IS NOT NULL")) == repr([(value,)])
    if name != "ok":
        assert repr(env.sql("SELECT MIN(k), MAX(k) FROM $T")) == repr([(value, value)])


def test_files_are_skipped_by_partition(env):
    env.create(
        pa.schema([("id", pa.int64()), ("s", pa.string()), ("x", pa.float64()), ("ts", pa.timestamp("us"))]),
        *((name, IdentityTransform()) for name in ("s", "x", "ts")),
    )
    day = datetime.datetime(2026, 2, 3, tzinfo=datetime.UTC)
    parts = [("a prefix, then 1", 1.5, day), ("a prefix, then 2", float("nan"), None)]
    files = []
    for n, part in enumerate(parts):
        path = env.root / "data" / f"{n}.avro"
        _avro(path, [n])
        files.append(_declared(path, FileFormat.AVRO, 1, tuple(map(_stored, part))))
    add_files(env.table, files)
    for where, ids, skipped in [
        ("s = 'a prefix, then 2'", [1], False),  # the two share the 8 bytes a bound keeps
        ("s < 'a prefix, then 2'", [0], False),
        ("s > 'a prefix, then 1'", [1], False),
        ("s <> 'a prefix, then 1'", [1], False),
        ("s = 'b'", [], True),
        ("x > 5.0", [1], True),
        ("x < 5.0", [0], True),
        ("x <> 1.5", [1], True),
        ("ts >= CAST('2026-02-03' AS TIMESTAMP)", [0], False),  # an all-NULL file is kept
        ("ts < CAST('2026-02-03' AS TIMESTAMP)", [], True),
    ]:
        assert env.sql(f"SELECT id FROM $T WHERE {where}") == [(i,) for i in ids], where
        plan = repr(env.sql(f"EXPLAIN ANALYZE SELECT id FROM $T WHERE {where}"))
        assert ("files pruned" in plan) is skipped, (where, plan)


def test_deleted_rows_do_not_answer_from_the_partition(env):
    """MIN, MAX and COUNT over a file whose every row is deleted, from a manifest without bounds."""
    env.create(pa.schema([("id", pa.int64()), ("yr", pa.int64())]), ("yr", IdentityTransform()))
    files = []
    for n, yr in enumerate([2024, 2030]):
        path = env.root / "data" / f"{n}.parquet"
        pq.write_table(
            pa.table({"id": [n]}, schema=pa.schema([pa.field("id", pa.int64(), metadata={"PARQUET:field_id": "1"})])),
            path,
        )
        files.append(_declared(path, FileFormat.PARQUET, 1, (yr,)))
    add_files(env.table, files)
    assert env.sql("SELECT MIN(yr), MAX(yr), COUNT(yr) FROM $T") == [(2024, 2030, 2)]
    last = files[1].file_path
    deletes = env.root / "data" / "deletes.parquet"
    pq.write_table(pa.table({"file_path": [last], "pos": pa.array([0], pa.int64())}), deletes)
    entry = delete_file(f"file://{deletes}", (2030,), path_bounds=(last, last))
    commit(env.table, snapshot_with_deletes(env.table, [(entry, None)]))
    assert env.sql("SELECT MIN(yr), MAX(yr), COUNT(yr) FROM $T") == [(2024, 2024, 1)]


def test_a_uuid_partition(env):
    """Declared by hand: pyiceberg does not write a uuid partition."""
    value = uuid.UUID("12345678-1234-5678-1234-567812345678")
    env.create(
        Schema(NestedField(1, "id", LongType()), NestedField(2, "u", UUIDType())),
        ("u", IdentityTransform()),
    )
    path = env.root / "data" / "u.avro"
    _avro(path, [1])
    add_files(env.table, [_declared(path, FileFormat.AVRO, 1, (value,))])
    assert env.sql("SELECT id, u FROM $T") == [(1, value)]
    assert env.sql(f"SELECT id FROM $T WHERE u = '{value}'") == [(1,)]


@pytest.mark.parametrize("extension", ["avro", "orc"])
def test_a_required_partition_column(env, extension):
    """The file leaves out a column that cannot be NULL; the value says it is not."""
    env.create(
        Schema(NestedField(1, "id", LongType()), NestedField(2, "k", LongType(), required=True)),
        ("k", IdentityTransform()),
    )
    path = env.root / "data" / f"k.{extension}"
    {"avro": _avro, "orc": _orc}[extension](path, [1, 2])
    add_files(env.table, [_declared(path, FileFormat(extension.upper()), 2, (9,))])
    assert env.sql("SELECT id, k FROM $T") == [(1, 9), (2, 9)]
    assert env.sql("SELECT id FROM $T WHERE id = 2 AND k = 9") == [(2,)]


def _declared(path, file_format, rows, partition):
    return DataFile.from_args(
        _table_format_version=2,
        content=DataFileContent.DATA,
        file_path=f"file://{path}",
        file_format=file_format,
        partition=Record(*partition),
        record_count=rows,
        file_size_in_bytes=path.stat().st_size,
    )


def _avro(path, ids):
    write_avro_data_file(path, [avro_field("id", 1, "long")], [{"id": i} for i in ids])


def _orc(path, ids):
    sink = pa.BufferOutputStream()
    po.write_table(pa.table({"id": pa.array(ids, pa.int64())}), sink, compression="uncompressed")
    path.write_bytes(with_iceberg_ids(sink.getvalue().to_pybytes(), {"id": 1}))


@pytest.mark.parametrize("file_format, write", [(FileFormat.AVRO, _avro), (FileFormat.ORC, _orc)])
def test_avro_and_orc_data_files(env, file_format, write):
    """And manifests that carry no bounds at all."""
    env.create(
        pa.schema([("id", pa.int64()), ("region", pa.string()), ("d", pa.date32())]),
        ("region", IdentityTransform()),
        ("d", IdentityTransform()),
    )
    day = datetime.date(2026, 2, 3)
    parts = [("us", day), ("eu", None), (None, day)]
    files = []
    for n, part in enumerate(parts):
        path = env.root / "data" / f"{n}.{file_format.value.lower()}"
        write(path, [n * 2, n * 2 + 1])
        days = None if part[1] is None else (day - datetime.date(1970, 1, 1)).days
        files.append(_declared(path, file_format, 2, (part[0], days)))
    add_files(env.table, files)
    want = sorted([(n * 2 + k, *part) for n, part in enumerate(parts) for k in (0, 1)], key=repr)
    assert env.sql("SELECT id, region, d FROM $T") == want
    assert env.sql("SELECT region FROM $T") == sorted([(r,) for _, r, _ in want], key=repr)
    assert env.sql("SELECT id FROM $T WHERE region = 'us'") == [(0,), (1,)]
    assert env.sql("SELECT id FROM $T WHERE region IS NULL") == [(4,), (5,)]
    assert env.sql("SELECT id FROM $T WHERE d = CAST('2026-02-03' AS DATE) AND id > 0") == [(1,), (4,), (5,)]
    assert env.sql("SELECT region, COUNT(*) FROM $T GROUP BY region") == [("eu", 2), ("us", 2), (None, 2)]
