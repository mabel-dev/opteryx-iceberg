"""Rows holding NaN, in tables whose file bounds leave NaN out.

Iceberg keeps NaN out of a column's bounds and counts it in `nan_value_counts`, which a
writer may leave out (pyiceberg does). The engine ranks NaN above every number, so a file
whose bounds stop at 4.0 can still hold rows greater than 5.0."""

import itertools
import math

import opteryx
import pyarrow as pa
import pytest
from _avro_data_files import add_files
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.conversions import to_bytes
from pyiceberg.manifest import DataFile
from pyiceberg.manifest import DataFileContent
from pyiceberg.manifest import FileFormat
from pyiceberg.typedef import Record
from pyiceberg.types import DoubleType
from pyiceberg.types import FloatType
from rugo.parquet import write_parquet

from opteryx_iceberg import UnrestrictedIcebergMetastore

NAN = float("nan")
_workspaces = itertools.count()


@pytest.fixture(params=[pa.float32(), pa.float64()], ids=["float", "double"])
def table(request, tmp_path):
    """`load(nan_counts, *files)` declares one data file per list of values, with the
    bounds Iceberg gives it and `nan_counts` of each (None: the writer counted nothing);
    it returns a function that runs SQL over the table."""
    workspace = f"nan{next(_workspaces)}"
    properties = {"uri": f"sqlite:///{tmp_path}/c.db", "warehouse": f"file://{tmp_path}/wh"}
    catalog = SqlCatalog(workspace, **properties)
    catalog.create_namespace("ns")
    register_workspace(
        workspace, OpteryxConnector, catalog=UnrestrictedIcebergMetastore, catalog_type="sql", **properties
    )
    made = catalog.create_table("ns.t", schema=pa.schema([("id", pa.int64()), ("f", request.param)]))
    iceberg_type = FloatType() if request.param == pa.float32() else DoubleType()

    def load(nan_counts, *files):
        entries = []
        ids = itertools.count(1)
        for n, values in enumerate(files):
            rows = pa.table({"id": [next(ids) for _ in values], "f": pa.array(values, request.param)})
            path = tmp_path / f"{n}.parquet"
            path.write_bytes(write_parquet(_morsel(rows), field_ids={"id": 1, "f": 2}, statistics=False))
            numbers = [v for v in values if v is not None and not math.isnan(v)]
            stats = {
                "lower_bounds": {2: to_bytes(iceberg_type, min(numbers))} if numbers else {},
                "upper_bounds": {2: to_bytes(iceberg_type, max(numbers))} if numbers else {},
                "null_value_counts": {2: sum(v is None for v in values)},
                "value_counts": {2: len(values)},
            }
            if nan_counts is not None:
                stats["nan_value_counts"] = {2: nan_counts[n]}
            entries.append(
                DataFile.from_args(
                    _table_format_version=2,
                    content=DataFileContent.DATA,
                    file_path=f"file://{path}",
                    file_format=FileFormat.PARQUET,
                    partition=Record(),
                    record_count=len(values),
                    file_size_in_bytes=path.stat().st_size,
                    **stats,
                )
            )
        add_files(made, entries)

        def sql(text):
            rows = []
            for morsel in opteryx.session(user="tests").execute_to_morsels(
                text.replace("$T", f"{workspace}.ns.t")
            ):
                rows += zip(*(morsel.column(name).to_pylist() for name in morsel.column_names))
            return sorted(rows, key=repr)

        return sql

    return load


def _morsel(rows):
    from draken.interop.vector_sequence import vector_from_sequence
    from draken.morsels.morsel import Morsel

    types = {pa.int64(): "INT64", pa.float32(): "FLOAT32", pa.float64(): "FLOAT64"}
    return Morsel.from_vectors(
        rows.column_names,
        [vector_from_sequence(rows[c].to_pylist(), types[rows[c].type]) for c in rows.column_names],
    )


@pytest.mark.parametrize("nan_counts", [None, [1]], ids=["uncounted", "counted"])
@pytest.mark.parametrize(
    "where, ids",
    [
        ("f > 5.0", [2]),
        ("f >= 5.0", [2]),
        ("NOT (f < 5.0)", [2]),
        ("f = CAST('NaN' AS FLOAT64)", [2]),
        ("f <> 1.0", [2, 3]),
        ("f > 2.0", [2, 3]),
        ("f < 5.0", [1, 3]),
        ("f BETWEEN 0.0 AND 5.0", [1, 3]),
    ],
)
def test_a_file_keeps_its_nan_rows(table, nan_counts, where, ids):
    sql = table(nan_counts, [1.0, NAN, 4.0])
    assert sql(f"SELECT id FROM $T WHERE {where}") == [(i,) for i in ids]
    assert sql(f"SELECT COUNT(*) FROM $T WHERE {where}") == [(len(ids),)]


def test_one_value_and_nan(table):
    """`f <> 4.0` skips a file whose bounds are both 4.0, unless it may hold a NaN."""
    sql = table(None, [4.0, NAN])
    assert sql("SELECT id FROM $T WHERE f <> 4.0") == [(2,)]


def test_only_nan(table):
    """A file of nothing else has no bounds at all."""
    sql = table([2], [NAN, NAN])
    assert sql("SELECT id FROM $T WHERE f > 5.0") == [(1,), (2,)]


def test_top_and_extremes(table):
    sql = table(None, [1.0, NAN], [8.0, 9.0])
    assert sql("SELECT id FROM $T ORDER BY f DESC LIMIT 1") == [(2,)]
    assert repr(sql("SELECT MIN(f), MAX(f) FROM $T")) == "[(1.0, nan)]"


def test_joins_on_nan(table):
    """A join carries one side's range onto the other, and NaN equals NaN."""
    sql = table(None, [1.0, NAN], [NAN, 3.0])
    assert sql("SELECT a.id, b.id FROM $T AS a INNER JOIN $T AS b ON a.f = b.f WHERE a.id < 3") == [
        (1, 1), (2, 2), (2, 3)
    ]
    assert sql("SELECT a.id, b.id FROM $T AS a INNER JOIN $T AS b ON a.f > b.f WHERE b.id = 4") == [
        (2, 4), (3, 4)
    ]


@pytest.mark.parametrize(
    "nan_counts, where, skipped",
    [
        ([0, 0], "f > 5.0", True),
        ([0, 1], "f > 5.0", True),
        ([1, 0], "f > 5.0", False),
        (None, "f > 5.0", False),
        (None, "f < 5.0", True),
        (None, "f = 0.5", True),
    ],
)
def test_files_are_still_skipped(table, nan_counts, where, skipped):
    """A count of zero lets a file be skipped on its upper bound; the lower bound holds
    whatever the count."""
    sql = table(nan_counts, [1.0, 4.0], [8.0, 9.0])
    plan = repr(sql(f"EXPLAIN ANALYZE SELECT id FROM $T WHERE {where}"))
    assert ("files pruned" in plan) is skipped
