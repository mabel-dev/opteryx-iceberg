"""Unit coverage for the datafile-location rewrite in IcebergDataset.scan.

tests/test_end_to_end_sql.py proves the local case end to end - a "file://"
warehouse now reads through the engine - but it can only ever exercise the one
scheme a local SqlCatalog writes. These pin the cases a local fixture cannot
reach: object-store locations must survive untouched (rewriting "gs://" to a
plain path would send every cloud warehouse to the local filesystem). A percent
escape is part of a file's name, which the SQL tests here show against pyiceberg.
"""

import opteryx
import pyarrow as pa
import pytest
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.catalog.sql import SqlCatalog

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg.dataset import _reader_path


def test_local_uri_loses_its_scheme():
    assert _reader_path("file:///warehouse/ns/t/data/00000-0-abc.parquet") == (
        "/warehouse/ns/t/data/00000-0-abc.parquet"
    )


def test_localhost_authority_is_still_local():
    assert _reader_path("file://localhost/warehouse/t/x.parquet") == "/warehouse/t/x.parquet"


def test_hadoops_single_slash_is_local_and_not_percent_encoded():
    assert _reader_path("file:/warehouse/t/x.parquet") == "/warehouse/t/x.parquet"
    # Spark's directory for the partition value "a/b"
    assert _reader_path("file:/ware house/t/p=a%2Fb/x.parquet") == "/ware house/t/p=a%2Fb/x.parquet"


def test_a_percent_escape_is_part_of_the_name():
    for path in ("/ware%20house/t/x.parquet", "/ware house/t/ts=00%3A00/x.parquet"):
        assert _reader_path(f"file://{path}") == path


@pytest.mark.parametrize("warehouse", ["wh", "ware house", "ware%20house"])
def test_sql_over_partition_folders_with_escaped_names(tmp_path, warehouse):
    workspace = "escaped" + warehouse.replace(" ", "_").replace("%", "_")
    properties = {"uri": f"sqlite:///{tmp_path}/c.db", "warehouse": f"file://{tmp_path}/{warehouse}"}
    catalog = SqlCatalog(workspace, **properties)
    catalog.create_namespace("ns")
    register_workspace(
        workspace,
        OpteryxConnector,
        catalog=UnrestrictedIcebergMetastore,
        catalog_type="sql",
        **properties,
    )
    data = pa.table(
        {
            "id": [1, 2, 3, 4],
            "ts": pa.array([hour * 3_600_000_000 for hour in range(4)], pa.timestamp("us")),
            "s": ["a/b", "a b", "50%", "a%3Ab"],
        }
    )
    table = catalog.create_table("ns.t", schema=data.schema)
    with table.update_spec() as spec:
        spec.add_identity("ts")
        spec.add_identity("s")
    table.append(data)
    assert any("%3A" in task.file.file_path for task in table.scan().plan_files())

    def sql(text):
        rows = []
        for morsel in opteryx.session(user="tests").execute_to_morsels(text):
            rows += zip(*(morsel.column(name).to_pylist() for name in morsel.column_names))
        return sorted(rows)

    name = f"{workspace}.ns.t"
    assert sql(f"SELECT id, s FROM {name}") == [(1, "a/b"), (2, "a b"), (3, "50%"), (4, "a%3Ab")]
    assert sql(f"SELECT id FROM {name} WHERE ts = CAST('1970-01-01 02:00:00' AS TIMESTAMP)") == [(3,)]


def test_object_store_locations_pass_through():
    for location in (
        "gs://bucket/ns/t/data/x.parquet",
        "s3://bucket/ns/t/data/x.parquet",
        "abfss://container@acct.dfs.core.windows.net/t/x.parquet",
    ):
        assert _reader_path(location) == location


def test_remote_share_is_not_reinterpreted_as_local():
    # file://host/share is another machine's file - silently turning it into
    # /share would read an unrelated local path, so it is left as-is.
    assert _reader_path("file://fileserver/share/t/x.parquet") == (
        "file://fileserver/share/t/x.parquet"
    )


def test_plain_path_is_unchanged():
    assert _reader_path("/warehouse/ns/t/x.parquet") == "/warehouse/ns/t/x.parquet"
