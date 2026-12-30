"""A REST catalog that vends a GCS token: the table's gs:// files are read with that
token and never as Opteryx, nothing read with it reaches another workspace through a
process-wide cache, and writes - which would go out as Opteryx - are refused."""

import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(sys.path[0], ".."))

import pytest
from test_manifest_cache import cache  # noqa: F401 - a fixture
from test_manifest_cache import table  # noqa: F401 - a fixture
from test_manifest_planning import _ordinal_types
from test_rest import SCHEMA
from test_rest import start  # noqa: F401 - a fixture

from opteryx.compiled.http_client import RequestAuth
from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import fileio
from opteryx_iceberg.access import WriteRefused
from opteryx_iceberg.dataset import IcebergDataset
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import IcebergFileIO
from opteryx_iceberg.fileio import TenantLocations
from opteryx_iceberg.manifests import plan_data_files

TOKEN = "ya29.CANARY-9b2f"


def _in(seconds):
    return str(int((time.time() + seconds) * 1000))


def _vended(token=TOKEN, seconds=3600):
    return {"gcs.oauth2.token": token, "gcs.oauth2.token-expires-at": _in(seconds)}


@pytest.fixture(autouse=True)
def never_as_opteryx(monkeypatch):
    real = fileio._filesystem

    def filesystem(protocol):
        assert protocol != "gs", "gs:// was opened with Opteryx's own credentials"
        return real(protocol)

    monkeypatch.setattr(fileio, "_filesystem", filesystem)


def _bearer(io):
    return io.data_filesystem.request_auth()


def test_metadata_and_data_are_read_with_the_token():
    io = IcebergFileIO(_vended(), AnyLocation())
    assert _bearer(io) == RequestAuth.from_bearer(f"Bearer {TOKEN}")
    filesystem, path = io._reader._open("gcs://lake/t/snap.avro")
    assert filesystem is io.data_filesystem and path == "gs://lake/t/snap.avro"
    dataset = IcebergDataset("ns.t", SimpleNamespace(), io)
    assert dataset.data_filesystem is io.data_filesystem


def test_a_table_without_a_token_is_read_as_before():
    io = IcebergFileIO({}, AnyLocation())
    assert io.data_filesystem is None and io.read_as is None


def test_the_location_policy_still_applies(monkeypatch):
    """A token says what may be opened, not that a deployment's own bucket may be named."""
    monkeypatch.setenv(fileio.RESERVED_BUCKETS_ENV, "gs://opteryx_data")
    io = IcebergFileIO(_vended(), TenantLocations())
    io.check("gs://customer-lake/x.avro")
    for location in ("gs://opteryx_data/x.avro", "/etc/passwd"):
        with pytest.raises(PermissionError):
            io.check(location)


@pytest.mark.parametrize("act", ["create", "delete"])
def test_writes_are_refused_before_storage_is_touched(monkeypatch, act):
    monkeypatch.setattr(fileio, "_catalog_io", lambda protocol: pytest.fail("storage was reached"))
    io = IcebergFileIO(_vended(), AnyLocation())
    with pytest.raises(WriteRefused, match="read this table but not write") as refused:
        if act == "create":
            io.new_output("gs://lake/t/x.parquet").create()
        else:
            io.delete("gs://lake/t/x.parquet")
    assert TOKEN not in str(refused.value)


@pytest.mark.parametrize("expiry", [None, ""])
def test_an_expiry_the_catalog_does_not_give_is_not_invented(expiry):
    io = IcebergFileIO(
        {"gcs.oauth2.token": TOKEN, "gcs.oauth2.token-expires-at": expiry}, AnyLocation()
    )
    assert _bearer(io) == RequestAuth.from_bearer(f"Bearer {TOKEN}")


def test_an_expiry_that_is_not_a_time_is_refused():
    properties = {"gcs.oauth2.token": TOKEN, "gcs.oauth2.token-expires-at": "soon"}
    with pytest.raises(ValueError, match="not a time"):
        IcebergFileIO(properties, AnyLocation())


# ── from a catalog, over HTTP ─────────────────────────────────────────────────


@pytest.fixture
def served(start):  # noqa: F811
    """A catalog with the table ns.t, vending as BigLake does: `storage-credentials`."""
    service = start()
    metastore = UnrestrictedIcebergMetastore(workspace="ws", uri=service.uri, warehouse="w")
    metastore._catalog.create_namespace(("ns",))
    metastore._catalog.create_table(("ns", "t"), SCHEMA, {"format-version": "2"})

    def vend(config):
        service.table_response = {
            "storage-credentials": [] if config is None else [{"prefix": "", "config": config}]
        }

    return metastore, vend


def test_a_token_running_out_is_renewed_by_loading_the_table(served):
    metastore, vend = served
    vend(_vended("first", 60))
    dataset = metastore.load_dataset("ns.t")
    vend(_vended("second"))
    assert _bearer(dataset) == RequestAuth.from_bearer("Bearer second")


def test_a_catalog_that_stops_vending_does_not_fall_back_to_opteryx(served):
    metastore, vend = served
    vend(_vended("first", 60))
    dataset = metastore.load_dataset("ns.t")
    vend(None)
    with pytest.raises(ValueError, match="then stopped"):
        _bearer(dataset)


# ── the decoded manifests every workspace shares ──────────────────────────────


def _plan(table, io):  # noqa: F811
    return plan_data_files(io, table.current_snapshot(), "n.t", _ordinal_types(table))


def test_what_a_token_read_is_cached_for_its_workspace_alone(table, cache, monkeypatch):  # noqa: F811
    seen = []
    read = fileio._ObjectReader.read
    monkeypatch.setattr(
        fileio._ObjectReader, "read", lambda self, at: seen.append(at) or read(self, at)
    )

    def manifests_read(io):
        seen.clear()
        _plan(table, io)
        return len(seen) - 1  # the manifest list is always read

    def vended(workspace):
        return IcebergFileIO(_vended(), AnyLocation(), workspace)

    assert manifests_read(vended("a")) == 3
    assert manifests_read(vended("a")) == 0
    assert manifests_read(vended("b")) == 3
    assert manifests_read(IcebergFileIO({}, AnyLocation(), "c")) == 3
    # nobody to name: shared with nobody
    assert manifests_read(vended(None)) == 3
    assert manifests_read(vended(None)) == 3
