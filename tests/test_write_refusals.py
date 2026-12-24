"""Writes that are refused: by this package, because a connected catalog is
read-only unless configured otherwise; by the Iceberg service, in each way a REST
catalog can say no; and by the storage under it.

The service is a real REST catalog over HTTP (a SqlCatalog behind it) that reads
normally and answers every write with the status a test chooses. Whatever the
refusal, the table must be unchanged and no file left behind.
"""

import json
import pathlib
import threading
import uuid
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

import pytest
from opteryx.exceptions import ConcurrentModificationError
from opteryx.exceptions import ReadOnlyConnectorError
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import CommitStateUnknownException
from pyiceberg.schema import Schema
from pyiceberg.types import LongType
from pyiceberg.types import NestedField

import opteryx
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector

from opteryx_iceberg import IcebergMetastore
from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import check_tenant_properties
from opteryx_iceberg import fileio
from opteryx_iceberg.access import WriteRefused

STATEMENTS = {
    "insert": "INSERT INTO {ws}.ns.t SELECT 2 AS id",
    "replace": "CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 2 AS id",
    "truncate": "TRUNCATE TABLE {ws}.ns.t",
    "create": "CREATE TABLE {ws}.ns.n (a BIGINT)",
    "ctas": "CREATE TABLE {ws}.ns.c AS SELECT 1 AS a",
    "drop": "DROP TABLE {ws}.ns.t",
    "create_schema": "CREATE SCHEMA {ws}.other",
    "drop_schema": "DROP SCHEMA {ws}.empty",
}
READS = [
    "GET /v1/{prefix}/namespaces",
    "GET /v1/{prefix}/namespaces/{namespace}",
    "GET /v1/{prefix}/namespaces/{namespace}/tables",
    "GET /v1/{prefix}/namespaces/{namespace}/tables/{table}",
]
EACH_STATEMENT = pytest.mark.parametrize("statement", sorted(STATEMENTS))


class Service:
    """The REST catalog: `status` is its answer to every write."""

    def __init__(self, root):
        self.root = root
        self.status = 403
        self.message = "catalog is read-only"
        self.endpoints = None
        self.stages = False  # answer a staged create, so a CTAS reaches its commit
        self.writes = 0
        self.before_refusing = lambda: None
        (root / "warehouse").mkdir()
        self.backing = SqlCatalog(
            "backing", uri=f"sqlite:///{root / 'catalog.db'}", warehouse=f"file://{root / 'warehouse'}"
        )
        self.backing.create_namespace("ns")
        self.backing.create_namespace("empty")
        self.backing.create_table(
            "ns.t",
            schema=Schema(NestedField(1, "id", LongType(), required=False)),
            properties={"format-version": "2"},
        )
        self.append(1)
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def do_GET(self):
                self.reply(*service.read(self.path.partition("?")[0]))

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.reply(*service.write(json.loads(body) if body else {}))

            do_HEAD = do_GET
            do_DELETE = do_POST

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.uri = f"http://127.0.0.1:{self.server.server_port}"

    def append(self, value):
        import pyarrow as pa

        self.backing.load_table("ns.t").append(pa.table({"id": [value]}))

    def error(self, status, message):
        return status, {"error": {"message": message, "type": "Refused", "code": status}}

    def read(self, path):
        if path.endswith("/config"):
            served = {"defaults": {}, "overrides": {}}
            return 200, served if self.endpoints is None else {**served, "endpoints": self.endpoints}
        for namespace in ("ns", "empty"):
            if path.endswith(f"/namespaces/{namespace}"):
                return 200, {"namespace": [namespace], "properties": {}}
        if path.endswith("/empty/tables"):
            return 200, {"identifiers": []}
        if path.endswith("/tables/t"):
            table = self.backing.load_table("ns.t")
            metadata = json.loads(table.metadata.model_dump_json())
            return 200, {"metadata-location": table.metadata_location, "metadata": metadata, "config": {}}
        return self.error(404, "not found")

    def write(self, body):
        self.writes += 1
        if self.stages and body.get("stage-create"):
            staged = self.backing.create_table_transaction(
                ("ns", body["name"]), schema=Schema(**body["schema"]), properties={"format-version": "2"}
            )
            metadata = json.loads(staged.table_metadata.model_dump_json())
            return 200, {"metadata": metadata, "config": {}}
        self.before_refusing()
        return self.error(self.status, self.message)

    def session(self, access="read_write"):
        self.workspace = f"refuse_{uuid.uuid4().hex[:8]}"
        settings = {} if access is None else {"access": access}
        register_workspace(
            self.workspace,
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="rest",
            uri=self.uri,
            warehouse="w",
            **settings,
        )
        return opteryx.session(user="tests")

    def run(self, session, statement):
        return list(session.execute_to_morsels(STATEMENTS[statement].format(ws=self.workspace)))

    def files(self):
        root = pathlib.Path(self.root)
        return {str(path) for suffix in ("parquet", "avro") for path in root.rglob(f"*.{suffix}")}

    def state(self):
        rows = self.backing.load_table("ns.t").scan().to_arrow().column("id").to_pylist()
        return sorted(rows), self.files()


@pytest.fixture
def service(tmp_path):
    service = Service(tmp_path)
    yield service
    service.server.shutdown()
    service.server.server_close()


def refused(service, statement, error=WriteRefused):
    """Run `statement`, which must fail with `error` and change nothing."""
    before = service.state()
    session = service.session()
    with pytest.raises(error) as caught:
        service.run(session, statement)
    assert service.state() == before
    return str(caught.value)


# ── read-only unless configured ───────────────────────────────────────────────


@EACH_STATEMENT
@pytest.mark.parametrize("access", [None, "read"])
def test_a_workspace_is_read_only_by_default(service, statement, access):
    before = service.state()
    session = service.session(access)
    with pytest.raises(ReadOnlyConnectorError, match="connected to its Iceberg catalog read-only"):
        service.run(session, statement)
    assert service.writes == 0  # the service was never asked
    assert service.state() == before


def test_a_read_only_workspace_still_reads(service):
    session = service.session(None)
    (morsel,) = session.execute_to_morsels(f"SELECT id FROM {service.workspace}.ns.t")
    assert morsel.column("id").to_pylist() == [1]


def test_access_is_part_of_a_tenant_binding():
    binding = {"uri": "https://catalog.example", "warehouse": "w"}
    for access in ("read", "read_write"):
        check_tenant_properties("rest", {**binding, "access": access})
    for access in ("write", "READ_WRITE", "", None, True, ["read_write"]):
        with pytest.raises(ValueError, match="'access' must be"):
            check_tenant_properties("rest", {**binding, "access": access})
        with pytest.raises(ValueError, match="'access' must be"):
            IcebergMetastore("ws", access=access, **binding)


# ── refused by the service ────────────────────────────────────────────────────


@EACH_STATEMENT
@pytest.mark.parametrize("status", [400, 401, 403, 404, 405, 409, 422, 501])
def test_a_refusal_is_explained_and_changes_nothing(service, statement, status):
    service.status = status
    service.stages = True
    message = refused(service, statement)
    assert f"`{service.workspace}` refused this write ({status})" in message
    assert "catalog is read-only" in message
    assert "Nothing was changed" in message


def test_a_ctas_refused_when_it_is_staged(service):
    assert "refused this write (403)" in refused(service, "ctas")


@EACH_STATEMENT
def test_an_operation_the_service_does_not_offer(service, statement):
    service.endpoints = READS
    assert "does not offer the operation" in refused(service, statement)
    assert service.writes == 0


def test_a_409_after_another_commit_is_a_lost_race(service):
    service.status = 409
    service.before_refusing = lambda: service.append(50)
    session = service.session()
    with pytest.raises(ConcurrentModificationError):
        service.run(session, "insert")


@pytest.mark.parametrize("status", [408, 500, 502, 503, 504])
def test_an_ambiguous_answer_is_not_called_a_refusal(service, status):
    """The commit may have landed, so its files stay."""
    service.status = status
    before = service.files()
    session = service.session()
    with pytest.raises(Exception) as caught:
        service.run(session, "insert")
    assert not isinstance(caught.value, WriteRefused)
    assert len([path for path in service.files() - before if path.endswith(".parquet")]) == 1


def test_a_long_message_is_cut(service):
    service.message = "no " * 5000
    assert len(refused(service, "insert")) < 700


# ── refused by storage ────────────────────────────────────────────────────────


@pytest.mark.parametrize("statement", ["insert", "replace", "truncate", "ctas"])
@pytest.mark.parametrize("step", ["write", "close"])
def test_storage_that_refuses_is_named(service, monkeypatch, statement, step):
    service.stages = True

    def deny(self, *args):
        self.abort()
        raise OSError("Failed to write 'data/x' - status 403: storage.objects.create denied")

    monkeypatch.setattr(fileio._LocalOutputStream, step, deny)
    message = refused(service, statement)
    assert "Storage refused a write to" in message
    assert "storage.objects.create denied" in message
    assert "status 403" in message


def test_another_storage_failure_is_left_alone(service, monkeypatch):
    def fail(self, *args):
        self.abort()
        raise OSError("Failed to write 'data/x' - status 503: try later")

    monkeypatch.setattr(fileio._LocalOutputStream, "write", fail)
    session = service.session()
    with pytest.raises(OSError, match="status 503"):
        service.run(session, "insert")


def test_a_refusal_survives_storage_that_cannot_delete(service, monkeypatch):
    """An identity that may create but not delete: the reason given is still the
    catalog's refusal, not the failed clean-up."""

    def deny(self, location):
        raise PermissionError("storage.objects.delete denied")

    monkeypatch.setattr(fileio._ObjectWriter, "delete", deny)
    session = service.session()
    with pytest.raises(WriteRefused, match="catalog is read-only"):
        service.run(session, "insert")


# ── the commit landed ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("failure", [ConnectionError("gone"), CommitStateUnknownException("503")])
def test_a_landed_commit_succeeds_when_the_table_cannot_be_read_back(tmp_path, monkeypatch, failure):
    """Raising here would have the engine delete files the table now names."""
    (tmp_path / "warehouse").mkdir()
    workspace = f"landed_{uuid.uuid4().hex[:8]}"
    properties = {"uri": f"sqlite:///{tmp_path / 'c.db'}", "warehouse": f"file://{tmp_path / 'warehouse'}"}
    register_workspace(
        workspace, OpteryxConnector, catalog=UnrestrictedIcebergMetastore, catalog_type="sql",
        access="read_write", **properties,
    )
    session = opteryx.session(user="tests")
    list(session.execute_to_morsels(f"CREATE SCHEMA {workspace}.ns"))
    list(session.execute_to_morsels(f"CREATE TABLE {workspace}.ns.t (id BIGINT)"))
    commit, load = SqlCatalog.commit_table, SqlCatalog.load_table

    def unreadable(self, *args):
        raise failure

    def then_unreadable(self, *args):
        response = commit(self, *args)
        monkeypatch.setattr(SqlCatalog, "load_table", unreadable)
        return response

    monkeypatch.setattr(SqlCatalog, "commit_table", then_unreadable)
    list(session.execute_to_morsels(f"INSERT INTO {workspace}.ns.t SELECT 7 AS id"))
    monkeypatch.setattr(SqlCatalog, "load_table", load)
    (morsel,) = session.execute_to_morsels(f"SELECT id FROM {workspace}.ns.t")
    assert morsel.column("id").to_pylist() == [7]
