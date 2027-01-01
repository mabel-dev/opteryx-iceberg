"""opteryx_iceberg.rest over real HTTP: every statement against a working REST
catalog, each request beside the one pyiceberg's own REST client sends, and what
happens when the service answers badly, late or not at all."""

import datetime
import json
import os
import subprocess
import sys
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import opteryx
import pytest
import requests
from _rest_service import Service
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.catalog.rest import RestCatalog as PyIcebergRestCatalog
from pyiceberg.schema import Schema

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import errors
from opteryx_iceberg import rest
from opteryx_iceberg.rest import RestCatalog

SCHEMA = {
    "type": "struct",
    "schema-id": 0,
    "fields": [
        {"id": 1, "name": "id", "type": "long", "required": False},
        {"id": 2, "name": "price", "type": "decimal(9, 2)", "required": True},
    ],
}
V2 = {"format-version": "2"}
HEADS = [
    rest.NAMESPACE_EXISTS,
    rest.TABLE_EXISTS,
    *rest.DEFAULT_ENDPOINTS,
]


@pytest.fixture
def start(tmp_path):
    services = []

    def build(**options):
        root = tmp_path / str(len(services))
        root.mkdir()
        services.append(Service(root, **options))
        return services[-1]

    yield build
    for service in services:
        service.close()


def client(service, **properties):
    return RestCatalog({"uri": service.uri, "warehouse": "w", **properties}, tenant=False)


def workspace(service, **properties):
    name = f"rest_{uuid.uuid4().hex[:8]}"
    register_workspace(
        name,
        OpteryxConnector,
        catalog=UnrestrictedIcebergMetastore,
        catalog_type="rest",
        uri=service.uri,
        warehouse="w",
        access="read_write",
        **properties,
    )
    session = opteryx.session(user="tests")

    def run(sql):
        rows = []
        for morsel in session.execute_to_morsels(sql.replace("{ws}", name)):
            rows += zip(*(morsel.column(c).to_pylist() for c in morsel.column_names), strict=True)
        return rows

    return run


def values(run, table="{ws}.ns.t"):
    return sorted(row[0] for row in run(f"SELECT id FROM {table}"))


# ── every statement ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("endpoints", [None, HEADS])
def test_every_statement_over_rest(start, endpoints):
    service = start(config={} if endpoints is None else {"endpoints": endpoints})
    run = workspace(service)
    run("CREATE SCHEMA {ws}.ns")
    run("CREATE TABLE {ws}.ns.t (id BIGINT)")
    assert values(run) == []
    run("INSERT INTO {ws}.ns.t SELECT 1 AS id")
    run("INSERT INTO {ws}.ns.t SELECT 2 AS id")
    assert values(run) == [1, 2]
    run("CREATE TABLE {ws}.ns.copied AS SELECT id FROM {ws}.ns.t")
    assert values(run, "{ws}.ns.copied") == [1, 2]
    run("CREATE OR REPLACE TABLE {ws}.ns.t AS SELECT 9 AS id")
    assert values(run) == [9]
    run("TRUNCATE TABLE {ws}.ns.t")
    assert values(run) == []
    run("DROP TABLE {ws}.ns.t")
    run("DROP TABLE {ws}.ns.copied")
    run("DROP SCHEMA {ws}.ns")
    assert service.backing.list_namespaces() == []
    assert ("HEAD" in {r.method for r in service.requests}) == (endpoints is not None)


# ── the requests pyiceberg sends ──────────────────────────────────────────────


def _calls(catalog, ours):
    """The same work through either client."""
    nested = ("a b", "c/d")
    table = (*nested, "t%1")
    catalog.create_namespace(nested)
    catalog.namespace_exists(nested)
    catalog.namespace_exists(("absent",))
    schema = SCHEMA if ours else Schema.model_validate(SCHEMA)
    catalog.create_table(table, schema, properties=V2)
    catalog.table_exists(table)
    catalog.table_exists((*nested, "absent"))
    catalog.load_table(table)
    catalog.create_namespace(("flat",))
    if ours:
        catalog.create_table(("flat", "s"), schema, V2, stage=True)
    else:
        catalog.create_table_transaction(("flat", "s"), schema, properties=V2)
    catalog.list_tables(nested)
    catalog.list_namespaces()
    catalog.drop_table(table)
    catalog.drop_namespace(nested)


def _without_nulls(value):
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None and v != []}
    if isinstance(value, list):
        return [_without_nulls(v) for v in value]
    return value


@pytest.mark.parametrize("endpoints", [None, HEADS])
def test_the_requests_are_the_ones_pyiceberg_sends(start, endpoints):
    config = {} if endpoints is None else {"endpoints": endpoints}
    properties = {
        "token": "tk",
        "rest-page-size": "2",
        "header.x-goog-user-project": "p",
        "snapshot-loading-mode": "refs",
    }
    ours, theirs = start(config=config, page_size=2), start(config=config, page_size=2)
    _calls(client(ours, **properties), True)
    _calls(PyIcebergRestCatalog("w", uri=theirs.uri, warehouse="w", **properties), False)

    def wire(service):
        return [
            (
                r.method,
                r.path,
                r.query.lower(),
                _without_nulls(json.loads(r.body)) if r.body else None,
                *(
                    r.headers[name]
                    for name in (
                        "Authorization",
                        "x-goog-user-project",
                        "X-Iceberg-Access-Delegation",
                    )
                ),
            )
            for r in service.requests
        ]

    assert wire(ours) == wire(theirs)


def test_a_commit_is_the_protocols_json(start):
    service = start()
    run = workspace(service)
    run("CREATE SCHEMA {ws}.ns")
    run("CREATE TABLE {ws}.ns.t (id BIGINT)")
    run("INSERT INTO {ws}.ns.t SELECT 1 AS id")
    (commit,) = [r for r in service.requests if r.method == "POST" and r.path.endswith("/t")]
    body = json.loads(commit.body)
    assert commit.path == "/api/v1/a/b/namespaces/ns/tables/t"
    assert commit.headers["Content-Type"] == "application/json"
    assert body["identifier"] == {"namespace": ["ns"], "name": "t"}
    # an explicit null: the branch must not exist yet
    assert body["requirements"] == [
        {"type": "assert-ref-snapshot-id", "ref": "main", "snapshot-id": None}
    ]
    assert [update["action"] for update in body["updates"]] == ["add-snapshot", "set-snapshot-ref"]


# ── lists, paths and what a table is served with ──────────────────────────────


def test_lists_follow_every_page(start):
    service = start(page_size=2)
    catalog = client(service)
    names = [(f"n{i}",) for i in range(5)]
    for name in names:
        catalog.create_namespace(name)
        catalog.create_table(("n0", f"t{name[0]}"), SCHEMA, V2)
    assert sorted(catalog.list_namespaces()) == names
    assert sorted(catalog.list_tables(("n0",))) == [("n0", f"tn{i}") for i in range(5)]


@pytest.mark.parametrize(("separator", "path"), [("%1F", "a%1Fb"), (".", "a.b"), ("%2E", "a.b")])
def test_the_services_namespace_separator_is_used(start, separator, path):
    service = start(config={"overrides": {"prefix": "p", "namespace-separator": separator}})
    service.fail("GET", "/tables", 404)
    with pytest.raises(errors.NoSuchNamespace):
        client(service).list_tables(("a", "b"))
    assert service.requests[-1].path == f"/api/v1/p/namespaces/{path}/tables"


def test_a_tables_properties_are_merged_most_specific_last(start):
    service = start(config={"overrides": {"prefix": "a/b", "s3.region": "catalog"}})
    catalog = client(service, **{"s3.endpoint": "ours", "s3.path": "ours"})
    catalog.create_namespace(("ns",))
    catalog.create_table(("ns", "t"), SCHEMA, {**V2, "s3.path": "table"})
    service.table_response = {
        "metadata-location": "s3://bucket/t/metadata/1.json",
        "config": {"s3.endpoint": "served", "s3.access-key-id": "config"},
        "storage-credentials": [
            {"prefix": "s3://bucket/t", "config": {"s3.access-key-id": "longest"}},
            {"prefix": "s3://bucket", "config": {"s3.access-key-id": "shorter"}},
            {"prefix": "s3://elsewhere/and/longer/still", "config": {"s3.access-key-id": "no"}},
        ],
    }
    properties = catalog.load_table(("ns", "t")).properties
    assert properties["s3.region"] == "catalog"
    assert properties["s3.path"] == "table"
    assert properties["s3.endpoint"] == "served"
    assert properties["s3.access-key-id"] == "longest"


def test_an_operation_not_offered_is_refused_before_it_is_sent(start):
    service = start(config={"endpoints": [rest.LIST_NAMESPACES]})
    catalog = client(service)
    before = len(service.requests)
    with pytest.raises(NotImplementedError, match="does not offer"):
        catalog.load_table(("ns", "t"))
    assert len(service.requests) == before


# ── sign-in ───────────────────────────────────────────────────────────────────

CREDENTIAL = {"credential": "id:sec:ret", "scope": "PRINCIPAL_ROLE:ALL", "audience": "aud"}


def _form(request):
    return dict(pair.split("=") for pair in request.body.decode().split("&"))


def test_a_credential_is_exchanged_once_for_a_token(start):
    service = start(tokens=["one", "two"])
    client(service, **CREDENTIAL).list_namespaces()
    assert service.seen() == [
        "POST /api/v1/oauth/tokens",
        "GET /api/v1/config",
        "GET /api/v1/a/b/namespaces",
    ]
    assert _form(service.requests[0]) == {
        "grant_type": "client_credentials",
        "client_id": "id",
        "client_secret": "sec%3Aret",
        "scope": "PRINCIPAL_ROLE%3AALL",
        "audience": "aud",
    }
    assert service.requests[0].headers["Authorization"] is None
    assert service.requests[2].headers["Authorization"] == "Bearer one"


def test_a_secret_alone_has_no_client_id_and_the_default_scope(start):
    service = start(tokens=["one"])
    client(service, credential="secret")
    assert _form(service.requests[0]) == {
        "grant_type": "client_credentials",
        "client_secret": "secret",
        "scope": "catalog",
    }


def test_a_commit_with_an_expired_token_is_sent_again_with_a_new_one(start):
    service = start(tokens=["one", "two"])
    run = workspace(service, **CREDENTIAL)
    run("CREATE SCHEMA {ws}.ns")
    run("CREATE TABLE {ws}.ns.t (id BIGINT)")
    service.fail("POST", "/tables/t", 401)
    run("INSERT INTO {ws}.ns.t SELECT 1 AS id")
    assert values(run) == [1]
    assert service.seen().count("POST /api/v1/oauth/tokens") == 2


@pytest.mark.parametrize("status", [401, 419])
def test_a_request_is_only_sent_again_once(start, status):
    service = start(tokens=["one", "two", "three"])
    catalog = client(service, **CREDENTIAL)
    for _ in range(3):
        service.fail("GET", "/namespaces", status)
    with pytest.raises(errors.CatalogError) as caught:
        catalog.list_namespaces()
    assert caught.value.status_code == status
    assert service.seen().count("GET /api/v1/a/b/namespaces") == 2


def test_a_configured_token_that_is_refused_is_not_tried_again(start):
    service = start()
    catalog = client(service, token="tk")
    service.fail("GET", "/namespaces", 401)
    with pytest.raises(errors.CatalogError):
        catalog.list_namespaces()
    assert service.seen().count("GET /api/v1/a/b/namespaces") == 1


def test_queries_that_find_the_token_expired_together_fetch_one(start):
    service = start(tokens=["one", "two", "three"])
    catalog = client(service, **CREDENTIAL)
    stale = catalog._sign_in.current()
    barrier = threading.Barrier(8)

    def renew():
        barrier.wait()
        catalog._sign_in.renew(stale)

    threads = [threading.Thread(target=renew) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert service.seen().count("POST /api/v1/oauth/tokens") == 2


def test_a_refused_credential_says_why(start):
    service = start(tokens=[])
    body = b'{"error": "invalid_client", "error_description": "no such client"}'
    service.fail("POST", "/oauth/tokens", 401, body)
    with pytest.raises(errors.CatalogError, match="invalid_client: no such client"):
        client(service, **CREDENTIAL)
    assert len(service.requests) == 1


@pytest.mark.parametrize("secret", ["hush\n", "hu\r\nsh", " hush", "hush\u2019", b"hush"])
@pytest.mark.parametrize("name", ["token", "header.X-Goog-User-Project"])
def test_a_value_no_header_can_carry_is_refused_without_quoting_it(start, name, secret):
    service = start()
    with pytest.raises(ValueError, match="cannot be sent in an HTTP header") as caught:
        client(service, **{name: secret})
    assert "hu" not in str(caught.value)
    assert service.requests == []


def test_a_served_token_no_header_can_carry_is_refused_without_quoting_it(start):
    with pytest.raises(ValueError, match="the catalog's token") as caught:
        client(start(tokens=["hush\n"]), **CREDENTIAL)
    assert "hush" not in str(caught.value)


def test_with_no_credential_nothing_is_presented(start, tmp_path, monkeypatch):
    """Not even a password for the host in the process's own ~/.netrc."""
    (tmp_path / "netrc").write_text("machine 127.0.0.1 login me password secret\n")
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    service = start()
    client(service).list_namespaces()
    assert [r.headers["Authorization"] for r in service.requests] == [None, None]


def test_a_google_token_is_refreshed_only_when_it_is_not_valid(start):
    service = start()

    class Credentials:
        valid = False
        token = None
        refreshed = 0

        def refresh(self, request):
            assert request.keywords == {"timeout": rest.TIMEOUT}
            self.refreshed += 1
            self.valid, self.token = True, f"g{self.refreshed}"

    credentials = Credentials()
    with patch("google.auth.default", return_value=(credentials, "project")) as default:
        catalog = client(service, auth={"type": "google", "google": {"scopes": ["s"]}})
    default.assert_called_once_with(scopes=["s"])
    catalog.list_namespaces()
    credentials.valid = False
    catalog.list_namespaces()
    assert [r.headers["Authorization"] for r in service.requests] == [
        "Bearer g1",
        "Bearer g1",
        "Bearer g2",
    ]


@pytest.mark.parametrize(
    "auth", [{"type": "basic"}, {"type": "entra"}, {"type": "custom", "impl": "x.Y"}, {"impl": "x"}]
)
def test_an_auth_type_not_supported_is_named(start, auth):
    service = start()
    with pytest.raises(NotImplementedError, match="auth type"):
        client(service, auth=auth)
    assert service.requests == []


def test_requests_are_signed_as_pyiceberg_signs_them(start):
    service = start()
    properties = {
        "rest.sigv4-enabled": "true",
        "rest.signing-name": "s3tables",
        "rest.signing-region": "us-east-1",
        "client.access-key-id": "AKIDEXAMPLE",
        "client.secret-access-key": "secret",
    }
    ours = client(service, **properties)._session
    theirs = PyIcebergRestCatalog("w", uri=service.uri, warehouse="w", **properties)._session
    for method, body in (("GET", None), ("POST", b'{"a": 1}')):
        request = requests.Request(
            method, f"{service.uri}/v1/x%1Fy/tables", params={"b": "2 3", "a": "1/"}, data=body
        )
        signed = []
        # the time is part of a signature; the fixed one is for both
        now = datetime.datetime(2026, 12, 26, 1, 2, 3, tzinfo=datetime.UTC)
        with (
            patch("botocore.auth.get_current_datetime", return_value=now),
            patch("opteryx_iceberg.sigv4._now", return_value=now),
        ):
            for session in (ours, theirs):
                prepared = request.prepare()
                session.get_adapter(service.uri).add_headers(prepared)
                signed.append(dict(prepared.headers))
        assert signed[0] == signed[1]
        assert "Signature=" in signed[0]["Authorization"]


# ── bad answers ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("body", "said"),
    [
        (b'{"error": {"message": "no", "type": "Forbidden", "code": 403}}', "Forbidden: no"),
        (b"<html>an internal page</html>", "HTTP 403 Forbidden"),
        (b'{"secret": "value"}', "HTTP 403 Forbidden"),
        (b"[1]", "HTTP 403 Forbidden"),
        (b"", "HTTP 403 Forbidden"),
    ],
)
def test_only_an_iceberg_error_is_quoted(start, body, said):
    service = start()
    catalog = client(service)
    service.fail("GET", "/namespaces", 403, body)
    with pytest.raises(errors.CatalogError) as caught:
        catalog.list_namespaces()
    assert str(caught.value) == said
    assert caught.value.status_code == 403


@pytest.mark.parametrize("body", [b"<html>", b"[]", b'{"other": 1}', b""])
def test_a_success_that_is_not_an_iceberg_response_is_refused(start, body):
    service = start()
    catalog = client(service)
    service.fail("GET", "/tables/t", 200, body)
    with pytest.raises(errors.CatalogError, match="not an Iceberg REST response"):
        catalog.load_table(("ns", "t"))


# ── a commit whose answer is lost ─────────────────────────────────────────────


@pytest.fixture
def table(start):
    service = start()
    run = workspace(service)
    run("CREATE SCHEMA {ws}.ns")
    run("CREATE TABLE {ws}.ns.t (id BIGINT)")
    run("INSERT INTO {ws}.ns.t SELECT 1 AS id")
    return SimpleNamespace(service=service, run=run)


LOST = {
    "dropped": {},
    "late": {"delay": 1.0},
    "gateway": {"status": 504},
}


@pytest.mark.parametrize("lost", LOST)
@pytest.mark.parametrize("statement", ["insert", "ctas"])
def test_a_commit_that_landed_is_a_success(table, monkeypatch, lost, statement):
    monkeypatch.setattr(rest, "TIMEOUT", (10, 0.4))
    name = "t" if statement == "insert" else "c"
    table.service.fail("POST", f"/tables/{name}", after=True, **LOST[lost])
    if statement == "insert":
        table.run("INSERT INTO {ws}.ns.t SELECT 2 AS id")
        assert values(table.run) == [1, 2]
    else:
        table.run("CREATE TABLE {ws}.ns.c AS SELECT 5 AS id")
        assert values(table.run, "{ws}.ns.c") == [5]


@pytest.mark.parametrize("lost", LOST)
def test_a_commit_that_did_not_land_fails_and_deletes_nothing(table, monkeypatch, lost):
    monkeypatch.setattr(rest, "TIMEOUT", (10, 0.4))

    def files():
        return set((table.service.root / "warehouse").rglob("*.parquet"))

    before = files()
    table.service.fail("POST", "/tables/t", **LOST[lost])
    with pytest.raises((requests.RequestException, errors.CatalogError)):
        table.run("INSERT INTO {ws}.ns.t SELECT 2 AS id")
    assert values(table.run) == [1]
    assert before < files()  # it cannot be known here that nothing names them


def test_a_service_that_never_answers_is_given_up_on(start, monkeypatch):
    service = start()
    catalog = client(service)
    monkeypatch.setattr(rest, "TIMEOUT", (10, 0.2))
    service.fail("GET", "/namespaces", delay=1.0)
    with pytest.raises(requests.ReadTimeout):
        catalog.list_namespaces()


# ── what is not imported ──────────────────────────────────────────────────────

GUARD = """
import sys
import opteryx
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx_iceberg import UnrestrictedIcebergMetastore

register_workspace(
    "guard", OpteryxConnector, catalog=UnrestrictedIcebergMetastore, catalog_type="rest",
    uri=sys.argv[1], warehouse="w", access="read_write",
    **{"rest.sigv4-enabled": "true", "client.region": "us-east-1",
       "client.access-key-id": "AKIDEXAMPLE", "client.secret-access-key": "secret"},
)
session = opteryx.session(user="tests")
for sql in (
    "CREATE SCHEMA guard.ns",
    "CREATE TABLE guard.ns.t AS SELECT 7 AS id",
    "INSERT INTO guard.ns.t SELECT 8 AS id",
):
    list(session.execute_to_morsels(sql))
rows = [v for m in session.execute_to_morsels("SELECT id FROM guard.ns.t") for v in m.column("id").to_pylist()]
assert sorted(rows) == [7, 8], rows
loaded = {"pyiceberg", "pydantic", "botocore"} & set(sys.modules)
assert not loaded, loaded
"""


def test_a_rest_catalog_is_read_and_written_without_pyiceberg(start):
    result = subprocess.run(
        [sys.executable, "-c", GUARD, start().uri],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_another_catalog_type_says_what_to_install():
    with (
        patch.dict(sys.modules, {"pyiceberg": None, "opteryx_iceberg.pyiceberg_catalog": None}),
        pytest.raises(ModuleNotFoundError, match=r"'sql' needs pyiceberg.*\[pyiceberg\]"),
    ):
        UnrestrictedIcebergMetastore("ws", catalog_type="sql", uri="sqlite://")


def test_the_content_type_glue_serves_is_ignored(start):
    header = {"header.Content-Type": "application/x-amz-json-1.1"}
    service = start(config={"defaults": header})
    client(service).list_namespaces()
    assert header["header.Content-Type"] not in [r.headers["Content-Type"] for r in service.requests]
    with pytest.raises(ValueError, match="tried to set"):
        client(start(config={"overrides": header}))
    with pytest.raises(ValueError, match="tried to set"):
        client(start(config={"defaults": {**header, "header.X-Other": "1"}}))
