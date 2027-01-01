"""A workspace's tables on AWS, read with the workspace's own credential and nothing else
(opteryx-core docs/HOSTED_AWS_ICEBERG_READS_DESIGN.md).

The tenant client is the real one: TLS to the AWS host names, which resolve to a local
server that checks each request's signature with botocore. The files are in hadro, which
checks S3 signatures and records the key that made each. This process also holds an AWS key
that hadro would accept, so a read made as Opteryx would succeed, and be seen.

Needs a hadro with `hadro.Key` (after 0.8.2).
"""

import datetime
import http.server
import json
import os
import ssl
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.io.pyarrow import PyArrowFileIO
from test_tenant_egress import _certificates
from test_tenant_egress import _resolving
from test_tenant_egress import loopback_is_public  # noqa: F401 - a fixture
from test_tenant_egress import trusted_ca  # noqa: F401 - a fixture

_hadro_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "hadro", "src"))
if os.path.isdir(_hadro_src) and _hadro_src not in sys.path:
    sys.path.insert(1, _hadro_src)
hadro = pytest.importorskip("hadro", reason="hadro (S3 test server) is not importable")

import opteryx
from hadro import auth as hadro_auth
from opteryx.connectors import register_workspace
from opteryx.connectors.io_systems.s3_filesystem import reset_credential_cache
from opteryx.connectors.io_systems.workspace_s3_filesystem import WorkspaceS3FileSystem
from opteryx.connectors.opteryx_connector import OpteryxConnector
from opteryx.exceptions import DatasetReadError
from opteryx.exceptions import ReadOnlyConnectorError

from opteryx_iceberg import IcebergMetastore
from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import check_tenant_properties
from opteryx_iceberg import egress
from opteryx_iceberg.access import WriteRefused
from opteryx_iceberg.fileio import RESERVED_BUCKETS_ENV

REGION = "eu-west-2"
GLUE = f"https://glue.{REGION}.amazonaws.com/iceberg"
S3_TABLES = f"https://s3tables.{REGION}.amazonaws.com/iceberg"
OTHER = "https://catalog.test/iceberg"  # a catalog that is not AWS's
PLATFORM = hadro.Key("PLATFORM", "platform-secret")
A = hadro.Key("AKIDALPHA", "alpha-secret", buckets=["lake"])
B = hadro.Key("AKIDBETA", "beta-secret", buckets=["lake"])
NO_FILES = hadro.Key("AKIDNOFILES", "nofiles-secret", buckets=["elsewhere"])
VENDED = hadro.Key("ASIAVENDED", "vended-secret", session_token="tok/en+==", buckets=["lake"])


def aws(key=A, region=REGION):
    return {
        "region": region,
        "access-key-id": key.access_key,
        "secret-access-key": key.secret_key,
    }


def vended(key=VENDED, seconds=3600, **changes):
    config = {
        "s3.access-key-id": key.access_key,
        "s3.secret-access-key": key.secret_key,
        "s3.session-token": key.session_token,
        "s3.session-token-expires-at-ms": str(int((time.time() + seconds) * 1000)),
        "client.region": REGION,
        **changes,
    }
    return {name: value for name, value in config.items() if value is not None}


class S3Directory(PyArrowFileIO):
    """pyiceberg writing s3://<bucket>/<key> to the directory hadro serves."""

    def _at(self, make, location):
        path = location.replace("s3://", self.properties["root"] + "/")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        file = make(path)
        file._location = location
        return file

    def new_input(self, location):
        return self._at(super().new_input, location)

    def new_output(self, location):
        return self._at(super().new_output, location)


class Catalog:
    """A read-only REST catalog over TLS, serving `ns.t`. Requests to an AWS host must be
    signed, for that service and region, by one of `keys`."""

    def __init__(self, tmp_path, host, metadata, keys):
        self.ca, cert, key = _certificates(tmp_path, host)
        self.requests = []
        self.unsigned = []
        self.config = {"overrides": {"prefix": "catalogs/1"}}
        self.table = {"metadata-location": metadata["location"] + "/m.json", "metadata": metadata}
        catalog = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                signer = catalog._signer(self, host, keys)
                catalog.requests.append((self.command, self.path.partition("?")[0], signer))
                path = self.path.partition("?")[0]
                if host.endswith(".amazonaws.com") and signer is None:
                    catalog.unsigned.append((self.path, dict(self.headers), body))
                    status, reply = 403, {"message": "The request signature does not match"}
                elif path == "/iceberg/v1/config":
                    status, reply = 200, catalog.config
                elif path == "/iceberg/v1/catalogs/1/namespaces/ns/tables/t":
                    status, reply = 200, catalog.table
                else:
                    status, reply = 404, {"error": {"message": "none", "type": "NoSuchTable"}}
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_HEAD = do_POST = do_DELETE = answer

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        self.httpd.socket = context.wrap_socket(self.httpd.socket, server_side=True)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @staticmethod
    def _signer(request, host, keys):
        """The key ID whose signature, by botocore's reckoning, the request carries."""
        authorization = request.headers.get("Authorization") or ""
        service = host.partition(".")[0]
        for key in keys:
            if not authorization.startswith(f"AWS4-HMAC-SHA256 Credential={key.access_key}/"):
                continue
            names = authorization.partition("SignedHeaders=")[2].partition(",")[0].split(";")
            theirs = AWSRequest(
                method=request.command,
                url=f"https://{host}{request.path}",
                headers={name: request.headers[name] for name in names if name != "x-amz-date"},
            )
            now = datetime.datetime.strptime(request.headers["X-Amz-Date"], "%Y%m%dT%H%M%S%z")
            with patch("botocore.auth.get_current_datetime", return_value=now):
                SigV4Auth(Credentials(key.access_key, key.secret_key), service, REGION).add_auth(
                    theirs
                )
            if theirs.headers["Authorization"] == authorization:
                return key.access_key
        return None

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def lake(tmp_path, monkeypatch, loopback_is_public, trusted_ca):  # noqa: F811
    """One Iceberg table in s3://lake, a hadro serving it, and `open(uri)` to serve the
    catalog at an address."""
    root = tmp_path / "s3"
    root.mkdir()
    (tmp_path / "warehouse").mkdir()
    # the engine's caches outlive a test, so every test's files have a name of their own
    name = uuid.uuid4().hex
    writer = SqlCatalog(
        "writer",
        uri=f"sqlite:///{tmp_path / 'catalog.db'}",
        warehouse=f"s3://lake/{name}",
        root=str(root),
        **{"py-io-impl": f"{__name__}.S3Directory"},
    )
    writer.create_namespace("ns")
    rows = pa.table({"id": pa.array([1, 2, 3], pa.int64()), "name": ["a", "b", "c"]})
    table = writer.create_table("ns.t", rows.schema)
    table.append(rows)
    table.append(pa.table({"id": pa.array([4], pa.int64()), "name": ["d"]}))
    metadata = json.loads(table.metadata.model_dump_json(by_alias=True, exclude_none=True))
    assert metadata["location"].startswith("s3://lake/")

    signed = []
    verify = hadro_auth.verify

    def recording(**request):
        key = verify(**request)
        signed.append(key.access_key)
        return key

    monkeypatch.setattr(hadro_auth, "verify", recording)
    monkeypatch.setenv(RESERVED_BUCKETS_ENV, "s3://opteryx-own")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", PLATFORM.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", PLATFORM.secret_key)
    monkeypatch.setenv("AWS_REGION", REGION)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    config = hadro.Config(
        data=str(root), keys=[PLATFORM, A, B, NO_FILES, VENDED], refuse_presigned=True
    )
    catalogs = []
    connect = egress.connection.create_connection
    with hadro.Server(config=config, port=0) as server:
        monkeypatch.setenv("AWS_S3_ENDPOINT", server.endpoint)
        reset_credential_cache()
        construct = WorkspaceS3FileSystem.__init__

        def at_hadro(self, *args, **kwargs):
            construct(self, *args, **kwargs)
            self.endpoint = server.endpoint  # production has no way to set it

        monkeypatch.setattr(WorkspaceS3FileSystem, "__init__", at_hadro)

        def open_catalog(uri):
            host = uri.split("/")[2]
            place = tmp_path / host
            place.mkdir()
            catalog = Catalog(place, host, metadata, [A, B, NO_FILES])
            catalogs.append(catalog)
            trusted_ca["ca"] = catalog.ca
            # the addresses are at port 443, which a test cannot listen on
            monkeypatch.setattr(
                egress.connection,
                "create_connection",
                lambda address, *args, **kwargs: connect(
                    (address[0], catalog.port), *args, **kwargs
                ),
            )
            return catalog

        hosts = {uri.split("/")[2]: ["127.0.0.1"] for uri in (GLUE, S3_TABLES, OTHER)}
        with _resolving(hosts):
            yield SimpleNamespace(
                open=open_catalog, signed=signed, server=server, metadata=metadata
            )
    for catalog in catalogs:
        catalog.close()
    reset_credential_cache()


def bind(uri, name=None, **properties):
    name = name or f"aws_{uuid.uuid4().hex[:8]}"
    register_workspace(
        name, OpteryxConnector, catalog=IcebergMetastore, uri=uri, warehouse="1", **properties
    )
    return name


def rows(sql):
    found = []
    for morsel in opteryx.session(user="tests").execute_to_morsels(sql):
        found += zip(*(morsel.column(c).to_pylist() for c in morsel.column_names), strict=True)
    return sorted(found)


def ids(workspace):
    return [row[0] for row in rows(f"SELECT id FROM {workspace}.ns.t")]


def signers(lake):
    found = set(lake.signed)
    lake.signed.clear()
    return found


# ── the workspace's own key ───────────────────────────────────────────────────


@pytest.mark.parametrize("uri", [GLUE, S3_TABLES])
def test_the_workspaces_key_signs_every_request_to_the_catalog_and_to_s3(lake, uri):
    catalog = lake.open(uri)
    workspace = bind(uri, aws=aws())
    assert rows(f"SELECT id, name FROM {workspace}.ns.t WHERE id > 1") == [
        (2, "b"),
        (3, "c"),
        (4, "d"),
    ]
    assert catalog.unsigned == []
    assert {signer for _, _, signer in catalog.requests} == {A.access_key}
    assert signers(lake) == {A.access_key}


def test_two_workspaces_at_once_each_use_their_own_key(lake):
    catalog = lake.open(GLUE)
    workspaces = [bind(GLUE, aws=aws(A)), bind(GLUE, aws=aws(B))]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(ids, workspaces * 20)) == [[1, 2, 3, 4]] * 40
    assert signers(lake) == {A.access_key, B.access_key}
    assert {signer for _, _, signer in catalog.requests} == {A.access_key, B.access_key}


@pytest.mark.parametrize("sql", ["SELECT id FROM {}.ns.t", "SELECT COUNT(*) FROM {}.ns.t"])
def test_a_new_key_is_not_answered_with_what_the_old_one_read(lake, sql):
    """COUNT(*) needs only the manifests, which are cached: the new key must open them."""
    lake.open(GLUE)
    workspace = bind(GLUE, aws=aws(A))
    for _ in range(2):
        assert rows(sql.format(workspace))
    signers(lake)
    bind(GLUE, name=workspace, aws=aws(NO_FILES))
    with pytest.raises(DatasetReadError, match="S3 refused this workspace's AWS credential"):
        rows(sql.format(workspace))
    assert signers(lake) == {NO_FILES.access_key}


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO {}.ns.t SELECT 9 AS id, 'z' AS name",
        "DELETE FROM {}.ns.t WHERE id = 1",
        "UPDATE {}.ns.t SET name = 'z' WHERE id = 1",
        "CREATE TABLE {}.ns.u (id BIGINT)",
        "CREATE TABLE {}.ns.u AS SELECT 1 AS id",
        "CREATE SCHEMA {}.other",
        "DROP SCHEMA {}.ns",
        "DROP TABLE {}.ns.t",
        "TRUNCATE TABLE {}.ns.t",
        "OPTIMIZE TABLE {}.ns.t",
    ],
)
def test_every_write_is_refused_even_where_writes_are_on(lake, statement):
    catalog = lake.open(GLUE)
    workspace = bind(GLUE, aws=aws(), access="read_write", expire_snapshots=True)
    with pytest.raises(ReadOnlyConnectorError, match="does not write to it"):
        rows(statement.format(workspace))
    assert {method for method, _, _ in catalog.requests} <= {"GET", "HEAD"}
    assert signers(lake) <= {A.access_key}  # planning may have read the table
    assert ids(workspace) == [1, 2, 3, 4]


def test_the_signed_connection_is_still_held_to_public_addresses(lake):
    """The signer replaces the adapter that checks the address, so it must check it too."""
    lake.open(GLUE)
    with (
        _resolving({f"glue.{REGION}.amazonaws.com": ["10.142.0.7"]}),
        pytest.raises(Exception, match="not at a public address"),
    ):
        IcebergMetastore("ws", uri=GLUE, aws=aws())


def test_check_files_opens_a_file_with_the_workspaces_key(lake):
    lake.open(GLUE)
    assert IcebergMetastore("ws", uri=GLUE, aws=aws()).load_dataset("ns.t").check_files() is True
    assert signers(lake) == {A.access_key}
    refused = IcebergMetastore("ws", uri=GLUE, aws=aws(NO_FILES)).load_dataset("ns.t")
    with pytest.raises(DatasetReadError) as error:
        refused.check_files()
    assert error.value.__cause__.status == 403


# ── what a binding may hold ───────────────────────────────────────────────────


@pytest.mark.parametrize("uri", [GLUE, S3_TABLES])
def test_a_complete_binding_is_accepted(uri):
    check_tenant_properties("rest", {"uri": uri, "warehouse": "1", "aws": aws()})


@pytest.mark.parametrize(
    "properties",
    [
        # signing is for these two addresses, spelled exactly so
        {"uri": "https://glue.us-east-1.amazonaws.com/iceberg", "aws": aws()},
        {"uri": GLUE + "/", "aws": aws()},
        {"uri": GLUE + "/../x", "aws": aws()},
        {"uri": "https://attacker.example/iceberg", "aws": aws()},
        {"uri": f"https://sts.{REGION}.amazonaws.com/iceberg", "aws": aws()},
        # a region is part of a host name
        *(
            {"uri": f"https://glue.{region}.amazonaws.com/iceberg", "aws": aws(region=region)}
            for region in ("evil.example/#", "x@evil.example/", "cn-north-1", "us-gov-west-1", "")
        ),
        # complete, and nothing more
        *(
            {"uri": GLUE, "aws": {**aws(), name: value}}
            for name, value in [
                ("role-arn", "arn:aws:iam::1:role/r"),
                ("endpoint", "https://evil.example"),
                ("access-key-id", ""),
                ("access-key-id", "AKID\r\nX-Injected: 1"),
                ("secret-access-key", None),
                ("secret-access-key", ""),
            ]
        ),
        {"uri": GLUE, "aws": {"region": REGION}},
        {"uri": GLUE, "aws": None},
        {"uri": GLUE, "aws": "key"},
        # one sign-in
        {"uri": GLUE, "aws": aws(), "token": "t"},
        {"uri": GLUE, "aws": aws(), "credential": "id:secret"},
    ],
)
def test_any_other_binding_is_refused_without_quoting_it(properties):
    with pytest.raises(ValueError, match="aws") as refused:
        check_tenant_properties("rest", {"warehouse": "1", **properties})
    assert A.secret_key not in str(refused.value) and "evil" not in str(refused.value)


def test_aws_settings_are_not_an_operators():
    with pytest.raises(ValueError, match="rest.sigv4-enabled"):
        UnrestrictedIcebergMetastore("ws", uri=GLUE, aws=aws())


@pytest.mark.parametrize("part", ["defaults", "overrides"])
@pytest.mark.parametrize(("uri", "given"), [(GLUE, {"aws": aws()}), (OTHER, {})])
def test_a_catalog_cannot_serve_aws_settings(lake, part, uri, given):
    lake.open(uri).config = {part: {"aws": aws(B)}}
    if part == "defaults" and given:
        IcebergMetastore("ws", uri=uri, **given)  # the binding's own value stands
        return
    with pytest.raises(ValueError, match="tried to set.*aws"):
        IcebergMetastore("ws", uri=uri, **given)


# what Glue's /v1/config really serves, but for the region and the account
GLUE_DEFAULTS = {
    "header.Content-Type": "application/x-amz-json-1.1",
    "rest.sigv4-enabled": "true",
    "rest.signing-name": "glue",
    "rest.signing-region": REGION,
    "rest-table-scan-enabled": "true",
    "rest-data-commit-enabled": "true",
    "token-refresh-enabled": "false",
    "prefix": "1",
}


def test_the_settings_glue_serves_are_accepted(lake):
    lake.open(GLUE).config = {
        "defaults": GLUE_DEFAULTS,
        "overrides": {"prefix": "catalogs/1"},
    }
    assert ids(bind(GLUE, aws=aws())) == [1, 2, 3, 4]
    assert signers(lake) == {A.access_key}


@pytest.mark.parametrize("part", ["defaults", "overrides"])
@pytest.mark.parametrize(
    "changed",
    [
        {"rest.sigv4-enabled": "false"},
        {"rest.signing-name": "s3"},
        {"rest.signing-region": "us-east-1"},
        {"rest.endpoint": "https://evil.example"},
    ],
)
def test_a_catalog_cannot_change_how_requests_are_signed(lake, part, changed):
    lake.open(GLUE).config = {part: changed}
    with pytest.raises(ValueError, match=f"tried to set.*{next(iter(changed))}"):
        IcebergMetastore("ws", uri=GLUE, aws=aws())


def test_signing_settings_are_refused_from_a_catalog_that_is_not_aws(lake):
    lake.open(OTHER).config = {"defaults": {"rest.sigv4-enabled": "true"}}
    with pytest.raises(ValueError, match="tried to set.*rest.sigv4-enabled"):
        IcebergMetastore("ws", uri=OTHER, token="t")


# ── a key the catalog vends ───────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["config", "storage-credentials"])
def test_a_vended_key_reads_the_table(lake, where):
    catalog = lake.open(OTHER)
    config = vended()
    catalog.table[where] = (
        config if where == "config" else [{"prefix": "s3://lake/", "config": config}]
    )
    assert ids(bind(OTHER, token="t")) == [1, 2, 3, 4]
    assert signers(lake) == {VENDED.access_key}


def test_a_vended_key_is_used_before_the_workspaces_own(lake):
    lake.open(GLUE).table["config"] = vended()
    assert ids(bind(GLUE, aws=aws())) == [1, 2, 3, 4]
    assert signers(lake) == {VENDED.access_key}


def test_a_vended_key_running_out_is_renewed_by_loading_the_table(lake):
    catalog = lake.open(OTHER)
    catalog.table["config"] = vended(NO_FILES, 60)
    dataset = IcebergMetastore("ws", uri=OTHER, token="t").load_dataset("ns.t")
    catalog.table["config"] = vended()
    assert dataset.data_filesystem.credentials.frozen()[0] == VENDED.access_key
    catalog.table["config"] = vended(seconds=60)
    dataset = IcebergMetastore("ws", uri=OTHER, token="t").load_dataset("ns.t")
    del catalog.table["config"]
    with pytest.raises(ValueError, match="then stopped"):
        dataset.data_filesystem.credentials.frozen()


@pytest.mark.parametrize(
    ("config", "said"),
    [
        (vended(**{"client.region": None}), "not its region"),
        (vended(**{"s3.endpoint": "https://evil.example"}), "names an S3 endpoint"),
        (vended(**{"s3.session-token-expires-at-ms": "soon"}), "not a time"),
        (vended(**{"client.region": "evil.example/#"}), "not an AWS region"),
        (vended(**{"s3.secret-access-key": None}), "no AWS access key"),
        ({}, "did not supply a credential"),
    ],
)
def test_an_s3_table_with_no_usable_credential_is_refused_not_read_as_opteryx(lake, config, said):
    lake.open(OTHER).table["config"] = config
    with pytest.raises(Exception, match=said) as refused:
        ids(bind(OTHER, token="t"))
    assert VENDED.secret_key not in str(refused.value)
    assert lake.signed == []


def test_a_key_in_the_tables_own_properties_is_not_used(lake):
    """Anyone who can write the table can set them."""
    catalog = lake.open(OTHER)
    catalog.table["metadata"] = {**lake.metadata, "properties": vended()}
    with pytest.raises(Exception, match="did not supply a credential"):
        ids(bind(OTHER, token="t"))
    assert lake.signed == []


def test_a_table_read_with_a_vended_key_is_not_written(lake):
    lake.open(OTHER).table["config"] = vended()
    workspace = bind(OTHER, token="t", access="read_write")
    with pytest.raises(WriteRefused, match="does not write to them"):
        rows(f"INSERT INTO {workspace}.ns.t SELECT 9 AS id, 'z' AS name")
    assert PLATFORM.access_key not in lake.signed
