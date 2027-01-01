"""A workspace's Google catalog and gs:// files, opened as the workspace's own account.

`ALICE` has been granted the catalog and the bucket. Both are on 127.0.0.1 and answer by the
token each request carries. This process's own identity raises if anything asks for it.
"""

import datetime
import http.server
import json
import threading
import urllib.parse
import uuid

import google.auth
import opteryx
import pytest
import requests
from _rest_service import Service
from google.oauth2.credentials import Credentials
from opteryx.compiled.http_client import RequestAuth
from opteryx.connectors import register_workspace
from opteryx.connectors.io_systems import gcs_filesystem
from opteryx.connectors.io_systems.vended_gcs_filesystem import VendedGcsFileSystem
from opteryx.connectors.opteryx_connector import OpteryxConnector

from opteryx_iceberg import IcebergMetastore
from opteryx_iceberg import check_tenant_properties
from opteryx_iceberg import fileio
from opteryx_iceberg import google_account
from opteryx_iceberg import metastore as metastore_module
from opteryx_iceberg import rest
from opteryx_iceberg.fileio import NoGoogleAccount

ALICE = "ws-alice@opteryx-workspaces.iam.gserviceaccount.com"
BIGLAKE = {
    "uri": "https://biglake.googleapis.com/iceberg/v1/restcatalog",
    "warehouse": "gs://lake",
    "auth": {"type": "google"},
}
ANY_SIGN_IN = {"uri": "https://catalog.test", "warehouse": "w", "token": "t"}


class Lake(Service):
    """The catalog, whose tables are at gs://lake, and the store holding them. Both answer
    the accounts in `granted`, and record who asked. Anyone may use what is in `public`."""

    def __init__(self, root):
        super().__init__(root)
        self.granted = {ALICE}
        self.public = set()
        self.asked = []  # (what of, whose token)
        self.files = root / "warehouse"
        lake = self

        class Objects(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                path = lake.files / urllib.parse.unquote(url.path).removeprefix("/lake/")
                who = self.headers["Authorization"] or url.query  # see `scans`
                what = "data" if path.suffix == ".parquet" else "read"
                body = b""
                status = 200 if lake.admit(what, who) else 403
                if status == 200:
                    body = path.read_bytes()
                    if span := self.headers["Range"]:
                        size = len(body)
                        first, _, last = span.removeprefix("bytes=").partition("-")
                        start = int(first) if first else max(0, size - int(last))
                        body = body[start : int(last) + 1 if first and last else size]
                        status = 206
                self.send_response(status)
                if status == 206:
                    end = start + len(body) - 1
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command == "GET":
                    self.wfile.write(body)

            do_HEAD = do_GET

        self.store = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Objects)
        threading.Thread(target=self.store.serve_forever, args=(0.01,), daemon=True).start()

    def admit(self, what, authorization):
        who = (authorization or "").removeprefix("Bearer ")
        self.asked.append((what, who))
        return who in self.granted or what in self.public

    def _answer(self, request):
        if not self.admit("catalog", request.headers["Authorization"]):
            return 403, {"error": {"message": "denied", "type": "Forbidden", "code": 403}}
        on_disk = f"file://{self.files}".encode()
        request.body = request.body.replace(b"gs://lake", on_disk)
        status, answer = super()._answer(request)
        return status, json.loads(json.dumps(answer).replace(on_disk.decode(), "gs://lake"))

    def close(self):
        super().close()
        self.store.shutdown()
        self.store.server_close()

    def who(self, what):
        return {who for asked, who in self.asked if asked == what}


class Output:
    def __init__(self, path):
        self._path, self._data = path, b""

    def create(self):
        return self

    def write(self, data):
        self._data += bytes(data)
        return len(data)

    def close(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_bytes(self._data)

    def abort(self):
        pass


@pytest.fixture
def no_process_identity(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("used Opteryx's own identity")

    monkeypatch.setattr(google.auth, "default", refuse)
    monkeypatch.setattr(gcs_filesystem, "get_storage_credentials", refuse)
    monkeypatch.setattr(fileio, "_filesystem", refuse)
    monkeypatch.setattr(fileio, "_catalog_io", refuse)
    monkeypatch.setenv(fileio.RESERVED_BUCKETS_ENV, "gs://opteryx_data")
    # Nothing listens there: whatever the doubles miss does not reach Google.
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")


@pytest.fixture
def lake(tmp_path, monkeypatch, no_process_identity):
    made = Lake(tmp_path)

    def credentials_as(email, scopes):
        expiry = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
        return Credentials(email, expiry=expiry.replace(tzinfo=None))

    class GcsFileIO:
        def __init__(self, credentials):
            self._who = f"Bearer {credentials.token}"

        def _path(self, what, location):
            if not made.admit(what, self._who):
                raise OSError("denied - status 403")
            return made.files / location.removeprefix("gs://lake/")

        def new_output(self, location):
            return Output(self._path("write", location))

        def delete(self, location):
            self._path("delete", location).unlink(missing_ok=True)

    def catalog(properties, tenant, google_account):
        assert tenant
        if google_account is None and "auth" in properties:
            return rest.RestCatalog(properties, tenant=True)  # refused
        # 127.0.0.1 is not a public https host, so this client alone is an operator's
        return rest.RestCatalog(
            {**properties, "uri": made.uri}, tenant=False, google_account=google_account
        )

    monkeypatch.setattr(google_account, "credentials_as", credentials_as)
    monkeypatch.setattr(rest, "credentials_as", credentials_as)
    monkeypatch.setattr("opteryx_catalog.iops.gcs.GcsFileIO", GcsFileIO)
    monkeypatch.setattr(metastore_module, "RestCatalog", catalog)
    monkeypatch.setattr(
        gcs_filesystem.OpteryxGcsFileSystem,
        "object_url",
        staticmethod(
            lambda path: f"http://127.0.0.1:{made.store.server_port}/{path.removeprefix('gs://')}"
        ),
    )
    yield made
    made.close()


@pytest.fixture
def scans(lake, monkeypatch):
    """SELECT, from the local store. The engine sends a gs:// path with a credential to Google
    itself, so here a scan is given a URL that ends with its token."""

    def fetch_url(self, path):
        self._bearer_auth()  # renews the token
        return f"{self.object_url(path)}?{self.client_credentials.token}"

    monkeypatch.setattr(VendedGcsFileSystem, "fetch_url", fetch_url)
    monkeypatch.setattr(VendedGcsFileSystem, "request_auth", lambda self: RequestAuth())


def workspace(account, settings=BIGLAKE):
    name = f"google_{uuid.uuid4().hex[:8]}"
    register_workspace(
        name,
        OpteryxConnector,
        catalog=IcebergMetastore,
        access="read_write",
        google_service_account=account,
        **settings,
    )
    return name


def run(sql):
    """The first column of what `sql` returns."""
    morsels = opteryx.session(user="someone").execute_to_morsels(sql)
    return [value for m in morsels for value in m.column(m.column_names[0]).to_pylist()]


@pytest.fixture
def table(lake):
    """ns.t of ALICE's, holding one row; what was asked while making it is forgotten."""
    alice = workspace(ALICE)
    run(f"CREATE SCHEMA {alice}.ns")
    run(f"CREATE TABLE {alice}.ns.t AS SELECT 1 AS id")
    made = {what: lake.who(what) for what in ("catalog", "write")}
    assert made == {"catalog": {ALICE}, "write": {ALICE}}
    lake.asked.clear()
    return f"{alice}.ns.t"


def metastore(account, **properties):
    return IcebergMetastore("ws", google_service_account=account, **(properties or BIGLAKE))


# ── the workspace's own tables ────────────────────────────────────────────────


def test_metadata_and_data_are_read_as_the_workspace(lake, table):
    dataset = metastore(ALICE).load_dataset("ns.t")
    (entry,) = dataset._manifest_entries(None)
    assert entry["file_path"].startswith("gs://lake/")
    assert lake.who("catalog") == lake.who("read") == {ALICE}
    # what opteryx-core's scan sends for the data files
    assert dataset.data_filesystem.request_auth() == RequestAuth.from_bearer(f"Bearer {ALICE}")


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO {t} SELECT 2 AS id",  # reads the manifest list it adds to
        "CREATE OR REPLACE TABLE {t} AS SELECT 2 AS id",  # and the manifests it replaces
        "TRUNCATE TABLE {t}",
    ],
)
def test_statements_read_and_write_as_the_workspace(lake, table, sql):
    run(sql.format(t=table))
    assert {who for _, who in lake.asked} == {ALICE}
    assert lake.who("read") and lake.who("write")


def test_files_are_deleted_as_the_workspace(lake, table):
    metastore(ALICE).io.delete("gs://lake/gone.parquet")
    assert lake.asked[-1] == ("delete", ALICE)


# ── a workspace with no account ───────────────────────────────────────────────


def test_a_google_catalog_needs_an_account(no_process_identity, monkeypatch):
    monkeypatch.setattr(
        requests.Session, "send", lambda *_, **__: pytest.fail("a request was sent")
    )
    with pytest.raises(PermissionError, match="no Google service account of its own"):
        IcebergMetastore("ws", **BIGLAKE)


def test_gs_files_need_an_account(no_process_identity, monkeypatch):
    monkeypatch.setattr(metastore_module, "RestCatalog", lambda *_, **__: None)
    io = IcebergMetastore("ws", **ANY_SIGN_IN).io
    at = "gs://lake/t/x.parquet"
    for act in (io.read, io.admit, io.check, io.delete, lambda a: io.new_output(a).create()):
        with pytest.raises(NoGoogleAccount, match="no Google service account of its own"):
            act(at)


@pytest.mark.parametrize("sql", ["SELECT id FROM {t}", "INSERT INTO {t} SELECT 2 AS id"])
@pytest.mark.parametrize("settings", [BIGLAKE, ANY_SIGN_IN], ids=["google", "another sign-in"])
def test_statements_need_an_account(lake, scans, table, sql, settings):
    """Not sent as anyone: everything here would answer."""
    lake.public = {"catalog", "read", "data", "write"}
    with pytest.raises(Exception, match="no Google service account of its own"):
        run(sql.format(t=f"{workspace(None, settings=settings)}.ns.t"))
    assert {what for what, _ in lake.asked} <= ({"catalog"} if settings is ANY_SIGN_IN else set())


def test_a_binding_cannot_name_an_account():
    with pytest.raises(ValueError, match="'google_service_account' is not a catalog property"):
        check_tenant_properties("rest", {**BIGLAKE, "google_service_account": ALICE})


# ── acting as the account ─────────────────────────────────────────────────────


@pytest.mark.parametrize("writes, scope", [(False, "read_only"), (True, "read_write")])
def test_the_token_is_the_accounts_and_is_fetched_when_first_used(monkeypatch, writes, scope):
    sent = []
    end = datetime.datetime.now(datetime.UTC).replace(microsecond=0) + datetime.timedelta(hours=1)

    def request(self, method, url, data=None, headers=None, **kwargs):
        sent.append((url, json.loads(data)["scope"], headers["authorization"]))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"accessToken": "alices", "expireTime": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
        ).encode()
        return response

    monkeypatch.setattr(google.auth, "default", lambda scopes: (Credentials("process"), "p"))
    monkeypatch.setattr(requests.Session, "request", request)
    gcs = google_account.WorkspaceGcs(ALICE, writes)
    first, second = gcs.filesystem(), gcs.filesystem()
    assert sent == []
    for filesystem in (first, second, first):
        assert filesystem.request_auth() == RequestAuth.from_bearer("Bearer alices")
    ((url, scopes, authorization),) = sent  # one token for the workspace, not one a table
    assert f"/serviceAccounts/{ALICE}:generateAccessToken" in url
    assert scopes == [f"https://www.googleapis.com/auth/devstorage.{scope}"]
    assert authorization == "Bearer process"
    assert gcs._token() == ("alices", end.timestamp())
