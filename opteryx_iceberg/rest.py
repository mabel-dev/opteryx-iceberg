"""An Iceberg REST catalog: the calls this package makes of one, and nothing else.

Offers the same methods as `opteryx_iceberg.pyiceberg_catalog.PyIcebergCatalog`,
so nothing above knows which it has. Tables come back as
`opteryx_iceberg.metadata.Table`, commits go out as the protocol's own JSON, and
an answer that is not a success is raised as `opteryx_iceberg.errors`. A reply
that never comes is raised as `requests` raises it.

Design: opteryx-core docs/ICEBERG_REST_CLIENT_DESIGN.md.
"""

from __future__ import annotations

import functools
import re
import threading
from http import HTTPStatus
from urllib.parse import quote
from urllib.parse import unquote

import requests

from opteryx_iceberg.access import CREATE_NAMESPACE
from opteryx_iceberg.access import CREATE_TABLE
from opteryx_iceberg.access import DROP_NAMESPACE
from opteryx_iceberg.access import DROP_TABLE
from opteryx_iceberg.access import RENAME_TABLE
from opteryx_iceberg.access import UPDATE_TABLE
from opteryx_iceberg.aws import signing_service
from opteryx_iceberg.egress import harden
from opteryx_iceberg.errors import CatalogError
from opteryx_iceberg.errors import CommitConflict
from opteryx_iceberg.errors import NamespaceAlreadyExists
from opteryx_iceberg.errors import NamespaceNotEmpty
from opteryx_iceberg.errors import NoSuchNamespace
from opteryx_iceberg.errors import NoSuchTable
from opteryx_iceberg.errors import TableAlreadyExists
from opteryx_iceberg.google_account import CLOUD_PLATFORM
from opteryx_iceberg.google_account import credentials_as
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Table

# Seconds, for connecting and for each wait for data - not for a whole request. The
# wait outlasts a catalog that starts when it is asked: Polaris on Cloud Run takes 13.
TIMEOUT = (10, 30)

# As a service publishes them; the writes are in `opteryx_iceberg.access`.
LIST_NAMESPACES = "GET /v1/{prefix}/namespaces"
LOAD_NAMESPACE = "GET /v1/{prefix}/namespaces/{namespace}"
NAMESPACE_EXISTS = "HEAD /v1/{prefix}/namespaces/{namespace}"
LIST_TABLES = "GET /v1/{prefix}/namespaces/{namespace}/tables"
LOAD_TABLE = "GET /v1/{prefix}/namespaces/{namespace}/tables/{table}"
TABLE_EXISTS = "HEAD /v1/{prefix}/namespaces/{namespace}/tables/{table}"

# What a service offers when it publishes no list, as the spec defines it. The two
# HEAD operations are not among them.
DEFAULT_ENDPOINTS = frozenset(
    {
        LIST_NAMESPACES,
        LOAD_NAMESPACE,
        CREATE_NAMESPACE,
        DROP_NAMESPACE,
        LIST_TABLES,
        LOAD_TABLE,
        CREATE_TABLE,
        UPDATE_TABLE,
        DROP_TABLE,
        RENAME_TABLE,
    }
)

# Properties that address, authenticate or configure this client. A server's
# /v1/config `defaults` and `overrides` are merged into the client's properties, so
# without this check the server - an address the binding chose - could redirect the
# client or change the identity it presents.
_TRANSPORT_KEYS = frozenset(
    {
        "uri",
        "auth",
        "aws",
        "ssl",
        "token",
        "credential",
        "scope",
        "audience",
        "resource",
        "oauth2-server-uri",
        "botocore_session",
    }
)
_TRANSPORT_PREFIXES = ("header.", "rest.", "client.", "py-")

_EXPIRED = (401, 419)


class RestCatalog:
    # the format versions a table may have for this package to commit to it here
    written_format_versions = (2, 3)

    def __init__(self, properties: dict, tenant: bool, google_account: str | None = None):
        """A `tenant`'s catalog is reached only at public https addresses, with no
        redirects (opteryx_iceberg.egress); an operator's may be private. Google sign-in
        is as `google_account`, the workspace's own, which a tenant's must have; an
        operator's is as this process."""
        self._uri = properties["uri"].rstrip("/")
        self._properties = properties
        self._session = requests.Session()
        if tenant:
            harden(self._session)  # before the token request, the first thing sent
        _set_headers(self._session, properties)
        _set_ssl(self._session, properties.get("ssl"))
        if str(properties.get("rest.sigv4-enabled", "")).lower() == "true":
            from opteryx_iceberg.sigv4 import SigV4Adapter

            self._session.mount(self._uri, SigV4Adapter(properties))
        self._signing = {}  # how an `aws` binding's requests are signed
        if "aws" in properties:
            if not tenant:
                raise ValueError(
                    "opteryx-iceberg: 'aws' is a workspace binding's setting. An operator's "
                    "catalog is signed with 'rest.sigv4-enabled'."
                )
            from opteryx_iceberg.sigv4 import PinnedSigV4Adapter

            self._signing = {
                "rest.sigv4-enabled": "true",
                "rest.signing-name": signing_service(properties),
                "rest.signing-region": properties["aws"]["region"],
            }
            signer = PinnedSigV4Adapter(
                {
                    **self._signing,
                    "client.access-key-id": properties["aws"]["access-key-id"],
                    "client.secret-access-key": properties["aws"]["secret-access-key"],
                }
            )
            self._session.mount(self._uri, signer)
        if tenant and google_account is None and "auth" in properties:
            raise PermissionError(
                "opteryx-iceberg cannot sign in to this catalog: the workspace has no Google "
                "service account of its own, and Opteryx does not present its own identity "
                "for a workspace."
            )
        self._sign_in = _sign_in(self._session, self._uri, properties, google_account)
        self._configure()

    def _configure(self) -> None:
        """Merge what the service serves into the properties, and learn what it offers."""
        params = {}
        if warehouse := self._properties.get("warehouse"):
            params["warehouse"] = warehouse
        served = _json(self._send("GET", f"{self._uri}/v1/config", params=params))
        configured = self._properties
        # AWS Glue serves a default for this header; each request already sets its own.
        defaults = dict(served.get("defaults") or {})
        defaults.pop("header.Content-Type", None)
        merged = {
            **defaults,
            **configured,
            **(served.get("overrides") or {}),
        }
        # AWS Glue also serves how to sign for it, which is no change if it is done already.
        known = {**self._signing, **configured}
        changed = sorted(
            key
            for key, value in merged.items()
            if (key in _TRANSPORT_KEYS or key.startswith(_TRANSPORT_PREFIXES))
            and known.get(key) != value
        )
        if changed:
            raise ValueError(
                f"opteryx-iceberg: the REST catalog's /v1/config tried to set {changed}. A catalog "
                "server may not change how Opteryx addresses, authenticates to, or loads code for it."
            )
        self._properties = merged
        # "GET /v1/...": a service may space or case the method differently
        published = (endpoint.split(None, 1) for endpoint in served.get("endpoints") or ())
        self.endpoints = (
            frozenset(f"{method.upper()} {path.strip()}" for method, path in published)
            or DEFAULT_ENDPOINTS
        )
        prefix = merged.get("prefix", "").strip("/")
        self._base = f"{self._uri}/v1/{prefix}/" if prefix else f"{self._uri}/v1/"
        separator = merged.get("namespace-separator", "%1F")
        if not separator:
            raise ValueError("opteryx-iceberg: 'namespace-separator' cannot be empty.")
        self._separator = quote(unquote(separator), safe="")

    # ── requests ──────────────────────────────────────────────────────────────

    def _send(self, method: str, url: str, known: dict | None = None, **request):
        """One request, signed in. `known` maps a status to the error it means here.
        Nothing is retried but a request refused for an expired token, which the
        service did not act on."""
        auth = self._sign_in.current()
        response = self._session.request(method, url, auth=auth, timeout=TIMEOUT, **request)
        if response.status_code in _EXPIRED and self._sign_in.renew(auth):
            auth = self._sign_in.current()
            response = self._session.request(method, url, auth=auth, timeout=TIMEOUT, **request)
        _raise_unless_ok(response, known or {})
        return response

    def _call(self, endpoint: str, path: str, known: dict | None = None, **request):
        if endpoint not in self.endpoints:
            raise NotImplementedError(
                f"The Iceberg catalog does not offer the operation this needs ({endpoint})."
            )
        method = endpoint.partition(" ")[0]
        return self._send(method, self._base + path, known, **request)

    def _pages(self, endpoint: str, path: str, item: str):
        params = {}
        if page_size := self._properties.get("rest-page-size"):
            params["pageSize"] = str(int(page_size))
        while True:
            page = _json(self._call(endpoint, path, {404: NoSuchNamespace}, params=params), item)
            yield from page[item]
            if not page.get("next-page-token"):
                return
            params["pageToken"] = page["next-page-token"]

    def _namespace_path(self, namespace: tuple) -> str:
        return f"namespaces/{self._separator.join(quote(level, safe='') for level in namespace)}"

    def _table_path(self, identifier: tuple) -> str:
        return f"{self._namespace_path(identifier[:-1])}/tables/{quote(identifier[-1], safe='')}"

    def _table(self, identifier: tuple, response) -> Table:
        served = _json(response, "metadata")
        metadata = Metadata(served["metadata"])
        # the credential for the longest prefix of the table's location wins
        location = served.get("metadata-location") or ""
        credentials = [
            credential
            for credential in served.get("storage-credentials") or ()
            if location.startswith(credential["prefix"])
        ]
        credential = (
            max(credentials, key=lambda c: len(c["prefix"]))["config"] if credentials else {}
        )
        vended = {**(served.get("config") or {}), **credential}
        properties = {**self._properties, **metadata.properties, **vended}
        return Table(identifier, metadata, properties, self, vended=vended)

    # ── the catalog ───────────────────────────────────────────────────────────

    def list_namespaces(self) -> list[tuple]:
        return [
            tuple(levels) for levels in self._pages(LIST_NAMESPACES, "namespaces", "namespaces")
        ]

    def namespace_exists(self, namespace: tuple) -> bool:
        endpoint = NAMESPACE_EXISTS if NAMESPACE_EXISTS in self.endpoints else LOAD_NAMESPACE
        try:
            self._call(endpoint, self._namespace_path(namespace), {404: NoSuchNamespace})
        except NoSuchNamespace:
            return False
        return True

    def create_namespace(self, namespace: tuple) -> None:
        body = {"namespace": namespace, "properties": {}}
        self._call(CREATE_NAMESPACE, "namespaces", {409: NamespaceAlreadyExists}, json=body)

    def drop_namespace(self, namespace: tuple) -> None:
        known = {404: NoSuchNamespace, 409: NamespaceNotEmpty}
        self._call(DROP_NAMESPACE, self._namespace_path(namespace), known)

    def list_tables(self, namespace: tuple) -> list[tuple]:
        path = f"{self._namespace_path(namespace)}/tables"
        return [
            (*table["namespace"], table["name"])
            for table in self._pages(LIST_TABLES, path, "identifiers")
        ]

    def load_table(self, identifier: tuple) -> Table:
        params = {}
        if mode := self._properties.get("snapshot-loading-mode"):
            params["snapshots"] = mode
        path = self._table_path(identifier)
        response = self._call(LOAD_TABLE, path, {404: NoSuchTable}, params=params)
        return self._table(identifier, response)

    def table_exists(self, identifier: tuple) -> bool:
        try:
            if TABLE_EXISTS in self.endpoints:
                self._call(TABLE_EXISTS, self._table_path(identifier), {404: NoSuchTable})
            else:
                self.load_table(identifier)
        except NoSuchTable:
            return False
        return True

    def create_table(
        self, identifier: tuple, schema: dict, properties: dict, stage: bool = False
    ) -> Table:
        """Create an unpartitioned, unsorted table of `schema` (JSON). With `stage`,
        nothing exists until a commit asserting the create; the table returned says
        where it will be."""
        body = {
            "name": identifier[-1],
            "schema": schema,
            "partition-spec": {"spec-id": 0, "fields": []},
            "write-order": {"order-id": 0, "fields": []},
            "stage-create": stage,
            "properties": properties,
        }
        path = f"{self._namespace_path(identifier[:-1])}/tables"
        known = {404: NoSuchNamespace, 409: TableAlreadyExists}
        return self._table(identifier, self._call(CREATE_TABLE, path, known, json=body))

    def drop_table(self, identifier: tuple) -> None:
        """Forget the table; its files stay."""
        params = {"purgeRequested": "false"}
        self._call(DROP_TABLE, self._table_path(identifier), {404: NoSuchTable}, params=params)

    def rename_table(self, identifier: tuple, new_identifier: tuple) -> None:
        """404 is a source that is not there, or a namespace to move to that is not."""

        def named(identifier: tuple) -> dict:
            *namespace, name = identifier
            return {"namespace": namespace, "name": name}

        body = {"source": named(identifier), "destination": named(new_identifier)}
        known = {404: NoSuchTable, 409: TableAlreadyExists}
        self._call(RENAME_TABLE, "tables/rename", known, json=body)

    def commit(self, table: Table, requirements: list[dict], updates: list[dict]) -> None:
        """One atomic commit; `requirements` and `updates` are the protocol's JSON."""
        *namespace, name = table.identifier
        body = {
            "identifier": {"namespace": namespace, "name": name},
            "requirements": requirements,
            "updates": updates,
        }
        path = self._table_path(table.identifier)
        self._call(UPDATE_TABLE, path, {409: CommitConflict}, json=body)


# ── answers ───────────────────────────────────────────────────────────────────


def _raise_unless_ok(response, known: dict) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return
    raise known.get(status, CatalogError)(_reason(response), status)


def _reason(response) -> str:
    """The service's own words, where its answer is an error as the spec shapes one
    (or OAuth2 does, for a token). Anything else is not quoted: a tenant's address
    could be made to answer with a page that is not theirs to read."""
    try:
        error = response.json()
    except ValueError:
        error = None
    if isinstance(error, dict):
        detail = error.get("error")
        if isinstance(detail, dict) and isinstance(detail.get("message"), str):
            return f"{detail.get('type')}: {detail['message']}"
        if isinstance(detail, str):
            description = error.get("error_description")
            return f"{detail}: {description}" if description else detail
    status = response.status_code
    known = status in HTTPStatus.__members__.values()
    return f"HTTP {status} {HTTPStatus(status).phrase}" if known else f"HTTP {status}"


def _json(response, *required: str) -> dict:
    """The answer's JSON object, holding every key in `required`."""
    try:
        answer = response.json()
    except ValueError:
        answer = None
    if not isinstance(answer, dict) or any(key not in answer for key in required):
        raise CatalogError(
            f"The Iceberg catalog answered HTTP {response.status_code} with something that is not "
            "an Iceberg REST response.",
            response.status_code,
        )
    return answer


# ── the session ───────────────────────────────────────────────────────────────


def _set_headers(session, properties: dict) -> None:
    session.headers["User-Agent"] = "opteryx-iceberg"
    session.headers["X-Iceberg-Access-Delegation"] = "vended-credentials"
    for key, value in properties.items():
        if key.startswith("header."):
            session.headers[key.removeprefix("header.")] = _header_value(repr(key), value)


# What an HTTP header can carry: printable, with no space at the start.
_HEADER_VALUE = re.compile(r"([!-~\xa1-\xff][ -~\t\xa0-\xff]*)?")


def _header_value(name: str, value: str) -> str:
    """`value`, or an error that does not quote it: the HTTP client's own does, and
    the value may be a secret."""
    if not isinstance(value, str) or not _HEADER_VALUE.fullmatch(value):
        raise ValueError(
            f"opteryx-iceberg: {name} cannot be sent in an HTTP header - look for a line break, a "
            "leading space or a character that is not plain text."
        )
    return value


def _set_ssl(session, ssl: dict | None) -> None:
    if not ssl:
        return
    if "cabundle" in ssl:
        session.verify = ssl["cabundle"]
    if client := ssl.get("client"):
        session.cert = (client["cert"], client["key"]) if "key" in client else client["cert"]


# ── sign-in ───────────────────────────────────────────────────────────────────


class _Bearer(requests.auth.AuthBase):
    """Always given, even with no token: without an `auth`, requests looks for a
    password for the host in the user's ~/.netrc."""

    def __init__(self, token: str | None):
        self._token = None if token is None else _header_value("the catalog's token", token)

    def __call__(self, request):
        if self._token is not None:
            request.headers["Authorization"] = f"Bearer {self._token}"
        return request


class _StaticToken:
    """The configured `token`, or none."""

    def __init__(self, token: str | None):
        self._auth = _Bearer(token)

    def current(self) -> _Bearer:
        return self._auth

    def renew(self, refused: _Bearer) -> bool:
        return False


class _ClientCredential:
    """A `credential` ("id:secret", or a secret alone) exchanged for a token."""

    def __init__(self, session, uri: str, properties: dict):
        self._session = session
        self._url = properties.get("oauth2-server-uri") or f"{uri}/v1/oauth/tokens"
        client_id, separator, secret = properties["credential"].partition(":")
        self._form = {"grant_type": "client_credentials"}
        if separator:
            self._form["client_id"] = client_id
        self._form["client_secret"] = secret if separator else client_id
        self._form["scope"] = properties.get("scope") or "catalog"
        for name in ("audience", "resource"):
            if properties.get(name):
                self._form[name] = properties[name]
        self._lock = threading.Lock()
        self._auth = self._fetch()

    def _fetch(self) -> _Bearer:
        response = self._session.post(
            self._url, data=self._form, auth=_Bearer(None), timeout=TIMEOUT
        )
        _raise_unless_ok(response, {})
        return _Bearer(_json(response, "access_token")["access_token"])

    def current(self) -> _Bearer:
        return self._auth

    def renew(self, refused: _Bearer) -> bool:
        with self._lock:
            if self._auth is refused:  # else another query has renewed it already
                self._auth = self._fetch()
        return True


class _Google:
    """A workspace's own service account, or with none Google's application default
    credentials."""

    def __init__(self, account: str | None, scopes: list[str] | None = None):
        import google.auth
        from google.auth.transport.requests import Request

        if account is None:
            self._credentials, _ = google.auth.default(scopes=scopes)
        else:
            self._credentials = credentials_as(account, scopes or [CLOUD_PLATFORM])
        self._request = functools.partial(Request(), timeout=TIMEOUT)
        self._lock = threading.Lock()

    def current(self) -> _Bearer:
        with self._lock:
            if not self._credentials.valid:
                self._credentials.refresh(self._request)
            return _Bearer(self._credentials.token)

    def renew(self, refused: _Bearer) -> bool:
        return False


def _sign_in(session, uri: str, properties: dict, google_account: str | None):
    if auth := properties.get("auth"):
        if auth.get("type") != "google" or "impl" in auth:
            raise NotImplementedError(
                f"opteryx-iceberg does not support auth type {auth.get('type')!r} - only 'google', "
                "or the 'token' or 'credential' property."
            )
        return _Google(google_account, **auth.get("google", {}))
    if properties.get("credential") is not None:
        return _ClientCredential(session, uri, properties)
    return _StaticToken(properties.get("token"))
