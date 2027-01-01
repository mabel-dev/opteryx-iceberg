"""AWS request signing (SigV4) for a REST catalog, with the standard library.

The engine's own signer (libcurl) signs S3 reads but cannot sign these: for every other
service AWS signs the path encoded a second time, and libcurl 8.6 signs it as sent.
tests/test_sigv4.py holds this one to botocore's signatures.

Properties: `rest.signing-name` (default "execute-api"), `rest.signing-region` or
`client.region`, and `client.access-key-id` / `client.secret-access-key` /
`client.session-token`. A key or region not given is the one opteryx-core reads S3 with.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC
from datetime import datetime
from urllib.parse import parse_qsl
from urllib.parse import quote
from urllib.parse import urlsplit

from requests.adapters import HTTPAdapter

from opteryx_iceberg.egress import PinnedHTTPSAdapter

# What a client or proxy may change in transit, and the bearer token a signature replaces.
_UNSIGNED_HEADERS = frozenset(
    {
        "authorization",
        "connection",
        "expect",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "user-agent",
        "x-amzn-trace-id",
    }
)
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _host(parts) -> str:
    """The Host header the HTTP client sends for these URL parts."""
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    if parts.port in (None, _DEFAULT_PORTS.get(parts.scheme)):
        return host
    return f"{host}:{parts.port}"


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def signed_headers(
    method: str,
    url: str,
    headers,
    body: bytes | None,
    service: str,
    region: str,
    key,
    now: datetime,
) -> dict:
    """The headers to add to a request so that AWS accepts it as `key`'s: an (access key id,
    secret access key, session token or None) triple. `now` is in UTC."""
    access_key, secret_key, token = key
    parts = urlsplit(url)
    timestamp = now.strftime("%Y%m%dT%H%M%SZ")
    payload_hash = hashlib.sha256(body or b"").hexdigest()
    added = {"X-Amz-Date": timestamp}
    if token:
        added["X-Amz-Security-Token"] = token
    if not body:
        added["x-amz-content-sha256"] = payload_hash

    signed = {"host": _host(parts)}
    for name, value in {**headers, **added}.items():
        if name.lower() not in _UNSIGNED_HEADERS:
            signed[name.lower()] = " ".join(value.split())
    names = sorted(signed)
    query = sorted(
        (quote(name, safe=""), quote(value, safe=""))
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
    )
    canonical = "\n".join(
        [
            method,
            quote(parts.path or "/", safe="/~"),  # already encoded once: AWS signs it encoded twice
            "&".join(f"{name}={value}" for name, value in query),
            *(f"{name}:{signed[name]}" for name in names),
            "",
            ";".join(names),
            payload_hash,
        ]
    )
    scope = f"{timestamp[:8]}/{region}/{service}/aws4_request"
    signing_key = f"AWS4{secret_key}".encode()
    for part in scope.split("/"):
        signing_key = _hmac(signing_key, part)
    canonical_hash = hashlib.sha256(canonical.encode()).hexdigest()
    signature = _hmac(
        signing_key, f"AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{canonical_hash}"
    ).hex()
    added["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={';'.join(names)}, Signature={signature}"
    )
    return added


def _now() -> datetime:
    return datetime.now(UTC)


class SigV4Adapter(HTTPAdapter):
    def __init__(self, properties: dict):
        super().__init__()
        unsupported = sorted({"botocore_session", "client.profile-name"} & set(properties))
        if unsupported:
            raise ValueError(
                f"opteryx-iceberg: {unsupported} are not supported. Set AWS_PROFILE, or give "
                "'client.access-key-id' and 'client.secret-access-key'."
            )
        self._service = properties.get("rest.signing-name", "execute-api")
        self._region = properties.get("rest.signing-region") or properties.get("client.region")
        self._key = None
        if access_key := properties.get("client.access-key-id"):
            self._key = (
                access_key,
                properties["client.secret-access-key"],
                properties.get("client.session-token"),
            )
        if self._key is None or self._region is None:
            from opteryx_iceberg.fileio import _filesystem

            filesystem = _filesystem("s3")
            self._credentials = filesystem.credentials
            self._region = self._region or filesystem.region

    def add_headers(self, request, **kwargs) -> None:
        # changes in transit, so it cannot be part of what is signed
        request.headers.pop("connection", None)
        body = request.body.encode() if isinstance(request.body, str) else request.body
        signed = signed_headers(
            request.method,
            request.url,
            request.headers,
            body,
            self._service,
            self._region,
            self._key or self._credentials.frozen(),  # the engine renews a temporary key
            _now(),
        )
        if "Authorization" in request.headers:  # a bearer token makes way for the signature
            request.headers["Original-Authorization"] = request.headers["Authorization"]
        request.headers.update(signed)


class PinnedSigV4Adapter(SigV4Adapter, PinnedHTTPSAdapter):
    """For a tenant's catalog: signs, and connects as opteryx_iceberg.egress has it."""
