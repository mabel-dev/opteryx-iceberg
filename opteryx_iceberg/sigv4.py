"""AWS request signing (SigV4) for an operator's REST catalog, with botocore.

Properties: `rest.signing-name` (default "execute-api"), `rest.signing-region` or
`client.region`, and `client.access-key-id` / `client.secret-access-key` /
`client.session-token`. Without a key, botocore finds the credentials as it always
does, under `client.profile-name` if given.
"""

from __future__ import annotations

import hashlib
from urllib.parse import parse_qsl
from urllib.parse import urlsplit

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from botocore.session import Session
from requests.adapters import HTTPAdapter

_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class SigV4Adapter(HTTPAdapter):
    def __init__(self, properties: dict):
        super().__init__()
        session = properties.get("botocore_session") or Session(
            profile=properties.get("client.profile-name")
        )
        if key := properties.get("client.access-key-id"):
            self._credentials = Credentials(
                key, properties["client.secret-access-key"], properties.get("client.session-token")
            )
        else:
            self._credentials = session.get_credentials()
        self._region = (
            properties.get("rest.signing-region")
            or properties.get("client.region")
            or session.get_config_variable("region")
        )
        self._service = properties.get("rest.signing-name", "execute-api")
        if self._credentials is None or self._region is None:
            raise ValueError(
                "opteryx-iceberg: 'rest.sigv4-enabled' needs AWS credentials and a region."
            )

    def add_headers(self, request, **kwargs) -> None:
        # changes in transit, so it cannot be part of what is signed
        request.headers.pop("connection", None)
        if not request.body:
            request.headers["x-amz-content-sha256"] = _EMPTY_SHA256
        signed = AWSRequest(
            method=request.method,
            url=request.url.partition("?")[0],
            params=dict(parse_qsl(urlsplit(request.url).query, keep_blank_values=True)),
            data=request.body,
            headers=dict(request.headers),
        )
        credentials = self._credentials.get_frozen_credentials()
        SigV4Auth(credentials, self._service, self._region).add_auth(signed)
        if "Authorization" in request.headers:  # a bearer token makes way for the signature
            request.headers["Original-Authorization"] = request.headers["Authorization"]
        request.headers.update(signed.headers)
