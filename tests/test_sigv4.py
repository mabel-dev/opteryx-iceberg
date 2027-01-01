"""opteryx_iceberg.sigv4 against botocore's signer, which is installed for the tests only."""

import datetime
from unittest.mock import patch
from urllib.parse import parse_qsl
from urllib.parse import quote
from urllib.parse import urlsplit

import pytest
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

from opteryx_iceberg import fileio
from opteryx_iceberg import sigv4
from opteryx_iceberg.sigv4 import SigV4Adapter
from opteryx_iceberg.sigv4 import signed_headers

NOW = datetime.datetime(2026, 12, 31, 23, 59, 59, tzinfo=datetime.UTC)
ARN = quote("arn:aws:s3tables:eu-west-1:111122223333:bucket/demo", safe="")
S3_TABLES = "https://s3tables.eu-west-1.amazonaws.com/iceberg/v1"
GLUE = "https://glue.eu-west-1.amazonaws.com/iceberg/v1"
KEY = {"client.access-key-id": "AKIDEXAMPLE", "client.secret-access-key": "a/secret+key"}


def botocore_headers(method, url, headers, body, service, region, key):
    request = AWSRequest(
        method=method,
        url=url.partition("?")[0],
        params=parse_qsl(urlsplit(url).query, keep_blank_values=True),
        data=body,
        headers=headers,
    )
    with patch("botocore.auth.get_current_datetime", return_value=NOW):
        SigV4Auth(Credentials(*key), service, region).add_auth(request)
    return request.headers


@pytest.mark.parametrize("token", [None, "a/session+token=="])
@pytest.mark.parametrize(
    ("service", "method", "url", "body"),
    [
        ("s3tables", "GET", f"{S3_TABLES}/config?warehouse={ARN}", None),
        ("s3tables", "GET", f"{S3_TABLES}/{ARN}/namespaces", None),
        ("s3tables", "HEAD", f"{S3_TABLES}/{ARN}/namespaces/a%1Fb/tables/t%20%C3%A9~x", None),
        (
            "glue",
            "GET",
            f"{GLUE}/catalogs/:/namespaces?parent=&pageToken=a%2Bb%2F%3D+c&A=1&a=2",
            None,
        ),
        ("glue", "GET", f"{GLUE}/catalogs/1%3As3tablescatalog%2Fdemo/namespaces?x=2&x=1", None),
        ("glue", "POST", f"{GLUE}/catalogs/:/namespaces/db/tables/t", b'{"a": "\xc3\xa9"}'),
        ("execute-api", "GET", "http://localhost:9000/_iceberg/v1/config", None),
        ("execute-api", "GET", "https://example.com:443", None),
        ("execute-api", "GET", "http://[::1]:8181/v1/config", None),
    ],
)
def test_signs_as_botocore_does(service, method, url, body, token):
    key = ("AKIDEXAMPLE", "a/secret+key", token)
    headers = {
        "Accept": "*/*",
        "User-Agent": "not signed",
        "X-Iceberg-Access-Delegation": "  vended-credentials,   remote-signing ",
    }
    ours = signed_headers(method, url, headers, body, service, "eu-west-1", key, NOW)
    sent = {**headers, **{k: v for k, v in ours.items() if k == "x-amz-content-sha256"}}
    theirs = botocore_headers(method, url, sent, body, service, "eu-west-1", key)
    assert ours["Authorization"] == theirs["Authorization"]
    assert ours["X-Amz-Date"] == theirs["X-Amz-Date"]
    assert ours.get("X-Amz-Security-Token") == theirs.get("X-Amz-Security-Token") == token


def sent(properties, **request):
    prepared = requests.Request("GET", f"{GLUE}/config", **request).prepare()
    with patch.object(sigv4, "_now", return_value=NOW):
        SigV4Adapter(properties).add_headers(prepared)
    return prepared.headers


def test_a_bearer_token_makes_way_for_the_signature():
    headers = sent(
        {"rest.signing-region": "eu-west-1", **KEY}, headers={"Authorization": "Bearer t"}
    )
    assert headers["Original-Authorization"] == "Bearer t"
    assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "authorization" not in headers["Authorization"].partition("SignedHeaders=")[2]


class EngineS3:
    region = "ap-south-1"

    class credentials:
        keys = iter([("FIRST", "s", None), ("SECOND", "s", "token")])

        @classmethod
        def frozen(cls):
            return next(cls.keys)


def test_without_a_key_it_signs_as_the_engine_reads_and_follows_a_renewed_key():
    prepared = requests.Request("GET", f"{GLUE}/config").prepare()
    with patch.dict(fileio._filesystems, {"s3": EngineS3}):
        adapter = SigV4Adapter({"rest.signing-name": "glue"})
    adapter.add_headers(prepared)
    assert "Credential=FIRST/" in prepared.headers["Authorization"]
    assert "/ap-south-1/glue/aws4_request" in prepared.headers["Authorization"]
    adapter.add_headers(prepared)
    assert "Credential=SECOND/" in prepared.headers["Authorization"]
    assert prepared.headers["X-Amz-Security-Token"] == "token"


def test_a_given_key_and_region_never_reach_the_engines():
    with patch.object(fileio, "_filesystem", side_effect=AssertionError("looked for a credential")):
        headers = sent({"client.region": "eu-west-1", **KEY})
    assert "Credential=AKIDEXAMPLE/20261231/eu-west-1/execute-api/" in headers["Authorization"]


@pytest.mark.parametrize("name", ["client.profile-name", "botocore_session"])
def test_a_setting_only_botocore_understood_is_refused(name):
    with pytest.raises(ValueError, match=f"{name}.*AWS_PROFILE"):
        SigV4Adapter({name: "x", **KEY})
