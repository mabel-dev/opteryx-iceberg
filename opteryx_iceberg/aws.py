"""A workspace's `aws` settings: the key a customer gives to read their AWS Glue or
Amazon S3 Tables catalog with (opteryx-core docs/HOSTED_AWS_ICEBERG_READS_DESIGN.md)."""

from __future__ import annotations

import re

_FIELDS = ("region", "access-key-id", "secret-access-key")
_ACCESS_KEY_ID = re.compile(r"[A-Za-z0-9]+")
# Each says who is asking; the signature does that here.
_OTHER_SIGN_INS = frozenset({"token", "credential", "scope", "oauth2-server-uri", "auth"})


def signing_service(properties: dict) -> str:
    """The AWS service to sign catalog requests for, or ValueError unless `properties` hold
    complete `aws` settings and `uri` is exactly that service's address in their region, so
    that a signed request can go nowhere else. The error quotes no value."""
    from opteryx.connectors.io_systems.workspace_s3_filesystem import COMMERCIAL_REGION

    aws = properties["aws"]
    if (
        not isinstance(aws, dict)
        or set(aws) != set(_FIELDS)
        or not all(isinstance(value, str) and value for value in aws.values())
    ):
        raise ValueError(
            f"opteryx-iceberg: 'aws' needs exactly {list(_FIELDS)}, each with a value."
        )
    if not COMMERCIAL_REGION.fullmatch(aws["region"]):
        raise ValueError(
            "opteryx-iceberg: the 'aws' region must be a commercial AWS region, such as us-east-1."
        )
    if not _ACCESS_KEY_ID.fullmatch(aws["access-key-id"]):
        raise ValueError("opteryx-iceberg: the 'aws' access-key-id is not an AWS access key ID.")
    if clash := sorted(_OTHER_SIGN_INS & set(properties)):
        raise ValueError(f"opteryx-iceberg: {clash} cannot be used together with 'aws'.")
    for service in ("glue", "s3tables"):
        if properties["uri"] == f"https://{service}.{aws['region']}.amazonaws.com/iceberg":
            return service
    raise ValueError(
        "opteryx-iceberg: with 'aws', the 'uri' must be https://glue.<region>.amazonaws.com/iceberg "
        "or https://s3tables.<region>.amazonaws.com/iceberg, for the region in 'aws'."
    )
