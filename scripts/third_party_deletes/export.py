"""The lake's files, catalog and rows as tests/fixtures/third_party_deletes.tar.gz."""

import json
import os
import pathlib
import sqlite3
import sys
import tarfile

import boto3
from botocore.config import Config

work, target = map(pathlib.Path, sys.argv[1:])
out = work / "fixture"
s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["S3_ENDPOINT"],
    aws_access_key_id="interop",
    aws_secret_access_key=(work / "key").read_text().strip(),
    region_name="us-east-1",
    config=Config(s3={"addressing_style": "path"}),
)
for page in s3.get_paginator("list_objects_v2").paginate(Bucket="interop", Prefix="lake/"):
    for item in page["Contents"]:
        path = out / "s3" / "interop" / item["Key"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(s3.get_object(Bucket="interop", Key=item["Key"])["Body"].read())

query = "SELECT table_namespace || '.' || table_name, metadata_location FROM iceberg_tables"
tables = dict(sqlite3.connect(work / "lake.db").execute(query))
assert len(tables) == 18, sorted(tables)
(out / "tables.json").write_text(json.dumps(tables, indent=1, sort_keys=True))
(out / "rows").mkdir()
for name in tables:
    files = [
        f
        for f in sorted((work / f"rows_{name.partition('.')[0]}" / name).rglob("*"))
        if f.is_file() and not f.name.startswith((".", "_"))
    ]
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert rows, name
    (out / "rows" / f"{name}.json").write_text(json.dumps(rows))
with tarfile.open(target, "w:gz") as archive:
    for name in ("s3", "tables.json", "rows"):
        archive.add(out / name, name)
print(f"{len(tables)} tables -> {target}")
