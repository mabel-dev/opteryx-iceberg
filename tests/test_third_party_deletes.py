"""Merge-on-read tables written by Spark, Flink, and Athena and DuckDB on AWS Glue, read through SQL.

The fixtures (scripts/third_party_deletes/generate.sh, scripts/aws_interop.py save) hold each table's files and the
rows the engine that wrote it reads back. The files are served by hadro, which checks
every request's signature, and the tables by a REST catalog of fixed answers. A table is
read as its writer reads it, or refused: never read with a deleted row in it.
"""

import datetime
import decimal
import json
import os
import pathlib
import tarfile
import threading
from collections import Counter
from collections import defaultdict
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

import opteryx
import pytest
from opteryx.connectors import register_workspace
from opteryx.connectors.io_systems.s3_filesystem import reset_credential_cache
from opteryx.connectors.opteryx_connector import OpteryxConnector
from test_remote_avro_orc_hadro import _AWS_VARS
from test_remote_avro_orc_hadro import ACCESS_KEY
from test_remote_avro_orc_hadro import SECRET_KEY
from test_remote_avro_orc_hadro import hadro

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import fileio

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
ARCHIVES = [FIXTURES / "third_party_deletes.tar.gz", FIXTURES / "aws_glue.tar.gz"]
WORKSPACE = "third_party"

READ = [
    "glue.compacted",
    "glue.plain",
    "glue.vectors",
    "spark.v2_cow",  # no delete files
    "spark.v2_rewritten",  # compacted since its deletes
    "spark.v3_bucket_file",
    "spark.v3_evolved",  # deletes under two partition specs
    "spark.v3_flat",
    "spark.v3_merge",
    "spark.v3_part",
    "spark.v3_rewritten",
]
REFUSED = {
    "glue.deleted": "merge-on-read delete files",
    "glue.updated": "merge-on-read delete files",
    "flink.v2_upsert_flat": "equality delete files",
    "flink.v2_upsert_part": "equality delete files",
    "flink.v3_upsert_flat": "equality delete files",
    "flink.v3_upsert_part": "equality delete files",
    "spark.v2_bucket_file": "merge-on-read delete files",
    "spark.v2_evolved": "merge-on-read delete files",
    "spark.v2_flat": "merge-on-read delete files",
    "spark.v2_merge": "merge-on-read delete files",
    "spark.v2_part": "merge-on-read delete files",
    # version 3 now, with a version 2 delete file still on one data file
    "spark.v3_upgraded": "merge-on-read delete files",
}


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("third_party")
    tables = {}
    for path in ARCHIVES:
        with tarfile.open(path) as archive:
            archive.extractall(root, filter="data")
        tables |= json.loads((root / "tables.json").read_text())
    (root / "tables.json").write_text(json.dumps(tables))

    class Catalog(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.partition("?")[0].split("/")
            if path[-1] == "config":
                answer = {"defaults": {}, "overrides": {}}
            else:
                location = tables[f"{path[-3]}.{path[-1]}"]
                metadata = (root / "s3" / location.removeprefix("s3://")).read_text()
                answer = {"metadata-location": location, "metadata": json.loads(metadata)}
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    catalog = ThreadingHTTPServer(("127.0.0.1", 0), Catalog)
    threading.Thread(target=catalog.serve_forever, args=(0.01,), daemon=True).start()
    config = hadro.Config(
        data=str(root / "s3"), access_key=ACCESS_KEY, secret_key=SECRET_KEY, refuse_presigned=True
    )
    with pytest.MonkeyPatch.context() as patch, hadro.Server(config=config, port=0) as server:
        for name in _AWS_VARS:
            patch.delenv(name, raising=False)
        patch.setenv("AWS_S3_ENDPOINT", server.endpoint)
        patch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
        patch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
        patch.setenv("AWS_REGION", "us-east-1")
        patch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        patch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.fspath(root / "absent"))
        patch.setattr(fileio, "_filesystems", {})
        reset_credential_cache()
        register_workspace(
            WORKSPACE,
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="rest",
            uri=f"http://127.0.0.1:{catalog.server_port}",
        )
        yield root
    reset_credential_cache()
    catalog.shutdown()
    catalog.server_close()


def _run(sql):
    rows = []
    for morsel in opteryx.session(user="tests").execute_to_morsels(sql):
        rows += zip(*(morsel.column(c).to_pylist() for c in morsel.column_names), strict=True)
    return rows


def _plain(value):
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, datetime.date):
        return value.isoformat()[:10]
    return value


def _same(sql, expected):
    assert Counter(tuple(map(_plain, r)) for r in _run(sql)) == Counter(expected), sql


def test_every_table_is_covered(lake):
    assert set(json.loads((lake / "tables.json").read_text())) == {*READ, *REFUSED}


@pytest.mark.parametrize("name", READ)
def test_read_as_its_writer_reads_it(lake, name):
    rows = json.loads((lake / "rows" / f"{name}.json").read_text())
    columns = ["id", "grp", "name", *([] if name.startswith("glue.") else ["v", "d", "amt"])]
    rows = [tuple(row.get(c) for c in columns) for row in rows]
    table = f"{WORKSPACE}.{name}"
    ids = sorted(r[0] for r in rows)

    _same(f"SELECT {', '.join(columns)} FROM {table}", rows)
    # answered from metadata where the engine can, so a delete it forgot would show
    _same(f"SELECT COUNT(*) FROM {table}", [(len(rows),)])
    _same(f"SELECT MIN(id), MAX(id) FROM {table}", [(ids[0], ids[-1])])
    _same(f"SELECT id FROM {table} ORDER BY id LIMIT 20", [(i,) for i in ids[:20]])
    _same(f"SELECT id FROM {table} WHERE id BETWEEN 900 AND 1100", [(i,) for i in ids if 900 <= i <= 1100])
    _same(f"SELECT COUNT(*) FROM {table} WHERE name IS NULL", [(sum(r[2] is None for r in rows),)])
    groups = defaultdict(int)
    for row in rows:
        groups[row[1]] += 1
    _same(f"SELECT grp, COUNT(*) FROM {table} GROUP BY grp", list(groups.items()))


@pytest.mark.parametrize("name", REFUSED)
@pytest.mark.parametrize("what", ["*", "COUNT(*)"])
def test_refused_with_the_reason(lake, name, what):
    with pytest.raises(Exception, match=REFUSED[name]):
        _run(f"SELECT {what} FROM {WORKSPACE}.{name}")
