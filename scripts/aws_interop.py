"""Reads Iceberg tables from AWS Glue and Amazon S3 Tables, as written by Athena and DuckDB.

Run in this order, all in us-east-1:

  identities ADMIN_PROFILE   make a writer and a reader IAM user, limited to the resources below
  create                     make the resources and tables, and record the rows their writer reads
  read                       read the tables with Opteryx and compare
  save                       optional: rebuild tests/fixtures/aws_glue.tar.gz from the Glue tables
  destroy                    delete what `create` made
  forget ADMIN_PROFILE       delete the two users, their keys and the local folder

The two users' keys go to ~/.aws/opteryx-interop/credentials and are never printed.
`create` stops if a resource already exists, and `destroy` deletes only what it recorded.
"""

import io
import json
import os
import pathlib
import shutil
import sys
import tarfile
import time
import zlib

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
NAME = "opteryx-interop"
DATABASE = "opteryx_interop"
HOME = pathlib.Path.home() / ".aws" / NAME
KEYS = HOME / "credentials"
CREATED = HOME / "created.json"
ROWS = HOME / "rows.json"
WRITER, READER = f"{NAME}-write", f"{NAME}-read"

# what each table should do: "read" as its writer reads it, or "refused"
EXPECTED = {
    "glue.plain": "read",
    "glue.deleted": "read",
    "glue.updated": "read",
    "glue.compacted": "read",
    "glue.vectors": "read",
    "s3tables.plain": "read",
    "s3tables.deleted": "read",
    "s3tables.vectors": "read",
}
QUERIES = [
    "SELECT id, grp, name FROM {}",
    "SELECT COUNT(*) FROM {}",
    "SELECT MIN(id), MAX(id), COUNT(name) FROM {}",
    "SELECT grp, COUNT(*) FROM {} GROUP BY grp",
    "SELECT id, name FROM {} WHERE id BETWEEN 900 AND 1100",
]


def policies(account):
    bucket = f"arn:aws:s3:::{NAME}-{account}"
    glue = f"arn:aws:glue:{REGION}:{account}"
    tables = f"arn:aws:s3tables:{REGION}:{account}:bucket/{NAME}"
    database = [f"{glue}:catalog", f"{glue}:database/{DATABASE}", f"{glue}:table/{DATABASE}/*"]

    def allow(actions, resources):
        return {"Effect": "Allow", "Action": actions, "Resource": resources}

    write = [
        allow("s3:*", [bucket, f"{bucket}/*"]),
        allow("s3tables:*", [tables, f"{tables}/*"]),
        allow("athena:*", f"arn:aws:athena:{REGION}:{account}:workgroup/{NAME}"),
        allow(
            [
                "glue:GetCatalog",
                "glue:GetDatabase",
                "glue:GetDatabases",
                "glue:CreateDatabase",
                "glue:DeleteDatabase",
                "glue:GetTable",
                "glue:GetTables",
                "glue:CreateTable",
                "glue:UpdateTable",
                "glue:DeleteTable",
            ],
            # DeleteDatabase is also checked against the database's functions
            [*database, f"{glue}:userDefinedFunction/{DATABASE}/*"],
        ),
        allow("glue:GetDatabase", f"{glue}:database/default"),  # Athena looks it up
    ]
    read = [
        allow("s3:GetObject", f"{bucket}/*"),
        allow(
            [
                "glue:GetCatalog",
                "glue:GetDatabase",
                "glue:GetDatabases",
                "glue:GetTable",
                "glue:GetTables",
            ],
            database,
        ),
        allow(
            [
                "s3tables:GetTableBucket",
                "s3tables:GetNamespace",
                "s3tables:ListNamespaces",
                "s3tables:ListTables",
            ],
            tables,
        ),
        allow(
            ["s3tables:GetTable", "s3tables:GetTableMetadataLocation", "s3tables:GetTableData"],
            f"{tables}/table/*",
        ),
    ]
    return {WRITER: write, READER: read}


def session(profile):
    return boto3.Session(profile_name=profile, region_name=REGION)


def account_of(aws):
    return aws.client("sts").get_caller_identity()["Account"]


def identities(admin):
    if HOME.exists():
        raise SystemExit(f"{HOME} exists: run `forget` first.")
    aws = session(admin)
    account = account_of(aws)
    if input(f"Make IAM users {WRITER} and {READER} in account {account}? (yes) ") != "yes":
        raise SystemExit("Nothing made.")
    iam = aws.client("iam")
    HOME.mkdir(mode=0o700, parents=True)
    KEYS.touch(mode=0o600)
    for user, statements in policies(account).items():
        iam.create_user(UserName=user)
        document = json.dumps({"Version": "2012-10-17", "Statement": statements})
        iam.put_user_policy(UserName=user, PolicyName=NAME, PolicyDocument=document)
        key = iam.create_access_key(UserName=user)["AccessKey"]
        with KEYS.open("a") as file:
            file.write(
                f"[{user}]\naws_access_key_id = {key['AccessKeyId']}\n"
                f"aws_secret_access_key = {key['SecretAccessKey']}\n"
            )
        print(f"made {user}")


def forget(admin):
    if CREATED.exists():
        raise SystemExit("The AWS resources are still there: run `destroy` first.")
    aws = session(admin)
    account = account_of(aws)
    if input(f"Delete IAM users {WRITER} and {READER} in account {account}? (yes) ") != "yes":
        raise SystemExit("Nothing deleted.")
    iam = aws.client("iam")
    for user in (WRITER, READER):
        try:
            for key in iam.list_access_keys(UserName=user)["AccessKeyMetadata"]:
                iam.delete_access_key(UserName=user, AccessKeyId=key["AccessKeyId"])
            for policy in iam.list_user_policies(UserName=user)["PolicyNames"]:
                iam.delete_user_policy(UserName=user, PolicyName=policy)
            iam.delete_user(UserName=user)
            print(f"deleted {user}")
        except iam.exceptions.NoSuchEntityException:
            print(f"{user} was not there")
    if HOME.exists():
        shutil.rmtree(HOME)


def use(profile):
    """Every AWS client in this process signs in as `profile`, from our file alone."""
    for name in [n for n in os.environ if n.startswith("AWS_")]:
        del os.environ[name]
    os.environ.update(
        AWS_SHARED_CREDENTIALS_FILE=str(KEYS),
        AWS_CONFIG_FILE=os.devnull,
        AWS_PROFILE=profile,
        AWS_REGION=REGION,
        AWS_EC2_METADATA_DISABLED="true",
    )
    return session(profile)


def athena(aws, sql):
    client = aws.client("athena")
    query = client.start_query_execution(
        QueryString=sql, QueryExecutionContext={"Database": DATABASE}, WorkGroup=NAME
    )["QueryExecutionId"]
    while True:
        status = client.get_query_execution(QueryExecutionId=query)["QueryExecution"]["Status"]
        if status["State"] == "SUCCEEDED":
            break
        if status["State"] in ("FAILED", "CANCELLED"):
            raise SystemExit(f"Athena: {status.get('StateChangeReason')}\n{sql}")
        time.sleep(1)
    rows = []
    for page in client.get_paginator("get_query_results").paginate(QueryExecutionId=query):
        rows += [
            [cell.get("VarCharValue") for cell in row["Data"]] for row in page["ResultSet"]["Rows"]
        ]
    return rows[1:]  # the first row of a SELECT is its column names


def duck(aws, warehouse, endpoint):
    import duckdb

    keys = aws.get_credentials().get_frozen_credentials()
    connection = duckdb.connect(config={"autoinstall_known_extensions": "false"})
    connection.execute("LOAD httpfs; LOAD iceberg")
    connection.execute(
        f"CREATE SECRET aws (TYPE s3, KEY_ID '{keys.access_key}', SECRET '{keys.secret_key}', "
        f"REGION '{REGION}')"
    )
    connection.execute(
        f"ATTACH '{warehouse}' AS lake (TYPE iceberg, ENDPOINT_TYPE {endpoint}, SECRET aws)"
    )
    return connection


def create():
    if CREATED.exists():
        raise SystemExit("Already created: run `destroy` first.")
    aws = use(WRITER)
    account = account_of(aws)
    bucket = f"{NAME}-{account}"
    created, rows = [], {}

    def made(kind, name):
        created.append([kind, name])
        CREATED.write_text(json.dumps(created))
        print("made", kind, name, flush=True)

    s3 = aws.client("s3")
    try:
        s3.head_bucket(Bucket=bucket)
        raise SystemExit(f"Bucket {bucket} exists already.")
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
    s3.create_bucket(Bucket=bucket)
    made("bucket", bucket)
    aws.client("glue").create_database(DatabaseInput={"Name": DATABASE})
    made("database", DATABASE)
    aws.client("athena").create_work_group(
        Name=NAME,
        Configuration={
            "ResultConfiguration": {"OutputLocation": f"s3://{bucket}/athena/"},
            "EnforceWorkGroupConfiguration": True,
            "BytesScannedCutoffPerQuery": 100_000_000,
        },
    )
    made("workgroup", NAME)
    s3tables = aws.client("s3tables")
    arn = s3tables.create_table_bucket(name=NAME)["arn"]
    made("table bucket", arn)

    for table, partitioned, changes in (
        ("plain", "", []),
        ("deleted", "", ["DELETE FROM {} WHERE id % 7 = 0"]),
        ("updated", "PARTITIONED BY (grp)", ["UPDATE {} SET name = 'u' WHERE id % 13 = 0"]),
        (
            "compacted",
            "",
            ["DELETE FROM {} WHERE id % 7 = 0", "OPTIMIZE {} REWRITE DATA USING BIN_PACK"],
        ),
    ):
        athena(
            aws,
            f"CREATE TABLE {table} (id bigint, grp int, name string) {partitioned} "
            f"LOCATION 's3://{bucket}/{table}/' TBLPROPERTIES "
            "('table_type'='ICEBERG', 'optimize_rewrite_delete_file_threshold'='1')",
        )
        for start in (0, 2000):
            athena(
                aws,
                f"INSERT INTO {table} SELECT n, CAST(n % 5 AS integer), "
                "IF(n % 11 = 0, NULL, 'n' || CAST(n AS varchar)) "
                f"FROM UNNEST(sequence({start}, {start + 1999})) AS s(n)",
            )
        for change in changes:
            athena(aws, change.format(table))
        rows[f"glue.{table}"] = [
            [int(i), int(g), n] for i, g, n in athena(aws, f"SELECT id, grp, name FROM {table}")
        ]
        print("wrote", f"glue.{table}", len(rows[f"glue.{table}"]), "rows", flush=True)

    s3tables.create_namespace(tableBucketARN=arn, namespace=[DATABASE])
    glue, tables = duck(aws, account, "glue"), duck(aws, arn, "s3_tables")
    for catalog, connection, table, version in (
        ("glue", glue, "vectors", 3),
        ("s3tables", tables, "plain", 2),
        ("s3tables", tables, "deleted", 2),
        ("s3tables", tables, "vectors", 3),
    ):
        name = f"lake.{DATABASE}.{table}"
        location = f", 'location'='s3://{bucket}/{table}'" if catalog == "glue" else ""
        connection.execute(
            f"CREATE TABLE {name} (id BIGINT, grp INTEGER, name VARCHAR) "
            f"WITH ('format-version'='{version}'{location})"
        )
        if catalog == "s3tables":  # its compaction would apply the deletes this is testing
            s3tables.put_table_maintenance_configuration(
                tableBucketARN=arn,
                namespace=DATABASE,
                name=table,
                type="icebergCompaction",
                value={"status": "disabled"},
            )
        for start in (0, 2000):
            connection.execute(
                f"INSERT INTO {name} SELECT i, (i % 5)::INTEGER, "
                f"CASE WHEN i % 11 <> 0 THEN 'n' || i END FROM range({start}, {start + 2000}) r(i)"
            )
        if table != "plain":
            connection.execute(f"DELETE FROM {name} WHERE id % 7 = 0")
        found = connection.execute(f"SELECT id, grp, name FROM {name}").fetchall()
        rows[f"{catalog}.{table}"] = [list(row) for row in found]
        print("wrote", f"{catalog}.{table}", len(found), "rows", flush=True)
    assert set(rows) == set(EXPECTED)
    ROWS.write_text(json.dumps(rows))


def served(properties, table):
    """What the catalog hands out with a table: names only, as the values can be keys."""
    import requests

    from opteryx_iceberg.rest import RestCatalog

    seen = []

    class Watched(requests.Session):
        def request(self, *args, **kwargs):
            response = super().request(*args, **kwargs)
            seen.append(response)
            return response

    original, requests.Session = requests.Session, Watched
    try:
        RestCatalog(properties, tenant=False).load_table((DATABASE, table))
    finally:
        requests.Session = original
    answer = seen[-1].json()
    print("  config:", sorted(answer.get("config") or {}))
    print(
        "  storage-credentials:",
        [sorted(c["config"]) for c in answer.get("storage-credentials") or ()],
    )


def read():
    import duckdb
    import opteryx
    from opteryx.connectors import register_workspace
    from opteryx.connectors.opteryx_connector import OpteryxConnector

    from opteryx_iceberg import UnrestrictedIcebergMetastore

    aws = use(READER)
    account = account_of(aws)
    warehouses = {
        "glue": account,
        "s3tables": f"arn:aws:s3tables:{REGION}:{account}:bucket/{NAME}",
    }
    for service, warehouse in warehouses.items():
        properties = {
            "uri": f"https://{service}.{REGION}.amazonaws.com/iceberg",
            "warehouse": warehouse,
            "rest.sigv4-enabled": "true",
            "rest.signing-name": service,
            "rest.signing-region": REGION,
        }
        register_workspace(
            f"aws_{service}",
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="rest",
            **properties,
        )
        print(service, "serves:")
        try:
            served(properties, "plain")
        except Exception as error:  # noqa: BLE001 - reported; the reads below meet it too
            print("  failed:", type(error).__name__, error)

    def run(sql):
        rows = []
        for morsel in opteryx.session(user="tests").execute_to_morsels(sql):
            columns = (morsel.column(c).to_pylist() for c in morsel.column_names)
            rows += zip(*columns, strict=True)
        return sorted(map(repr, rows))

    failed = False
    for table, expected in EXPECTED.items():
        rows = json.loads(ROWS.read_text())[table]
        truth = duckdb.connect()
        truth.execute("CREATE TABLE t (id BIGINT, grp INTEGER, name VARCHAR)")
        truth.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)
        service, _, name = table.partition(".")
        results, reasons = set(), set()
        for query in QUERIES:
            want = sorted(map(repr, truth.execute(query.format("t")).fetchall()))
            try:
                got = run(query.format(f"aws_{service}.{DATABASE}.{name}"))
            except Exception as error:  # noqa: BLE001 - any failure is a result here
                deletes = "merge-on-read" in str(error)
                results.add("refused" if deletes else "ERROR")
                reasons.add(f"{type(error).__name__}: {error}")
            else:
                results.add("read" if got == want else "WRONG ANSWER")
        failed |= results != {expected}
        print(f"{table:20} {', '.join(sorted(results)):14} expected {expected}")
        for reason in sorted(reasons):
            print("   ", reason[:500])
    sys.exit(failed)


def varint(data, at):
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at, shift = at + 1, shift + 7
        if byte < 0x80:
            return (value >> 1) ^ -(value & 1), at


def as_varint(value):
    value, out = value << 1, bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def edit_avro(data, edit):
    """The deflate Avro file `data`, with `edit` applied to each block's records."""
    assert b"avro.codec\x0edeflate" in data[:8000]
    sync = data[-16:]
    at = data.index(sync) + 16
    out = bytearray(data[:at])
    while at < len(data):
        count, at = varint(data, at)
        size, at = varint(data, at)
        packer = zlib.compressobj(wbits=-15)
        block = packer.compress(edit(zlib.decompress(data[at : at + size], -15))) + packer.flush()
        out += as_varint(count) + as_varint(len(block)) + block + sync
        at += size + 16
    return bytes(out)


def edit_position_deletes(data, edit):
    """The Parquet position delete file `data`, with `edit` applied to each path in it."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data))
    paths = [edit(path.encode()).decode() for path in table["file_path"].to_pylist()]
    column = table.schema.get_field_index("file_path")
    field = table.schema.field(column)
    out = io.BytesIO()
    pq.write_table(table.set_column(column, field, pa.array(paths, field.type)), out, compression="zstd")
    return out.getvalue()


def is_position_deletes(data):
    import pyarrow.parquet as pq

    return data[:4] == b"PAR1" and pq.read_schema(io.BytesIO(data)).names[:2] == ["file_path", "pos"]


def save():
    """The Glue tables' files and rows, for the offline tests. The account number in every path
    becomes zeros, and each manifest's recorded length follows its new size. S3 Tables does not
    let its files be listed, so its tables are not saved."""
    aws = use(WRITER)
    account = account_of(aws)
    bucket, hidden = f"{NAME}-{account}", f"{NAME}-{'0' * len(account)}"
    client = aws.client("s3")
    files, tables = {}, {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for key in (item["Key"] for item in page.get("Contents", ())):
            if not key.startswith("athena/"):
                files[key] = client.get_object(Bucket=bucket, Key=key)["Body"].read()

    def hide(data):
        return data.replace(bucket.encode(), hidden.encode())

    def is_list(key):
        return "/snap-" in key

    lengths = {}
    for key in sorted(files, key=is_list):  # each manifest before the lists that hold its length

        def lengthen(records):
            for path, length in lengths.items():
                found = records.find(path)
                if found >= 0:
                    _, end = varint(records, found + len(path))
                    records = records[: found + len(path)] + as_varint(length) + records[end:]
            return records

        if key.endswith(".avro"):
            files[key] = edit_avro(files[key], lambda records: lengthen(hide(records)))
            if not is_list(key):
                lengths[f"s3://{hidden}/{key}".encode()] = len(files[key])
        elif is_position_deletes(files[key]):
            files[key] = edit_position_deletes(files[key], hide)
        else:
            files[key] = hide(files[key])
        if key.endswith(".metadata.json"):  # numbered, so the last is the current one
            table = f"glue.{key.partition('/')[0]}"
            tables[table] = max(tables.get(table, ""), f"s3://{hidden}/{key}")

    rows = json.loads(ROWS.read_text())
    contents = {f"s3/{hidden}/{key}": data for key, data in files.items()}
    contents["tables.json"] = json.dumps(tables, indent=1).encode()
    for table in tables:
        named = [dict(zip(("id", "grp", "name"), row, strict=True)) for row in rows[table]]
        contents[f"rows/{table}.json"] = json.dumps(named).encode()
    assert not any(account.encode() in data for data in contents.values())
    path = pathlib.Path(__file__).parents[1] / "tests" / "fixtures" / "aws_glue.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in sorted(contents.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    print("saved", path, sorted(tables))


def destroy():
    if not CREATED.exists():
        raise SystemExit("Nothing recorded to delete.")
    aws = use(WRITER)
    created = json.loads(CREATED.read_text())
    while created:
        kind, name = created[-1]
        if kind == "table bucket":
            client = aws.client("s3tables")
            for page in client.get_paginator("list_tables").paginate(tableBucketARN=name):
                for table in page["tables"]:
                    client.delete_table(
                        tableBucketARN=name, namespace=table["namespace"][0], name=table["name"]
                    )
            for page in client.get_paginator("list_namespaces").paginate(tableBucketARN=name):
                for namespace in page["namespaces"]:
                    client.delete_namespace(
                        tableBucketARN=name, namespace=namespace["namespace"][0]
                    )
            client.delete_table_bucket(tableBucketARN=name)
        elif kind == "workgroup":
            aws.client("athena").delete_work_group(WorkGroup=name, RecursiveDeleteOption=True)
        elif kind == "database":
            client = aws.client("glue")
            for page in client.get_paginator("get_tables").paginate(DatabaseName=name):
                for table in page["TableList"]:
                    client.delete_table(DatabaseName=name, Name=table["Name"])
            client.delete_database(Name=name)
        elif kind == "bucket":
            client = aws.client("s3")
            for page in client.get_paginator("list_objects_v2").paginate(Bucket=name):
                for item in page.get("Contents", ()):
                    client.delete_object(Bucket=name, Key=item["Key"])
            client.delete_bucket(Bucket=name)
        print("deleted", kind, name, flush=True)
        created.pop()
        CREATED.write_text(json.dumps(created))
    CREATED.unlink()


if __name__ == "__main__":
    commands = {"create": create, "read": read, "save": save, "destroy": destroy}
    match sys.argv[1:]:
        case ["identities", admin]:
            identities(admin)
        case ["forget", admin]:
            forget(admin)
        case [command] if command in commands:
            commands[command]()
        case _:
            raise SystemExit(__doc__)
