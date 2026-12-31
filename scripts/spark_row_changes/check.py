"""Row changes on Spark's tables, read back by Spark (run by run.sh, which says more).

Both engines use the REST catalog of tests/_v3_lake.py, over files on local disk. The
rows expected are worked out here in plain Python."""

import json
import os
import pathlib
import subprocess
from collections import Counter

import pytest
from _v3_lake import DELETED
from _v3_lake import check_lineage
from _v3_lake import entries
from _v3_lake import lake  # noqa: F401 - a fixture
from _v3_lake import manifests

WORK = pathlib.Path(os.environ["WORK"])
CATALOG = "spark.sql.catalog.lk"
CHANGES = {
    "delete": "DELETE FROM {t} WHERE id % 3 = 0",
    "update": "UPDATE {t} SET name = 'ox' WHERE id % 13 = 1 AND id < 1000",  # one data file
    "merge": (
        "MERGE INTO {t} AS t USING (SELECT * FROM (VALUES (7, 'back'), (8, 'gone'), (9, 'nine'), "
        "(5000, 'new')) AS v(id, name)) AS s ON t.id = s.id "
        "WHEN MATCHED AND s.name = 'gone' THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET name = s.name "
        "WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
    ),
    "empty": "DELETE FROM {t} WHERE id < 1000",  # all of one data file
}
# "file" writes a delete file per data file, "partition" one for all three
TABLES = {f"{change}_{g}": (change, g) for change in CHANGES for g in ("file", "partition")}
WRITTEN = {i: f"n{i}" for i in range(4000) if i % 7}


def changed(change):
    if change == "delete":
        return {i: name for i, name in WRITTEN.items() if i % 3}
    if change == "update":
        return {i: "ox" if i % 13 == 1 and i < 1000 else name for i, name in WRITTEN.items()}
    if change == "merge":
        rows = WRITTEN | {7: "back", 9: "nine", 5000: "new"}
        del rows[8]
        return rows
    return {i: name for i, name in WRITTEN.items() if i >= 1000}


def spark(step, statements, port):
    """Run `statements` in Spark; its output is kept in the work directory."""
    script = WORK / f"{step}.sql"
    script.write_text("".join(f"{statement};\n" for statement in statements))
    settings = {
        "spark.sql.extensions": "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        CATALOG: "org.apache.iceberg.spark.SparkCatalog",
        f"{CATALOG}.type": "rest",
        f"{CATALOG}.uri": f"http://host.docker.internal:{port}/api",
        f"{CATALOG}.warehouse": "w",
        f"{CATALOG}.io-impl": "org.apache.iceberg.hadoop.HadoopFileIO",
        f"{CATALOG}.cache-enabled": "false",
        f"{CATALOG}.rest-metrics-reporting-enabled": "false",
        "spark.ui.enabled": "false",
        # one task writes a table's deletes, so "partition" makes one delete file
        "spark.sql.shuffle.partitions": "1",
        "spark.sql.adaptive.enabled": "false",
    }
    command = ["docker", "run", "--rm", "-u", "0", "-v", f"{WORK}:{WORK}", "-w", "/tmp"]
    command += [os.environ["SPARK_IMAGE"], "/opt/spark/bin/spark-sql", "--master", "local[1]"]
    command += ["--driver-memory", "2g", "--jars", os.environ["ICEBERG_JAR"]]
    for name, value in settings.items():
        command += ["--conf", f"{name}={value}"]
    done = subprocess.run([*command, "-f", str(script)], capture_output=True, text=True, check=False)
    (WORK / f"{step}.log").write_text(done.stdout + done.stderr)
    # the exit status does not say that a statement failed; a missing namespace is only noted
    errors = done.stderr.replace("NoSuchObjectException", "")
    failed = done.returncode or "Exception" in errors or "Failed to load" in errors
    assert not failed, f"see {WORK / step}.log"


def save(step, table):
    return (
        f"INSERT OVERWRITE DIRECTORY 'file://{WORK}/rows/{step}/{table}' USING json "
        f"OPTIONS('ignoreNullFields'='false') SELECT id, name FROM lk.ns.{table}"
    )


def saved(step, table):
    files = (WORK / "rows" / step / table).glob("*.json")
    rows = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    return Counter((row["id"], row["name"]) for row in rows)


@pytest.fixture
def port(lake, monkeypatch):  # noqa: F811
    """The lake's port, with it made to suit the Java client."""
    answer = lake.service._table

    def with_location(table):
        # the Java client sees a commit only by this having changed
        status, body = answer(table)
        name = body["metadata"]["location"].rpartition("/")[2]
        if lake.service.backing.table_exists(("ns", name)):
            body["metadata-location"] = lake.table(name).metadata_location
        return status, body

    monkeypatch.setattr(lake.service, "_table", with_location)
    return lake.service.server.server_port


def test_spark_reads_what_opteryx_changed(lake, port):  # noqa: F811
    def ours(table):
        rows = Counter(lake.run(f"SELECT id, name FROM {{ws}}.ns.{table}"))
        assert lake.run(f"SELECT COUNT(*) FROM {{ws}}.ns.{table}") == [(rows.total(),)]
        return rows

    def delete_files(table):
        """How many live ones the table has, by format."""
        found = Counter()
        for manifest in manifests(lake.table(table))[0]:
            if manifest["content"] == 1:
                held = entries(lake.table(table), manifest)[0]
                found.update(e["data_file"]["file_format"] for e in held if e["status"] != DELETED)
        return found

    statements = []
    for table, (_, granularity) in TABLES.items():
        statements.append(
            f"CREATE TABLE lk.ns.{table} (id BIGINT, name STRING) USING iceberg TBLPROPERTIES ("
            "'format-version'='2', 'write.delete.mode'='merge-on-read', "
            f"'write.delete.granularity'='{granularity}')"
        )
        for start, end in ((0, 1000), (1000, 2500), (2500, 4000)):
            rows = f"SELECT id, concat('n', id) FROM range({start}, {end})"
            statements.append(f"INSERT INTO lk.ns.{table} {rows}")
        statements.append(f"DELETE FROM lk.ns.{table} WHERE id % 7 = 0")
    spark("1_write", statements, port)

    for table, (change, granularity) in TABLES.items():
        # what this is a check of, so make sure Spark wrote it
        assert delete_files(table) == {"PARQUET": 3 if granularity == "file" else 1}
        assert ours(table) == Counter(WRITTEN.items())
        lake.run(CHANGES[change].replace("{t}", f"{{ws}}.ns.{table}"))
        assert lake.table(table).metadata.format_version == 3
        assert ours(table) == Counter(changed(change).items())
        check_lineage(lake.table(table))

    spark("2_read", [save("2_read", table) for table in TABLES], port)
    different = []
    for table, (change, _) in TABLES.items():
        rows, expected = saved("2_read", table), Counter(changed(change).items())
        print(f"{table:18} Spark read {rows.total()} rows, expected {expected.total()}")
        if rows != expected:
            different.append(table)
    assert not different

    statements = [f"DELETE FROM lk.ns.{table} WHERE id % 5 = 2" for table in TABLES]
    spark("3_delete", statements + [save("3_delete", table) for table in TABLES], port)
    for table, (change, _) in TABLES.items():
        expected = Counter({(i, n): 1 for i, n in changed(change).items() if i % 5 != 2})
        if not saved("3_delete", table) == expected == ours(table):
            different.append(table)
    assert not different
    print("Spark and Opteryx agree after Spark's own delete")
