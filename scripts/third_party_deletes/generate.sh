#!/usr/bin/env bash
# Rebuilds tests/fixtures/third_party_deletes.tar.gz: Iceberg tables with merge-on-read
# deletes written by Spark and Flink, and the rows each engine reads back from them.
# Needs Docker (or Colima; set DOCKER_HOST) able to mount this directory's work folder,
# and boto3. Downloads the images and jars below. The S3 key is made here and thrown away.
#
#   scripts/third_party_deletes/generate.sh <empty work directory>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mkdir -p "$1" && cd "$1" && pwd)"
[ -z "$(ls -A "$WORK")" ] || { echo "ERROR: $WORK is not empty" >&2; exit 1; }

SPARK=apache/spark:4.1.4-java17
FLINK=flink:2.2.2-java17
S3=chrislusf/seaweedfs:3.97
MAVEN=https://repo1.maven.org/maven2
JARS="org/apache/iceberg/iceberg-spark-runtime-4.1_2.13/1.12.0/iceberg-spark-runtime-4.1_2.13-1.12.0.jar
org/apache/iceberg/iceberg-flink-runtime-2.2/1.12.0/iceberg-flink-runtime-2.2-1.12.0.jar
org/apache/iceberg/iceberg-aws-bundle/1.12.0/iceberg-aws-bundle-1.12.0.jar
org/xerial/sqlite-jdbc/3.50.3.0/sqlite-jdbc-3.50.3.0.jar
org/apache/hadoop/hadoop-client-api/3.4.1/hadoop-client-api-3.4.1.jar
org/apache/hadoop/hadoop-client-runtime/3.4.1/hadoop-client-runtime-3.4.1.jar"

mkdir -p "$WORK"/{jars,rows_spark,rows_flink}
for jar in $JARS; do
    curl -sSf -o "$WORK/jars/$(basename "$jar")" "$MAVEN/$jar"
done
openssl rand -hex 20 > "$WORK/key"
KEY="$(cat "$WORK/key")"
cat > "$WORK/s3.json" <<JSON
{"identities": [{"name": "interop", "credentials": [{"accessKey": "interop", "secretKey": "$KEY"}],
  "actions": ["Admin", "Read", "Write", "List", "Tagging"]}]}
JSON
# SeaweedFS 3.97 stores the SDK's trailing checksum as part of the object, so none is sent
cat > "$WORK/env" <<ENV
AWS_ACCESS_KEY_ID=interop
AWS_SECRET_ACCESS_KEY=$KEY
AWS_REGION=us-east-1
AWS_REQUEST_CHECKSUM_CALCULATION=when_required
AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
ENV
python "$HERE/spark_sql.py" > "$WORK/spark.sql"
cp "$HERE/flink.sql" "$WORK/flink.sql"
chmod -R a+rwX "$WORK"

NET="iceberg-interop-$$"
trap 'docker rm -fv "$NET-s3" > /dev/null 2>&1; docker network rm "$NET" > /dev/null 2>&1' EXIT
docker network create "$NET" > /dev/null
docker run -d --name "$NET-s3" --network "$NET" --network-alias s3 -p 127.0.0.1::8333 \
    -v "$WORK/s3.json:/etc/seaweedfs/s3.json:ro" "$S3" \
    server -s3 -s3.port=8333 -s3.config=/etc/seaweedfs/s3.json -dir=/data > /dev/null
S3_ENDPOINT="http://$(docker port "$NET-s3" 8333/tcp | head -1)"
export S3_ENDPOINT
for attempt in $(seq 1 60); do
    curl -s -o /dev/null "$S3_ENDPOINT/" && break
    [ "$attempt" -lt 60 ] || { echo "ERROR: the S3 server did not start" >&2; exit 1; }
    sleep 1
done
python - "$WORK" <<'PY'
import os, pathlib, sys, time
import boto3
key = pathlib.Path(sys.argv[1], "key").read_text().strip()
s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"], aws_access_key_id="interop",
                  aws_secret_access_key=key, region_name="us-east-1")
for attempt in range(30):  # it answers before it can make a bucket
    try:
        s3.create_bucket(Bucket="interop")
        break
    except Exception:
        if attempt == 29:
            raise
        time.sleep(1)
PY

run() {
    docker run --rm --network "$NET" --env-file "$WORK/env" -v "$WORK:/work" "$@"
}
CATALOG=spark.sql.catalog.lk
run "$SPARK" bash -c "
    jars=\$(ls /work/jars/iceberg-spark* /work/jars/iceberg-aws* /work/jars/sqlite* | paste -sd, -)
    cd /tmp && /opt/spark/bin/spark-sql --master 'local[4]' --driver-memory 3g \
    --jars \$jars --driver-class-path \${jars//,/:} \
    --conf spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions \
    --conf $CATALOG=org.apache.iceberg.spark.SparkCatalog \
    --conf $CATALOG.catalog-impl=org.apache.iceberg.jdbc.JdbcCatalog \
    --conf $CATALOG.uri=jdbc:sqlite:/work/lake.db --conf $CATALOG.jdbc.schema-version=V1 \
    --conf $CATALOG.warehouse=s3://interop/lake \
    --conf $CATALOG.io-impl=org.apache.iceberg.aws.s3.S3FileIO \
    --conf $CATALOG.s3.endpoint=http://s3:8333 --conf $CATALOG.s3.path-style-access=true \
    --conf spark.sql.session.timeZone=UTC --conf spark.ui.enabled=false -f /work/spark.sql
" > "$WORK/spark.log" 2>&1 || { tail -40 "$WORK/spark.log" >&2; exit 1; }
run --entrypoint bash "$FLINK" -c "
    cp /work/jars/{iceberg-flink,iceberg-aws,hadoop,sqlite}* lib/
    bin/start-cluster.sh && sleep 6 && bin/sql-client.sh -f /work/flink.sql
" > "$WORK/flink.log" 2>&1
# neither client's exit status says that a statement failed
if grep -E '\[ERROR\]|CATALOG_NOT_FOUND|AnalysisException' "$WORK/spark.log" "$WORK/flink.log"; then exit 1; fi

python "$HERE/export.py" "$WORK" "$HERE/../../tests/fixtures/third_party_deletes.tar.gz"
