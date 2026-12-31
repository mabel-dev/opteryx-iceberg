#!/usr/bin/env bash
# Checks with Spark that DELETE, UPDATE and MERGE leave a table with version 2 position
# deletes as Spark expects it: Spark writes the tables, Opteryx changes them, Spark reads
# them and deletes more, Opteryx reads that. For before a release; not part of the tests.
# Needs Docker Desktop or Colima (set DOCKER_HOST) able to mount the work directory, and
# opteryx-core built beside this repository (or OPTERYX_CORE_ROOT). Downloads the image
# (about 800 MB) and jar (48 MB) below, and leaves both for the next run.
#
#   scripts/spark_row_changes/run.sh <work directory>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CORE="$(cd "${OPTERYX_CORE_ROOT:-$ROOT/../opteryx-core}" && pwd)"
WORK="$(mkdir -p "$1" && cd "$1" && pwd)"

export SPARK_IMAGE=apache/spark:4.1.4-java17
JAR=iceberg-spark-runtime-4.1_2.13-1.12.0.jar
URL="https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-spark-runtime-4.1_2.13/1.12.0/$JAR"

[ -f "$WORK/$JAR" ] || curl -sSf -o "$WORK/$JAR" "$URL"
echo "$(curl -sSf "$URL.sha1")  $WORK/$JAR" | shasum -c -
docker image inspect "$SPARK_IMAGE" > /dev/null 2>&1 || docker pull "$SPARK_IMAGE"

export WORK ICEBERG_JAR="$WORK/$JAR" OPTERYX_CORE_ROOT="$CORE"
PYTHONPATH="$CORE:$ROOT:$ROOT/tests" python -m pytest -p no:cacheprovider --rootdir="$HERE" \
    --basetemp="$WORK/tables" -s -q --tb=short "$HERE/check.py"
