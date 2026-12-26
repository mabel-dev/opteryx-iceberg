"""opteryx_iceberg.metadata against pyiceberg's own reading of the same JSON, and
the adapter's commits and errors against what pyiceberg sends and raises."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pyiceberg import exceptions as theirs
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.schema import Schema as PyIcebergSchema
from pyiceberg.table.metadata import TableMetadataUtil

import opteryx_iceberg
from opteryx_iceberg import errors
from opteryx_iceberg.dataset import IcebergDataset
from opteryx_iceberg.metadata import DecimalType
from opteryx_iceberg.metadata import FixedType
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import PrimitiveType
from opteryx_iceberg.metadata import Table
from opteryx_iceberg.metadata import parse_type
from opteryx_iceberg.pyiceberg_catalog import PyIcebergCatalog
from opteryx_iceberg.pyiceberg_catalog import _translated
from opteryx_iceberg.writes import _create_updates

PRIMITIVES = [
    *("boolean", "int", "long", "float", "double", "date", "time", "timestamp", "timestamptz"),
    *("timestamp_ns", "timestamptz_ns", "string", "uuid", "binary", "decimal(9, 2)", "fixed[16]"),
]
NESTED = {
    "type": "struct",
    "fields": [
        {
            "id": 101,
            "name": "tags",
            "required": False,
            "type": {
                "type": "list",
                "element-id": 102,
                "element": "string",
                "element-required": True,
            },
        },
        {
            "id": 103,
            "name": "by",
            "required": True,
            "type": {
                "type": "map",
                "key-id": 104,
                "key": "string",
                "value-id": 105,
                "value": "decimal(38, 10)",
                "value-required": False,
            },
        },
    ],
}
SCHEMA = {
    "type": "struct",
    "schema-id": 0,
    "identifier-field-ids": [],
    "fields": [
        {"id": index, "name": f"c{index}", "type": name, "required": index == 1}
        for index, name in enumerate(PRIMITIVES, start=1)
    ]
    + [{"id": 100, "name": "nested", "type": NESTED, "required": False}],
}
NARROW = {**SCHEMA, "schema-id": 1, "fields": SCHEMA["fields"][:2]}


def _snapshot(snapshot_id, parent=None, **more):
    snapshot = {
        "snapshot-id": snapshot_id,
        "timestamp-ms": 1_700_000_000_000 + snapshot_id,
        "manifest-list": f"s3://b/t/metadata/{snapshot_id}.avro",
        "summary": {"operation": "append", "total-records": "5"},
        "schema-id": 0,
        **more,
    }
    return snapshot if parent is None else {**snapshot, "parent-snapshot-id": parent}


V2 = {
    "format-version": 2,
    "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c1",
    "location": "s3://b/t",
    "last-sequence-number": 2,
    "last-updated-ms": 1_700_000_000_002,
    "last-column-id": 105,
    "current-schema-id": 1,
    "schemas": [SCHEMA, NARROW],
    "default-spec-id": 0,
    "partition-specs": [{"spec-id": 0, "fields": []}],
    "last-partition-id": 999,
    "default-sort-order-id": 0,
    "sort-orders": [{"order-id": 0, "fields": []}],
    "properties": {"owner": "me"},
    "current-snapshot-id": 2,
    "snapshots": [
        _snapshot(1, **{"sequence-number": 1}),
        _snapshot(2, 1, **{"sequence-number": 2}),
    ],
    "refs": {"main": {"snapshot-id": 2, "type": "branch"}, "v1": {"snapshot-id": 1, "type": "tag"}},
}
# version 1 as its first writers left it: the singular schema and spec, no refs
V1 = {
    "format-version": 1,
    "table-uuid": V2["table-uuid"],
    "location": "s3://b/t",
    "last-updated-ms": 1_700_000_000_001,
    "last-column-id": 105,
    "schema": {key: value for key, value in NARROW.items() if key != "schema-id"},
    "partition-spec": [{"name": "c1", "transform": "identity", "source-id": 1, "field-id": 1000}],
    "current-snapshot-id": 1,
    "snapshots": [_snapshot(1)],
}
CASES = {
    "v1": V1,
    "v1-schemas": {**V1, "schemas": [SCHEMA, NARROW], "current-schema-id": 1, "schema": NARROW},
    "v2": V2,
    "v2-no-main-ref": {key: value for key, value in V2.items() if key != "refs"},
    "v2-empty": {**V2, "current-snapshot-id": -1, "snapshots": [], "refs": {}},
    "v2-partitioned-and-sorted": {
        **V2,
        "default-spec-id": 1,
        "partition-specs": [
            {"spec-id": 0, "fields": []},
            {
                "spec-id": 1,
                "fields": [
                    {
                        "name": "c2_bucket",
                        "transform": "bucket[16]",
                        "source-id": 2,
                        "field-id": 1000,
                    }
                ],
            },
        ],
        "default-sort-order-id": 3,
        "sort-orders": [
            {
                "order-id": 3,
                "fields": [
                    {
                        "transform": "identity",
                        "source-id": 2,
                        "direction": "desc",
                        "null-order": "nulls-last",
                    }
                ],
            }
        ],
    },
    "v3": {**V2, "format-version": 3, "next-row-id": 5},
}


@pytest.mark.parametrize("case", CASES)
def test_metadata_reads_as_pyiceberg_reads_it(case):
    json_ = copy.deepcopy(CASES[case])
    expected = TableMetadataUtil.parse_obj(copy.deepcopy(json_))
    ours = Metadata(json_)

    assert ours.location == expected.location
    assert ours.properties == expected.properties
    assert ours.current_snapshot_id == expected.current_snapshot_id
    assert ours.current_schema_id == expected.current_schema_id
    assert ours.default_spec_id == expected.default_spec_id
    assert ours.last_updated_ms == expected.last_updated_ms
    assert ours.default_sort_order_id == expected.default_sort_order_id
    assert [
        (s.spec_id, [(f.name, f.source_id, f.transform) for f in s.fields])
        for s in ours.partition_specs
    ] == [
        (s.spec_id, [(f.name, f.source_id, str(f.transform)) for f in s.fields])
        for s in expected.partition_specs
    ]
    assert [
        (o.order_id, [(f.source_id, f.transform, f.direction) for f in o.fields])
        for o in ours.sort_orders
        if o.fields
    ] == [
        (o.order_id, [(f.source_id, str(f.transform), f.direction.value) for f in o.fields])
        for o in expected.sort_orders
        if o.fields
    ]
    assert bool(ours.partition_spec()["fields"]) != expected.spec().is_unpartitioned()
    assert {n: (r.snapshot_id, r.kind) for n, r in ours.refs.items()} == {
        n: (r.snapshot_id, r.snapshot_ref_type.value) for n, r in expected.refs.items()
    }
    assert set(ours.schemas) == {schema.schema_id for schema in expected.schemas}
    for schema in expected.schemas:
        assert [
            (f.field_id, f.name, f.required) for f in ours.schemas[schema.schema_id].fields
        ] == [(f.field_id, f.name, f.required) for f in schema.fields]
    assert [
        (
            s.snapshot_id,
            s.parent_snapshot_id,
            s.sequence_number,
            s.timestamp_ms,
            s.manifest_list,
            s.schema_id,
        )
        for s in ours.snapshots()
    ] == [
        (
            s.snapshot_id,
            s.parent_snapshot_id,
            s.sequence_number or 0,
            s.timestamp_ms,
            s.manifest_list,
            s.schema_id,
        )
        for s in expected.snapshots
    ]
    for snapshot, other in zip(ours.snapshots(), expected.snapshots, strict=True):
        assert snapshot.summary == other.summary.model_dump(mode="json")


def test_every_type_is_read():
    for field, other in zip(
        Metadata(copy.deepcopy(V2)).schemas[0].fields,
        PyIcebergSchema.model_validate(SCHEMA).fields,
        strict=True,
    ):
        dumped = other.field_type.model_dump(mode="json", by_alias=True)
        assert field.field_type == parse_type(dumped)
    assert parse_type("decimal(9,2)") == DecimalType(9, 2)
    assert parse_type("fixed[16]") == FixedType(16)
    assert parse_type("a_later_type") == PrimitiveType("a_later_type")
    with pytest.raises(ValueError, match="'variant'"):
        parse_type({"type": "variant"})


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"format-version": 4}, NotImplementedError),
        ({"current-schema-id": 9}, ValueError),
        ({"default-spec-id": 9}, ValueError),
    ],
)
def test_metadata_that_cannot_be_read_right_is_refused(change, error):
    with pytest.raises(error, match=str(next(iter(change.values())))):
        Metadata({**V2, **change})


def test_a_current_snapshot_that_is_missing_is_not_an_empty_table():
    metadata = Metadata({**copy.deepcopy(V2), "current-snapshot-id": 404})
    with pytest.raises(ValueError, match="404"):
        metadata.current_snapshot()


def _dataset_with_field(field):
    """A table whose schema 0 holds `a`, and whose current schema 1 holds `field` too."""
    first = {"id": 1, "name": "a", "type": "long", "required": False}
    json_ = {
        "format-version": 3,
        "location": "file:///t",
        "schemas": [
            {"type": "struct", "schema-id": 0, "fields": [first]},
            {"type": "struct", "schema-id": 1, "fields": [first, field]},
        ],
        "current-schema-id": 1,
    }
    return IcebergDataset("n.t", Table(("n", "t"), Metadata(json_), {}, None), None)


DEFAULTED = {"id": 2, "name": "b", "type": "long", "required": False, "initial-default": 0}
STRUCT = {"type": "struct", "fields": [DEFAULTED]}
LIST = {"type": "list", "element-id": 4, "element": STRUCT, "element-required": False}


@pytest.mark.parametrize(
    "field",
    [
        DEFAULTED,
        {"id": 3, "name": "s", "type": STRUCT, "required": False},
        {"id": 3, "name": "s", "type": LIST, "required": False},
    ],
)
def test_a_column_added_with_a_default_is_refused_where_it_would_be_read(field):
    dataset = _dataset_with_field(field)
    with pytest.raises(NotImplementedError, match="default value yet .'b'."):
        dataset.schema()
    assert [column.name for column in dataset.schema(0).columns] == ["a"]


def test_a_column_with_no_value_for_older_rows_is_read():
    # `write-default` is for a writer; an `initial-default` of null is what a scan reads anyway
    field = {**DEFAULTED, "initial-default": None, "write-default": 7}
    assert len(_dataset_with_field(field).schema().columns) == 2


def test_a_tables_repr_has_no_credentials():
    table = Table(("n", "t"), Metadata(copy.deepcopy(V2)), {"credential": "id:hush"}, None)
    assert "hush" not in repr(table)


def test_a_staged_create_sends_what_pyiceberg_would(tmp_path):
    catalog = SqlCatalog("t", uri=f"sqlite:///{tmp_path}/c.db", warehouse=f"file://{tmp_path}/wh")
    catalog.create_namespace("n")
    schema = {**SCHEMA, "fields": SCHEMA["fields"][:9]}
    staged = PyIcebergCatalog(catalog).create_table(
        ("n", "t"), schema, {"format-version": "2"}, stage=True
    )
    transaction = catalog.create_table_transaction(
        ("n", "t"), PyIcebergSchema.model_validate(schema), properties={"format-version": "2"}
    )
    expected = [
        json.loads(update.model_dump_json(exclude={"last_column_id"}))
        for update in transaction._updates
    ]
    ours = _create_updates(staged.metadata)
    for update in (*expected, *ours):
        update.pop("uuid", None)  # each staging has its own
        update.pop("last-column-id", None)
    assert ours == expected


@pytest.mark.parametrize(
    ("kind", "ours"),
    [
        (theirs.NoSuchTableError, errors.NoSuchTable),
        (theirs.NoSuchIcebergTableError, errors.NoSuchTable),
        (theirs.NoSuchNamespaceError, errors.NoSuchNamespace),
        (theirs.TableAlreadyExistsError, errors.TableAlreadyExists),
        (theirs.NamespaceAlreadyExistsError, errors.NamespaceAlreadyExists),
        (theirs.NamespaceNotEmptyError, errors.NamespaceNotEmpty),
        (theirs.CommitFailedException, errors.CommitConflict),
    ],
)
def test_pyicebergs_errors_become_ours(kind, ours):
    with pytest.raises(ours, match="said the catalog") as caught, _translated():
        raise kind("said the catalog")
    assert type(caught.value) is ours
    assert caught.value.status_code is None


def test_only_the_adapter_imports_pyiceberg():
    package = Path(opteryx_iceberg.__file__).parent
    importing = {
        path.name
        for path in package.glob("*.py")
        for line in path.read_text().splitlines()
        if line.strip().startswith(("import pyiceberg", "from pyiceberg"))
    }
    assert importing == {"pyiceberg_catalog.py"}
