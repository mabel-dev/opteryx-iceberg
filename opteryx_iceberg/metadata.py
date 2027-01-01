"""An Iceberg table's metadata, read from the JSON the table spec defines.

The JSON is what a REST catalog serves and what a `metadata.json` file holds.
Format versions 1, 2 and 3 are read; version 1 is read through version 2's shape.
Attributes that nothing here models stay in `Metadata.json`, and the schema and
partition spec a manifest carries are written from that JSON, not rebuilt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from typing import Any

FORMAT_VERSIONS = (1, 2, 3)
MAIN_BRANCH = "main"
TAG = "tag"


# ── types ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PrimitiveType:
    """A type the spec writes as one word ("long", "timestamptz"), kept as that
    word. A word this package does not map is refused where the column is used."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class DecimalType:
    precision: int
    scale: int

    def __str__(self) -> str:
        return f"decimal({self.precision}, {self.scale})"


@dataclass(frozen=True)
class FixedType:
    length: int

    def __str__(self) -> str:
        return f"fixed[{self.length}]"


@dataclass(frozen=True)
class NestedField:
    field_id: int
    name: str
    field_type: Any
    required: bool
    # What rows written before the column was added hold in it (format version 3).
    initial_default: Any = None


@dataclass(frozen=True)
class StructType:
    fields: tuple[NestedField, ...]

    def __str__(self) -> str:
        return f"struct<{', '.join(f'{f.name}: {f.field_type}' for f in self.fields)}>"


@dataclass(frozen=True)
class ListType:
    element_id: int
    element_type: Any
    element_required: bool

    def __str__(self) -> str:
        return f"list<{self.element_type}>"


@dataclass(frozen=True)
class MapType:
    key_id: int
    key_type: Any
    value_id: int
    value_type: Any
    value_required: bool

    def __str__(self) -> str:
        return f"map<{self.key_type}, {self.value_type}>"


NESTED_TYPES = (StructType, ListType, MapType)

_DECIMAL = re.compile(r"decimal\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_FIXED = re.compile(r"fixed\[\s*(\d+)\s*\]")


def parse_type(json: Any) -> Any:
    if isinstance(json, str):
        if match := _DECIMAL.fullmatch(json):
            return DecimalType(int(match[1]), int(match[2]))
        if match := _FIXED.fullmatch(json):
            return FixedType(int(match[1]))
        return PrimitiveType(json)
    kind = json["type"]
    if kind == "struct":
        return StructType(_parse_fields(json))
    if kind == "list":
        return ListType(json["element-id"], parse_type(json["element"]), json["element-required"])
    if kind == "map":
        return MapType(
            json["key-id"],
            parse_type(json["key"]),
            json["value-id"],
            parse_type(json["value"]),
            json["value-required"],
        )
    raise ValueError(f"Iceberg table metadata: {kind!r} is not a nested type.")


def _parse_fields(json: dict) -> tuple[NestedField, ...]:
    return tuple(
        NestedField(
            f["id"], f["name"], parse_type(f["type"]), f["required"], f.get("initial-default")
        )
        for f in json["fields"]
    )


# ── schemas and snapshots ─────────────────────────────────────────────────────


class Schema:
    """One schema of a table; `json` is as the catalog gave it."""

    __slots__ = ("fields", "json", "schema_id")

    def __init__(self, json: dict):
        self.json = json
        self.schema_id = json.get("schema-id", 0)
        self.fields = _parse_fields(json)


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: int
    parent_snapshot_id: int | None
    sequence_number: int
    timestamp_ms: int
    manifest_list: str
    schema_id: int | None
    summary: dict
    # Row lineage (format version 3): the first row id this snapshot assigned, and
    # how many it assigned. None for a snapshot of an earlier version.
    first_row_id: int | None = None
    added_rows: int | None = None

    @classmethod
    def from_json(cls, json: dict) -> Snapshot:
        if "manifest-list" not in json:
            raise NotImplementedError(
                f"opteryx-iceberg cannot read snapshot {json['snapshot-id']}: it lists its manifests "
                "inline (an early format-version 1 table), not in a manifest list."
            )
        return cls(
            snapshot_id=json["snapshot-id"],
            parent_snapshot_id=json.get("parent-snapshot-id"),
            sequence_number=json.get("sequence-number", 0),
            timestamp_ms=json["timestamp-ms"],
            manifest_list=json["manifest-list"],
            schema_id=json.get("schema-id"),
            summary=json.get("summary") or {},
            first_row_id=json.get("first-row-id"),
            added_rows=json.get("added-rows"),
        )

    def to_json(self) -> dict:
        json = {
            "snapshot-id": self.snapshot_id,
            "sequence-number": self.sequence_number,
            "timestamp-ms": self.timestamp_ms,
            "manifest-list": self.manifest_list,
            "summary": self.summary,
            "schema-id": self.schema_id,
        }
        if self.parent_snapshot_id is not None:
            json["parent-snapshot-id"] = self.parent_snapshot_id
        if self.first_row_id is not None:
            json["first-row-id"] = self.first_row_id
            json["added-rows"] = self.added_rows
        return json


@dataclass(frozen=True)
class SnapshotRef:
    snapshot_id: int
    kind: str  # "branch" or "tag"


@dataclass(frozen=True)
class PartitionField:
    name: str
    source_id: int | None
    transform: str


@dataclass(frozen=True)
class PartitionSpec:
    spec_id: int
    fields: tuple[PartitionField, ...]


@dataclass(frozen=True)
class SortField:
    source_id: int | None
    transform: str
    direction: str  # "asc" or "desc"


@dataclass(frozen=True)
class SortOrder:
    order_id: int
    fields: tuple[SortField, ...]


# ── the table ─────────────────────────────────────────────────────────────────


# The table property an engine keeps a table's comment in.
COMMENT = "comment"


class Metadata:
    def __init__(self, json: dict):
        self.json = json
        self.format_version = json["format-version"]
        if self.format_version not in FORMAT_VERSIONS:
            raise NotImplementedError(
                f"opteryx-iceberg does not read Iceberg format-version {self.format_version} tables."
            )
        self.location: str = json["location"]
        self.properties: dict = json.get("properties") or {}
        self.last_updated_ms: int | None = json.get("last-updated-ms")
        self.default_sort_order_id: int = json.get("default-sort-order-id", 0)
        self.last_sequence_number: int = json.get("last-sequence-number", 0)
        # The first row id not yet assigned; required from version 3, absent before.
        self.next_row_id: int | None = json.get("next-row-id")
        # -1 is how older writers spell "no snapshot"
        current = json.get("current-snapshot-id")
        self.current_snapshot_id: int | None = None if current == -1 else current
        self.refs = {
            name: SnapshotRef(ref["snapshot-id"], ref["type"])
            for name, ref in (json.get("refs") or {}).items()
        }
        if self.current_snapshot_id is not None and MAIN_BRANCH not in self.refs:
            self.refs[MAIN_BRANCH] = SnapshotRef(self.current_snapshot_id, "branch")

        # Version 1 may hold only the singular "schema" and "partition-spec".
        self.schemas = {
            schema.schema_id: schema
            for schema in map(Schema, json.get("schemas") or [json["schema"]])
        }
        if "current-schema-id" in json:
            self.current_schema_id: int = json["current-schema-id"]
        else:
            self.current_schema_id = json["schema"].get("schema-id", 0)
        if self.current_schema_id not in self.schemas:
            raise ValueError(
                f"Iceberg table metadata: current-schema-id {self.current_schema_id} is not one of "
                f"its schemas {sorted(self.schemas)}."
            )
        specs = json.get("partition-specs") or [
            {"spec-id": 0, "fields": json.get("partition-spec") or []}
        ]
        self.default_spec_id: int = json.get("default-spec-id", 0)
        self._specs = {spec["spec-id"]: spec for spec in specs}
        if self.default_spec_id not in self._specs:
            raise ValueError(
                f"Iceberg table metadata: default-spec-id {self.default_spec_id} is not one of its "
                f"partition specs {sorted(self._specs)}."
            )

    @property
    def description(self) -> str | None:
        """What the table is, in words: the property Spark and Trino call its comment."""
        return self.properties.get(COMMENT) or None

    def schema(self) -> Schema:
        return self.schemas[self.current_schema_id]

    def partition_spec(self) -> dict:
        """The default partition spec, as its JSON; no fields means unpartitioned."""
        return self._specs[self.default_spec_id]

    def identity_partitions(self) -> dict[int, dict[int, int]]:
        """{spec id: {partition field id: the column it holds unchanged}}, for the specs
        that have one. Version 1 may leave field ids out; they then count from 1000."""
        found = {
            spec_id: {
                field.get("field-id", 1000 + at): field["source-id"]
                for at, field in enumerate(spec["fields"])
                if field["transform"] == "identity"
            }
            for spec_id, spec in self._specs.items()
        }
        return {spec_id: fields for spec_id, fields in found.items() if fields}

    # These two are read by control.opteryx, to describe an external table.
    # opteryx-core asks for `IcebergDataset.cluster_by_columns` instead: an Iceberg
    # order may sort by a transform of a column.
    @property
    def partition_specs(self) -> list[PartitionSpec]:
        return [
            PartitionSpec(
                spec_id,
                tuple(
                    PartitionField(f["name"], f.get("source-id"), f["transform"])
                    for f in spec["fields"]
                ),
            )
            for spec_id, spec in self._specs.items()
        ]

    @property
    def sort_orders(self) -> list[SortOrder]:
        return [
            SortOrder(
                order["order-id"],
                tuple(
                    SortField(f.get("source-id"), f["transform"], f["direction"])
                    for f in order["fields"]
                ),
            )
            for order in self.json.get("sort-orders") or ()
        ]

    def snapshots(self) -> list[Snapshot]:
        return [Snapshot.from_json(json) for json in self.json.get("snapshots") or ()]

    def snapshot_by_id(self, snapshot_id: int) -> Snapshot | None:
        for json in self.json.get("snapshots") or ():
            if json["snapshot-id"] == snapshot_id:
                return Snapshot.from_json(json)
        return None

    def current_snapshot(self) -> Snapshot | None:
        if self.current_snapshot_id is None:
            return None
        snapshot = self.snapshot_by_id(self.current_snapshot_id)
        if snapshot is None:  # None would say the table is empty
            raise ValueError(
                f"Iceberg table metadata: current-snapshot-id {self.current_snapshot_id} is not one "
                "of its snapshots."
            )
        return snapshot


@dataclass
class Table:
    """A table as a catalog returned it. `properties` are the storage properties
    its files are read and written under: the catalog's, overlaid with the table's
    and with what the catalog served for it."""

    identifier: tuple[str, ...]
    metadata: Metadata
    # not in the repr: they hold the catalog's credentials
    properties: dict = field(repr=False)
    catalog: Any
    # The catalog's own handle on the table, for the catalog that made it.
    handle: Any = field(default=None, repr=False)
    # What the catalog served for this table alone. Unlike `properties` it holds nothing a
    # writer of the table can set, so an S3 key is taken only from here.
    vended: dict = field(default_factory=dict, repr=False)
    # The snapshot the commit that returned this table made, if it made one. Not always the
    # current one: another commit can land before the table is read back.
    committed: Snapshot | None = None

    @property
    def name(self) -> str:
        return ".".join(self.identifier)
