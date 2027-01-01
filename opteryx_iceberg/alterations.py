"""ALTER TABLE on an Iceberg table: its columns, the order it is sorted by, and its comment.

A change is one catalog commit to the table's metadata, and no file is touched. Every
column has an id that it keeps for life and no other column is ever given, and a data
file says which ids it holds. So a renamed column's old rows are still its rows, a
dropped column's are nobody's, and a new column reads as NULL in the files written
before it, whatever its name was used for once.

A commit that loses to another is worked out again on what the other left, since what the
statement asks for does not depend on what it lost to. One whose answer never came is
looked for in the table before it is called a failure.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import Any

from opteryx_iceberg.access import is_final
from opteryx_iceberg.embeddings import PROPERTY
from opteryx_iceberg.embeddings import embedding_of
from opteryx_iceberg.embeddings import property_value
from opteryx_iceberg.errors import CommitConflict
from opteryx_iceberg.metadata import COMMENT
from opteryx_iceberg.metadata import NESTED_TYPES
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Table
from opteryx_iceberg.writes import _iceberg_type

logger = logging.getLogger(__name__)

_ATTEMPTS = 4

# The widenings the spec allows and the engine reads: files hold the narrower type still.
_WIDENS = {"int": "long", "float": "double"}


def alter_columns(
    table: Table,
    add: list[dict] | None = None,
    drop: list[str] | None = None,
    rename: dict[str, str] | None = None,
    retype: dict[str, dict] | None = None,
) -> Table:
    """The table with its columns changed. Each argument is as `Dataset.alter_columns`
    takes it, with `column_type` the engine's type."""

    def change(metadata: Metadata) -> tuple[list[dict], list[dict]]:
        current = metadata.schema().json
        fields = copy.deepcopy(current["fields"])
        for name in drop or ():
            _refuse_drop(table, metadata, _field(table, fields, name))
            fields = [field for field in fields if field["name"] != name]
        if not fields:
            raise ValueError(f"Iceberg table {table.name}: its last column cannot be dropped.")
        for old, new in (rename or {}).items():
            field = _field(table, fields, old)
            _refuse_taken(table, fields, new)
            field["name"] = new
        for name, wanted in (retype or {}).items():
            field = _field(table, fields, name)
            widened = _iceberg_type(wanted["column_type"], name)
            if _WIDENS.get(str(field["type"])) != widened:
                raise NotImplementedError(
                    f"Iceberg column {name!r} is {field['type']} and cannot become {widened}: "
                    "an Iceberg column can be widened from int to long, or from float to double."
                )
            field["type"] = widened
        last = metadata.json["last-column-id"]
        for column in add or ():
            _refuse_taken(table, fields, column["name"])
            last += 1
            fields.append(_new_field(column, last))
        return _unchanged_columns(metadata), _schema_updates(metadata, {**current, "fields": fields})

    return _commit(table, "ALTER TABLE", change, lambda metadata: metadata.schema().fields)


def declare_embedding(
    table: Table, source: str, name: str, dimensions: int, identity: str
) -> Table:
    """The table with an embedding column `name`, describing `source` (CREATE EMBEDDING
    INDEX). The rows it already has hold no vector."""

    def change(metadata: Metadata) -> tuple[list[dict], list[dict]]:
        current = metadata.schema().json
        existing = embedding_of(metadata)
        if existing is not None:
            raise ValueError(
                f"Iceberg table {table.name} already has an embedding column, "
                f"{existing.name!r} (describing {existing.source_name!r})."
            )
        described = _field(table, current["fields"], source)
        _refuse_taken(table, current["fields"], name)
        field_id = metadata.json["last-column-id"] + 1
        column = {
            "id": field_id,
            "name": name,
            "required": False,
            "type": {
                "type": "list",
                "element-id": field_id + 1,
                "element": "float",
                "element-required": True,
            },
        }
        value = property_value(field_id, described["id"], dimensions, identity)
        updates = _schema_updates(metadata, {**current, "fields": [*current["fields"], column]})
        return _unchanged_columns(metadata), [
            *updates,
            {"action": "set-properties", "updates": {PROPERTY: value}},
        ]

    return _commit(table, "CREATE EMBEDDING INDEX", change, _columns_and_embedding)


def drop_embedding(table: Table, name: str) -> Table:
    """The table without its embedding column (DROP EMBEDDING INDEX)."""

    def change(metadata: Metadata) -> tuple[list[dict], list[dict]]:
        existing = embedding_of(metadata)
        if existing is None or existing.name != name:
            raise ValueError(f"Iceberg table {table.name} has no embedding column {name!r}.")
        current = metadata.schema().json
        fields = [field for field in current["fields"] if field["id"] != existing.field_id]
        return _unchanged_columns(metadata), [
            *_schema_updates(metadata, {**current, "fields": fields}),
            {"action": "remove-properties", "removals": [PROPERTY]},
        ]

    return _commit(table, "DROP EMBEDDING INDEX", change, _columns_and_embedding)


def _columns_and_embedding(metadata: Metadata) -> tuple:
    return metadata.schema().fields, metadata.properties.get(PROPERTY)


def _unchanged_columns(metadata: Metadata) -> list[dict]:
    """What a change of the columns requires: that nobody else has changed them."""
    return [
        {"type": "assert-table-uuid", "uuid": metadata.json["table-uuid"]},
        {"type": "assert-current-schema-id", "current-schema-id": metadata.current_schema_id},
        {
            "type": "assert-last-assigned-field-id",
            "last-assigned-field-id": metadata.json["last-column-id"],
        },
    ]


def sort_by(table: Table, columns: list[str]) -> Table:
    """The table sorted by `columns`, ascending, in place of any order it had."""
    if not columns:
        raise ValueError("CLUSTER BY needs at least one column.")

    def change(metadata: Metadata) -> tuple[list[dict], list[dict]]:
        found = {field.name: field for field in metadata.schema().fields}
        unknown = [name for name in columns if name not in found]
        if unknown:
            raise ValueError(f"Iceberg table {table.name} has no column {unknown}.")
        nested = [name for name in columns if isinstance(found[name].field_type, NESTED_TYPES)]
        if nested:
            raise ValueError(f"Iceberg table {table.name} cannot be sorted by nested {nested}.")
        fields = [
            {
                "source-id": found[name].field_id,
                "transform": "identity",
                "direction": "asc",
                "null-order": "nulls-first",
            }
            for name in columns
        ]
        requirements = [
            {"type": "assert-table-uuid", "uuid": metadata.json["table-uuid"]},
            {"type": "assert-current-schema-id", "current-schema-id": metadata.current_schema_id},
            {
                "type": "assert-default-sort-order-id",
                "default-sort-order-id": metadata.default_sort_order_id,
            },
        ]
        orders = metadata.json.get("sort-orders") or []
        known = next((o["order-id"] for o in orders if o["fields"] == fields), None)
        if known == metadata.default_sort_order_id:
            return requirements, []
        if known is not None:
            return requirements, [{"action": "set-default-sort-order", "sort-order-id": known}]
        order_id = max((order["order-id"] for order in orders), default=0) + 1
        return requirements, [
            {"action": "add-sort-order", "sort-order": {"order-id": order_id, "fields": fields}},
            {"action": "set-default-sort-order", "sort-order-id": -1},
        ]

    return _commit(table, "ALTER TABLE ... CLUSTER BY", change, _sort_fields)


def _sort_fields(metadata: Metadata) -> list[dict]:
    for order in metadata.json.get("sort-orders") or ():
        if order["order-id"] == metadata.default_sort_order_id:
            return order["fields"]
    return []


def describe(table: Table, description: str | None) -> Table:
    """The table with this comment, or with none (COMMENT ON TABLE)."""

    def change(metadata: Metadata) -> tuple[list[dict], list[dict]]:
        requirements = [{"type": "assert-table-uuid", "uuid": metadata.json["table-uuid"]}]
        if metadata.description == (description or None):
            return requirements, []
        if not description:
            return requirements, [{"action": "remove-properties", "removals": [COMMENT]}]
        return requirements, [{"action": "set-properties", "updates": {COMMENT: description}}]

    return _commit(table, "COMMENT ON TABLE", change, lambda metadata: metadata.description)


# ── the new schema ────────────────────────────────────────────────────────────


def _field(table: Table, fields: list[dict], name: str) -> dict:
    for field in fields:
        if field["name"] == name:
            return field
    raise ValueError(f"Iceberg table {table.name} has no column {name!r}.")


def _refuse_taken(table: Table, fields: list[dict], name: str) -> None:
    if any(field["name"] == name for field in fields):
        raise ValueError(f"Iceberg table {table.name} already has a column {name!r}.")


def _new_field(column: dict, field_id: int) -> dict:
    name = column["name"]
    if column.get("donor") is not None:
        raise NotImplementedError(
            f"opteryx-iceberg cannot add a column with a default value ({name!r}). Add it "
            "without one, then UPDATE the table to fill it."
        )
    if column.get("purpose"):
        raise NotImplementedError(
            f"opteryx-iceberg tables hold no index columns ({name!r}, {column['purpose']})."
        )
    kind = _iceberg_type(column["column_type"], name)
    return {"id": field_id, "name": name, "type": kind, "required": False}


def _refuse_drop(table: Table, metadata: Metadata, field: dict) -> None:
    """What the table is laid out by must stay in it: an engine reads the partitions, the
    order and the identifier through their columns."""
    uses = {
        "its partitioning": [
            f.source_id for spec in metadata.partition_specs for f in spec.fields
        ],
        "its sort order": [f["source-id"] for f in _sort_fields(metadata)],
        "its identifier": metadata.schema().json.get("identifier-field-ids") or [],
    }
    embedding = embedding_of(metadata)
    if embedding is not None:
        uses["its embedding index"] = [embedding.source_id, embedding.field_id]
    for use, ids in uses.items():
        if field["id"] in ids:
            raise ValueError(
                f"Iceberg table {table.name}: column {field['name']!r} cannot be dropped, "
                f"because {use} needs it."
            )


def _schema_updates(metadata: Metadata, wanted: dict) -> list[dict]:
    def columns(schema: dict):
        return schema["fields"], schema.get("identifier-field-ids") or []

    if columns(wanted) == columns(metadata.schema().json):
        return []
    for schema in metadata.schemas.values():
        # The table has had these columns before: a schema is not listed twice.
        if columns(schema.json) == columns(wanted):
            return [{"action": "set-current-schema", "schema-id": schema.schema_id}]
    schema_id = max(metadata.schemas) + 1
    return [
        {"action": "add-schema", "schema": {**wanted, "schema-id": schema_id}},
        {"action": "set-current-schema", "schema-id": -1},
    ]


# ── the commit ────────────────────────────────────────────────────────────────


def _commit(
    table: Table,
    statement: str,
    change: Callable[[Metadata], tuple[list[dict], list[dict]]],
    outcome: Callable[[Metadata], Any],
) -> Table:
    """Commit `change` of the table's metadata; returns the table after it. `outcome` is
    the part of the metadata a change is for, which tells whether one landed."""
    from opteryx_catalog.exceptions import SnapshotRaceError

    catalog = table.catalog
    written = catalog.written_format_versions
    if table.metadata.format_version not in written:
        raise NotImplementedError(
            f"opteryx-iceberg changes format-version {' and '.join(map(str, written))} tables only "
            f"in this kind of catalog; {table.name} is format-version "
            f"{table.metadata.format_version}."
        )
    for attempt in range(1, _ATTEMPTS + 1):
        requirements, updates = change(table.metadata)
        if not updates:
            return table
        try:
            catalog.commit(table, requirements, updates)
        except CommitConflict as exc:
            current = catalog.load_table(table.identifier)
            if current.metadata.json == table.metadata.json:
                raise  # nothing got in first: the service refused for a reason of its own
            if attempt == _ATTEMPTS:
                raise SnapshotRaceError(
                    f"Iceberg table {table.name} kept changing during this {statement}: {exc}"
                ) from exc
            table = current
            continue
        except Exception as exc:
            if is_final(exc):
                raise
            try:
                current = catalog.load_table(table.identifier)
            except Exception:  # noqa: BLE001 - the commit's own error is the one to report
                raise exc from None
            if outcome(current.metadata) != outcome(_applied(table.metadata, updates)):
                raise
            return current
        try:
            return catalog.load_table(table.identifier)
        except Exception:  # the change landed, so the statement did not fail
            logger.warning(
                "Could not re-read Iceberg table %s after its commit", table.name, exc_info=True
            )
            return table
    raise AssertionError("unreachable")


def _applied(metadata: Metadata, updates: list[dict]) -> Metadata:
    """`metadata` as `updates`, one of this module's, would leave it."""
    json = copy.copy(metadata.json)
    for update in updates:
        match update["action"]:
            case "add-schema":
                added = update["schema"]
                schemas = [schema.json for schema in metadata.schemas.values()]
                json |= {"schemas": [*schemas, added], "current-schema-id": added["schema-id"]}
            case "add-sort-order":
                added = update["sort-order"]
                orders = json.get("sort-orders") or []
                json |= {"sort-orders": [*orders, added], "default-sort-order-id": added["order-id"]}
            case "set-properties":
                json["properties"] = {**(json.get("properties") or {}), **update["updates"]}
            case "remove-properties":
                kept = json.get("properties") or {}
                json["properties"] = {k: v for k, v in kept.items() if k not in update["removals"]}
            case "set-current-schema" if update["schema-id"] != -1:
                json["current-schema-id"] = update["schema-id"]
            case "set-default-sort-order" if update["sort-order-id"] != -1:
                json["default-sort-order-id"] = update["sort-order-id"]
    return Metadata(json)
