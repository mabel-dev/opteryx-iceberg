"""The embedding column of an Iceberg table (CREATE EMBEDDING INDEX).

The engine fills it with a vector of another column's text on every write, and searches
by it. Iceberg has no vector type before format version 4, so the column is a list of
floats, which every reader knows, and one table property says what else it is: which
column it describes, how long each vector is, and which embedder makes them. The
property goes by field id, so it outlives a rename by any engine.

A half-precision vector, which is what the engine holds, is exact as floats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from opteryx_iceberg.metadata import ListType
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import PrimitiveType

PROPERTY = "opteryx.embedding"


@dataclass(frozen=True)
class Embedding:
    field_id: int
    element_id: int
    name: str
    source_id: int
    source_name: str
    dimensions: int
    identity: str

    @property
    def type_name(self) -> str:
        return f"VECTOR({self.dimensions})"


def property_value(field_id: int, source_id: int, dimensions: int, identity: str) -> str:
    return json.dumps(
        {
            "column-id": field_id,
            "source-id": source_id,
            "dimensions": dimensions,
            "identity": identity,
        }
    )


def list_type(element_id: int) -> dict:
    """The type of an embedding column, as JSON."""
    return {
        "type": "list",
        "element-id": element_id,
        "element": "float",
        "element-required": True,
    }


def embedding_column(schema: Any) -> Any:
    """The column of an engine schema that is an embedding index, or None."""
    for column in getattr(schema, "columns", None) or ():
        purpose = getattr(column, "purpose", None)
        if purpose and purpose["type"] == "vector_index":
            return column
    return None


def embedding_of(metadata: Metadata, schema: Any = None) -> Embedding | None:
    """The table's embedding as `schema`, the current one by default, has it. None when the
    table has none, and when another engine has dropped the column or the one it describes,
    or changed its type: what is left is a list of floats like any other."""
    stored = metadata.properties.get(PROPERTY)
    if stored is None:
        return None
    try:
        declared = json.loads(stored)
        field_id, source_id = int(declared["column-id"]), int(declared["source-id"])
        dimensions, identity = int(declared["dimensions"]), str(declared["identity"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Iceberg table property {PROPERTY!r} does not describe an embedding column: {stored!r}"
        ) from exc
    fields = {field.field_id: field for field in (schema or metadata.schema()).fields}
    column, source = fields.get(field_id), fields.get(source_id)
    if column is None or source is None:
        return None
    kind = column.field_type
    if not isinstance(kind, ListType) or kind.element_type != PrimitiveType("float"):
        return None
    return Embedding(
        field_id, kind.element_id, column.name, source_id, source.name, dimensions, identity
    )
