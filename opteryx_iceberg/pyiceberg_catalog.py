"""SQL, Hive and Glue catalogs, through pyiceberg: the only module that imports
it, and an optional install (`opteryx-iceberg[pyiceberg]`). A REST catalog is
`opteryx_iceberg.rest`.

`PyIcebergCatalog` gives a pyiceberg catalog this package's own surface - tables
as `opteryx_iceberg.metadata.Table`, commits as the REST protocol's JSON, errors
as `opteryx_iceberg.errors` - so nothing above it knows which catalog it has.
pyiceberg reads and writes the `metadata.json` of a SQL, Hive or Glue catalog
itself, through the FileIO classes here.
"""

from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO

from pydantic import TypeAdapter
from pyiceberg import exceptions as pyiceberg_errors
from pyiceberg.catalog import load_catalog
from pyiceberg.io import FileIO as PyIcebergFileIO
from pyiceberg.io import InputFile as PyIcebergInputFile
from pyiceberg.io import InputStream
from pyiceberg.io import OutputFile as PyIcebergOutputFile
from pyiceberg.schema import Schema as PyIcebergSchema
from pyiceberg.table.update import TableRequirement
from pyiceberg.table.update import TableUpdate

from opteryx_iceberg import errors
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import _ObjectReader
from opteryx_iceberg.fileio import _ObjectWriter
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metadata import Table

# pyiceberg's `py-io-impl`: the FileIO it reads and writes metadata.json through.
PY_IO_IMPL = "opteryx_iceberg.pyiceberg_catalog.OpteryxFileIO"

_UPDATE = TypeAdapter(TableUpdate)
_REQUIREMENT = TypeAdapter(TableRequirement)

# ── errors ────────────────────────────────────────────────────────────────────

_ERRORS = {
    pyiceberg_errors.NoSuchTableError: errors.NoSuchTable,
    pyiceberg_errors.NoSuchNamespaceError: errors.NoSuchNamespace,
    pyiceberg_errors.TableAlreadyExistsError: errors.TableAlreadyExists,
    pyiceberg_errors.NamespaceAlreadyExistsError: errors.NamespaceAlreadyExists,
    pyiceberg_errors.NamespaceNotEmptyError: errors.NamespaceNotEmpty,
    pyiceberg_errors.CommitFailedException: errors.CommitConflict,
}


@contextmanager
def _translated():
    try:
        yield
    except tuple(_ERRORS) as exc:
        ours = next(ours for theirs, ours in _ERRORS.items() if isinstance(exc, theirs))
        raise ours(str(exc)) from exc


# ── the catalog ───────────────────────────────────────────────────────────────


class PyIcebergCatalog:
    # what a REST service offers; these catalogs are not services
    endpoints = None
    # pyiceberg writes the metadata.json of these catalogs, and not version 3's
    written_format_versions = (2,)

    def __init__(self, catalog):
        self._catalog = catalog

    @classmethod
    def load(cls, name: str, catalog_type: str, properties: dict) -> PyIcebergCatalog:
        """A `catalog_type` pyiceberg has ("sql", "hive", "glue", ...)."""
        with _translated():
            return cls(
                load_catalog(name, type=catalog_type, **{"py-io-impl": PY_IO_IMPL, **properties})
            )

    def _table(self, theirs) -> Table:
        # model_dump, not model_dump_json: pyiceberg refuses the latter for version 3
        json = theirs.metadata.model_dump(mode="json", by_alias=True, exclude_none=True)
        return Table(theirs.name(), Metadata(json), theirs.io.properties, self, theirs)

    def load_table(self, identifier: tuple) -> Table:
        with _translated():
            return self._table(self._catalog.load_table(identifier))

    def table_exists(self, identifier: tuple) -> bool:
        with _translated():
            return self._catalog.table_exists(identifier)

    def list_tables(self, namespace: tuple) -> list[tuple]:
        with _translated():
            return self._catalog.list_tables(namespace)

    def list_namespaces(self) -> list[tuple]:
        with _translated():
            return self._catalog.list_namespaces()

    def namespace_exists(self, namespace: tuple) -> bool:
        with _translated():
            return self._catalog.namespace_exists(namespace)

    def create_namespace(self, namespace: tuple) -> None:
        with _translated():
            self._catalog.create_namespace(namespace)

    def drop_namespace(self, namespace: tuple) -> None:
        with _translated():
            self._catalog.drop_namespace(namespace)

    def create_table(
        self, identifier: tuple, schema: dict, properties: dict, stage: bool = False
    ) -> Table:
        """Create a table of `schema` (JSON). With `stage`, nothing exists until a
        commit asserting the create; the table returned says where it will be."""
        with _translated():
            arguments = {"schema": PyIcebergSchema.model_validate(schema), "properties": properties}
            if stage:
                return self._table(
                    self._catalog.create_table_transaction(identifier, **arguments)._table
                )
            return self._table(self._catalog.create_table(identifier, **arguments))

    def drop_table(self, identifier: tuple) -> None:
        with _translated():
            self._catalog.drop_table(identifier)

    def rename_table(self, identifier: tuple, new_identifier: tuple) -> None:
        with _translated():
            self._catalog.rename_table(identifier, new_identifier)

    def commit(self, table: Table, requirements: list[dict], updates: list[dict]) -> None:
        """One atomic commit; `requirements` and `updates` are the REST protocol's JSON."""
        with _translated():
            self._catalog.commit_table(
                table.handle,
                tuple(_REQUIREMENT.validate_python(requirement) for requirement in requirements),
                tuple(_UPDATE.validate_python(update) for update in updates),
            )


# ── FileIO ────────────────────────────────────────────────────────────────────


class OpteryxInputFile(PyIcebergInputFile):
    """An Iceberg metadata file, fetched whole on first use."""

    def __init__(self, location: str, reader: _ObjectReader):
        super().__init__(location)
        self._reader = reader
        self._content: bytes | None = None

    def _bytes(self) -> bytes:
        if self._content is None:
            self._content = self._reader.read(self.location)
        return self._content

    def __len__(self) -> int:
        return len(self._bytes())

    def exists(self) -> bool:
        raise NotImplementedError(
            "opteryx-iceberg's FileIO serves whole-object metadata reads only; exists() is "
            "not on its read path."
        )

    def open(self, seekable: bool = True) -> InputStream:
        return BytesIO(self._bytes())


class OpteryxFileIO(PyIcebergFileIO):
    """pyiceberg FileIO reading through opteryx-core (see module docstring): every
    location the reader supports, since only an operator has these catalogs."""

    def __init__(self, properties: dict | None = None):
        super().__init__(properties or {})
        self.policy = AnyLocation()
        self._reader = _ObjectReader(dict(self.properties), self.policy)

    def new_input(self, location: str) -> OpteryxInputFile:
        return OpteryxInputFile(location, self._reader)

    def new_output(self, location: str) -> PyIcebergOutputFile:
        return OpteryxOutputFile(location, _ObjectWriter(dict(self.properties), self.policy))

    def delete(self, location: str) -> None:
        _ObjectWriter(dict(self.properties), self.policy).delete(location)


class _PyIcebergOutputStream:
    """pyiceberg's OutputStream protocol over one catalog/local write stream."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, data: bytes) -> int:
        return self._stream.write(data)

    def close(self) -> None:
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._stream.close()
        else:
            self._stream.abort()


class OpteryxOutputFile(PyIcebergOutputFile):
    """An Iceberg metadata file pyiceberg writes (a SQL/Hive/Glue catalog's
    metadata.json), through the same writer as data files and manifests."""

    def __init__(self, location: str, writer: _ObjectWriter):
        super().__init__(location)
        self._writer = writer

    def __len__(self) -> int:
        raise NotImplementedError("opteryx-iceberg output files do not report a length.")

    def exists(self) -> bool:
        return self._writer.exists(self.location)

    def to_input_file(self) -> OpteryxInputFile:
        return OpteryxInputFile(
            self.location, _ObjectReader(self._writer.properties, self._writer.policy)
        )

    def create(self, overwrite: bool = False) -> _PyIcebergOutputStream:
        if not overwrite and self._writer.exists(self.location):
            raise FileExistsError(f"refusing to overwrite {self.location!r}")
        return _PyIcebergOutputStream(self._writer.open(self.location))
