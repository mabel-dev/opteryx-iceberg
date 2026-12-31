"""A REST catalog that holds format-version 3 tables, and what the spec says of them.

pyiceberg refuses to write version 3 metadata; the service behind `lake` is let past
that refusal, and its own checks on `first-row-id` still run. `row_ids` works every
row's id out as the spec tells a reader to, from the files alone and with pyiceberg's
Avro reader, so it shares no code with the writer.
"""

import json
import uuid

import opteryx
import pytest
from _rest_service import Service
from _synthetic_deletes import commit
from _synthetic_deletes import deletion_vector
from _synthetic_deletes import snapshot_with_deletes
from _synthetic_deletes import write_deletion_vectors
from opteryx.connectors import register_workspace
from opteryx.connectors.opteryx_connector import OpteryxConnector
from pyiceberg.avro.file import AvroFile
from pyiceberg.avro.file import AvroOutputFile
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.manifest import MANIFEST_ENTRY_SCHEMAS
from pyiceberg.manifest import MANIFEST_LIST_FILE_SCHEMAS
from pyiceberg.table import metadata as pyiceberg_metadata
from pyiceberg.table import update as pyiceberg_update
from pyiceberg.typedef import IcebergBaseModel
from pyiceberg.typedef import Record

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg import writes
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import IcebergFileIO
from opteryx_iceberg.rest import RestCatalog

EXISTING, ADDED, DELETED = 0, 1, 2


@pytest.fixture
def lake(tmp_path, monkeypatch):
    v3 = pyiceberg_metadata.TableMetadataV3
    monkeypatch.setattr(v3, "model_dump_json", IcebergBaseModel.model_dump_json)
    monkeypatch.setattr(pyiceberg_update, "SUPPORTED_TABLE_FORMAT_VERSION", 3)

    # pyiceberg leaves out next-row-id, which the spec requires of a new or upgraded
    # table: here where it creates one, and below where a commit does.
    made = v3.__init__

    def with_next_row_id(self, **data):
        if "next-row-id" not in data and "next_row_id" not in data:
            data["next_row_id"] = 0
        made(self, **data)

    monkeypatch.setattr(v3, "__init__", with_next_row_id)
    util = pyiceberg_metadata.TableMetadataUtil
    construct = util._construct_without_validation

    def construct_with_next_row_id(metadata):
        if metadata.format_version == 3 and getattr(metadata, "next_row_id", None) is None:
            metadata = metadata.model_copy(update={"next_row_id": 0})
        return construct(metadata)

    monkeypatch.setattr(util, "_construct_without_validation", staticmethod(construct_with_next_row_id))
    lake = Lake(tmp_path)
    yield lake
    lake.service.close()


class Lake:
    def __init__(self, root):
        self.service = Service(root)
        self.connect()
        self.run("CREATE SCHEMA {ws}.ns")

    def connect(self, **settings):
        """Name the catalog as a new workspace, with `settings` of its own."""
        self.name = f"v3_{uuid.uuid4().hex[:8]}"
        register_workspace(
            self.name,
            OpteryxConnector,
            catalog=UnrestrictedIcebergMetastore,
            catalog_type="rest",
            uri=self.service.uri,
            warehouse="w",
            **{"access": "read_write", **settings},
        )
        self.session = opteryx.session(user="tests")

    def run(self, sql):
        rows = []
        for morsel in self.session.execute_to_morsels(sql.replace("{ws}", self.name)):
            rows += zip(*(morsel.column(c).to_pylist() for c in morsel.column_names), strict=True)
        return rows

    def create(self, version=3):
        schema = {
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "id", "type": "long", "required": False},
                {"id": 2, "name": "name", "type": "string", "required": False},
            ],
        }
        self.service.backing.create_table(("ns", "t"), schema, {"format-version": str(version)})

    def insert(self, *ids):
        rows = ", ".join(f"({i}, 'n{i}')" for i in ids)
        self.run(f"INSERT INTO {{ws}}.ns.t SELECT * FROM (VALUES {rows}) AS v(id, name)")

    def ids(self):
        return sorted(i for (i,) in self.run("SELECT id FROM {ws}.ns.t"))

    def table(self, name="t"):
        """The table as pyiceberg has it."""
        return self.service.backing._catalog.load_table(("ns", name))

    def edit(self, change):
        """Change the table's metadata file in place."""
        path = self.table().metadata_location.removeprefix("file:")
        with open(path) as handle:
            metadata = json.load(handle)
        change(metadata)
        with open(path, "w") as handle:
            json.dump(metadata, handle)

    def list_in_one_manifest(self):
        """Commit the table's data files again, as added by one manifest."""
        catalog = RestCatalog({"uri": self.service.uri, "warehouse": "w"}, tenant=False)
        table = catalog.load_table(("ns", "t"))
        io = IcebergFileIO({}, AnyLocation())
        parent = table.metadata.current_snapshot()
        listed = writes._parent_manifest_files(table, parent, io)
        files = [
            writes._Entry(writes._ADDED, {**entry.data_file, "first_row_id": None})
            for entries in writes._live_entries(table, listed, io)
            for entry in entries
        ]
        new = [(writes._DATA, files)]
        staged = writes._StagedSnapshot(table, io)
        staged.write(parent, new, [], writes._summary(parent, new, True, False))
        catalog.commit(table, [], staged.updates())

    def delete_rows(self, positions):
        """Commit a deletion vector per data file: {data file: positions}."""
        where = write_deletion_vectors(self.table(), positions)
        entries = [(deletion_vector(where[path], path), None) for path in positions]
        table = self.table()
        snapshot = snapshot_with_deletes(table, entries, version=3)
        _keep_row_ids(table, snapshot)
        commit(
            table,
            snapshot.model_copy(
                update={"first_row_id": table.metadata.next_row_id, "added_rows": 0}
            ),
        )


def _keep_row_ids(table, snapshot):
    """Rewrite `snapshot`'s manifest list as version 3's, with the row ids the
    table's current manifests have: pyiceberg writes version 2's, which drops them."""
    schema = MANIFEST_LIST_FILE_SCHEMAS[3]
    known = {m["manifest_path"]: m["first_row_id"] for m in manifests(table)[0]}
    listed, header = manifests(table, snapshot)
    path = snapshot.manifest_list.removeprefix("file://")
    with AvroOutputFile(
        PyArrowFileIO().new_output(path),
        file_schema=schema,
        schema_name="manifest_file",
        metadata={
            k: v for k, v in header.items() if not k.startswith("avro.")
        } | {"format-version": "3", "avro.codec": "null"},
    ) as out:
        out.write_block(
            [Record(*{**m, "first_row_id": known.get(m["manifest_path"])}.values()) for m in listed]
        )


def _avro(table, path, schema):
    """The records of an Avro file by `schema`'s field names, and its header."""
    names = [field.name for field in schema.fields]
    with AvroFile(table.io.new_input(path), schema) as reader:
        records = [dict(zip(names, record._data, strict=True)) for record in reader]
        return records, dict(reader.header.meta)


def manifests(table, snapshot=None):
    snapshot = snapshot or table.current_snapshot()
    return _avro(table, snapshot.manifest_list, MANIFEST_LIST_FILE_SCHEMAS[3])


def entries(table, manifest):
    schema = MANIFEST_ENTRY_SCHEMAS[3]
    names = [field.name for field in schema.find_field("data_file").field_type.fields]
    records, header = _avro(table, manifest["manifest_path"], schema)
    for record in records:
        record["data_file"] = dict(zip(names, record["data_file"]._data, strict=True))
    return records, header


def row_ids(table, snapshot=None):
    """{data file: (first row id, rows)} of a snapshot's live data files."""
    found = {}
    for manifest in manifests(table, snapshot)[0]:
        if manifest["content"] != 0:
            assert manifest["first_row_id"] is None
            continue
        following = manifest["first_row_id"]
        for entry in entries(table, manifest)[0]:
            if entry["status"] == DELETED:
                continue
            data_file = entry["data_file"]
            first = data_file["first_row_id"]
            if first is None:
                first = following
                following += data_file["record_count"]
            found[data_file["file_path"]] = (first, data_file["record_count"])
    return found


def check_lineage(table):
    """No two live rows share an id, and none has one the table could give again."""
    ids = [i for first, rows in row_ids(table).values() for i in range(first, first + rows)]
    assert len(ids) == len(set(ids))
    assert all(i < table.metadata.next_row_id for i in ids)
    return sorted(ids)
