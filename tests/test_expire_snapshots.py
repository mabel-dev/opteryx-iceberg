"""Snapshot expiry: which snapshots go, which files go with them, and what stops it."""

import glob
import os

import pytest
import requests
from _v3_lake import lake  # noqa: F401
from test_optimize_sql import head

from opteryx_iceberg import UnrestrictedIcebergMetastore
from opteryx_iceberg.errors import CatalogError
from opteryx_iceberg.expiration import expire_snapshots
from opteryx_iceberg.expiration import expired
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import IcebergFileIO
from opteryx_iceberg.metadata import Metadata
from opteryx_iceberg.metastore import check_tenant_properties
from opteryx_iceberg.rest import RestCatalog

DAY = 24 * 60 * 60 * 1000
NOW = 1_000 * DAY


# ── which snapshots ───────────────────────────────────────────────────────────


def _metadata(ages, refs=None, properties=None, parents=None):
    """Snapshots 1, 2, ... of these ages in days, each the child of the one before."""
    parents = parents or {}
    ids = range(1, len(ages) + 1)
    return Metadata(
        {
            "format-version": 2,
            "location": "gs://lake/t",
            "properties": properties or {},
            "current-schema-id": 0,
            "schemas": [{"type": "struct", "schema-id": 0, "fields": []}],
            "current-snapshot-id": len(ages),
            "refs": {"main": {"snapshot-id": len(ages), "type": "branch"}, **(refs or {})},
            "snapshots": [
                {
                    "snapshot-id": i,
                    "parent-snapshot-id": parents.get(i, i - 1 or None),
                    "timestamp-ms": NOW - int(age * DAY),
                    "manifest-list": f"gs://lake/t/{i}.avro",
                }
                for i, age in zip(ids, ages, strict=True)
            ],
        }
    )


def _ref(snapshot, type="tag", **settings):
    return {"snapshot-id": snapshot, "type": type} | {
        name.replace("_", "-"): value for name, value in settings.items()
    }


@pytest.mark.parametrize(
    "ages, options, gone",
    [
        ([9, 8, 7], {}, {1, 2}),  # the current one stays, however old
        ([9, 6, 4, 1], {}, {1, 2}),
        ([9, 6, 4, 1], {"properties": {"history.expire.max-snapshot-age-ms": str(7 * DAY)}}, {1}),
        ([9, 6, 4, 1], {"properties": {"history.expire.min-snapshots-to-keep": "3"}}, {1}),
        # never one under a day old
        ([3, 2, 0.5, 0.1], {"properties": {"history.expire.max-snapshot-age-ms": "1"}}, {1, 2}),
        ([9, 8, 7], {"refs": {"v1": _ref(1)}}, {2}),
        ([9, 8, 7], {"refs": {"dev": _ref(2, "branch")}}, {1}),
        ([9, 8, 7], {"refs": {"dev": _ref(2, "branch", min_snapshots_to_keep=2)}}, set()),
        ([9, 8, 7], {"refs": {"dev": _ref(2, "branch", max_snapshot_age_ms=10 * DAY)}}, set()),
        # main's own age, shorter than the table's
        ([9, 4, 3], {"refs": {"main": _ref(3, "branch", max_snapshot_age_ms=2 * DAY)}}, {1, 2}),
        # a branch rolled back from: 3 leads nowhere
        ([9, 8, 7, 1], {"parents": {4: 2}}, {1, 2, 3}),
        ([9, 4, 3, 1], {"parents": {4: 1}}, {1}),
    ],
)
def test_the_snapshots_that_go(ages, options, gone):
    assert expired(_metadata(ages, **options), NOW) == (gone, [])


def test_a_tag_or_branch_past_its_own_age_goes():
    refs = {"old": _ref(1, max_ref_age_ms=8 * DAY), "kept": _ref(2)}
    assert expired(_metadata([9, 8.5, 1], refs), NOW) == ({1}, ["old"])
    aged = {"history.expire.max-ref-age-ms": 2 * DAY}
    found = expired(_metadata([9, 8.5, 7], refs, aged), NOW)
    assert (found[0], sorted(found[1])) == ({1, 2}, ["kept", "old"])  # never main


@pytest.mark.parametrize("value", ["soon", "0", "-1", ""])
def test_a_setting_that_is_not_a_number_stops_it(value):
    with pytest.raises(ValueError, match="not a number above 0"):
        expired(_metadata([9, 1], properties={"history.expire.max-snapshot-age-ms": value}), NOW)


def test_a_tag_on_a_snapshot_the_table_does_not_have_stops_it():
    with pytest.raises(ValueError, match="does not have"):
        expired(_metadata([9, 1], {"v1": _ref(77)}), NOW)


# ── which files ───────────────────────────────────────────────────────────────


@pytest.fixture(params=[2, 3])
def old(request, lake):  # noqa: F811
    """Three inserts and two deletes, all but the last commit ten days old."""
    lake.create(version=request.param)
    for ids in ([1, 2, 3], [4, 5, 6], [7, 8, 9]):
        lake.insert(*ids)
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 2")
    lake.run("DELETE FROM {ws}.ns.t WHERE id = 5")
    _age(lake)
    return lake


def _age(lake, days=10):
    def change(metadata):
        for snapshot in metadata["snapshots"]:
            snapshot["timestamp-ms"] -= days * DAY
        for entry in metadata.get("snapshot-log", ()):
            entry["timestamp-ms"] -= days * DAY

    lake.edit(change)


def _stored(lake):
    """Every file of the table but its metadata.json files."""
    root = lake.table().metadata.location.removeprefix("file://")
    files = glob.glob(os.path.join(root, "**", "*.*"), recursive=True)
    return {f for f in files if os.path.isfile(f) and not f.endswith(".json")}


def _needed(lake):
    """What pyiceberg says the table's snapshots use."""
    table, needed = lake.table(), set()
    for snapshot in table.metadata.snapshots:
        needed.add(snapshot.manifest_list)
        for manifest in snapshot.manifests(table.io):
            needed.add(manifest.manifest_path)
            for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True):
                needed.add(entry.data_file.file_path)
    return {f.removeprefix("file://") for f in needed}


def _snapshots(lake):
    return [s.snapshot_id for s in lake.table().metadata.snapshots]


def _parts(lake):
    catalog = RestCatalog({"uri": lake.service.uri, "warehouse": "w"}, tenant=False)
    return catalog.load_table(("ns", "t")), IcebergFileIO({}, AnyLocation())


def test_only_what_no_snapshot_needs_is_deleted(old):
    current, before = head(old), _stored(old)
    removed = expire_snapshots(*_parts(old))
    assert _snapshots(old) == [current]
    assert old.ids() == [1, 3, 4, 6, 7, 8, 9]
    assert _stored(old) == _needed(old)
    assert sum(removed.values()) == len(before - _stored(old)) > 0
    assert removed["snapshots"] == 4
    assert sum(expire_snapshots(*_parts(old)).values()) == 0


def test_a_tagged_snapshot_keeps_its_files(old):
    first = _snapshots(old)[0]
    old.edit(lambda m: m["refs"].update({"v1": _ref(first)}))
    expire_snapshots(*_parts(old))
    assert sorted(_snapshots(old)) == sorted([first, head(old)])
    assert _stored(old) == _needed(old)
    assert old.run(f"SELECT COUNT(*) FROM {{ws}}.ns.t VERSION AS OF {first}") == [(3,)]


def test_replaced_files_go(old):
    old.run("OPTIMIZE TABLE {ws}.ns.t")
    _age(old)
    expire_snapshots(*_parts(old))
    assert old.ids() == [1, 3, 4, 6, 7, 8, 9]
    assert _stored(old) == _needed(old)


# ── what stops it ─────────────────────────────────────────────────────────────


def test_a_table_whose_files_are_not_its_own(old):
    old.edit(lambda m: m["properties"].update({"gc.enabled": "false"}))
    before = (_stored(old), _snapshots(old))
    assert sum(expire_snapshots(*_parts(old)).values()) == 0
    assert (_stored(old), _snapshots(old)) == before


@pytest.mark.parametrize("which", [0, -1])
def test_a_manifest_that_cannot_be_read(old, which):
    table = old.table()
    path = table.metadata.snapshots[which].manifests(table.io)[0].manifest_path
    with open(path.removeprefix("file://"), "wb") as handle:
        handle.write(b"not avro")
    before = (_stored(old), _snapshots(old))
    with pytest.raises(Exception, match="(?i)avro"):
        expire_snapshots(*_parts(old))
    assert (_stored(old), _snapshots(old)) == before


@pytest.mark.parametrize("status, after", [(500, False), (500, True), (None, True), (403, False)])
def test_a_commit_that_fails_or_may_have(old, status, after):
    before, snapshots = _stored(old), _snapshots(old)
    old.service.fail("POST", "/tables/t", status, after=after)
    with pytest.raises((CatalogError, requests.ConnectionError)):
        expire_snapshots(*_parts(old))
    assert _stored(old) == before
    assert (_snapshots(old) == snapshots) is not after


def test_a_lost_race_removes_nothing(old):
    parts, before = _parts(old), _snapshots(old)
    old.insert(10)
    stored = _stored(old)
    assert sum(expire_snapshots(*parts).values()) == 0
    assert (_stored(old), _snapshots(old)[:-1]) == (stored, before)


def test_a_catalog_that_does_not_do_it(old, monkeypatch):
    table, io = _parts(old)
    monkeypatch.setattr(table.catalog, "commit", lambda *_: None)
    before = _stored(old)
    with pytest.raises(RuntimeError, match="still has them. No file was deleted"):
        expire_snapshots(table, io)
    assert _stored(old) == before


def test_a_snapshot_committed_meanwhile_keeps_what_it_uses(old, monkeypatch):
    """A rollback to an old snapshot's files, landing just after the expiry's commit."""
    table, io = _parts(old)
    commit = table.catalog.commit
    first = old.table().metadata.snapshots[0].model_dump(mode="json", by_alias=True)

    def and_then(*args):
        commit(*args)
        old.edit(lambda m: m["snapshots"].append({**first, "snapshot-id": 4242}))

    monkeypatch.setattr(table.catalog, "commit", and_then)
    expire_snapshots(table, io)
    assert _needed(old) <= _stored(old)


def test_a_table_that_cannot_be_read_after(old):
    table, io = _parts(old)
    before = _stored(old)
    old.service.fail("GET", "/tables/t", 403)
    with pytest.raises(RuntimeError, match="are removed, but the table could not be read again"):
        expire_snapshots(table, io)
    assert _stored(old) == before


def test_a_file_that_cannot_be_deleted_is_reported(old, monkeypatch):
    table, io = _parts(old)
    delete = io.delete_expired
    refused = []

    def one_refused(location):
        if location.endswith(".avro") and not refused:
            refused.append(location)
            raise PermissionError("no")
        delete(location)

    monkeypatch.setattr(io, "delete_expired", one_refused)
    with pytest.raises(RuntimeError, match="1 of the files they used could not be deleted"):
        expire_snapshots(table, io)
    assert _stored(old) - _needed(old) == {refused[0].removeprefix("file://")}


# ── OPTIMIZE and the setting ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "settings, expires",
    [
        ({"expire_snapshots": True}, True),
        ({}, False),
        ({"expire_snapshots": "true"}, False),
        ({"expire_snapshots": 1}, False),
    ],
)
def test_optimize_expires_only_when_set(old, settings, expires):
    before = _snapshots(old)
    old.connect(**settings)
    old.run("OPTIMIZE TABLE {ws}.ns.t")
    assert (before[0] not in _snapshots(old)) is expires
    assert old.ids() == [1, 3, 4, 6, 7, 8, 9]
    assert (_stored(old) == _needed(old)) is True


@pytest.mark.parametrize("access, expires", [("read", False), ("read_write", True)])
def test_a_read_only_workspace_never_expires(lake, access, expires):  # noqa: F811
    metastore = UnrestrictedIcebergMetastore(
        "w", access=access, expire_snapshots=True, uri=lake.service.uri, warehouse="w"
    )
    assert metastore.expires_on_optimize is expires


def test_a_stored_binding_cannot_turn_it_on():
    with pytest.raises(ValueError, match="expire_snapshots"):
        check_tenant_properties("rest", {"uri": "https://x.example", "expire_snapshots": True})
