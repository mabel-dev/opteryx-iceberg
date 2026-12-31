"""Decoded manifests are kept for the life of the process (`manifests._ManifestCache`):
a snapshot reads its manifest list and only the manifests no earlier plan decoded.

What a hit must not do: answer for a location the table may not open, hand back
bounds decoded for another column type, or lack the partitions deletes match on."""

import os
import sys

sys.path.insert(0, os.path.join(sys.path[0], ".."))

import pytest
from _synthetic_deletes import snapshot_with_deletes
from _synthetic_deletes import write_position_deletes
from test_manifest_planning import BY_CAT
from test_manifest_planning import SCHEMA
from test_manifest_planning import _batch
from test_manifest_planning import _catalog
from test_manifest_planning import _ordinal_types
from test_manifest_planning import _summary

from opteryx_iceberg import fileio
from opteryx_iceberg import manifests
from opteryx_iceberg.fileio import AnyLocation
from opteryx_iceberg.fileio import IcebergFileIO
from opteryx_iceberg.fileio import TenantLocations
from opteryx_iceberg.manifests import plan_data_files


@pytest.fixture
def cache(monkeypatch):
    cache = manifests._ManifestCache(1 << 20)
    monkeypatch.setattr(manifests, "_decoded_manifests", cache)
    return cache


@pytest.fixture
def reads(monkeypatch):
    """Every location read from storage, in no particular order."""
    seen = []
    original = fileio._ObjectReader.read

    def read(self, location):
        seen.append(location)
        return original(self, location)

    monkeypatch.setattr(fileio._ObjectReader, "read", read)
    return seen


@pytest.fixture
def table(tmp_path):
    table = _catalog(tmp_path).create_table(
        "n.t", schema=SCHEMA, partition_spec=BY_CAT, properties={"format-version": "2"}
    )
    for k in range(3):
        table.append(_batch(k))
    return table


def _plan(table, snapshot=None, types=None, policy=None):
    return plan_data_files(
        IcebergFileIO({}, policy or AnyLocation()),
        snapshot or table.current_snapshot(),
        "n.t",
        _ordinal_types(table) if types is None else types,
    )


def _manifests(table):
    return {m.manifest_path for m in table.current_snapshot().manifests(table.io)}


def test_after_a_commit_only_the_manifest_list_and_the_new_manifest_are_read(table, cache, reads):
    _plan(table)
    before = _manifests(table)
    assert len(before) == 3
    assert sorted(reads) == sorted({table.current_snapshot().manifest_list, *before})

    table.append(_batch(3))
    reads.clear()
    got = _plan(table)
    (added,) = _manifests(table) - before
    assert sorted(reads) == sorted([table.current_snapshot().manifest_list, added])

    # and the answer is the one a process with nothing cached gives
    cache._entries.clear()
    assert [_summary(d) for d in got] == [_summary(d) for d in _plan(table)]


def test_a_cached_manifest_is_refused_to_a_table_that_may_not_open_it(table, cache):
    """The cache is shared by every workspace of the process."""
    _plan(table)
    (path, *_) = _manifests(table)
    assert any(key[0] == path for key in cache._entries)

    class ListOnly(TenantLocations):
        def check(self, location):
            if location != table.current_snapshot().manifest_list:
                super().check(location)

    with pytest.raises(PermissionError, match="may only name"):
        _plan(table, policy=ListOnly())


def test_bounds_are_decoded_again_for_another_column_type(table, cache):
    assert any(v is not None for d in _plan(table) for v in d.min_values)
    # a widened column is left out of the types: no bounds, not the ones cached
    assert all(v is None for d in _plan(table, types={}) for v in d.min_values)


def test_the_first_delete_applies_to_data_files_already_cached(table, cache):
    """Partitions are read only once a delete manifest is open."""
    path = next(d.file_path for d in _plan(table) if "cat=c0" in d.file_path)
    delete = write_position_deletes(table, [(path, 1)], ("c0",))
    got = _plan(table, snapshot_with_deletes(table, [(delete, None)]))
    assert [d.file_path for d in got if d.position_deletes] == [path]


def test_a_position_delete_file_is_read_once_and_only_by_a_table_that_may_open_it(table, cache, reads):
    path = next(d.file_path for d in _plan(table) if "cat=c0" in d.file_path)
    delete = write_position_deletes(table, [(path, 1)], ("c0",))
    snapshot = snapshot_with_deletes(table, [(delete, None)])
    _plan(table, snapshot)
    _plan(table, snapshot)
    assert reads.count(delete.file_path) == 1

    class NotTheDeletes(AnyLocation):
        def check(self, location):
            if location == delete.file_path:
                raise PermissionError("not this one")

    with pytest.raises(PermissionError, match="not this one"):
        _plan(table, snapshot, policy=NotTheDeletes())


def test_the_least_recently_used_manifest_goes_first_and_the_budget_holds():
    cols = {"status": [1] * 100}
    size = manifests._resident_bytes(cols)
    cache = manifests._ManifestCache(2 * size)
    cache.put("a", cols)
    cache.put("b", cols)
    assert cache.get("a") is cols
    cache.put("c", cols)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (cols, None, cols)
    assert cache._bytes == 2 * size
    cache.put("too big", {"status": [1] * 1000})
    assert cache.get("too big") is None
    assert cache.get("a") is cols
