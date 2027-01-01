"""Snapshot expiry: removing old snapshots from a table, then the files that only they used.

Which snapshots go is the Iceberg spec's rule ("Snapshot Retention Policy"), with the
table's own `history.expire.*` properties and each branch's and tag's own settings. No
snapshot younger than `_YOUNGEST_MS` goes, whatever those say: a query may be reading it.

The files go last, after the catalog holds the table without the snapshots. Everything
that decides which files those are is read BEFORE the commit, and the table is read again
after it, so a manifest that cannot be read, or a commit that did not do what it was asked,
stops the expiry with every file still there. What is left behind when a delete fails is
an unused file; there is no mistake here that costs a used one.

Files are deleted with the credential they are written with, wherever the location policy lets the catalog
name them (`opteryx_iceberg.fileio.TenantLocations`), exactly as they are read.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from opteryx_iceberg.errors import CommitConflict
from opteryx_iceberg.metadata import MAIN_BRANCH

logger = logging.getLogger(__name__)

_DAY_MS = 24 * 60 * 60 * 1000
# The spec leaves the defaults to the implementation; these are Iceberg's own.
_MAX_SNAPSHOT_AGE_MS = 5 * _DAY_MS
_MIN_SNAPSHOTS_TO_KEEP = 1
_YOUNGEST_MS = _DAY_MS

_NOTHING = {"data": 0, "manifests": 0, "snapshots": 0, "tmp": 0}


def expired(metadata, now_ms: int) -> tuple[set[int], list[str]]:
    """(the ids of the snapshots to remove, the names of the branches and tags to remove)."""
    properties = metadata.properties
    max_age = _whole(properties, "history.expire.max-snapshot-age-ms", _MAX_SNAPSHOT_AGE_MS)
    min_kept = _whole(properties, "history.expire.min-snapshots-to-keep", _MIN_SNAPSHOTS_TO_KEEP)
    max_ref_age = _whole(properties, "history.expire.max-ref-age-ms", None)
    snapshots = {snapshot.snapshot_id: snapshot for snapshot in metadata.snapshots()}
    stated = metadata.json.get("refs") or {}

    def ancestors(snapshot_id):
        seen = set()
        while snapshot_id in snapshots and snapshot_id not in seen:
            seen.add(snapshot_id)
            yield snapshots[snapshot_id]
            snapshot_id = snapshots[snapshot_id].parent_snapshot_id

    kept, referenced, gone_refs = set(), set(), []
    for name, ref in metadata.refs.items():
        if ref.snapshot_id not in snapshots:
            raise ValueError(
                f"Iceberg table metadata: {name!r} names snapshot {ref.snapshot_id}, which the "
                "table does not have."
            )
        settings = stated.get(name) or {}
        if name != MAIN_BRANCH:
            ref_age = _whole(settings, "max-ref-age-ms", max_ref_age)
            age = now_ms - snapshots[ref.snapshot_id].timestamp_ms
            if ref_age is not None and age > max(ref_age, _YOUNGEST_MS):
                gone_refs.append(name)
                continue
        kept.add(ref.snapshot_id)
        referenced.add(ref.snapshot_id)
        if ref.kind != "branch":
            continue
        oldest = now_ms - max(_whole(settings, "max-snapshot-age-ms", max_age), _YOUNGEST_MS)
        at_least = _whole(settings, "min-snapshots-to-keep", min_kept)
        within = True
        for position, snapshot in enumerate(ancestors(ref.snapshot_id)):
            referenced.add(snapshot.snapshot_id)
            within = within and (position < at_least or snapshot.timestamp_ms >= oldest)
            if within:
                kept.add(snapshot.snapshot_id)
    # A snapshot nothing leads to, such as one rolled back from.
    oldest = now_ms - max(max_age, _YOUNGEST_MS)
    kept |= {i for i in snapshots.keys() - referenced if snapshots[i].timestamp_ms >= oldest}
    return snapshots.keys() - kept, gone_refs


def _whole(settings: dict, name: str, default: int | None) -> int | None:
    value = settings.get(name)
    if value is None:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number <= 0:
        raise ValueError(f"Iceberg table metadata: {name} is {value!r}, not a number above 0.")
    return number


def expire_snapshots(table, io, now_ms: int | None = None) -> dict[str, int]:
    """Remove the table's expired snapshots and the files only they used; how many files of
    each kind were deleted. Losing a race with another commit removes nothing."""
    metadata = table.metadata
    if str(metadata.properties.get("gc.enabled", "true")).lower() == "false":
        return dict(_NOTHING)  # the table's files are not its own to delete
    if metadata.format_version < 2:
        raise NotImplementedError(
            f"opteryx-iceberg does not expire the snapshots of version 1 tables ({table.name})."
        )
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    going, gone_refs = expired(metadata, now_ms)
    if not going and not gone_refs:
        return dict(_NOTHING)

    reader = _Files(io, metadata.format_version)
    kept_ids = {s.snapshot_id for s in metadata.snapshots()} - going
    used = reader.of(metadata, kept_ids)
    unused = _without(reader.of(metadata, going), used)
    for locations in unused.values():
        for location in locations.values():
            io.check_delete(location)

    try:
        _commit(table, going, gone_refs)
    except CommitConflict:
        logger.info("Iceberg table %s changed while its snapshots were expiring", table.name)
        return dict(_NOTHING)

    # What the catalog holds now decides, not what it was asked for.
    try:
        current = table.catalog.load_table(table.identifier).metadata
    except Exception as exc:
        # Not raised as it is: a refusal would be reported as "Nothing was changed".
        raise RuntimeError(
            f"Iceberg table {table.name}: its old snapshots are removed, but the table could not "
            "be read again, so the files they used were not deleted and are now unused."
        ) from exc
    ids = {snapshot.snapshot_id for snapshot in current.snapshots()}
    if current.json.get("table-uuid") != metadata.json.get("table-uuid") or ids & going:
        raise RuntimeError(
            f"Iceberg table {table.name}: the catalog accepted the removal of {len(going)} "
            "snapshots but still has them. No file was deleted."
        )
    unused = _without(unused, reader.of(current, ids - kept_ids))
    unused = _without(unused, {"snapshots": _statistics(current)})
    return _delete(table, io, unused)


def _commit(table, going: set[int], gone_refs: list[str]) -> None:
    metadata = table.metadata
    requirements = [{"type": "assert-table-uuid", "uuid": metadata.json["table-uuid"]}]
    requirements += [
        {"type": "assert-ref-snapshot-id", "ref": name, "snapshot-id": ref.snapshot_id}
        for name, ref in metadata.refs.items()
    ]
    updates = [{"action": "remove-snapshot-ref", "ref-name": name} for name in gone_refs]
    if going:
        updates.append({"action": "remove-snapshots", "snapshot-ids": sorted(going)})
    table.catalog.commit(table, requirements, updates)


# ── the files ─────────────────────────────────────────────────────────────────


def _key(location: str) -> tuple[str, str]:
    """What a location opens, so two spellings of one file are one file."""
    from opteryx_iceberg.fileio import _resolve

    return _resolve(location)


def _statistics(metadata) -> dict:
    """The statistics files the metadata names, by `_key`."""
    return {
        _key(found["statistics-path"]): found["statistics-path"]
        for kind in ("statistics", "partition-statistics")
        for found in metadata.json.get(kind) or ()
    }


def _without(files: dict, others: dict) -> dict:
    """`files` that are in no kind of `others`."""
    used = {key for kind in others.values() for key in kind}
    return {
        kind: {key: location for key, location in found.items() if key not in used}
        for kind, found in files.items()
    }


class _Files:
    """Finds every file a snapshot uses. A manifest many snapshots share is read once."""

    def __init__(self, io, format_version: int):
        self._io = io
        self._format_version = format_version
        self._live: dict[str, list[str]] = {}

    def of(self, metadata, snapshot_ids: set[int]) -> dict[str, dict]:
        """{kind: {`_key`: location}} of the files those snapshots use."""
        from opteryx_iceberg.writes import _listed_manifests

        snapshots = [s for s in metadata.snapshots() if s.snapshot_id in snapshot_ids]
        with ThreadPoolExecutor() as pool:
            listed = pool.map(
                lambda s: _listed_manifests(self._format_version, s, self._io), snapshots
            )
            manifests = {row["manifest_path"] for rows in listed for row in rows}
            unread = [path for path in manifests if path not in self._live]
            self._live.update(zip(unread, pool.map(self._live_files, unread), strict=True))
        statistics = {
            _key(found["statistics-path"]): found["statistics-path"]
            for kind in ("statistics", "partition-statistics")
            for found in metadata.json.get(kind) or ()
            if found["snapshot-id"] in snapshot_ids
        }
        return {
            "data": {_key(file): file for path in manifests for file in self._live[path]},
            "manifests": {_key(path): path for path in manifests},
            "snapshots": {_key(s.manifest_list): s.manifest_list for s in snapshots} | statistics,
        }

    def _live_files(self, manifest: str) -> list[str]:
        """The data and delete files the manifest lists, but for those it says are gone."""
        from rugo.avro import read_avro

        from opteryx_iceberg.manifests import _reader_schema
        from opteryx_iceberg.writes import _DELETED

        data = self._io.read(manifest)
        found = []
        columns = ["status", "data_file"]
        schema = _reader_schema(data)
        with read_avro(data, columns=columns, reader_schema=schema, max_threads=1) as reader:
            for morsel in reader:
                entries = zip(*(morsel.column(name).to_pylist() for name in columns), strict=True)
                found += [json.loads(f)["file_path"] for status, f in entries if status != _DELETED]
        return found


def _delete(table, io, unused: dict[str, dict]) -> dict[str, int]:
    """Delete the files, data first: a manifest left behind still says what it listed."""
    removed, failed = dict(_NOTHING), []

    def delete(location):
        try:
            io.delete_expired(location)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001 - the others are still to be deleted
            return location, exc
        return None

    with ThreadPoolExecutor() as pool:
        for kind in ("data", "manifests", "snapshots"):
            problems = [found for found in pool.map(delete, unused[kind].values()) if found]
            removed[kind] = len(unused[kind]) - len(problems)
            failed += problems
    if failed:
        location, reason = failed[0]
        raise RuntimeError(
            f"Iceberg table {table.name}: its old snapshots are removed, but {len(failed)} of the "
            f"files they used could not be deleted and are now unused. The first is {location}: "
            f"{reason}"
        ) from reason
    return removed
