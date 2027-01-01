"""Iceberg metadata reads through opteryx-core's own storage clients.

`IcebergFileIO` is the opteryx_catalog FileIO surface: the metastore's own
(`metastore.io`), and one per table built from the table's merged properties,
which `opteryx_iceberg.manifests` reads the manifest list and manifests through.
The FileIO pyiceberg needs for the catalogs it serves is in
`opteryx_iceberg.pyiceberg_catalog`, over the same readers and writers.

Each read is the whole object in ONE GET, via
`opteryx.connectors.io_systems.create_filesystem` - the same S3 (SigV4
signed), GCS and local clients the engine's scans use. This replaces
pyiceberg's default PyArrowFileIO, which sends a HEAD (for the object size)
before every GET: two serial round trips per metadata file, where one does,
since Iceberg metadata files are always read whole. The clients are held per
scheme for the life of the process, so every table's reads share one
connection cache instead of dialling per table.

Credentials and endpoint come from opteryx-core's configuration (the process
environment / application default credentials), not from the catalog's
properties. Where the properties name a different S3 endpoint or access key, the
read is refused rather than silently served under a different identity.

A GCS token the catalog vends (`gcs.oauth2.token`) is the exception: the table's
gs:// files, metadata and data, are read with that token and never with Opteryx's
credentials (opteryx-core's `VendedGcsFileSystem`). Writes go through a FileIO
that has only Opteryx's credentials, so to such a table they are refused.

A TENANT's s3:// files are never opened as Opteryx: they are read with the key their
catalog vends, or the workspace's own `aws` key (`s3_filesystem`), and with neither
they are refused. They are not written at all.

Nor are a tenant's gs:// files: unless the catalog vends a token, they are read, written
and deleted as the workspace's own Google account (opteryx_iceberg.google_account), and
refused if it has none.

Writes (Tier 2: CREATE TABLE / INSERT) go through the same surface:
local files directly, S3 and GCS through opteryx_catalog's own FileIO
(opteryx-core's filesystems are read-only) built with opteryx-core's S3
endpoint and credentials, so a write runs under the identity reads do. The
same identity check refuses a write the properties expect elsewhere.

A TENANT's catalog (IcebergMetastore) is also held to `TenantLocations`: gs:// and
s3:// objects only, and none in a bucket the deployment reserves - otherwise a
workspace's catalog could name the worker's own disk, and a mistaken grant on one of
Opteryx's buckets would be enough to read it. An operator's catalog
(UnrestrictedIcebergMetastore) has `AnyLocation`, which admits every location the
reader supports.
"""

from __future__ import annotations

import os
import re
import threading
from io import BytesIO
from typing import BinaryIO

from opteryx.connectors.io_systems import create_filesystem
from opteryx_catalog.iops.base import FileIO
from opteryx_catalog.iops.base import InputFile as BaseInputFile
from opteryx_catalog.iops.base import OutputFile as BaseOutputFile

from opteryx_iceberg.access import WriteRefused
from opteryx_iceberg.access import storage_refusals_explained
from opteryx_iceberg.dataset import _reader_path

# The buckets this deployment owns - its native catalog's data, query results,
# scratch: anything Opteryx's identity can read that is not a customer's lake -
# as a comma-separated list of `gs://<bucket>` / `s3://<bucket>`. Required for a
# tenant's catalog to be read at all: an unset list would mean no bucket is
# protected, so it is refused rather than assumed empty.
RESERVED_BUCKETS_ENV = "OPTERYX_ICEBERG_RESERVED_BUCKETS"

# A bucket name as GCS and S3 accept it: lowercase letters, digits, dots, dashes
# and underscores, alphanumeric at both ends. Anything else - a capital, a
# percent-escape, a userinfo `@`, an empty name - is refused, never normalised,
# so the name compared against the reserved list is the name the store resolves.
_BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")

# Location scheme -> the opteryx-core filesystem protocol that reads it.
_PROTOCOL_BY_SCHEME = {
    "s3": "s3",
    "s3a": "s3",
    "s3n": "s3",
    "gs": "gs",
    "gcs": "gs",
    "file": "file",
    "": "file",
}

_filesystems: dict = {}
_filesystems_lock = threading.Lock()


def _filesystem(protocol: str):
    """The process's one opteryx-core filesystem for `protocol`."""
    with _filesystems_lock:
        filesystem = _filesystems.get(protocol)
        if filesystem is None:
            filesystem = create_filesystem(protocol)
            _filesystems[protocol] = filesystem
        return filesystem


def _resolve(location: str) -> tuple[str, str]:
    """(protocol, path in the form that protocol's filesystem opens)."""
    scheme, separator, remainder = location.partition("://")
    if not separator:
        scheme, remainder = "", location
    protocol = _PROTOCOL_BY_SCHEME.get(scheme)
    if protocol is None:
        raise ValueError(
            f"opteryx-iceberg cannot read {location!r}: scheme {scheme!r} is not supported "
            f"(supported: {sorted(s for s in _PROTOCOL_BY_SCHEME if s)})."
        )
    if protocol == "file":
        path = _reader_path(location)
        if path.startswith("file://"):
            raise ValueError(
                f"opteryx-iceberg cannot read {location!r}: a file:// location on another "
                "host is not a local file."
            )
        return protocol, path
    return protocol, f"{protocol}://{remainder}"


# The properties a REST catalog vends a GCS token in.
GCS_TOKEN = "gcs.oauth2.token"
_GCS_TOKEN_EXPIRY = "gcs.oauth2.token-expires-at"  # milliseconds since the epoch


def _vended_gcs_token(properties: dict) -> tuple[str, float | None]:
    """(token, when it expires in seconds since the epoch, None if not said)."""
    token = properties.get(GCS_TOKEN)
    if not token:
        raise ValueError(
            "The Iceberg catalog supplied a storage token for this table and then stopped."
        )
    return token, _expiry(properties, _GCS_TOKEN_EXPIRY)


def _expiry(properties: dict, name: str) -> float | None:
    """When a vended credential ends, in seconds since the epoch; None if not said."""
    expires_at = properties.get(name)
    if expires_at in (None, ""):
        return None
    try:
        return int(expires_at) / 1000
    except (TypeError, ValueError):
        raise ValueError(f"The Iceberg catalog supplied a {name!r} that is not a time.") from None


def _vended_s3_key(vended: dict) -> tuple:
    """(access key id, secret access key, session token or None, when it expires)."""
    if not vended.get("s3.access-key-id"):
        raise ValueError(
            "The Iceberg catalog supplied an S3 credential for this table and then stopped."
        )
    return (
        vended["s3.access-key-id"],
        vended.get("s3.secret-access-key"),
        vended.get("s3.session-token"),
        _expiry(vended, "s3.session-token-expires-at-ms"),
    )


def s3_filesystem(aws: dict | None, vended: dict, renew):
    """What a tenant's table on S3 is read with: the key its catalog vended for it, else the
    workspace's own (`aws`), else None. `renew` loads the table again and returns `vended`."""
    from opteryx.connectors.io_systems.workspace_s3_filesystem import WorkspaceS3FileSystem

    has_key = bool(vended.get("s3.access-key-id"))
    if not has_key and aws is None:
        return None
    if vended.get("s3.endpoint"):
        raise ValueError(
            "The Iceberg catalog names an S3 endpoint for this table ('s3.endpoint'). "
            "Opteryx reads a workspace's S3 files from AWS only."
        )
    if not has_key:
        return WorkspaceS3FileSystem(aws["region"], aws["access-key-id"], aws["secret-access-key"])
    region = vended.get("client.region") or (aws or {}).get("region")
    if not region:
        raise ValueError(
            "The Iceberg catalog supplied an S3 credential for this table but not its region "
            "('client.region')."
        )
    return WorkspaceS3FileSystem(
        region, *_vended_s3_key(vended), renew=lambda: _vended_s3_key(renew())
    )


def _check_identity(protocol: str, filesystem, properties: dict) -> None:
    """Refuse an access as Opteryx that the properties expect under a different
    identity/endpoint."""
    if protocol == "s3":
        endpoint = str(properties.get("s3.endpoint") or "").rstrip("/")
        if endpoint and endpoint != filesystem.endpoint:
            raise ValueError(
                f"Iceberg properties name S3 endpoint {endpoint!r} but opteryx-core's S3 "
                f"filesystem is configured for {filesystem.endpoint or 'AWS'!r} "
                "(AWS_S3_ENDPOINT). Metadata is read through opteryx-core, so the two must agree."
            )
        access_key = properties.get("s3.access-key-id")
        if access_key and access_key != filesystem.credentials.frozen()[0]:
            raise ValueError(
                "Iceberg properties carry an S3 access key that differs from opteryx-core's "
                "credentials (AWS_ACCESS_KEY_ID / credential chain). Metadata is read through "
                "opteryx-core, so the catalog's vended or configured key would be ignored."
            )
    elif protocol == "gs" and properties.get(GCS_TOKEN):
        raise WriteRefused(
            "opteryx-iceberg can read this table but not write to it: its catalog supplies "
            f"the storage token to use ({GCS_TOKEN}), and writes would use Opteryx's own "
            "credentials instead."
        )


# ── which locations a catalog may name ───────────────────────────────────────


def _object_bucket(location: str) -> tuple[str, str] | None:
    """(protocol, bucket) for a gs:// or s3:// location, None for any other.
    Raises ValueError for an object location whose bucket is not a valid name."""
    scheme, separator, remainder = location.partition("://")
    protocol = _PROTOCOL_BY_SCHEME.get(scheme) if separator else None
    if protocol not in ("gs", "s3"):
        return None
    bucket = remainder.partition("/")[0]
    if not _BUCKET_NAME.fullmatch(bucket):
        raise ValueError(f"{location!r} does not name a valid {protocol}:// bucket")
    return protocol, bucket


def _reserved_buckets() -> frozenset:
    """The deployment's reserved buckets, as (protocol, bucket), from RESERVED_BUCKETS_ENV."""
    if RESERVED_BUCKETS_ENV not in os.environ:
        raise RuntimeError(
            f"{RESERVED_BUCKETS_ENV} is not set. A workspace's Iceberg catalog cannot be read "
            "until the deployment names the buckets no workspace may name (comma-separated "
            "gs://<bucket> / s3://<bucket>)."
        )
    reserved = set()
    for entry in os.environ[RESERVED_BUCKETS_ENV].split(","):
        entry = entry.strip()
        scheme, separator, bucket = entry.partition("://")
        if (
            not separator
            or _PROTOCOL_BY_SCHEME.get(scheme) not in ("gs", "s3")
            or not _BUCKET_NAME.fullmatch(bucket)
        ):
            raise RuntimeError(
                f"{RESERVED_BUCKETS_ENV}: {entry!r} is not gs://<bucket> or s3://<bucket>."
            )
        reserved.add((_PROTOCOL_BY_SCHEME[scheme], bucket))
    return frozenset(reserved)


class NoFileCredential(PermissionError):
    """A tenant's file, and no credential for it but Opteryx's, which is never used."""


class NoGoogleAccount(NoFileCredential):
    """A tenant's gs:// file, and no Google service account made for its workspace."""


_NO_GOOGLE_ACCOUNT = (
    "this workspace has no Google service account of its own, and Opteryx does not open a "
    "workspace's files as itself."
)


class AnyLocation:
    """An OPERATOR's catalog may name every location the reader supports."""

    as_opteryx = True  # files with no other credential are opened with Opteryx's

    def check(self, location: str) -> None:
        return None


class TenantLocations:
    """A TENANT's catalog may name gs:// and s3:// objects outside the
    deployment's reserved buckets, and nothing else.

    A local path would be read from the worker's own disk, which no credential guards. A
    reserved bucket holds data of other workspaces or of Opteryx: the workspace's own
    credential should not open it, and this does not depend on that.
    """

    as_opteryx = False

    def __init__(self):
        self._reserved: frozenset | None = None

    def check(self, location: str) -> None:
        bucket = _object_bucket(location)
        if bucket is None:
            raise PermissionError(
                f"opteryx-iceberg refuses {location!r}: a workspace's catalog may only name "
                "gs:// or s3:// locations."
            )
        if self._reserved is None:
            self._reserved = _reserved_buckets()
        if bucket in self._reserved:
            raise PermissionError(
                f"opteryx-iceberg refuses {location!r}: that bucket belongs to this "
                "deployment, not to the workspace's catalog."
            )


class _ObjectReader:
    """Reads for one set of Iceberg properties, of the locations `policy` admits.

    `renew` loads the table again and returns its properties, for a new token when
    the one in `properties` runs out. `s3` is what s3:// is read with, and `google` the
    `WorkspaceGcs` gs:// is, if not Opteryx's own credentials."""

    def __init__(self, properties: dict, policy, renew=None, s3=None, google=None):
        self._properties = properties
        self.s3 = s3
        self.policy = policy
        self._checked: set = set()
        # what gs:// is read with, if not Opteryx's own credentials
        self.gcs = None if google is None else google.filesystem()
        if properties.get(GCS_TOKEN):
            from opteryx.connectors.io_systems.vended_gcs_filesystem import VendedGcsFileSystem

            self.gcs = VendedGcsFileSystem(
                *_vended_gcs_token(properties),
                renew=None if renew is None else lambda: _vended_gcs_token(renew()),
            )

    def admit(self, location: str) -> None:
        """Refuse a location the policy refuses, and a tenant's that there is no
        credential for but Opteryx's."""
        self.policy.check(location)
        if self.policy.as_opteryx:
            return
        protocol = _resolve(location)[0]
        if protocol == "s3" and self.s3 is None:
            raise NoFileCredential(
                f"opteryx-iceberg cannot read {location!r}: this workspace's catalog did not "
                "supply a credential for its S3 files. This is not supported yet."
            )
        if protocol == "gs" and self.gcs is None:
            raise NoGoogleAccount(
                f"opteryx-iceberg cannot read {location!r}: {_NO_GOOGLE_ACCOUNT}"
            )

    def _open(self, location: str) -> tuple:
        """(filesystem, path) for `location`, once it is admitted."""
        self.admit(location)
        protocol, path = _resolve(location)
        if protocol == "s3" and self.s3 is not None:
            return self.s3, path
        if protocol == "gs" and self.gcs is not None:
            return self.gcs, path
        filesystem = _filesystem(protocol)
        if protocol not in self._checked:
            _check_identity(protocol, filesystem, self._properties)
            self._checked.add(protocol)
        return filesystem, path

    def check(self, location: str) -> None:
        self._open(location)

    def read_ranges(self, location: str, ranges: list[tuple[int, int]]) -> list:
        """The bytes of each (offset, length) of the object at `location`, in order.
        A store that returns any other number of bytes raises."""
        filesystem, path = self._open(location)
        found = filesystem.read_ranges(path, ranges)
        for (offset, length), data in zip(ranges, found, strict=True):
            if len(data) != length:
                raise ValueError(
                    f"opteryx-iceberg asked for {length} bytes at {offset} of {location!r} "
                    f"and was given {len(data)}."
                )
        return found

    def read(self, location: str) -> bytes:
        filesystem, path = self._open(location)
        handle = filesystem.open_input_stream(path)
        try:
            return bytes(handle.memoryview)
        finally:
            handle.close()


class _LocalOutputStream:
    """A local file written to a sibling temp path and renamed into place on
    close, so a reader never sees a partial file; abort removes the temp."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._path = path
        self._temp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        self._handle = open(self._temp, "wb")

    def write(self, data) -> int:
        return self._handle.write(data)

    def close(self) -> None:
        if self._handle.closed:
            return
        self._handle.close()
        os.replace(self._temp, self._path)

    def abort(self) -> None:
        if not self._handle.closed:
            self._handle.close()
        os.unlink(self._temp)


class _ExplainedStream:
    """A write stream whose denial by storage is raised as `WriteRefused`; an
    upload can be refused when it opens, part-way, or as it closes."""

    def __init__(self, stream, location: str):
        self._stream = stream
        self._location = location

    def write(self, data) -> int:
        with storage_refusals_explained(self._location):
            return self._stream.write(data)

    def close(self) -> None:
        with storage_refusals_explained(self._location):
            self._stream.close()

    def abort(self) -> None:
        self._stream.abort()


_catalog_ios: dict = {}
_catalog_ios_lock = threading.Lock()


def _catalog_io(protocol: str):
    """The process's one opteryx_catalog FileIO that writes `protocol` as Opteryx,
    the identity opteryx-core reads it with: opteryx-core's filesystems are
    read-only, and the catalog's own FileIO is what the native catalog writes
    through."""
    with _catalog_ios_lock:
        io = _catalog_ios.get(protocol)
        if io is not None:
            return io
        if protocol == "s3":
            try:
                from botocore.config import Config
            except ModuleNotFoundError as err:
                raise ModuleNotFoundError(
                    "Writing Iceberg tables to S3 needs boto3: "
                    "pip install 'opteryx-iceberg[s3]'"
                ) from err
            from opteryx_catalog.iops.s3 import S3FileIO

            filesystem = _filesystem("s3")
            access_key, secret_key, token = filesystem.credentials.frozen()
            # shortcut: credentials are frozen when the client is built; a
            # rotating session token outlives no process restart - resolve per
            # request if a long-lived writer needs it.
            io = S3FileIO(
                endpoint_url=filesystem.endpoint or None,
                region_name=filesystem.region,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                aws_session_token=token,
                config=Config(s3={"addressing_style": "path" if filesystem.endpoint else "auto"}),
            )
        elif protocol == "gs":
            from opteryx_catalog.iops.gcs import GcsFileIO

            io = GcsFileIO()
        else:
            raise ValueError(f"opteryx-iceberg has no catalog FileIO for protocol {protocol!r}")
        _catalog_ios[protocol] = io
        return io


class _ObjectWriter:
    """Writes, existence checks and deletes for one set of Iceberg properties,
    refused under the same identity check and location policy as reads. `google` is the
    `WorkspaceGcs` gs:// is written with, if not Opteryx's own credentials."""

    def __init__(self, properties: dict, policy, google=None):
        self.properties = properties
        self.policy = policy
        self._google = google
        self._checked: set = set()

    def _target(self, location: str) -> tuple[str, str]:
        self.policy.check(location)
        protocol, path = _resolve(location)
        if protocol == "s3" and not self.policy.as_opteryx:
            raise WriteRefused(
                "opteryx-iceberg reads this workspace's S3 files but does not write to them. "
                "Nothing was changed."
            )
        if protocol != "file" and protocol not in self._checked:
            # a GCS check reads the properties alone, so it needs no filesystem
            filesystem = _filesystem(protocol) if protocol == "s3" else None
            _check_identity(protocol, filesystem, self.properties)
            self._checked.add(protocol)
        if protocol == "gs" and self._google is None and not self.policy.as_opteryx:
            raise NoGoogleAccount(
                f"opteryx-iceberg cannot write {location!r}: {_NO_GOOGLE_ACCOUNT}"
            )
        return protocol, path

    def _io(self, protocol: str):
        if protocol == "gs" and self._google is not None:
            return self._google.catalog_io
        return _catalog_io(protocol)

    def open(self, location: str):
        """A stream with write / close / abort; nothing is visible until close."""
        protocol, path = self._target(location)
        with storage_refusals_explained(location):
            if protocol == "file":
                stream = _LocalOutputStream(path)
            else:
                stream = self._io(protocol).new_output(path).create()
        return _ExplainedStream(stream, location)

    def check(self, location: str) -> None:
        self._target(location)

    def exists(self, location: str) -> bool:
        protocol, path = self._target(location)
        if protocol == "file":
            return os.path.exists(path)
        return self._io(protocol).exists(path)

    def delete(self, location: str) -> None:
        protocol, path = self._target(location)
        if protocol == "file":
            os.unlink(path)
        else:
            self._io(protocol).delete(path)


# ── opteryx_catalog surface ──────────────────────────────────────────────────


class IcebergInputFile(BaseInputFile):
    def __init__(self, location: str, reader: _ObjectReader):
        super().__init__(location)
        self._reader = reader

    def open(self) -> BinaryIO:
        return BytesIO(self._reader.read(self.location))


# Data files a commit of unknown outcome may have published: never deleted.
_kept_files: set = set()


def keep_files(locations) -> None:
    """Refuse every later delete of `locations` in this process. A failed
    statement's data files are deleted by the engine (`metastore.io.delete`),
    which must not happen when its commit may have landed - see
    `opteryx_iceberg.writes._publish`."""
    _kept_files.update(locations)


class IcebergFileIO(FileIO):
    """opteryx_catalog's FileIO surface over the same reads, of the
    locations `policy` admits (`AnyLocation` / `TenantLocations`).

    `reader` is who the table is read for, and the rest are `_ObjectReader`'s."""

    def __init__(
        self, properties: dict | None, policy, reader=None, renew=None, s3=None, google=None
    ):
        self.properties = dict(properties or {})
        self.policy = policy
        self._reader = _ObjectReader(self.properties, policy, renew, s3, google)
        # Who may be answered from a process-wide cache with what this read. Any other
        # credential can open files Opteryx cannot, so what it read is its reader's
        # alone; with no reader to name, this object's alone.
        self.read_as = None if self.data_filesystem is None else (reader or object())
        self.writer = _ObjectWriter(self.properties, policy, google)

    @property
    def data_filesystem(self):
        """The opteryx-core filesystem the table's data files must be read with, or
        None for the engine's own."""
        return self._reader.gcs or self._reader.s3

    def admit(self, location: str) -> None:
        """Refuse a data file the engine may not be handed to read."""
        self._reader.admit(location)

    def new_input(self, location: str) -> IcebergInputFile:
        return IcebergInputFile(location, self._reader)

    def check(self, location: str) -> None:
        """Refuse `location` exactly as reading it would, without reading it."""
        self._reader.check(location)

    def read_ranges(self, location: str, ranges: list[tuple[int, int]]) -> list:
        return self._reader.read_ranges(location, ranges)

    def new_output(self, location: str) -> "IcebergOutputFile":
        return IcebergOutputFile(location, self.writer)

    def read(self, location: str) -> bytes:
        return self._reader.read(location)

    def check_delete(self, location: str) -> None:
        """Refuse `location` exactly as deleting it would, without deleting it."""
        self.writer.check(location)

    def delete_expired(self, location: str) -> None:
        """Delete a file no snapshot uses any more, `keep_files` or not: its commit did
        land, and has since expired."""
        self.writer.delete(location)

    def delete(self, location: str) -> None:
        if location in _kept_files:
            raise PermissionError(
                f"opteryx-iceberg keeps {location!r}: the commit that names it may have landed."
            )
        self.writer.delete(location)


class IcebergOutputFile(BaseOutputFile):
    def __init__(self, location: str, writer: _ObjectWriter):
        super().__init__(location)
        self._writer = writer

    def create(self):
        return self._writer.open(self.location)
