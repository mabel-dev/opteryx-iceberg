"""Whether a workspace's Iceberg catalog may be written, and what to say when
something refuses.

A connected catalog is READ-ONLY unless the metastore is opened with
`access="read_write"`: the lake is the customer's, and holding a credential that
could write to it is not permission to. In the hosted product that is the workspace
property `writes`, set with `ALTER WORKSPACE`, never part of the saved catalog
configuration. The engine asks (`IcebergMetastore.require_writes`) while it plans a
statement; the checks here are the backstop. The default lives here, so a caller
that passes no setting cannot write.

With writes allowed, the catalog or the bucket can still say no. Every such
refusal becomes one `WriteRefused` naming who refused, the status and the
service's own words. `is_final` is the one rule for whether a failed commit
certainly did not land, which is what makes it safe to delete its files.
"""

from __future__ import annotations

import errno
import re
from contextlib import contextmanager

from opteryx.exceptions import PermissionsError
from opteryx.exceptions import ReadOnlyConnectorError
from pyiceberg.exceptions import BadRequestError
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.exceptions import ForbiddenError
from pyiceberg.exceptions import NamespaceAlreadyExistsError
from pyiceberg.exceptions import NamespaceNotEmptyError
from pyiceberg.exceptions import NoSuchNamespaceError
from pyiceberg.exceptions import NoSuchTableError
from pyiceberg.exceptions import RESTError
from pyiceberg.exceptions import TableAlreadyExistsError
from pyiceberg.exceptions import UnauthorizedError

READ = "read"
READ_WRITE = "read_write"

_MESSAGE_LIMIT = 300

# What pyiceberg raises for an answer the catalog gave. NotImplementedError is
# its 501; it is also what this package raises for what it does not support, so
# it only counts when it carries an HTTP status.
_CATALOG_ERRORS = (
    CommitFailedException,
    NamespaceAlreadyExistsError,
    NamespaceNotEmptyError,
    NoSuchNamespaceError,
    NoSuchTableError,
    NotImplementedError,
    RESTError,
    TableAlreadyExistsError,
)

_UNSUPPORTED = "The service does not offer this operation."
_ADVICE = {
    401: "It did not accept the workspace's credential.",
    403: "Ask the catalog's administrator for write access.",
    404: (
        "The service may answer this way to hide a missing permission, or what the "
        "statement names may just have been removed."
    ),
    405: _UNSUPPORTED,
    409: "If trying again gives the same answer, ask the catalog's administrator.",
    501: _UNSUPPORTED,
}


class WriteRefused(PermissionsError):
    """The Iceberg catalog, or the storage under it, refused a write."""


def check_access(access: str) -> str:
    if access not in (READ, READ_WRITE):
        raise ValueError(f"opteryx-iceberg: 'access' must be {READ!r} or {READ_WRITE!r}.")
    return access


def http_status(exc: BaseException) -> int | None:
    """The HTTP status pyiceberg raised `exc` for, None when there was no reply."""
    return getattr(getattr(exc.__cause__, "response", None), "status_code", None)


def is_final(exc: BaseException) -> bool:
    """Whether `exc` says for certain that a commit did NOT land. A 5xx, a request
    timeout or a dropped connection does not: the catalog may have applied it."""
    status = http_status(exc)
    if status is not None:
        return status == 501 or (400 <= status < 500 and status != 408)
    return isinstance(
        exc,
        (
            BadRequestError,
            CommitFailedException,
            ForbiddenError,
            NoSuchNamespaceError,
            NoSuchTableError,
            NotImplementedError,  # refused by the client, before anything was sent
            TableAlreadyExistsError,
            UnauthorizedError,
        ),
    )


def _words(text: object) -> str:
    """A service's message on one line, cut to a readable length."""
    line = " ".join(str(text).split())
    return line if len(line) <= _MESSAGE_LIMIT else f"{line[:_MESSAGE_LIMIT]}..."


class WriteAccess:
    """One workspace's permission to write its catalog."""

    def __init__(self, workspace: str, access: str = READ, catalog=None):
        self.workspace = workspace
        self.access = check_access(access)
        self._catalog = catalog

    def require(self, *capabilities: str) -> None:
        """Refuse before any work is done: when the workspace is read-only, or when
        the service publishes the operations it offers and one of `capabilities`
        (names on pyiceberg's `Capability`) is not among them."""
        if self.access != READ_WRITE:
            raise ReadOnlyConnectorError(
                f"Workspace `{self.workspace}` is connected to its Iceberg catalog read-only, "
                f"so nothing was changed. A workspace owner can allow writes with "
                f"`ALTER WORKSPACE {self.workspace} SET writes TO ON`."
            )
        from pyiceberg.catalog.rest import Capability

        offered = getattr(self._catalog, "_supported_endpoints", None)
        if offered is None:
            return  # not a REST catalog
        for name in capabilities:
            endpoint = getattr(Capability, name)
            if endpoint not in offered:
                raise WriteRefused(
                    f"The Iceberg catalog for workspace `{self.workspace}` does not offer the "
                    f"operation this write needs ({endpoint}). Nothing was changed."
                )

    @contextmanager
    def refusals_explained(self):
        """Raise a catalog's refusal as `WriteRefused`. Anything that is not a clear
        refusal passes through as it is."""
        try:
            yield
        except _CATALOG_ERRORS as exc:
            status = http_status(exc)
            if status is None:
                if isinstance(exc, ForbiddenError):
                    status = 403
                elif isinstance(exc, UnauthorizedError):
                    status = 401
                else:
                    raise
            if not is_final(exc):
                raise
            message = (
                f"The Iceberg catalog for workspace `{self.workspace}` refused this write "
                f"({status}): {_words(exc)} - Nothing was changed."
            )
            advice = _ADVICE.get(status)
            raise WriteRefused(f"{message} {advice}" if advice else message) from exc


def _storage_denied(exc: BaseException | None) -> bool:
    while exc is not None:
        response = getattr(exc, "response", None)  # botocore's ClientError
        if isinstance(response, dict):
            status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status in (401, 403):
                return True
        if isinstance(exc, OSError):
            if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
                return True
            # opteryx_catalog's GcsFileIO puts the status in the text only
            if re.search(r"\bstatus (401|403)\b", str(exc)):
                return True
        exc = exc.__cause__
    return False


@contextmanager
def storage_refusals_explained(location: str):
    """Raise storage's denial of a write to `location` as `WriteRefused`. Files are
    written before the commit that names them, so the table is untouched."""
    try:
        yield
    except Exception as exc:
        if not _storage_denied(exc):
            raise
        scheme, separator, rest = location.partition("://")
        place = f"{scheme}://{rest.partition('/')[0]}" if separator and scheme != "file" else location
        raise WriteRefused(
            f"Storage refused a write to `{place}`: {_words(exc)} - The table was not changed. "
            "Opteryx needs permission to create objects there."
        ) from exc
