"""What an Iceberg catalog said no with.

`status_code` is the HTTP status of the catalog's answer, or None where there was no
HTTP answer to report (a SQL catalog, a reply that never came). It is named as
`requests` names it: control.opteryx reads it to say why a connection test failed.
"""

from __future__ import annotations


class CatalogError(Exception):
    """An error the catalog reported that has no more specific class below."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class NoSuchTable(CatalogError):
    """The catalog holds no such table."""


class NoSuchNamespace(CatalogError):
    """The catalog holds no such namespace."""


class TableAlreadyExists(CatalogError):
    """The table's name is taken."""


class NamespaceAlreadyExists(CatalogError):
    """The namespace's name is taken."""


class NamespaceNotEmpty(CatalogError):
    """The namespace still holds something."""


class CommitConflict(CatalogError):
    """A commit's requirement was not met: the table changed, or its name was taken."""
