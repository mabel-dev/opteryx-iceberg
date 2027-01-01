"""Google as a workspace's own service account, never as Opteryx.

Opteryx makes one account per workspace, and the customer grants that account access to
their catalog and bucket. The process only needs leave to act as the accounts
(`roles/iam.serviceAccountTokenCreator`).
"""

from __future__ import annotations

import datetime
import threading
from functools import cached_property

CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
_READ_FILES = "https://www.googleapis.com/auth/devstorage.read_only"
_WRITE_FILES = "https://www.googleapis.com/auth/devstorage.read_write"


def credentials_as(email: str, scopes: list[str]):
    """Short-lived credentials of the account `email`, which renew themselves. Nothing is
    fetched until they are used."""
    import google.auth
    from google.auth import impersonated_credentials

    process, _ = google.auth.default(scopes=[CLOUD_PLATFORM])
    return impersonated_credentials.Credentials(
        source_credentials=process, target_principal=email, target_scopes=scopes
    )


class WorkspaceGcs:
    """gs:// as the workspace's account `email`, for one catalog binding."""

    def __init__(self, email: str, writes: bool):
        self._email = email
        self._scopes = [_WRITE_FILES if writes else _READ_FILES]
        self._lock = threading.Lock()

    @cached_property
    def _credentials(self):
        return credentials_as(self._email, self._scopes)

    def _token(self) -> tuple[str, float]:
        """(token, when it expires in seconds since the epoch)."""
        from google.auth.transport.requests import Request

        with self._lock:
            credentials = self._credentials
            if not credentials.valid:
                credentials.refresh(Request())
            expiry = credentials.expiry.replace(tzinfo=datetime.UTC)
            return credentials.token, expiry.timestamp()

    def filesystem(self):
        """A filesystem for one table: the object versions it holds are one statement's."""
        from opteryx.connectors.io_systems.vended_gcs_filesystem import VendedGcsFileSystem

        # Already expired, so the first read fetches the token and a table that is only
        # looked up does not. The placeholder is never sent.
        return VendedGcsFileSystem("unfetched", 0, renew=self._token)

    @cached_property
    def catalog_io(self):
        """The opteryx_catalog FileIO that writes and deletes as the account."""
        from opteryx_catalog.iops.gcs import GcsFileIO

        return GcsFileIO(self._credentials)
