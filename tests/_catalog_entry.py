"""A workspace bound to an Iceberg catalog, with its own Opteryx catalog entry beside it.

The entry is the real `OpteryxCatalog` over an in-memory Firestore: enough of one for what
the entry keeps, which is definitions. What the platform would submit to run unattended is
kept in `jobs`; `work()` runs it as worker.opteryx does."""

from __future__ import annotations

import re
from unittest.mock import patch

from opteryx_catalog import OpteryxCatalog
from opteryx_catalog import trigger_firing

import opteryx
from opteryx import connectors
from opteryx.connectors import Resolution
from opteryx.connectors.local_store_connector import LocalStoreConnector
from opteryx.connectors.opteryx_connector import OpteryxConnector


class _Document:
    def __init__(self, path: str):
        self.path = path
        self.id = path.rsplit("/", 1)[-1]
        self.data: dict | None = None
        self.held: dict[str, _Collection] = {}

    @property
    def reference(self):
        return self

    @property
    def exists(self) -> bool:
        return self.data is not None

    def get(self, *_args, **_kwargs):
        seen = _Document(self.path)
        seen.data = self.to_dict()
        return seen

    def to_dict(self):
        return None if self.data is None else dict(self.data)

    def set(self, data, merge=False):
        self.data = {**(self.data or {}), **data} if merge else dict(data)

    def update(self, data):
        if self.data is None:
            raise KeyError(self.id)
        self.data.update(data)

    def delete(self):
        self.data = None

    def collection(self, name: str) -> _Collection:
        return self.held.setdefault(name, _Collection(f"{self.path}/{name}"))

    def collections(self):
        return [held for held in self.held.values() if held.list_documents()]


class _Collection:
    def __init__(self, path: str):
        self.path = path
        self.documents: dict[str, _Document] = {}

    def document(self, name: str) -> _Document:
        return self.documents.setdefault(name, _Document(f"{self.path}/{name}"))

    def stream(self, **_kwargs):
        return [document.get() for document in self.documents.values() if document.exists]

    def list_documents(self):
        return [d for d in self.documents.values() if d.exists or d.collections()]


class _Writes:
    """A batch, and as much of a transaction as `firestore.transactional` drives."""

    _read_only = False
    _max_attempts = 1
    _id = b"transaction"

    def __init__(self):
        self.writes = []

    def set(self, document, data, merge=False):
        self.writes.append(lambda: document.set(data, merge))

    def update(self, document, data):
        self.writes.append(lambda: document.update(data))

    def delete(self, document):
        self.writes.append(document.delete)

    def commit(self):
        for write in self.writes:
            write()
        self.writes = []

    _commit = commit

    def _begin(self, **_kwargs):
        pass

    def _clean_up(self):
        self.writes = []

    _rollback = _clean_up


class _Group:
    """Every document in collections of one name, filtered by equality."""

    def __init__(self, documents):
        self.documents = documents

    def where(self, filter):  # noqa: A002 - Firestore's name for it
        field, value = filter.field_path.strip("`"), filter.value
        return _Group([d for d in self.documents if d.to_dict().get(field) == value])

    def stream(self):
        return self.documents


class _Firestore:
    def __init__(self):
        self.root: dict[str, _Collection] = {}

    def collection(self, name: str) -> _Collection:
        return self.root.setdefault(name, _Collection(name))

    def get_all(self, documents):
        return [document.get() for document in documents]

    def collection_group(self, name: str) -> _Group:
        found, left = [], list(self.root.values())
        while left:
            collection = left.pop()
            if collection.path.endswith(f"/{name}"):
                found += collection.stream()
            for document in collection.documents.values():
                left += document.held.values()
        return _Group(found)

    def batch(self):
        return _Writes()

    transaction = batch


class BoundWorkspace:
    """`workspace`, whose tables are in `metastore` with the settings `binding`."""

    def __init__(self, workspace: str, metastore, **binding):
        self.workspace = workspace
        self.jobs: list[str] = []
        entry = object.__new__(OpteryxCatalog)
        entry.workspace = workspace
        entry.io = None
        entry.gcs_bucket = None
        entry.firestore_client = _Firestore()
        entry._catalog_ref = entry.firestore_client.collection(workspace)
        entry._catalog_ref.document("$properties").set(
            {"owner": "tests", "egress_protection": False, "catalog": {"kind": "iceberg"}}
        )
        self.entry = entry
        self._patches = [
            patch.object(connectors, "_workspace_resolver", self._resolver(metastore, binding)),
            patch.object(
                connectors,
                "_workspace_settings_resolver",
                self._resolver(lambda *_, **__: entry, {}),
            ),
            patch.object(trigger_firing, "_post_job", side_effect=self._submitted),
            patch("opteryx_catalog.opteryx_catalog.send_webhook"),
        ]
        self.session = opteryx.session(user="tests")

    def _resolver(self, catalog, config):
        resolution = Resolution(
            connector=OpteryxConnector, config={"catalog": catalog, **config}, version="1"
        )
        return lambda name: resolution if name == self.workspace else None

    def beside(self, name: str, root) -> None:
        """Another workspace, on local disk, that this one's entry holds the settings of."""
        connectors.register_workspace(name, LocalStoreConnector, store_root=str(root))
        local = Resolution(connector=LocalStoreConnector, config={"store_root": str(root)})
        ours = connectors._workspace_settings_resolver
        connectors._workspace_settings_resolver = lambda at: local if at == name else ours(at)

    def _submitted(self, payload):
        self.jobs.append(payload["sql_text"])
        return {"execution_id": str(len(self.jobs))}

    def __enter__(self):
        for each in self._patches:
            each.start()
        return self

    def __exit__(self, *_):
        for each in self._patches:
            each.stop()

    def run(self, sql: str):
        return list(self.session.execute_to_morsels(sql.format(ws=self.workspace)))

    def rows(self, sql: str) -> list[tuple]:
        out = []
        for morsel in self.run(sql):
            out.extend(zip(*[morsel.column(name).to_pylist() for name in morsel.column_names]))
        return out

    def work(self) -> list[str]:
        """Run the jobs submitted since the last call, and those they submit in turn."""
        done = []
        while self.jobs:
            sql = self.jobs.pop(0)
            done.append(sql)
            task = re.match(r"EXECUTE (\S+)", sql)
            try:
                self.run(sql)
            except Exception:
                if task:
                    self.entry.mark_task_fired(task[1], "failed")
                raise
            if task:
                window = re.search(r"(\d+) AS current_version", sql)
                self.entry.mark_task_fired(
                    task[1], "succeeded", window_to=int(window[1]) if window else None
                )
        return done
