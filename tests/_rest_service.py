"""A working Iceberg REST catalog on 127.0.0.1, over a SQL catalog on disk.

Every request is recorded. `faults` holds what to do to coming requests instead of
answering them, by (method, path ending): see `Service.fail`.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs
from urllib.parse import unquote

from pyiceberg.catalog.sql import SqlCatalog

from opteryx_iceberg import errors
from opteryx_iceberg.pyiceberg_catalog import PyIcebergCatalog

_STATUS = {
    errors.NoSuchTable: 404,
    errors.NoSuchNamespace: 404,
    errors.TableAlreadyExists: 409,
    errors.NamespaceAlreadyExists: 409,
    errors.NamespaceNotEmpty: 409,
    errors.CommitConflict: 409,
}


class Service:
    def __init__(self, root, config=None, page_size=None, tokens=None):
        """`tokens`: the tokens to issue, in order; each request must then carry one
        that is in `accepted`."""
        (root / "warehouse").mkdir()
        self.root = root
        self.backing = PyIcebergCatalog(
            SqlCatalog(
                "backing",
                uri=f"sqlite:///{root / 'catalog.db'}",
                warehouse=f"file://{root / 'warehouse'}",
            )
        )
        self.config = {"defaults": {}, "overrides": {"prefix": "a/b"}, **(config or {})}
        self.page_size = page_size
        self.tokens = None if tokens is None else iter(tokens)
        self.accepted = set()
        self.requests = []
        self.faults = []
        self.staged = {}
        self.table_response = {}  # merged into every table served
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path, _, query = self.path.partition("?")
                request = SimpleNamespace(
                    method=self.command, path=path, query=query, headers=self.headers, body=body
                )
                service.requests.append(request)
                fault = service._fault(request)
                if fault and not fault.after:
                    return self._send(fault)
                status, answer = service._answer(request)
                if fault:
                    return self._send(fault)
                self._reply(status, b"" if answer is None else json.dumps(answer).encode())

            def _send(self, fault):
                if fault.delay:
                    time.sleep(fault.delay)
                if fault.status is None:
                    self.close_connection = True  # no reply at all
                else:
                    self._reply(fault.status, fault.body)

            def _reply(self, status, data):
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_POST = do_HEAD = do_DELETE = answer

        class Server(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass  # a client that gave up waiting

        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.uri = f"http://127.0.0.1:{self.server.server_port}/api"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def fail(self, method, ending, status=None, body=b"", after=False, delay=0):
        """Answer the next `method` request whose path ends with `ending` with
        `status` and `body`, or not at all. With `after`, do what it asks first."""
        self.faults.append(
            SimpleNamespace(
                method=method, ending=ending, status=status, body=body, after=after, delay=delay
            )
        )

    def _fault(self, request):
        for fault in self.faults:
            if fault.method == request.method and request.path.endswith(fault.ending):
                self.faults.remove(fault)
                return fault
        return None

    def seen(self, method=None):
        return [f"{r.method} {r.path}" for r in self.requests if method in (None, r.method)]

    def _answer(self, request):
        path = request.path.removeprefix("/api/v1/")
        if path == "oauth/tokens":
            token = next(self.tokens)
            self.accepted = {token}
            return 200, {"access_token": token, "token_type": "bearer", "expires_in": 3600}
        if self.tokens is not None:
            token = (request.headers["Authorization"] or "").removeprefix("Bearer ")
            if token not in self.accepted:
                return self._error(401, "expired")
        if path == "config":
            return 200, self.config
        parts = path.removeprefix("a/b/").split("/")
        body = json.loads(request.body) if request.body else {}
        try:
            return self._route(request.method, parts, parse_qs(request.query), body)
        except errors.CatalogError as exc:
            return self._error(_STATUS[type(exc)], str(exc))

    def _error(self, status, message):
        return status, {"error": {"message": message, "type": "Refused", "code": status}}

    def _page(self, query, name, items):
        if self.page_size is None:
            return 200, {name: items}
        start = int(query.get("pageToken", ["0"])[0])
        end = start + self.page_size
        more = {"next-page-token": str(end)} if end < len(items) else {"next-page-token": None}
        return 200, {name: items[start:end], **more}

    def _route(self, method, parts, query, body):
        if (method, parts) == ("POST", ["tables", "rename"]):
            source, target = (
                (*body[end]["namespace"], body[end]["name"]) for end in ("source", "destination")
            )
            self.backing.rename_table(source, target)
            return 204, None
        namespace = tuple(unquote(parts[1]).split("\x1f")) if len(parts) > 1 else ()
        table = (*namespace, unquote(parts[3])) if len(parts) > 3 else ()
        catalog = self.backing
        match (method, len(parts)):
            case ("GET", 1):
                return self._page(query, "namespaces", catalog.list_namespaces())
            case ("POST", 1):
                catalog.create_namespace(tuple(body["namespace"]))
                return 200, body
            case ("GET" | "HEAD", 2):
                if not catalog.namespace_exists(namespace):
                    raise errors.NoSuchNamespace("no such namespace")
                return 200, {"namespace": namespace, "properties": {}}
            case ("DELETE", 2):
                catalog.drop_namespace(namespace)
                return 204, None
            case ("GET", 3):
                names = [
                    {"namespace": t[:-1], "name": t[-1]} for t in catalog.list_tables(namespace)
                ]
                return self._page(query, "identifiers", names)
            case ("POST", 3):
                identifier = (*namespace, body["name"])
                stage = body["stage-create"]
                made = catalog.create_table(identifier, body["schema"], body["properties"], stage)
                if stage:
                    self.staged[identifier] = made
                return self._table(made)
            case ("GET", 4):
                return self._table(catalog.load_table(table))
            case ("HEAD", 4):
                return (204 if catalog.table_exists(table) else 404), None
            case ("POST", 4):
                if body["requirements"] == [{"type": "assert-create"}]:
                    target = self.staged.pop(table)
                else:
                    target = catalog.load_table(table)
                catalog.commit(target, body["requirements"], body["updates"])
                return self._table(catalog.load_table(table))
            case ("DELETE", 4):
                catalog.drop_table(table)
                return 204, None
        raise AssertionError((method, parts))

    def _table(self, table):
        return 200, {"metadata": table.metadata.json, "config": {}, **self.table_response}
