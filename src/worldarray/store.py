"""Where an array's files are, reading its metadata documents, and opening it.

Everything goes through tensorstore's kvstore: ``zarr.json``, ``.zarray``, ``.zattrs``,
``.zgroup``, ``attributes.json`` and ``info`` are read as bytes and parsed here, so no
zarr-python is involved. Remote stores are read the way a public dataset most likely lets
one in, with credentials only when a public read is refused (spec, Conventions 5).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import tensorstore as ts

from .context import watch
from .retry import Retry, with_retries

logger = logging.getLogger(__name__)
T = TypeVar("T")

PRECOMPUTED_PREFIX = "precomputed://"
GCS_PUBLIC_URL = "https://storage.googleapis.com"
METADATA_RETRIES = {"max_retries": 5, "initial_delay": "0.2s", "max_delay": "2s"}
PROBE_KEYS = ("zarr.json", ".zarray", ".zgroup", "info", "attributes.json")

_SCHEME = re.compile(r"^(s3|gs|http|https|file|memory)://")
_REMOTE = ("s3://", "gs://", "http://", "https://")
# a Windows drive's root as normalize_path writes it (D:/), which tensorstore will not open
_DRIVE_ROOT = re.compile(r"^[A-Za-z]:/$")
# a Windows path's root as normalize_path writes it, with its slash: a drive's, or a network
# share's (//host/share/, which tensorstore opens); on POSIX //host/share is a plain path
_WINDOWS_ROOT = re.compile(r"^(?:[A-Za-z]:|//[^/]+/[^/]+)/$") if os.name == "nt" else _DRIVE_ROOT

# the Retry that documents and opens wait under: the policy of the public call they serve
_documents_retry: contextvars.ContextVar[Retry | None] = contextvars.ContextVar(
    "worldarray_documents_retry", default=None
)


# ---------------------------------------------------------------------------
# Paths


def normalize_path(path: str) -> str:
    """``precomputed://`` dropped, trailing slashes dropped, a local path made absolute.

    A Windows path comes back with forward slashes (``D:/data/a.zarr``), which Windows and
    tensorstore both read: everything here, and every key tensorstore appends, splits and
    joins on ``/``. A drive's root keeps its slash (``D:/``: ``D:`` alone is the drive's
    current directory), and so does a network share's (``//host/share/``)."""
    path = str(path)
    if path.startswith(PRECOMPUTED_PREFIX):
        path = path[len(PRECOMPUTED_PREFIX) :]
    if _SCHEME.match(path):
        return path.rstrip("/")
    if os.sep == "/":
        return os.path.abspath(path.rstrip("/") or "/")
    drive, rest = os.path.splitdrive(os.path.abspath(path).replace(os.sep, "/"))
    return drive + (rest.rstrip("/") or "/")


def is_remote(path: str) -> bool:
    return normalize_path(path).startswith(_REMOTE)


def parent(path: str) -> str | None:
    """The containing directory or URL prefix; None at a root (``/``, ``D:/``,
    ``//host/share/``, ``s3://bucket``)."""
    path = normalize_path(path)
    m = _SCHEME.match(path)
    head = m.group(0) if m else ""
    rest = path[len(head) :]
    if _WINDOWS_ROOT.match(rest):
        return None
    if "/" not in rest.strip("/"):
        return None if (head or rest == "/") else "/"
    up = head + rest.rsplit("/", 1)[0]
    return up + "/" if _WINDOWS_ROOT.match(up + "/") else up


def is_root(path: str | None) -> bool:
    """The filesystem root, a URL's host or bucket root, or nothing: never probed for documents."""
    if path is None:
        return True
    path = normalize_path(path)
    if path == "/" or _WINDOWS_ROOT.match(path):
        return True
    m = _SCHEME.match(path)
    return bool(m) and "/" not in path[len(m.group(0)) :].strip("/")


GUARD_GCE_METADATA = True  # see kvstore_specs


def basename(path: str) -> str:
    """The last component of a path or URL (``s3://b/a/s0`` gives ``s0``); a trailing slash
    is dropped first."""
    return normalize_path(path).rsplit("/", 1)[-1]


def join(base: str, *parts: str) -> str:
    """``base`` and ``parts`` joined by single slashes, keeping a URL's scheme
    (``join("s3://b/a/", "s0")`` gives ``s3://b/a/s0``). Public, with ``parent`` and
    ``basename``; like them it normalizes ``base`` first (a local path made absolute)."""
    return "/".join([normalize_path(base).rstrip("/"), *(p.strip("/") for p in parts)])


# ---------------------------------------------------------------------------
# Access


@functools.lru_cache(maxsize=1)
def _on_google_cloud() -> bool:
    """A Google VM or GKE node, decided with no network call: the environment names a
    metadata host, or the machine's DMI product name says Google."""
    if os.environ.get("GCE_METADATA_HOST") or os.environ.get("GCE_METADATA_ROOT"):
        return True
    try:
        with open("/sys/class/dmi/id/product_name") as f:
            return f.read().strip().startswith("Google")
    except OSError:
        return False


def kvstore_specs(root: str) -> list[dict]:
    """The tensorstore kvstore specs that read the directory ``root``, in the order to try
    them. ``s3://``: anonymously, then AWS's default credentials (S3 refuses even a public
    read signed with a stale or foreign key). ``gs://``: Google's default credentials
    (anonymous without any), then the bucket's public https URL for credentials that are
    there but broken (``TENSORSTORE_GCS_HTTP_URL`` moves it). Anything else: one way. Each
    root ends in ``/`` because tensorstore concatenates keys literally."""
    root = normalize_path(root).rstrip("/") + "/"  # "/" stays "/", never "//"
    if not _SCHEME.match(root):
        return [{"driver": "file", "path": root}]
    spec = ts.KvStore.Spec(root).to_json()
    if spec["driver"] == "s3":
        extra: dict = {}
        endpoint = os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
        if endpoint:  # an S3-compatible endpoint (MinIO, moto, a mirror), as the AWS tools read it
            extra["endpoint"] = endpoint
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if region:
            extra["aws_region"] = region
        return [{**spec, **extra, "aws_credentials": {"type": t}} for t in ("anonymous", "default")]
    if spec["driver"] == "gcs":
        if GUARD_GCE_METADATA and not _on_google_cloud():
            # off Google Cloud, tensorstore's probe of the GCE metadata server for credentials
            # stalls every gs:// open for seconds; point it at a name that fails at once. On a
            # Google machine the server is real and the credentials it serves must keep working
            os.environ.setdefault("GCE_METADATA_ROOT", "metadata.google.internal.invalid")
        public = (os.environ.get("TENSORSTORE_GCS_HTTP_URL") or GCS_PUBLIC_URL).rstrip("/")
        return [
            spec,
            {
                "driver": "http",
                "base_url": public,
                "path": f"/{spec['bucket']}/{spec.get('path', '')}",
            },
        ]
    return [spec]


class Refused(Exception):
    """A read was refused for want of credentials (not a missing key, not a network error)."""


# An OAuth 2.0 token endpoint's error codes (RFC 6749, 5.2), the string "error" member of the
# body it answers; a store's own error bodies hold an object there. Quotes may come escaped.
_TOKEN_ERROR = re.compile(
    r'error\\*"\s*:\s*\\*"(?:invalid_grant|invalid_client|invalid_request|invalid_scope'
    r'|unauthorized_client|unsupported_grant_type)\\*"'
)


def login_failed(error: BaseException) -> bool:
    """``error`` came from getting an access token, before any request reached the store: a
    stale Google login (HTTP 400 ``invalid_grant``, which starts neither refusal code), a
    rejected client, or (up to tensorstore 0.1.85) a token endpoint out of reach. Up to
    0.1.85 tensorstore names its oauth2 code among the error's source locations; 0.1.86
    leaves source locations out, so the token endpoint's own error code is matched too."""
    message = str(error)
    return "tensorstore/internal/oauth2/" in message or bool(_TOKEN_ERROR.search(message))


def is_refused(error: BaseException) -> bool:
    return (
        isinstance(error, Refused)
        or str(error).startswith(("PERMISSION_DENIED", "UNAUTHENTICATED"))
        or login_failed(error)
    )


_admitted: dict[tuple[str, str], int] = {}  # (driver, bucket) -> index of the spec let in
_admitted_lock = threading.Lock()


def with_access(specs: Sequence[dict], attempt: Callable[[dict], T]) -> T:
    """``attempt(spec)`` with each spec in turn, moving on only while access is refused; the
    way that worked is tried first next time, for its bucket. Any other error, and the last
    refusal, is raised; after a refusal, with the first refusal as its cause, since that
    can be the reason the read failed (a stale login passed over for a public URL that
    refuses too)."""
    if len(specs) == 1:
        return attempt(specs[0])
    key = (specs[0]["driver"], specs[0].get("bucket", ""))
    with _admitted_lock:
        first = _admitted.get(key, 0)
    order = [first] + [i for i in range(len(specs)) if i != first]
    refusal: BaseException | None = None
    for i in order[:-1]:
        try:
            result = attempt(specs[i])
        except Exception as e:
            if not is_refused(e):
                raise
            refusal = refusal or e
            logger.info(
                "%s refused a read (%s); trying the next way in", key, str(e).splitlines()[0][:200]
            )
            continue
        with _admitted_lock:
            _admitted[key] = i
        return result
    try:
        result = attempt(specs[order[-1]])
    except Exception as e:
        if refusal is None or e.__cause__ is not None:
            raise
        raise e from refusal
    with _admitted_lock:
        _admitted[key] = order[-1]
    return result


@contextlib.contextmanager
def documents_retried(retry: Retry | None):
    """Metadata documents read or written, and stores opened, inside this block are timed
    out and retried per ``retry`` as reads of no bytes; ``None`` keeps the enclosing
    policy, else ``Retry()`` (spec, Behaviour 6)."""
    token = _documents_retry.set(retry) if retry is not None else None
    try:
        yield
    finally:
        if token is not None:
            _documents_retry.reset(token)


def retried_documents(fn: Callable[..., T]) -> Callable[..., T]:
    """``fn`` run under ``documents_retried(retries)``, ``retries`` being its keyword."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with documents_retried(kwargs.get("retries")):
            return fn(*args, **kwargs)

    return run


def _where(spec: dict, key: str = "") -> str:
    if spec["driver"] == "file":
        return spec["path"] + key
    if spec["driver"] == "http":
        return spec["base_url"].rstrip("/") + "/" + spec.get("path", "").lstrip("/") + key
    return f"{spec['driver']}://{spec.get('bucket', '')}/{spec.get('path', '')}{key}"


def _wait(start: Callable[[], Any], spec: dict, what: str, verb: str) -> Any:
    """``start().result()`` for a document or an open: a server that accepts and never
    answers would otherwise hold it forever (tensorstore's own request retries run inside
    each attempt)."""
    retry = _documents_retry.get() or Retry()
    remote = spec["driver"] in ("http", "gcs", "s3")
    return with_retries(start, 0, retry, remote=remote, what=what, verb=verb)


def metadata_spec(spec: dict) -> dict:
    """``spec`` with its requests' retries capped, so a mistyped host fails in seconds."""
    if spec["driver"] not in ("s3", "gcs", "http"):
        return spec
    return {**spec, "context": {f"{spec['driver']}_request_retries": METADATA_RETRIES}}


@functools.lru_cache(maxsize=512)
def _metadata_kvstore(spec_json: str, gcs_url: str | None) -> ts.KvStore:
    """One opened kvstore per spec, and per ``TENSORSTORE_GCS_HTTP_URL``: tensorstore's gcs
    driver reads that variable when the store is opened, so a cached store would keep
    talking to the host the variable named then."""
    spec = json.loads(spec_json)
    return _wait(lambda: ts.KvStore.open(metadata_spec(spec)), spec, _where(spec), "open")


def _metadata_kv(spec: dict) -> ts.KvStore:
    return _metadata_kvstore(
        json.dumps(spec, sort_keys=True), os.environ.get("TENSORSTORE_GCS_HTTP_URL")
    )


def _read_keys(spec: dict, keys: Sequence[str]) -> dict[str, bytes | None | BaseException]:
    """``keys`` under one way in, their reads begun at once: one round trip, not one per key
    (an http open probes five). Each value is the document, None when it is missing, or the
    error its read raised; after an error other than a refusal the rest are cancelled and
    left out, so a server that never answers costs one key's attempts, not five, and so
    does a failed login, which every key would meet."""
    kv = _metadata_kv(spec)
    started = {key: kv.read(key) for key in keys}
    out: dict[str, bytes | None | BaseException] = {}
    for key in keys:
        first = [started[key]]

        def start(key=key, first=first):
            return first.pop() if first else kv.read(key)

        try:
            result = _wait(start, spec, _where(spec, key), "read")
        except Exception as e:  # noqa: BLE001  the caller decides what a failed key means
            out[key] = e
            if not is_refused(e) or login_failed(e):
                for future in started.values():
                    future.cancel()
                return out
            continue
        out[key] = None if result.state == "missing" else bytes(result.value)
    return out


def _read_key(spec: dict, key: str) -> bytes | None:
    value = _read_keys(spec, [key])[key]
    if isinstance(value, BaseException):
        raise value
    return value


def _write_key(spec: dict, key: str, data: bytes) -> None:
    kv = _metadata_kv(spec)
    _wait(lambda: kv.write(key, data), spec, _where(spec, key), "write")


class Location:
    """A directory (local or a URL) and the ways in to it. ``let_in``: a probe has already
    got in here, at this directory or the node below it, so each document is read under the
    way that got in and a refusal is a missing document (a bucket with listing off answers
    403 for a key that is not there), not a reason to try the next way."""

    def __init__(self, root: str, *, let_in: bool = False):
        self.root = normalize_path(root)
        self.specs = kvstore_specs(self.root)
        self.let_in = let_in

    def read(self, key: str) -> bytes | None:
        if _DRIVE_ROOT.match(self.root):  # see read_many
            return None
        if self.let_in:
            return self.read_many([key])[key]
        return with_access(self.specs, lambda spec: _read_key(spec, key))

    def read_json(self, key: str) -> dict | None:
        data = self.read(key)
        return None if data is None else json.loads(data)

    def write(self, key: str, data: bytes) -> None:
        """One document under this location (the write side's group documents and
        ``.zattrs``); the same ways in as a read, an anonymous S3 way refused and skipped."""
        with_access(self.specs, lambda spec: _write_key(spec, key, data))

    def write_json(self, key: str, doc: dict) -> None:
        self.write(key, (json.dumps(doc, indent=2) + "\n").encode())

    def read_many(self, keys: Sequence[str]) -> dict[str, bytes | None]:
        """All of ``keys`` under one way in, read at once (``_read_keys``). A bucket with
        listing off answers a refusal for a missing key, so a refusal on one key counts as
        missing when another key was read under the same way; only when every key is refused
        is the next way tried, and at once after a failed login, which answers no key. Under
        ``let_in`` every refused key is missing.

        A Windows drive's root (``D:/``) is read as holding none of them: tensorstore
        refuses to open one (``Invalid file path``), where it opens ``/``, and the walks up
        from a path (``detect``'s look for a precomputed ``info``) reach it."""
        if _DRIVE_ROOT.match(self.root):
            return {key: None for key in keys}

        def attempt(spec: dict) -> dict[str, bytes | None]:
            found: dict[str, bytes | None] = {}
            refusals: dict[str, BaseException] = {}
            for key, value in _read_keys(spec, keys).items():
                if isinstance(value, BaseException):
                    if not is_refused(value) or login_failed(value):
                        raise value
                    refusals[key] = value
                else:
                    found[key] = value
            if refusals and len(refusals) == len(keys) and not self.let_in:
                raise Refused(next(iter(refusals.values())).args[0])
            for key in refusals:
                found[key] = None
            return found

        return with_access(self.specs, attempt)


# ---------------------------------------------------------------------------
# Detection


@dataclass(frozen=True)
class Node:
    """What is at a path: its format, whether it is an array or a group, and the JSON
    documents found there. For a precomputed scale named by its key, ``path`` is the
    volume root and ``scale_key`` the key."""

    format: str  # zarr2 | zarr3 | n5 | precomputed
    kind: str  # array | group
    path: str
    docs: dict[str, Any] = field(default_factory=dict)
    scale_key: str | None = None

    @property
    def location(self) -> Location:
        """This node's directory, which the probe that found it got into."""
        return Location(self.path, let_in=True)

    @property
    def attrs(self) -> dict:
        """The node's user attributes, raw: zarr v3 ``attributes``, zarr v2 ``.zattrs``, the N5
        ``attributes.json``, a precomputed ``info``. ``{}`` for a group with no document."""
        if self.format == "zarr3":
            return dict(self.docs.get("zarr.json", {}).get("attributes", {}) or {})
        if self.format == "zarr2":
            return dict(self.location.read_json(".zattrs") or {})
        if self.format == "n5":
            return dict(self.docs.get("attributes.json", {}) or {})
        return dict(self.docs.get("info", {}) or {})

    @property
    def ome_attrs(self) -> dict:
        """``attrs`` with OME-NGFF 0.5's ``ome`` member unwrapped onto the top level, so
        ``multiscales``, ``coordinateSystems``, ``coordinateTransformations`` and the rest
        read the same for 0.4 and 0.5."""
        attrs = self.attrs
        ome = attrs.get("ome")
        return {**attrs, **ome} if isinstance(ome, dict) else attrs

    @property
    def multiscales(self) -> list[dict]:
        """The OME-NGFF ``multiscales`` list (0.5's ``ome`` nesting unwrapped), else ``[]``."""
        return multiscales_of(self.attrs)


def multiscales_of(attrs: dict) -> list[dict]:
    ome = attrs.get("ome")
    if isinstance(ome, dict) and "multiscales" in ome:
        return list(ome["multiscales"])
    return list(attrs.get("multiscales", []) or [])


def _decode(docs: dict[str, bytes | None]) -> dict[str, Any]:
    return {k: json.loads(v) for k, v in docs.items() if v is not None}


@retried_documents
def detect(path: str, *, missing_ok: bool = False, retries: Retry | None = None) -> Node | None:
    """Probe ``zarr.json``, ``.zarray``, ``.zgroup``, ``info``, ``attributes.json`` in that
    order; failing all, probe the parent for ``info`` and take the last path segment as a
    precomputed scale key, then probe ``s0`` for a group that has no document of its own.
    The ``.n5`` or ``.zarr`` suffix is never consulted. Nothing found raises
    ``FileNotFoundError``, or returns None with ``missing_ok``. ``retries`` times out and
    retries each document read (Behaviour 6)."""
    path = normalize_path(path)
    docs = _decode(Location(path).read_many(PROBE_KEYS))
    if "zarr.json" in docs:
        node_type = docs["zarr.json"].get("node_type", "array")
        return Node("zarr3", "array" if node_type == "array" else "group", path, docs)
    if ".zarray" in docs:
        return Node("zarr2", "array", path, docs)
    if ".zgroup" in docs:
        return Node("zarr2", "group", path, docs)
    if "info" in docs:
        return Node("precomputed", "group", path, docs)
    if "attributes.json" in docs:
        kind = "array" if "dimensions" in docs["attributes.json"] else "group"
        return Node("n5", kind, path, docs)
    up = parent(path)
    if up is not None:
        info = Location(up).read_json("info")
        if info is not None:
            return Node("precomputed", "group", up, {"info": info}, scale_key=basename(path))
    child = _decode(
        Location(join(path, "s0")).read_many(("zarr.json", ".zarray", "attributes.json"))
    )
    if child:
        fmt = "zarr3" if "zarr.json" in child else "zarr2" if ".zarray" in child else "n5"
        return Node(fmt, "group", path, {})
    if missing_ok:
        return None
    raise FileNotFoundError(
        f"{path}: none of {', '.join(PROBE_KEYS)} found, the parent holds no precomputed info, and there is no s0"
    )


# ---------------------------------------------------------------------------
# Opening


def precomputed_scale_index(info: dict, key: str | int) -> int:
    """The index of a precomputed scale named by its key (``"8_8_8"``), by position
    (``1``), or by cellmap-flow's ``s<N>`` convention when no scale is keyed that way."""
    keys = [str(s.get("key", i)) for i, s in enumerate(info["scales"])]
    if isinstance(key, int) and not isinstance(key, bool):
        if not -len(keys) <= key < len(keys):
            raise ValueError(f"no precomputed scale {key}; there are {len(keys)}: {keys}")
        return key % len(keys)
    if key in keys:
        return keys.index(key)
    m = re.fullmatch(r"s(\d+)", str(key))
    if m and int(m.group(1)) < len(keys):
        return int(m.group(1))
    raise ValueError(f"no precomputed scale {key!r}; scales: {keys}")


_KNOWN_COMPRESSOR_MEMBERS = {
    "zstd": {"id", "level"},
    "blosc": {"id", "cname", "clevel", "shuffle", "blocksize"},
    "gzip": {"id", "level"},
    "zlib": {"id", "level"},
    "bz2": {"id", "level"},
}


def cleaned_zarray(zarray: dict) -> dict:
    """A zarr v2 ``.zarray`` with compressor members tensorstore rejects dropped, such as the
    ``checksum`` newer numcodecs writes for zstd."""
    compressor = zarray.get("compressor")
    if isinstance(compressor, dict) and compressor.get("id") in _KNOWN_COMPRESSOR_MEMBERS:
        keep = _KNOWN_COMPRESSOR_MEMBERS[compressor["id"]]
        compressor = {k: v for k, v in compressor.items() if k in keep}
    return {**zarray, "compressor": compressor}


_DRIVER = {"zarr2": "zarr", "zarr3": "zarr3", "n5": "n5", "precomputed": "neuroglancer_precomputed"}


def open_array(
    node: Node,
    *,
    context: ts.Context,
    scale_index: int | None = None,
    squeeze_channel: bool = True,
    write: bool = False,
    store_fill: bool = False,
) -> ts.TensorStore:
    """The tensorstore of an array node (or one scale of a precomputed node), in C order
    with its origin at 0: N5 and precomputed are transposed, a precomputed ``voxel_offset``
    is moved to 0 (and carried in the metadata as the translation), and a precomputed
    single channel is dropped. ``write`` opens it for writing as well (``mode="r+"``);
    ``store_fill`` then stores write units equal to the fill value instead of leaving them
    absent (a per-open setting of tensorstore's, not metadata)."""
    if node.kind != "array" and node.format != "precomputed":
        raise ValueError(f"{node.path} is a {node.format} group, not an array")

    def attempt(kvstore: dict) -> ts.TensorStore:
        spec: dict[str, Any] = {"driver": _DRIVER[node.format], "kvstore": kvstore}
        if write:
            spec["store_data_equal_to_fill_value"] = bool(store_fill)
        if node.format == "zarr2":
            spec["metadata"] = cleaned_zarray(node.docs[".zarray"])
            spec["assume_metadata"] = True
        if node.format == "n5":
            # only the array members: tensorstore rejects attributes it validates and finds
            # odd (a "units" string instead of a list); everything else is read here, not by it
            core = node.docs["attributes.json"]
            spec["metadata"] = {
                k: core[k]
                for k in ("dimensions", "blockSize", "dataType", "compression")
                if k in core
            }
            spec["assume_metadata"] = True
        if node.format == "precomputed" and scale_index is not None:
            spec["scale_index"] = scale_index
        return _wait(
            lambda: ts.open(spec, read=True, write=write, context=watch(context)),
            kvstore,
            node.path,
            "open",
        )

    store = with_access(kvstore_specs(node.path), attempt)
    if node.format in ("n5", "precomputed"):
        store = store.T
    if node.format == "precomputed":
        store = store[ts.d[:].translate_to[0]]
        if squeeze_channel and store.shape[0] == 1:
            store = store[0]
    return store


def list_chunk_keys(
    root: str, separator: str = ".", ndim: int | None = None
) -> list[tuple[int, ...]]:
    """The chunk indices present under ``root`` by listing its keys and parsing those that are
    ``separator``-joined integers (``0.1.2``, ``0/1/2``), with no metadata document needed:
    a directory of chunk files with no ``.zarray`` lists the same as one with it. ``ndim``
    keeps only keys with that many parts. Any kvstore, URLs included."""
    specs = kvstore_specs(root)
    kv = with_access(specs, lambda spec: ts.KvStore.open(metadata_spec(spec)).result())
    keys = [k.decode() if isinstance(k, bytes) else str(k) for k in kv.list().result()]
    pattern = re.compile(r"^\d+(?:" + re.escape(separator) + r"\d+)*$")
    found = {tuple(int(p) for p in k.split(separator)) for k in keys if pattern.match(k)}
    if ndim is not None:
        found = {f for f in found if len(f) == ndim}
    return sorted(found)
