"""Access fallbacks and detection, offline (spec, Conventions 5)."""

from __future__ import annotations

import functools
import gc
import http.server
import json
import logging
import os
import shutil
import socket
import socketserver
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import weakref

import numpy as np
import pytest
import tensorstore as ts

import worldarray as wa
from conftest import pattern, write_zarr2, write_zarr2_group
from worldarray import retry, store


@pytest.fixture(autouse=True)
def _forget_admissions(monkeypatch):
    monkeypatch.setattr(store, "_admitted", {})


def test_refusal_moves_on_and_the_way_in_is_remembered():
    specs = [
        {"driver": "s3", "bucket": "b", "aws_credentials": {"type": "anonymous"}},
        {"driver": "s3", "bucket": "b"},
    ]
    calls = []

    def attempt(spec):
        calls.append(spec.get("aws_credentials", {}).get("type", "default"))
        if "aws_credentials" in spec:
            raise RuntimeError("PERMISSION_DENIED: Access denied")
        return "ok"

    assert store.with_access(specs, attempt) == "ok"
    assert calls == ["anonymous", "default"]
    assert store.with_access(specs, attempt) == "ok"
    assert calls[-1] == "default" and len(calls) == 3  # remembered: default tried first, once


def test_other_errors_raise_at_once():
    specs = [
        {"driver": "s3", "bucket": "b", "aws_credentials": {"type": "anonymous"}},
        {"driver": "s3", "bucket": "b"},
    ]

    def attempt(spec):
        raise RuntimeError("NOT_FOUND: no such key")

    with pytest.raises(RuntimeError, match="NOT_FOUND"):
        store.with_access(specs, attempt)


def _per_key(read_key):
    """A ``store._read_keys`` stand-in built from a one-key fake."""

    def read_keys(spec, keys):
        out = {}
        for key in keys:
            try:
                out[key] = read_key(spec, key)
            except Exception as e:  # noqa: BLE001
                out[key] = e
        return out

    return read_keys


def test_a_refused_probe_key_counts_as_missing_when_another_key_was_read(monkeypatch):
    present = {"zarr.json": b'{"node_type": "array"}'}

    def fake_read_key(spec, key):
        if spec.get("aws_credentials", {}).get("type") != "anonymous":
            raise AssertionError("fell back to credentials for a key that is merely missing")
        if key in present:
            return present[key]
        raise RuntimeError("PERMISSION_DENIED: listing is off, so a missing key is a 403")

    monkeypatch.setattr(store, "_read_keys", _per_key(fake_read_key))
    loc = store.Location("s3://bucket/vol.zarr/s0")
    found = loc.read_many(store.PROBE_KEYS)
    assert found["zarr.json"] == present["zarr.json"]
    assert all(found[k] is None for k in store.PROBE_KEYS if k != "zarr.json")


def test_all_probe_keys_refused_falls_back(monkeypatch):
    def fake_read_key(spec, key):
        if spec.get("aws_credentials", {}).get("type") == "anonymous":
            raise RuntimeError("PERMISSION_DENIED")
        return b"{}" if key == ".zarray" else None

    monkeypatch.setattr(store, "_read_keys", _per_key(fake_read_key))
    found = store.Location("s3://bucket/vol.zarr/s0").read_many(store.PROBE_KEYS)
    assert found[".zarray"] == b"{}" and found["zarr.json"] is None


def test_a_store_that_refuses_missing_keys_opens_an_array_with_no_zattrs(cube, monkeypatch):
    # s3.janelia.org with listing off: an OME 0.4 level has no .zattrs, and asking for it is a 403
    level, data = cube
    real = store._read_keys

    def listing_off(spec, keys):
        refused = RuntimeError("PERMISSION_DENIED: a missing key, with listing off")
        return {k: refused if v is None else v for k, v in real(spec, keys).items()}

    monkeypatch.setattr(store, "_read_keys", listing_off)
    for vol in (wa.open(level), wa.open(store.parent(level), level="s0")):
        assert vol.translation == (2.0, 2.0, 2.0)
        np.testing.assert_array_equal(vol.read(((0, 0, 0), (24, 32, 40))), data)
    with pytest.raises(store.Refused, match="PERMISSION_DENIED"):  # a store that refuses all
        wa.open(store.join(store.parent(level), "elsewhere"))


_STALE_LOGIN = (  # tensorstore's error for gcloud's login after a reauth policy expired it
    'Unknown [HTTP code 400] [http_response_body=\'{"error": "invalid_grant"}\'] '
    "[source locations='tensorstore/internal/oauth2/oauth2_auth_provider.cc:83\n"
    "tensorstore/internal/oauth2/auth_provider.cc:30']"
)


def test_a_failed_login_is_a_refusal_and_the_cause_of_a_later_one():
    # tensorstore 0.1.86 leaves source locations out; the token endpoint's error code remains
    login = r"Bad Request [HTTP code 400] [http_response_body='{\"error\": \"invalid_grant\"}']"
    store_400 = r"Bad Request [HTTP code 400] [http_response_body='{\"error\": {\"code\": 400}}']"
    assert store.is_refused(ValueError(login)) and not store.is_refused(ValueError(store_400))
    unreachable = (
        "UNAVAILABLE: CURL error Could not resolve host [source locations='"
        "tensorstore/internal/curl/curl_transport.cc:475\n"
        "tensorstore/internal/oauth2/oauth2_auth_provider.cc:81']"
    )
    assert store.is_refused(ValueError(_STALE_LOGIN)) and store.is_refused(ValueError(unreachable))
    assert not store.is_refused(ValueError("Unknown [HTTP code 400] [source locations='x.cc:1']"))
    specs = [
        {"driver": "gcs", "bucket": "b"},
        {"driver": "http", "base_url": "https://storage.googleapis.com", "path": "/b/"},
    ]

    def attempt(spec, public=True):
        if spec["driver"] == "gcs":
            raise ValueError(_STALE_LOGIN)
        if public:
            return "ok"
        raise ValueError("PERMISSION_DENIED: Forbidden [http_response_code='403']")

    assert store.with_access(specs, attempt) == "ok"
    store._admitted.clear()
    with pytest.raises(ValueError, match="PERMISSION_DENIED") as raised:
        store.with_access(specs, functools.partial(attempt, public=False))
    assert "invalid_grant" in str(raised.value.__cause__)  # the stale login is in the traceback


def test_detection_ignores_the_suffix_and_finds_precomputed_scale_keys(tmp_path):
    misnamed = tmp_path / "actually_zarr.n5"
    write_zarr2_group(misnamed)
    write_zarr2(misnamed / "s0", pattern((2, 2, 2)))
    assert store.detect(str(misnamed / "s0")).format == "zarr2"
    assert store.detect(str(misnamed)).kind == "group"
    with pytest.raises(FileNotFoundError, match="none of"):
        store.detect(str(tmp_path / "nothing_here"))
    assert store.normalize_path("precomputed://gs://bucket/vol/") == "gs://bucket/vol"
    assert store.kvstore_specs("s3://bucket/vol")[0]["aws_credentials"] == {"type": "anonymous"}
    assert [s["driver"] for s in store.kvstore_specs("gs://bucket/vol")] == ["gcs", "http"]


def test_cleaned_zarray_drops_unknown_compressor_members():
    zarray = {"compressor": {"id": "zstd", "level": 3, "checksum": False}, "shape": [1]}
    assert store.cleaned_zarray(zarray)["compressor"] == {"id": "zstd", "level": 3}
    assert store.cleaned_zarray({"compressor": None})["compressor"] is None


def test_contexts_and_retry_timeouts():
    assert wa.shared_context(0) is wa.shared_context(0)
    assert wa.capped_context() is not wa.capped_context()
    assert wa.capped_context_spec(concurrency=2)["s3_request_concurrency"] == {"limit": 2}
    r = wa.Retry()
    assert (
        r.timeout_for(1 << 20, remote=True) == 5.0
        and r.timeout_for(1600 << 20, remote=True) == 100.0
    )
    assert (
        r.timeout_for(1 << 30, remote=False) == 5.0
        and r.timeout_for(16 << 30, remote=False) == 30.0
    )
    assert wa.Retry(timeout=7).timeout_for(10**12, remote=True) == 7.0


def test_the_thread_budget_follows_the_job(monkeypatch):
    monkeypatch.delenv("WORLDARRAY_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("LSB_DJOB_NUMPROC", raising=False)
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    assert wa.thread_budget() == allowed  # macOS has no affinity call
    monkeypatch.setenv("LSB_DJOB_NUMPROC", "12")
    assert wa.thread_budget() == 12
    monkeypatch.setenv("OMP_NUM_THREADS", "24")  # a job script's 2 * slots
    assert wa.thread_budget() == 24
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # what dask sets in each worker
    assert wa.thread_budget() == 1
    monkeypatch.setenv("OMP_NUM_THREADS", "x")
    assert wa.thread_budget() == 12
    monkeypatch.delenv("LSB_DJOB_NUMPROC")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert wa.thread_budget() == 6
    monkeypatch.setattr(wa.context, "_shared", {})
    spec = wa.shared_context(5).spec.to_json()
    assert spec["data_copy_concurrency"] == {"limit": 6}
    assert spec["file_io_concurrency"] == {
        "limit": wa.context.FILE_IO_FLOOR
    }  # it waits, not computes
    assert spec["cache_pool"] == {"total_bytes_limit": 5}


def test_a_job_script_gives_each_worker_its_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # what dask and a job prologue set, for numpy
    monkeypatch.setenv("LSB_DJOB_NUMPROC", "24")  # the whole job's slots, not one worker's
    monkeypatch.setenv("WORLDARRAY_THREADS", "3")  # the job's cpus over its worker processes
    assert wa.thread_budget() == 3
    monkeypatch.setenv("WORLDARRAY_THREADS", " ")
    assert wa.thread_budget() == 1  # empty is unset
    for bad in ("0", "-2", "x", "2.5"):  # worldarray's own variable: a bad value is an error
        monkeypatch.setenv("WORLDARRAY_THREADS", bad)
        with pytest.raises(ValueError, match="WORLDARRAY_THREADS"):
            wa.thread_budget()


def test_a_kick_runs_on_the_contexts_own_pools():
    ctx = wa.capped_context(concurrency=1)
    futures = wa.context.kick(ctx)
    assert len(futures) == 2
    assert [type(f.result(timeout=10)).__name__ for f in futures] == ["ndarray", "ReadResult"]


def test_every_context_the_package_touches_is_kicked(monkeypatch, tmp_path):
    # tensorstore's lost wakeup: a stranded task runs once anything else uses its pool, so
    # a watched context's pools get a no-op task every KICK_EVERY seconds, whoever waits
    kicked = []
    monkeypatch.setattr(wa.context, "_watched", weakref.WeakKeyDictionary())
    monkeypatch.setattr(wa.context, "kick", lambda c: kicked.append(id(c)) or [])
    monkeypatch.setattr(wa.context, "KICK_EVERY", 0.01)
    monkeypatch.setattr(wa.context, "_watchdog", None)
    capped = wa.capped_context(concurrency=1)
    own = ts.Context({"data_copy_concurrency": {"limit": 1}})
    write_zarr2(tmp_path / "a.zarr", pattern((4, 4)), chunks=(2, 2))
    wa.open_tensorstore(str(tmp_path / "a.zarr"), context=own)
    deadline = time.monotonic() + 5
    while not {id(capped), id(own)} <= set(kicked) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert {id(capped), id(own)} <= set(kicked)
    assert wa.context._watchdog.daemon and wa.context._watchdog.name == "worldarray-kick"
    n = len(wa.context._watched)
    del capped
    gc.collect()
    assert len(wa.context._watched) == n - 1  # a context that died is no longer watched


def test_a_process_exits_cleanly_while_the_watchdog_kicks(tmp_path):
    # Python up to 3.13 ends a daemon thread that takes the GIL back during finalization
    # with pthread_exit, which aborts inside a tensorstore call; the watchdog stops at exit
    script = tmp_path / "exit.py"
    script.write_text(
        textwrap.dedent("""
            import time
            import tensorstore as ts
            from worldarray import context
            context.KICK_EVERY = 0.0  # kick flat out
            limits = [{"cache_pool": {"total_bytes_limit": i}} for i in range(20)]
            contexts = [context.watch(ts.Context(spec)) for spec in limits]
            class SlowExit:  # finalization takes a while, with the GIL free
                def __del__(self):
                    time.sleep(0.5)
            slow = SlowExit()
            time.sleep(0.2)
        """)
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert "terminate" not in done.stderr


class _StalledView:
    """A view whose first ``stalls`` reads never finish (a future nothing resolves, as a
    read stuck on NFS looks from Python); later reads return ``0, 1, 2, 3``."""

    shape, dtype = (4,), ts.uint8

    def __init__(self, stalls):
        self.stalls, self.held = stalls, []

    def read(self):
        promise, future = ts.Promise.new()
        if len(self.held) < self.stalls:
            self.held.append((promise, future))
        else:
            promise.set_result(np.arange(4, dtype=np.uint8))
        return future


def test_a_timed_out_read_is_cancelled_and_retried(monkeypatch, caplog):
    # tensorstore's TimeoutError has an empty message; the warning names its type
    # (salamander's IndexError on /nrs under 0.4.0)
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    view = _StalledView(stalls=2)
    with caplog.at_level(logging.WARNING, logger="worldarray.retry"):
        got = retry.read_with_retries(
            view, wa.Retry(timeout=0.01, max_attempts=3), remote=False, what="v"
        )
    assert got.tolist() == [0, 1, 2, 3]
    assert [f.cancelled() for _, f in view.held] == [True, True]
    assert "read v failed on attempt 1/3 (TimeoutError)" in caplog.text
    with pytest.raises(TimeoutError, match="read v timed out on all 2 attempts"):
        retry.read_with_retries(
            _StalledView(stalls=9), wa.Retry(timeout=0.01, max_attempts=2), remote=False, what="v"
        )


def test_metadata_reads_carry_capped_retries():
    spec = store.metadata_spec({"driver": "s3", "bucket": "b", "path": "p/"})
    assert spec["context"]["s3_request_retries"] == store.METADATA_RETRIES
    assert "context" not in store.metadata_spec({"driver": "file", "path": "/x/"})
    assert wa.corner_to_centre((0, 0, 0, 0), (1, 2, 4, 8)) == (0.0, 1.0, 2.0, 4.0)
    assert wa.default_axes(4) == ("c", "z", "y", "x")


def test_s3_endpoint_and_region_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:5000")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    specs = store.kvstore_specs("s3://bucket/vol")
    assert all(
        s["endpoint"] == "http://localhost:5000" and s["aws_region"] == "us-west-2" for s in specs
    )
    monkeypatch.delenv("AWS_ENDPOINT_URL")
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    assert "endpoint" not in store.kvstore_specs("s3://bucket/vol")[0]


def test_s3_endpoint_service_variable_and_gcs_cache_key(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://s3.local:9000")
    assert store.kvstore_specs("s3://bucket/v")[0]["endpoint"] == "http://s3.local:9000"
    store._metadata_kvstore.cache_clear()
    monkeypatch.setenv("TENSORSTORE_GCS_HTTP_URL", "http://a.local")
    spec = '{"driver": "memory"}'
    first = store._metadata_kvstore(spec, "http://a.local")
    assert store._metadata_kvstore(spec, "http://b.local") is not first  # keyed on the variable too


def test_paths_near_the_filesystem_root_do_not_break_the_kvstore():
    root = store.normalize_path("/")  # "/", or on Windows the current drive's root ("D:/")
    assert store.kvstore_specs("/") == [{"driver": "file", "path": root}]
    assert store.kvstore_specs("/tmp") == [{"driver": "file", "path": root + "tmp/"}]
    assert wa.detect("/", missing_ok=True) is None  # probes the root's keys without raising
    assert store.parent("/tmp") == root and store.parent("/") is None


@pytest.mark.skipif(os.name != "nt", reason="a Windows path: drive letters and backslashes")
def test_a_windows_path_is_read_with_forward_slashes_and_its_drive_is_a_root(tmp_path):
    drive = os.path.splitdrive(str(tmp_path))[0]  # "C:"
    path = store.normalize_path(str(tmp_path / "vol.zarr") + "\\")
    assert "\\" not in path and path == str(tmp_path).replace("\\", "/") + "/vol.zarr"
    assert store.join(str(tmp_path), "vol.zarr", "s0") == path + "/s0"
    assert store.basename(path) == "vol.zarr" and store.parent(path) == str(tmp_path).replace(
        "\\", "/"
    )
    root = store.normalize_path(drive + "\\")
    assert root == drive + "/" and store.is_root(root) and store.parent(root) is None
    assert store.parent(drive + "\\data") == root and not store.is_root(drive + "\\data")
    assert store.kvstore_specs(root) == [{"driver": "file", "path": root}]
    assert wa.detect(root, missing_ok=True) is None  # read as empty: tensorstore will not open it
    with pytest.raises(ValueError, match="a drive's root"):  # where its group document would go
        wa.create(drive + "\\vol.zarr", (4, 4, 4), "uint8", (8, 8, 8), (0, 0, 0), chunks=(4, 4, 4))
    share = store.normalize_path("\\\\host\\share")  # a network share's root; lexical only
    assert share == "//host/share/" and store.is_root(share) and store.parent(share) is None
    assert store.parent("\\\\host\\share\\vol.zarr") == share
    wa.create(path, (4, 4, 4), "uint8", (8, 8, 8), (0, 0, 0), chunks=(4, 4, 4))
    assert wa.open(str(tmp_path / "vol.zarr")).shape == (4, 4, 4)


def test_roots_are_never_probed_and_bad_ancestors_do_not_break_an_open(tmp_path, monkeypatch):
    assert (
        store.is_root("/")
        and store.is_root("http://host")
        and store.is_root("s3://bucket")
        and store.is_root(None)
    )
    assert not store.is_root("/tmp") and not store.is_root("http://host/a")
    import importlib

    md = importlib.import_module(
        "worldarray.placement"
    )  # wa.metadata() the function shadows the module name

    calls = []
    real = md._group_attrs_at

    def flaky(path, fmt, **kwargs):
        calls.append(path)
        if path.endswith("boom"):
            raise RuntimeError("UNKNOWN: [HTTP code 301]")
        return real(path, fmt, **kwargs)

    monkeypatch.setattr(md, "_group_attrs_at", flaky)
    group = tmp_path / "boom" / "plain.zarr"
    write_zarr2(group / "s0", pattern((2, 2, 2)))  # no parent document at all
    assert (
        wa.open(str(group / "s0"), units=None).meta.placed_by is None
    )  # the 301 ancestor ends the walk quietly


def test_list_chunk_keys_needs_no_metadata(cube, tmp_path):
    path, _ = cube
    assert wa.list_chunk_keys(path) == sorted(np.ndindex(2, 2, 2))
    bare = tmp_path / "bare_chunks"
    bare.mkdir()
    for key in ("0.0.0", "0.1.0", "notes.txt"):
        (bare / key).write_bytes(b"x")
    assert wa.list_chunk_keys(str(bare), ndim=3) == [(0, 0, 0), (0, 1, 0)]


def test_capped_context_can_leave_the_network_alone():
    spec = wa.capped_context_spec(concurrency=2, network=False)
    assert "s3_request_concurrency" not in spec and spec["file_io_concurrency"] == {"limit": 2}
    assert "s3_request_concurrency" in wa.capped_context_spec()


def test_gce_guard_is_left_alone_on_a_google_machine(monkeypatch):
    """Off Google Cloud the metadata probe is short-circuited; on a Google machine the
    variable is left alone so the real metadata server's credentials keep working."""
    monkeypatch.setenv("GCE_METADATA_ROOT", "remembered-for-restoration")
    monkeypatch.delenv("GCE_METADATA_ROOT")
    monkeypatch.delenv("GCE_METADATA_HOST", raising=False)
    monkeypatch.setattr(store, "_on_google_cloud", lambda: True)
    store.kvstore_specs("gs://bucket/vol")
    assert "GCE_METADATA_ROOT" not in os.environ
    monkeypatch.setattr(store, "_on_google_cloud", lambda: False)
    store.kvstore_specs("gs://bucket/vol")
    assert os.environ["GCE_METADATA_ROOT"] == "metadata.google.internal.invalid"


def test_a_shared_context_takes_the_callers_thread_count(monkeypatch):
    monkeypatch.delenv("WORLDARRAY_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(wa.context, "_shared", {})
    default = wa.shared_context(7)
    spec = default.spec.to_json()
    assert spec["data_copy_concurrency"] == {"limit": 1} and spec["file_io_concurrency"] == {
        "limit": 8
    }
    assert spec["file_io_sync"] is False and spec["file_io_locking"] == {"mode": "none"}
    four = wa.shared_context(7, threads=4).spec.to_json()
    assert four["data_copy_concurrency"] == four["file_io_concurrency"] == {"limit": 4}
    machine = wa.shared_context(7, threads=0)
    assert machine is wa.shared_context(7, threads=0) and machine is not default
    spec = machine.spec.to_json()
    assert "data_copy_concurrency" not in spec and "file_io_concurrency" not in spec
    assert spec["cache_pool"] == {"total_bytes_limit": 7}
    assert machine in wa.context._watched
    assert wa.context.recipe_of(machine) == ("shared", (7, 0, False, "none", 8))
    assert wa.context.from_recipe(("shared", (7, 0))) is machine  # a 0.6 or 0.7 pickle
    durable = wa.shared_context(7, fsync=True, locking="os")
    spec = durable.spec.to_json()
    assert durable is not default and spec["file_io_sync"] is True
    assert spec["file_io_locking"] == {}  # "os", tensorstore's default, which its spec leaves out
    assert wa.context.from_recipe(wa.context.recipe_of(durable)) is durable
    assert wa.context.from_recipe(("shared", 7)) is default
    with pytest.raises(ValueError):
        wa.shared_context(threads=-1)


def test_file_io_can_follow_the_thread_budget(monkeypatch):
    monkeypatch.setenv("WORLDARRAY_THREADS", "3")
    monkeypatch.setattr(wa.context, "_shared", {})
    default = wa.shared_context(0)
    assert default.spec.to_json()["file_io_concurrency"] == {"limit": 8}
    level = wa.shared_context(0, file_io_floor=1)
    spec = level.spec.to_json()
    assert spec["data_copy_concurrency"] == spec["file_io_concurrency"] == {"limit": 3}
    assert level is not default and wa.shared_context(0, file_io_floor=0) is level
    assert wa.shared_context(0, file_io_floor=wa.context.FILE_IO_FLOOR) is default
    wide = wa.shared_context(0, file_io_floor=16).spec.to_json()
    assert wide["data_copy_concurrency"] == {"limit": 3}
    assert wide["file_io_concurrency"] == {"limit": 16}
    # the floor sizes the budget's pools alone: a thread count of its own ignores it
    assert wa.shared_context(0, threads=4, file_io_floor=1) is wa.shared_context(0, threads=4)
    assert wa.shared_context(0, threads=0, file_io_floor=1) is wa.shared_context(0, threads=0)
    assert wa.context.recipe_of(level) == ("shared", (0, None, False, "none", 1))
    assert wa.context.from_recipe(wa.context.recipe_of(level)) is level
    assert wa.context.recipe_of(default) == ("shared", 0)
    assert wa.context.from_recipe(("shared", (0, None, False, "none"))) is default  # 0.8
    with pytest.raises(ValueError):
        wa.shared_context(file_io_floor=-1)


@pytest.fixture
def silent_server():
    """An http address whose server accepts every connection and never answers."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    held = []

    def accept():
        while True:
            try:
                held.append(srv.accept()[0])
            except OSError:
                return

    threading.Thread(target=accept, daemon=True).start()
    yield f"http://127.0.0.1:{srv.getsockname()[1]}"
    srv.close()
    for c in held:
        c.close()


def test_a_server_that_never_answers_times_out_the_open(silent_server):
    quick = wa.Retry(timeout=0.3, max_attempts=2, base_delay=0.0)
    for open_it in (
        lambda url: wa.metadata(url, open=False, retries=quick),
        lambda url: wa.open(url, retries=quick),
        lambda url: wa.detect(url, retries=quick),
    ):
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="127.0.0.1.*2 attempts"):
            open_it(f"{silent_server}/vol.zarr/s0")
        assert time.monotonic() - start < 10


def test_an_http_open_probes_its_keys_at_once(tmp_path):
    """Five probe keys, one round trip: each answer here takes 0.3 s."""
    write_zarr2(tmp_path / "vol.zarr" / "s0", pattern((4, 4, 4)))

    class Slow(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.3)
            super().do_GET()

        def log_message(self, *args):
            pass

    handler = functools.partial(Slow, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        start = time.monotonic()
        node = wa.detect(f"http://127.0.0.1:{server.server_address[1]}/vol.zarr/s0")
        assert node.format == "zarr2" and node.kind == "array"
        assert time.monotonic() - start < 1.0  # in turn: 1.5 s
    finally:
        server.shutdown()


def _google_tls(tmp_path):
    """A test CA's certificate, and a TLS context serving a certificate it signed for
    Google's token hosts, with the extensions macOS requires of a TLS server's."""
    (tmp_path / "test.cnf").write_text(
        textwrap.dedent("""
            [req]
            distinguished_name = dn
            [dn]
            [ca]
            basicConstraints = critical, CA:TRUE
            keyUsage = critical, keyCertSign, cRLSign
            [leaf]
            basicConstraints = critical, CA:FALSE
            keyUsage = critical, digitalSignature, keyEncipherment
            extendedKeyUsage = serverAuth
            subjectAltName = DNS:www.googleapis.com, DNS:oauth2.googleapis.com
        """)
    )
    for args in (
        "req -x509 -config test.cnf -extensions ca -newkey rsa:2048 -nodes -keyout ca.key"
        " -out ca.pem -subj /CN=ca -days 1 -sha256",
        "req -new -config test.cnf -newkey rsa:2048 -nodes -keyout leaf.key -out leaf.csr"
        " -subj /CN=www.googleapis.com -sha256",
        "x509 -req -in leaf.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out leaf.pem -days 1"
        " -sha256 -extfile test.cnf -extensions leaf",
    ):
        subprocess.run(["openssl", *args.split()], cwd=tmp_path, check=True, capture_output=True)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "leaf.pem", tmp_path / "leaf.key")
    return tmp_path / "ca.pem", tls


@pytest.mark.skipif(shutil.which("openssl") is None, reason="the test CA is made with openssl")
@pytest.mark.skipif(
    os.name == "nt", reason="Windows' TLS checks the test CA's revocation, which it has none of"
)
def test_a_stale_google_login_falls_back_to_the_public_url(tmp_path):
    """Google answers the token refresh of an expired gcloud login 400 invalid_grant, which
    starts neither refusal code (cellmap-flow, on David's Mac). An https proxy plays
    www.googleapis.com, under a CA tensorstore is told to trust, and a local http server is
    the bucket's public URL."""
    public = tmp_path / "public"
    write_zarr2(public / "bucket" / "vol.zarr" / "s0", pattern((4, 4)))
    ca, tls = _google_tls(tmp_path)
    refreshes = []

    class Google(socketserver.StreamRequestHandler):
        def handle(self):
            target = self.rfile.readline().split()[1]
            while self.rfile.readline() not in (b"\r\n", b""):
                pass
            if target != b"www.googleapis.com:443":
                self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                return
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            with tls.wrap_socket(self.connection, server_side=True) as conn:
                request = conn.makefile("rb")
                headers = []
                while (line := request.readline()) not in (b"\r\n", b""):
                    headers.append(line.decode())
                sizes = [h.split(":")[1] for h in headers if h.lower().startswith("content-length")]
                request.read(int(sizes[0]) if sizes else 0)
                refreshes.append(headers[0].split()[1])
                body = b'{"error": "invalid_grant", "error_description": "reauth related error"}'
                conn.sendall(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
                    b"Connection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
                )

    class Files(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    proxy = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Google)
    proxy.daemon_threads = True
    files = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Files, directory=str(public))
    )
    for server in (proxy, files):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    login = tmp_path / "adc.json"  # gcloud's application default credentials, for a user
    login.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "c",
                "client_secret": "s",
                "refresh_token": "r",
            }
        )
    )
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env.update(
        HTTPS_PROXY=f"http://127.0.0.1:{proxy.server_address[1]}",
        NO_PROXY="127.0.0.1",
        TENSORSTORE_CA_BUNDLE=str(ca),
        GOOGLE_APPLICATION_CREDENTIALS=str(login),
        TENSORSTORE_GCS_HTTP_URL=f"http://127.0.0.1:{files.server_address[1]}",
        TENSORSTORE_CURL_VERBOSE="1",  # why a handshake with the proxy failed, if one does
    )
    read = (
        "import json, worldarray as wa; "
        "vol = wa.open('gs://bucket/vol.zarr/s0', units=None); "
        "print(json.dumps(vol.ts.read().result().tolist()))"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", read], env=env, capture_output=True, text=True, timeout=120
        )
    finally:
        proxy.shutdown()
        files.shutdown()
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == pattern((4, 4)).tolist()
    # the login was tried, and refused
    assert refreshes and set(refreshes) == {"/oauth2/v3/token"}, done.stderr[-4000:]


def test_capped_contexts_size_file_io_apart_and_write_without_sync_or_locks():
    spec = wa.capped_context_spec(concurrency=1, network=False)
    assert spec["data_copy_concurrency"] == spec["file_io_concurrency"] == {"limit": 1}
    assert spec["file_io_sync"] is False and spec["file_io_locking"] == {"mode": "none"}
    spec = wa.capped_context_spec(concurrency=1, file_io=8, fsync=True, locking="os")
    assert spec["file_io_concurrency"] == {"limit": 8} and spec["data_copy_concurrency"] == {
        "limit": 1
    }
    assert spec["file_io_sync"] is True and spec["file_io_locking"] == {"mode": "os"}  # as written
    capped = wa.capped_context(concurrency=1, file_io=8)
    assert capped.spec.to_json()["file_io_concurrency"] == {"limit": 8}
