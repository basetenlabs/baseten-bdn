from __future__ import annotations

import multiprocessing
import multiprocessing.forkserver
import os
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from baseten.bdn import snapshot
from baseten.bdn.snapshot import _standby

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="a standby needs Linux")


@pytest.fixture
def modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A directory for the preload modules each test writes. From 3.12 the
    forkserver takes this process's sys.path; 3.11 reads only PYTHONPATH."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    yield tmp_path
    # A test that fails before stopping its standby leaves no forkserver behind.
    _standby._stop_forkserver(_standby._forkserver()._forkserver_pid)


def module(directory: Path, name: str, source: str) -> str:
    (directory / f"{name}.py").write_text(textwrap.dedent(source))
    return name


def report(connection: Any, name: str) -> None:
    preloaded = sys.modules.get(name)
    connection.send(
        {
            "parent": os.getppid(),
            "imported_in": getattr(preloaded, "IMPORTED_IN", None),
            "env": os.environ.get("BDN_STANDBY_TEST"),
        }
    )


@linux_only
def test_a_child_has_the_preload_imported_and_the_callers_environment(
    modules: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = module(modules, "standby_ok", "import os\nIMPORTED_IN = os.getpid()\n")
    monkeypatch.setenv("BDN_STANDBY_TEST", "at start")
    standby = snapshot.Standby.start([name], timeout=30)
    assert name not in sys.modules
    # Set after the start: the child gets it from the caller, not the standby.
    monkeypatch.setenv("BDN_STANDBY_TEST", "at fork")

    reader, writer = standby.context.Pipe(duplex=False)
    child = standby.context.Process(target=report, args=(writer, name))
    child.start()
    writer.close()
    answer = reader.recv()
    child.join(10)

    assert child.exitcode == 0
    assert answer == {
        "parent": standby.pid,
        # Imported once, in the standby, which the child was forked from.
        "imported_in": standby.pid,
        "env": "at fork",
    }
    assert standby.running()
    standby.stop()
    assert not standby.running()
    standby.stop()


@pytest.mark.parametrize(
    "source, message",
    [
        ("import no_such_module_anywhere\n", "could not import"),
        # The forkserver ignores only ImportError: anything else stops it.
        ("raise RuntimeError('preload broke')\n", "did not start"),
        (
            # What torch records once CUDA is initialised.
            (
                "import sys, types\n"
                "torch = types.ModuleType('torch')\n"
                "torch.cuda = types.SimpleNamespace(_initialized=True)\n"
                "sys.modules['torch'] = torch\n"
            ),
            "cuda_initialized=True",
        ),
        (
            "import subprocess\nCHILD = subprocess.Popen(['sleep', '60'])\n",
            "child_processes=",
        ),
    ],
    ids=[
        "import-fails",
        "import-raises",
        "cuda-initialized",
        "child-left-running",
    ],
)
@linux_only
def test_start_refuses_a_preload_the_capture_cannot_hold(
    modules: Path, request: pytest.FixtureRequest, source: str, message: str
) -> None:
    name = module(
        modules, "standby_" + request.node.callspec.id.replace("-", "_"), source
    )

    with pytest.raises(snapshot.SnapshotError, match=message):
        snapshot.Standby.start([name], timeout=30)

    assert _standby._forkserver()._forkserver_pid is None


@linux_only
def test_start_stops_a_preload_that_runs_past_the_timeout(modules: Path) -> None:
    name = module(modules, "standby_slow", "import time\ntime.sleep(60)\n")
    started = time.monotonic()

    with pytest.raises(snapshot.SnapshotError, match="in 1.0s"):
        snapshot.Standby.start([name], timeout=1)

    assert time.monotonic() - started < 1 + _standby.PROBE_EXIT_TIMEOUT_SEC
    assert _standby._forkserver()._forkserver_pid is None


@linux_only
def test_start_leaves_a_forkserver_it_did_not_start(modules: Path) -> None:
    multiprocessing.forkserver.ensure_running()
    pid = _standby._forkserver()._forkserver_pid

    with pytest.raises(snapshot.SnapshotError, match="already runs"):
        snapshot.Standby.start([], timeout=30)

    assert _standby._forkserver()._forkserver_pid == pid


@linux_only
def test_a_killed_standby_is_not_running_and_stop_clears_it(modules: Path) -> None:
    standby = snapshot.Standby.start([], timeout=30)
    os.kill(standby.pid, 9)
    deadline = time.monotonic() + 5
    while standby.running() and time.monotonic() < deadline:
        time.sleep(0.05)

    assert not standby.running()
    standby.stop()
    assert _standby._forkserver()._forkserver_pid is None
    # The next start launches a new one.
    snapshot.Standby.start([], timeout=30).stop()


@pytest.mark.skipif(sys.platform == "linux", reason="tests the refusal elsewhere")
def test_start_needs_linux() -> None:
    with pytest.raises(snapshot.SnapshotError, match="needs Linux"):
        snapshot.Standby.start([], timeout=30)
