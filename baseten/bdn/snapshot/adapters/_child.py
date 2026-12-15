"""What ``vllm.start`` and ``sglang.start`` run in their child process: the
adapter's ``serve()`` with the release, then the server's arguments."""

import importlib
import sys
from typing import cast

from baseten.bdn.snapshot.adapters._engine import Release

ENGINES = ("vllm", "sglang")

if __name__ == "__main__":
    engine, release, *args = sys.argv[1:]
    if engine not in ENGINES:
        raise SystemExit(f"{engine!r} is not one of {ENGINES}")
    adapter = importlib.import_module(f"baseten.bdn.snapshot.adapters.{engine}")
    if engine == "vllm" and ":" in release:
        # A vllm.CustomRelease subclass, as module:qualname.
        from baseten.bdn.snapshot.adapters._vllm import load_custom_release

        adapter.serve(args, release=load_custom_release(release))
    else:
        # serve() checks the release.
        adapter.serve(args, release=cast(Release, release))
