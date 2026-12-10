"""What :func:`baseten.bdn.snapshot.adapters.vllm.start` runs in its child
process: ``serve()`` with the release, then the arguments of ``vllm serve``."""

import sys
from typing import cast

from baseten.bdn.snapshot.adapters import vllm
from baseten.bdn.snapshot.adapters._engine import Release

if __name__ == "__main__":
    # serve() checks the release.
    vllm.serve(sys.argv[2:], release=cast(Release, sys.argv[1]))
