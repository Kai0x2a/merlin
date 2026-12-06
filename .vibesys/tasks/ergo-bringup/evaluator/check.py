"""ergo-bringup check: a fast smoke subset of the repo's CPU tests passes (the full suite is each workstream's job,
scripts/cpu-tests.sh), then the device smoke passes on every core the job got."""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SMOKE = [
    "merlin/serving/ergo/tests/test_skeleton.py",
    "merlin/serving/ergo/tests/test_scheduler.py",
    "merlin/serving/ergo/neuron/tests/test_smoke_kernel.py",
]


def run(argv, **kw) -> int:
    print("+", " ".join(argv), flush=True)
    return subprocess.call(argv, **kw)


def main() -> int:
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    rc = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not device"] + SMOKE,
             cwd=ROOT, env=env)
    if rc != 0:
        print(f"CHECK FAIL: CPU unit tests exit {rc}", flush=True)
        return 1
    rc = run([sys.executable, os.path.join(HERE, "device_smoke.py")], cwd=HERE)
    if rc != 0:
        print(f"CHECK FAIL: device smoke exit {rc}", flush=True)
        return 1
    print("CHECK PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
