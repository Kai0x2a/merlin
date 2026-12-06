"""ergo-bringup benchmark: median synced latency of the tiny NKI kernel on one core (a placeholder number)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()
    out = subprocess.run([sys.executable, os.path.join(HERE, "device_smoke.py"), "--cores", "1", "--time", "200"],
                         cwd=HERE, capture_output=True, text=True)
    sys.stderr.write(out.stderr[-4000:])
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    print(json.dumps(rec), flush=True)
    if out.returncode != 0 or "median_ms" not in rec:
        return 1
    with open(args.output_json, "w") as f:
        json.dump({"smoke_kernel_ms": rec["median_ms"], "p90_ms": rec["p90_ms"]}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
