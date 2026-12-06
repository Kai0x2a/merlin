"""K paths whose static and dyn FP8 checks both passed in grid fp8_probe -> "cast,psum2" / "cast" / "" (stdout)."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
ok = {}
for r in rows:
    ok.setdefault(r.get("kt"), []).append(bool(r.get("ok")))
print(",".join(k for k in ("cast", "psum2") if ok.get(k) and all(ok[k])))
