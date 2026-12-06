"""Pick the decode_gather_dyn variant that passed the device probe (grid dyn_probe): prints "chip,hw" / "host,hw" /
"host,dflt" (preference order: on-chip counts need no engine input) or nothing."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
ok = {("host" if r.get("host") else "chip") + "," + r.get("dge", "hw") for r in rows
      if r.get("op") == "gather_mix" and r.get("ok")}
for v in ("chip,hw", "host,hw", "host,dflt"):
    if v in ok:
        print(v)
        break
