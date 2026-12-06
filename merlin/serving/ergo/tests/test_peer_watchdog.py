"""Peer-death fail-fast (engine2, j481): the runner's watchdog ends the process (exit 70) when a peer process dies
while not closing, and stays quiet on a normal close."""

import subprocess
import sys

_CHILD = r"""
import multiprocessing as mp, os, sys, time
sys.path.insert(0, os.getcwd())
from merlin.serving.ergo.neuron.engine.runner import _start_peer_watchdog

def peer(code):
    time.sleep(0.3)
    os._exit(code)

class R:
    pass

if __name__ == "__main__":
    r = R()
    ctx = mp.get_context("spawn")
    r.peers = [ctx.Process(target=peer, args=(int(sys.argv[1]),), daemon=True),
               ctx.Process(target=time.sleep, args=(30,), daemon=True)]  # a peer blocked "in a collective"
    for p in r.peers:
        p.start()
    r._closing = sys.argv[2] == "close"
    _start_peer_watchdog(r, poll_s=0.1)
    time.sleep(3)  # (blocked like rank 0 in a collective)
    r.peers[1].kill()
    sys.exit(0)
"""


def _run(code, mode, tmp_path):
    f = tmp_path / "child.py"
    f.write_text(_CHILD)
    return subprocess.run([sys.executable, str(f), str(code), mode], capture_output=True, text=True, timeout=60)


def test_watchdog_fails_fast_on_peer_death(tmp_path):
    r = _run(1, "run", tmp_path)
    assert r.returncode == 70 and "PEER DIED" in r.stderr, (r.returncode, r.stderr[-500:])


def test_watchdog_quiet_when_closing(tmp_path):
    r = _run(0, "close", tmp_path)
    assert r.returncode == 0, (r.returncode, r.stderr[-500:])
