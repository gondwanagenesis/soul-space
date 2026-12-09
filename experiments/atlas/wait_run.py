"""Wait for a detached stage A run to finish, by its end marker in the results volume (PREREG amendment 3).

    python wait_run.py <run> <deadline_seconds> [--every 120]

Lists the run's folder in the volume every --every seconds. Prints a line when the shard count changes. Exits 0 with the
marker's contents on _done.json, _aborted.json or _failed.json; exits 2 when the deadline passes without a marker (a
timeout kill leaves none). A network error or a laptop sleep only delays the next look: the run itself is detached.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

VOL = "persona-atlas-results"
MARKERS = ("_done.json", "_aborted.json", "_failed.json")


def modal(*args):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    return subprocess.run([sys.executable, "-m", "modal", *args], capture_output=True, text=True, env=env, timeout=120)


def names(run):
    r = modal("volume", "ls", VOL, run, "--json")
    if r.returncode != 0:
        return None
    try:
        return {os.path.basename(e.get("Filename", e.get("filename", ""))) for e in json.loads(r.stdout)}
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("deadline", type=float)
    ap.add_argument("--every", type=float, default=120)
    a = ap.parse_args()
    t0 = time.time()
    last = -1
    while True:
        n = names(a.run)
        if n is not None:
            shards = sorted(x for x in n if x.startswith("probs_s"))
            if len(shards) != last:
                print(f"[{time.strftime('%H:%M:%S')}] {len(shards)} shard(s) in: {', '.join(shards)}", flush=True)
                last = len(shards)
            for m in MARKERS:
                if m in n:
                    d = tempfile.mkdtemp()
                    modal("volume", "get", "--force", VOL, f"{a.run}/{m}", os.path.join(d, m))
                    try:
                        body = json.load(open(os.path.join(d, m)))
                    except (OSError, ValueError):
                        body = {}
                    print(f"MARKER {m} after {time.time() - t0:.0f}s")
                    print(json.dumps({k: v for k, v in body.items() if k not in ("sanity", "traceback")}, indent=1)[:3000])
                    if "traceback" in body:
                        print(body["traceback"][-1500:])
                    sys.exit(0)
        if time.time() - t0 > a.deadline:
            print(f"DEADLINE: no marker after {time.time() - t0:.0f}s (a timeout kill leaves none); check the app and the volume")
            sys.exit(2)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
