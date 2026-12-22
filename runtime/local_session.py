"""Measurement session on a local NVIDIA GPU (second architecture).

    python runtime/local_session.py --tag a5000            # all steps
    python runtime/local_session.py --tag a5000 --steps probe,robust
    python runtime/local_session.py --dry                  # control flow only, no GPU

Steps (each is a separate process, output in results/raw/<tag>_*.log):
  probe    per-layer copy and compute times at several prompt lengths under the clock lock
  robust   three repetitions, ten random placements, at the prompt lengths whose f/c is closest to
           4.2, 2.2 and 1.3, the ratios of the Tesla T4 study
  default  the same workloads without a clock lock
  llm      complete Llama-3.2-3B-Instruct with real weights (downloads about 6.4 GB)

Locking the clock (nvidia-smi -lgc) needs administrator or root rights. The lock is released at the end.
Without these rights use --lock none: per-layer times are then also recorded during streaming.
Requires torch with CUDA, transformers and accelerate. Close other GPU programs and plug in the charger.
"""
import argparse
import collections
import json
import math
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), "results", "raw")
TARGETS = (4.2, 2.2, 1.3)
PROBE_T = (256, 512, 1024, 2048, 4096)


def run(script, log, *args):
    path = os.path.join(RAW, log)
    cmd = [sys.executable, "-u", os.path.join(HERE, script), *map(str, args)]
    print("\n>>>", " ".join(cmd[2:]), "->", path, flush=True)
    with open(path, "w", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        for line in p.stdout:
            fh.write(line)
            if not line.startswith(("REC ", "{")):
                print("   ", line.rstrip()[:150], flush=True)
    print("    exit code", p.wait(), flush=True)
    return path


def records(path):
    return [json.loads(x[4:]) for x in open(path, encoding="utf-8") if x.startswith("REC ")]


def pick_lock():
    """Highest supported graphics clock not above 45% of the maximum: low enough to stay below the power limit."""
    q = subprocess.run(["nvidia-smi", "--query-supported-clocks=graphics", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    mhz = sorted({int(x) for x in q.stdout.split() if x.isdigit()})
    if not mhz:
        return "none"
    m = max(x for x in mhz if x <= 0.45 * mhz[-1])
    t = subprocess.run(["nvidia-smi", "-lgc", f"{m},{m}"], capture_output=True, text=True)
    if t.returncode:
        print("WARNING: the clock could not be locked (run as administrator/root):", (t.stdout + t.stderr).strip()[:200])
        return "none"
    subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)
    return str(m)


def choose_lengths(path):
    """Prompt lengths with f/c nearest to TARGETS, by interpolation of log(f/c) over log(T)."""
    R = records(path)
    f_idle = st.mean(r["f_ms"] for r in R if r["kind"] == "h2d")
    c, fl = collections.defaultdict(list), collections.defaultdict(list)
    for r in R:
        if r["kind"] == "compute":
            c[int(r["workload"].split(":")[1])].append(r["c_ms"])
        elif r["kind"] == "h2d_loaded":  # copy time in the loaded state, if recorded
            fl[int(r["workload"].split(":")[1])].append(r["f_ms"])
    f = {t: st.mean(fl[t]) if fl[t] else f_idle for t in c}
    pts = sorted((math.log(t), math.log(f[t] / st.mean(v))) for t, v in c.items())
    print("f idle = %.2f ms; f loaded:" % f_idle, {t: round(x, 2) for t, x in sorted(f.items())},
          "f/c:", {t: round(f[t] / st.mean(v), 2) for t, v in sorted(c.items())})
    out = []
    for g in map(math.log, TARGETS):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if y1 <= g <= y0:
                t = math.exp(x0 + (y0 - g) / (y0 - y1) * (x1 - x0))
                out.append(max(64, 64 * round(t / 64)))
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--steps", default="probe,robust,default,llm")
    ap.add_argument("--lock", default="auto", help="auto, none or a clock in MHz")
    ap.add_argument("--session-id", type=int, default=1)
    ap.add_argument("--warm", type=float, default=30.0, help="seconds of load before each workload's calibration")
    ap.add_argument("--settle", type=float, default=4.0, help="seconds of untimed streaming before each timed run")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    tag, steps, dry = ("dry" if a.dry else a.tag), a.steps.split(","), (["--dry"] if a.dry else [])
    lock = "none" if a.dry else pick_lock() if a.lock == "auto" else a.lock
    print("clock lock:", lock)
    probe = os.path.join(RAW, f"{tag}_probe.log")
    if "probe" in steps:
        run("robust_bench.py", f"{tag}_probe.log", "--workloads", ",".join(f"pre:{t}" for t in PROBE_T),
            "--rs", 14, "--ks", 2, "--reps", 1, "--n-random", 0, "--lock", lock, *dry)
    T = choose_lengths(probe) or [256, 512, 1024]
    print("prompt lengths for the study:", T)
    wl = ",".join(f"pre:{t}" for t in T)
    s = a.session_id
    if lock == "none" and "robust" in steps:
        print("No clock lock: the robust step runs at default clocks with in-run timelines; the default step is skipped.")
        steps = [x for x in steps if x != "default"]
    if "robust" in steps:
        run("robust_bench.py", f"{tag}_robust{'def' if lock == 'none' else ''}_S{s}.log", "--session-id", s, "--workloads", wl, "--lock", lock,
            "--warm", a.warm, "--timeline", "--settle", a.settle, *dry)
    if "default" in steps:
        run("robust_bench.py", f"{tag}_robustdef_S{s}.log", "--session-id", s, "--workloads", wl, "--lock", "none",
            "--n-random", 3, "--reps", 2, "--warm", a.warm, "--timeline", "--settle", a.settle, *dry)
    if "llm" in steps:
        w = wl + ",dec:16:512"
        run("full_llm.py", f"{tag}_llm_llama3b_{'default' if lock == 'none' else 'lock'}{'' if s == 1 else f'_S{s}'}.log", "--workloads", w, "--lock-clocks", lock, "--reps", 2, "--inrun",
            "--settle", a.settle, *dry)
    print("\nDone. Logs:", RAW, f"({tag}_*.log)")
