#!/usr/bin/env python3
"""Repeated, randomized placement runs for weight-streamed inference (robustness study).

Builds on runtime/stream_bench.py (imported as sb; same helpers, same record shapes). For one
model and every workload in turn:

  1. the GPU clock is set for that workload (--lock; see parse_lock),
  2. the resident-compute warm-up runs for --warm seconds,
  3. every unit's compute time c_i is measured (time_compute_unit),
  4. an all-resident period is measured (exp "allres"),
  5. every (r, placement, k) run is executed once per repetition, in an order shuffled with
     random.Random(session_id). Placements: contiguous_first and balanced, each --reps times,
     and random0 .. random{n-1}, once each. Each run is recorded as kind "stream", exp "robust",
     with fields rep and session (and seed for random placements),
  6. the all-resident period is measured again (exp "allres_end") so that drift can be checked.

The per-unit transfer times f_i (time_h2d_alone) are measured once per model before the first
workload. Records use the same kinds and fields as stream_bench (device, model, host_slab, attn,
h2d, warmup, compute, stream), so paper/analysis/analyze.py read_records and build_context can
read them. Clocks are changed between workloads with nvidia-smi -lgc / -rgc; every change is
recorded as kind "clock". The sampler and the final clock reset run in a finally block, as in
sb.main.

Examples (on a GPU VM):
  colab run --gpu T4 --timeout 3600 runtime/robust_bench.py --model llama3.2-3b --session-id 1
  colab run --gpu T4 --timeout 3600 runtime/robust_bench.py --lock "pre:768=450,default=570"

CPU control-flow check (no CUDA needed):
  python3 runtime/robust_bench.py --dry
"""

import argparse
import json
import random
import sys
import threading

import torch

import stream_bench as sb

DEFAULT_WORKLOADS = "pre:256,pre:512,pre:768,dec:64:512"
DEFAULT_RS = "7,14,21"
DEFAULT_KS = "2,3"
DEFAULT_LOCK = "570"
PLACEMENTS_FIXED = ("contiguous_first", "balanced")


# ----------------------------------------------------------------- clock lock per workload

def parse_lock(text, dry):
    """Parse --lock: a default value and optional per-workload overrides.

    Accepts "570", "auto", "none", or a comma-separated list where items of the form
    "<workload>=<value>" override the default for that workload and "default=<value>" sets the
    default. Values are none, auto or a MHz number (same meaning as stream_bench --lock-clocks).
    Returns (default_value, {workload_spec: value}).
    """
    default, per = None, {}
    for item in sb.split_list(text):
        if "=" in item:
            key, val = (s.strip() for s in item.split("=", 1))
            if key == "default":
                default = val
                continue
            spec = sb.parse_workload(key)
            if dry:
                spec = sb.cap_spec(spec)
            per[spec] = val
        else:
            default = item
    if default is None:
        default = "auto"
    for val in [default] + list(per.values()):
        if val not in ("none", "auto"):
            try:
                int(float(val))
            except ValueError:
                sys.exit(f"--lock values must be none, auto or a MHz value, got {val}")
    return default, per


class Clocks:
    """Sets, changes and resets the SM clock lock; every command is emitted as a 'clock' record."""

    def __init__(self, dry):
        self.dry = dry
        self.locked = False
        self.current = None      # MHz currently locked by this process
        self._supported = None

    def _supported_mhz(self):
        if self._supported is None:
            q = ["--query-supported-clocks=graphics", "--format=csv,noheader,nounits"]
            rc, out, err = sb.run_smi(q)
            sb._record_cmd(q, rc, out, err)
            vals = []
            for line in out.splitlines():
                try:
                    vals.append(int(float(line.strip())))
                except ValueError:
                    pass
            self._supported = vals if rc == 0 else []
        return self._supported

    def resolve(self, val):
        if val == "none":
            return None
        if val == "auto":
            cands = [c for c in self._supported_mhz() if c <= sb.LOCK_CAP_MHZ]
            if not cands:
                raise RuntimeError(f"no supported graphics clock <= {sb.LOCK_CAP_MHZ} MHz")
            return max(cands)
        return int(float(val))

    def apply(self, workload, val):
        rec = dict(kind="clock", workload=workload, requested=val, t=round(sb.elapsed(), 1))
        if self.dry:
            rec.update(dry=True, target_mhz=None if val == "none" else (None if val == "auto" else int(float(val))))
            sb.emit(rec)
            return
        target = self.resolve(val)
        rec["target_mhz"] = target
        if target is None:
            if self.locked:
                cmd = ["-rgc"]
                rc, out, err = sb.run_smi(cmd)
                sb._record_cmd(cmd, rc, out, err)
                rec.update(action="reset", rc=rc, out=out[:200], err=err[:200])
                self.locked = False
                self.current = None
            else:
                rec.update(action="none")
        elif self.locked and self.current == target:
            rec.update(action="unchanged")
        else:
            cmd = ["-lgc", f"{target},{target}"]
            rc, out, err = sb.run_smi(cmd)
            sb._record_cmd(cmd, rc, out, err)
            rec.update(action="lock", rc=rc, out=out[:200], err=err[:200])
            self.locked = rc == 0
            self.current = target if rc == 0 else None
        rec["locked"] = self.locked
        sb.emit(rec)

    def reset(self):
        if self.locked and not self.dry:
            cmd = ["-rgc"]
            rc, out, err = sb.run_smi(cmd)
            sb._record_cmd(cmd, rc, out, err)
            sb.emit(dict(kind="clock", workload=None, action="reset_final", rc=rc,
                         out=out[:200], err=err[:200], t=round(sb.elapsed(), 1)))
            self.locked = False
            self.current = None


# ----------------------------------------------------------------- measurements

def all_resident_record(bench, wl, gpu_all, c_map, exp, timeline=False):
    N, L = bench.N, bench.L
    sb.set_stage(f"{bench.name} {wl['name']} {exp}")
    w = sb.Window()
    with w:
        allres = bench.run_stream(list(range(N)), 2, wl, wl["n_iters"], wl["warmup"],
                                  gpu_res=gpu_all, timeline=timeline)
    rec = dict(exp=exp, model=bench.name, kind="stream", workload=wl["name"], placement="all_resident",
               r=L, k=0, k_req=0, resident=list(range(N)), streamed=[], m=0,
               n_iters=wl["n_iters"], warmup=wl["warmup"])
    rec.update(sb.stream_fields(allres, sum(c_map.values())))
    rec.update(w.stats())
    sb.emit(rec)
    return allres["period"]


def build_runs(L, rs, ks, reps, n_random):
    """Every (r, placement, rep, seed, k) combination, in a fixed order before shuffling."""
    runs = []
    for r_ref in rs:
        r = sb.scale_r(r_ref, L)
        if r < 0 or r > L:
            sb.NOTES.append(f"skipped r_ref={r_ref} (scaled r={r}, L={L})")
            continue
        if r == 0:
            for k in ks:
                runs.append(dict(r=0, placement="none", rep=0, seed=None, k=k))
            continue
        for pl in PLACEMENTS_FIXED:
            for rep in range(reps):
                for k in ks:
                    runs.append(dict(r=r, placement=pl, rep=rep, seed=None, k=k))
        for seed in range(n_random):
            for k in ks:
                runs.append(dict(r=r, placement=f"random{seed}", rep=0, seed=seed, k=k))
    return runs


def link_probe(bench, unit, slot):
    """Isolated copies of one unit outside the timed region (all samples, warm-up copies included)."""
    _, samples = bench.time_h2d_alone(unit, slot)
    return [sb.rnd(x) for x in samples]


def robust_run(bench, wl, run, session, f_alone, c_map, slot=None, timeline=False):
    N = bench.N
    res = sb.layer_set(run["placement"], bench.L, run["r"])
    res = sorted(res)
    res_set = set(res)
    S = [u for u in range(N) if u not in res_set]
    m = len(S)
    pl = run["placement"]
    sb.set_stage(f"{bench.name} {wl['name']} {pl} r={len(res)} k={run['k']} rep={run['rep']} m={m}")
    probe = slot is not None and bool(S) and not bench.dry
    link_pre = link_probe(bench, S[0], slot) if probe else None
    w = sb.Window()
    with w:
        out = bench.run_stream(res, run["k"], wl, wl["n_iters"], wl["warmup"], timeline=timeline)
    link_post = link_probe(bench, S[0], slot) if probe else None
    lb = max(sum(c_map[u] for u in range(N)), sum(f_alone[u] for u in S))
    rec = dict(exp="robust", model=bench.name, kind="stream", workload=wl["name"], placement=pl,
               r=len(res), k=out["k"], k_req=run["k"], resident=res, streamed=S, m=m,
               n_iters=wl["n_iters"], warmup=wl["warmup"], rep=run["rep"], session=session)
    if run["seed"] is not None:
        rec["seed"] = run["seed"]
    if probe:
        rec.update(link_unit=S[0], link_pre_ms=out["link_settled"] or link_pre, link_post_ms=link_post,
                   settle_s=sb.SETTLE_S)
    rec.update(sb.stream_fields(out, lb))
    rec.update(w.stats())
    sb.emit(rec)


# ----------------------------------------------------------------- per-model driver

def run_model(args, dry, workloads, lock_default, lock_map, clocks, rs, ks):
    name = args.model
    cfg = sb.setup_model(name, False, dry)
    if cfg is None:
        return {"skipped": True}
    bench = sb.Bench(name, cfg, dry, False, False)
    N, L = bench.N, bench.L
    sb.emit(dict(kind="model", model=name, L=L, d=cfg["d"], n_heads=cfg["n_heads"], n_kv=cfg["n_kv"],
                 head_dim=cfg["head_dim"], ff=cfg["ff"], vocab=cfg["vocab"], N=N,
                 layer_bytes=bench.layer_bytes, head_bytes=0, head=False, head_resident=False))

    sb.set_stage(f"{name}: host alloc")
    sb.say(f"{name}: allocating pinned slab for {N} units ({L} layers)")
    bench.alloc_host()
    sb.emit(dict(kind="host_slab", model=name, slab_bytes=bench.slab_bytes, pinned=not dry))
    bench.probe_attn()
    sb.emit(dict(kind="attn", model=name, mode=bench.attn_mode, capability=bench.cap, probe=bench.attn_probe))
    max_b = max(bench.ubytes(u) for u in range(N))
    slot = torch.empty(max_b, dtype=torch.uint8, device=bench.dev)

    f_alone = {}
    for u in range(N):
        sb.set_stage(f"{name}: h2d alone {bench.uname(u)}")
        w = sb.Window()
        with w:
            med, samples = bench.time_h2d_alone(u, slot)
        f_alone[u] = med
        sb.emit(dict(kind="h2d", model=name, unit=bench.uname(u), unit_index=u,
                     bytes=bench.ubytes(u), f_ms=sb.rnd(med), durations_ms=[sb.rnd(x) for x in samples],
                     **w.stats()))

    placements_note = (f"{len(PLACEMENTS_FIXED)} fixed x {args.reps} reps + "
                       f"{args.n_random} random, k={ks}")
    for spec in workloads:
        if sb.over_budget():
            sb.NOTES.append(f"budget reached before workload {spec} of {name}")
            break
        sb.say(f"{name}: workload {spec} ({placements_note})")
        clocks.apply(spec, lock_map.get(spec, lock_default))
        wl = bench.make_wl(spec)

        sb.set_stage(f"{name} {spec}: all-resident load")
        gpu_all = bench.load_units(range(N))
        Wv = {u: bench.views(u, gpu_all[u]) for u in range(N)}

        sb.set_stage(f"{name} {spec}: warm-up")
        warm_s = 0.0 if dry else args.warm
        w = sb.Window()
        with w:
            passes = bench.warm_resident(wl, Wv, warm_s)
        sb.emit(dict(kind="warmup", model=name, workload=spec, seconds=warm_s, passes=passes, **w.stats()))

        # Copy times under load: some hosts (laptops) change the PCIe link speed with the power
        # state, so f is measured again right after the warm-up, while the GPU is in its loaded state.
        for u in range(N):
            sb.set_stage(f"{name} {spec}: h2d loaded {bench.uname(u)}")
            med, samples = bench.time_h2d_alone(u, slot)
            sb.emit(dict(kind="h2d_loaded", model=name, workload=spec, unit=bench.uname(u), unit_index=u,
                         bytes=bench.ubytes(u), f_ms=sb.rnd(med), durations_ms=[sb.rnd(x) for x in samples]))

        c_map = {}
        for u in range(N):
            sb.set_stage(f"{name} {spec}: compute {bench.uname(u)}")
            w = sb.Window()
            with w:
                med, inner, samples = bench.time_compute_unit(u, Wv[u], wl)
            c_map[u] = med
            sb.emit(dict(kind="compute", model=name, workload=spec, unit=bench.uname(u),
                         unit_index=u, c_ms=sb.rnd(med), inner=inner,
                         durations_ms=[sb.rnd(x) for x in samples], **w.stats()))

        all_start = all_resident_record(bench, wl, gpu_all, c_map, "allres")

        runs = build_runs(L, rs, ks, args.reps, args.n_random)
        random.Random(args.session_id).shuffle(runs)
        sb.say(f"{name} {spec}: {len(runs)} runs in shuffled order (session {args.session_id})")
        for run in runs:
            if sb.over_budget():
                sb.NOTES.append(f"budget reached inside workload {spec} of {name}")
                break
            robust_run(bench, wl, run, args.session_id, f_alone, c_map, slot, args.timeline)

        all_end = all_resident_record(bench, wl, gpu_all, c_map, "allres_end")
        sb.say(f"{name} {spec}: all-resident drift end/start = {all_end / all_start:.4f}"
               if all_start else f"{name} {spec}: all-resident drift not computed")

        del Wv, gpu_all, wl
        bench.empty_cache()

    del slot
    bench.free_host()
    return {"L": L, "N": N, "attn_mode": bench.attn_mode, "slab_bytes": bench.slab_bytes}


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Repeated randomized placement runs (robustness study).")
    ap.add_argument("--model", default="llama3.2-3b", choices=sorted(sb.MODELS))
    ap.add_argument("--workloads", default=DEFAULT_WORKLOADS, help="pre:T or dec:B:ctx, comma-separated")
    ap.add_argument("--rs", default=DEFAULT_RS, help="resident layer counts, reference L=28, scaled by L/28")
    ap.add_argument("--ks", default=DEFAULT_KS, help="streaming slot counts")
    ap.add_argument("--n-random", type=int, default=10, help="random placements random0..random{n-1}")
    ap.add_argument("--reps", type=int, default=3, help="repetitions of contiguous_first and balanced")
    ap.add_argument("--session-id", type=int, default=0, help="seed of the run-order shuffle; tags records")
    ap.add_argument("--lock", default=DEFAULT_LOCK,
                    help='clock lock: none, auto, MHz, or a map such as "pre:768=450,default=570"')
    ap.add_argument("--warm", type=float, default=sb.WARM_SECONDS,
                    help="resident-compute warm-up seconds before each workload")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="seconds after which no new measurement starts (0 = unlimited)")
    ap.add_argument("--settle", type=float, default=0.0,
                    help="seconds of untimed streaming directly before each timed run")
    ap.add_argument("--timeline", action="store_true",
                    help="after each timed run, record per-unit start and end times of one further iteration")
    ap.add_argument("--dry", action="store_true", help="CPU control-flow check with tiny shapes")
    args = ap.parse_args()
    sb.SETTLE_S = args.settle

    if args.reps < 1 or args.n_random < 0:
        sys.exit("--reps must be >= 1 and --n-random >= 0")
    sb.BUDGET = args.budget
    dry = args.dry
    if not dry and not torch.cuda.is_available():
        sys.exit("CUDA is not available; use --dry for a CPU control-flow check")

    workloads = []
    for spec in sb.split_list(args.workloads):
        spec = sb.parse_workload(spec)
        if dry:
            spec = sb.cap_spec(spec)
        if spec not in workloads:
            workloads.append(spec)
    rs = [int(x) for x in sb.split_list(args.rs)]
    ks = [int(x) for x in sb.split_list(args.ks)]
    if any(k < 1 for k in ks):
        sys.exit("ks must be >= 1")
    lock_default, lock_map = parse_lock(args.lock, dry)

    threading.Thread(target=sb.heartbeat, daemon=True).start()
    clocks = Clocks(dry)
    sb.CLOCKS["mode"] = args.lock
    sb.CLOCKS["target_mhz"] = int(float(lock_default)) if lock_default not in ("none", "auto") else None

    sampler = None
    info = None
    models_out = {}
    try:
        sampler = sb.start_sampler(dry)
        info = sb.device_info(dry)
        info["clocks"] = dict(sb.CLOCKS)
        sb.emit(dict(kind="device", **info))
        sb.say(f"model={args.model} workloads={workloads} rs={rs} ks={ks} reps={args.reps} "
               f"n_random={args.n_random} session={args.session_id} lock={args.lock} "
               f"warm={0.0 if dry else args.warm}s dry={dry}")
        models_out[args.model] = run_model(args, dry, workloads, lock_default, lock_map, clocks, rs, ks)
    finally:
        sb.stop_sampler(sampler)
        clocks.reset()

    result = dict(device=info, clocks=sb.CLOCKS, models=models_out, records=sb.RECORDS, notes=sb.NOTES,
                  budget_s=args.budget, elapsed_s=round(sb.elapsed(), 1),
                  session_id=args.session_id, reps=args.reps, n_random=args.n_random)
    print("JSON_BEGIN", flush=True)
    print(json.dumps(result), flush=True)
    print("JSON_END", flush=True)


if __name__ == "__main__":
    main()
