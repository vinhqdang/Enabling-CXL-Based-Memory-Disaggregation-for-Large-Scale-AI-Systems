#!/usr/bin/env python3
"""Whole-layer versus split use of one resident-memory budget (weight-streamed inference).

Builds on runtime/stream_bench.py (imported as sb) and runtime/robust_bench.py (imported as rb);
same helpers and record shapes. The budget is r_ref layers of the reference L=28 model, that is
r = sb.scale_r(r_ref, L) resident layers' worth of bytes. Three placements use that budget:

  contiguous_first  r whole layers, the first r layers resident (rb.robust_run, unchanged)
  balanced          r whole layers, spread evenly (rb.robust_run, unchanged)
  split             a fraction r/L of EVERY layer resident; the rest of every layer is streamed.
                    The streamed part is one contiguous byte range of the layer:
                      r_ref=7  -> fields wgu + wdown (3/4 of the layer bytes)
                      r_ref=14 -> field wgu          (1/2)
                      r_ref=21 -> field wdown        (1/4)
                    The resident parts are the bytes before and after that range (wqkv, wo,
                    n1, n2). They are copied to the GPU once per split configuration.

For one model and every workload in turn:

  1. the GPU clock is set for that workload (--lock; see rb.parse_lock),
  2. the workload is loaded all-resident and warmed up for --warm seconds,
  3. for every split configuration, the streamed-part copy time of every layer is measured
     (exp "h2d_part") after a bitwise correctness check (kind "split_check"),
  4. every unit's compute time c_i is measured (time_compute_unit),
  5. an all-resident period is measured (exp "allres"),
  6. every (r, placement, rep, k) run is executed once, in an order shuffled with
     random.Random(session_id). Whole-layer runs are recorded by rb.robust_run; split runs are
     recorded as kind "stream", exp "robust", placement "split",
  7. the all-resident period is measured again (exp "allres_end") so that drift can be checked.

Examples (on a GPU VM):
  colab run --gpu T4 --timeout 3600 runtime/split_bench.py --model llama3.2-3b --session-id 1
  colab run --gpu T4 --timeout 3600 runtime/split_bench.py --lock "pre:768=450,default=570"

CPU control-flow check (no CUDA needed):
  python3 runtime/split_bench.py --dry
"""

import argparse
import json
import math
import random
import sys
import threading

import torch

import robust_bench as rb
import stream_bench as sb

FP16 = sb.FP16
DEFAULT_WORKLOADS = "pre:256,pre:512,pre:768,dec:64:512"
DEFAULT_RS = "7,14,21"
DEFAULT_KS = "2,3"
DEFAULT_LOCK = rb.DEFAULT_LOCK
PLACEMENTS = ("contiguous_first", "balanced", "split")
SPLIT_FIELDS = {7: ("wgu", "wdown"), 14: ("wgu",), 21: ("wdown",)}
SPLIT_TOL = 0.001          # real mode: streamed bytes within 0.1 percent of layer_bytes*(L-r)/L


# ----------------------------------------------------------------- byte ranges

def _nbytes(shape):
    return math.prod(shape) * 2


def split_range(lay, fields):
    """Byte range [lo, hi) of one layer holding the given fields, which must be adjacent."""
    spans = sorted((lay[f][0], lay[f][0] + _nbytes(lay[f][1])) for f in fields)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if sb._align(end) != start:
            raise RuntimeError(f"streamed fields {fields} are not adjacent in the layer layout")
    return spans[0][0], spans[-1][1]


def _field(buf, off, shape):
    n = _nbytes(shape)
    return buf[off:off + n].view(FP16).view(shape)


# ----------------------------------------------------------------- split benchmark object

class SplitBench(sb.Bench):
    """An sb.Bench in which only the byte range [lo, hi) of every layer is streamed.

    Built from an existing bench by copying its attributes, so the executor (run_stream,
    _pass, time_h2d_alone, compute) is inherited unchanged. Only the unit size, the unit kind
    and the slot views differ.
    """

    @classmethod
    def build(cls, base, r_ref):
        fields = SPLIT_FIELDS[r_ref]
        L, lb = base.L, base.layer_bytes
        r = sb.scale_r(r_ref, L)
        lo, hi = split_range(base.lay, fields)
        part = hi - lo
        if not base.dry:
            want = lb * (L - r) / L
            if abs(part - want) > SPLIT_TOL * want:
                raise RuntimeError(f"split r_ref={r_ref}: streamed bytes {part} differ from "
                                   f"layer_bytes*(L-r)/L = {want:.1f} by more than 0.1 percent")
        obj = cls.__new__(cls)
        obj.__dict__.update(base.__dict__)
        obj.r_ref, obj.r, obj.fields = r_ref, r, tuple(fields)
        obj.lo, obj.hi, obj.part_bytes = lo, hi, part
        obj.host = [h[lo:hi] for h in base.host]
        obj.res_pre, obj.res_suf = {}, {}
        for u in range(L):
            pre = torch.empty(lo, dtype=torch.uint8, device=base.dev)
            pre.copy_(base.host[u][:lo])
            suf = torch.empty(lb - hi, dtype=torch.uint8, device=base.dev)
            suf.copy_(base.host[u][hi:])
            obj.res_pre[u] = pre
            obj.res_suf[u] = suf
        base.sync()
        return obj

    def ubytes(self, u):
        return self.hi - self.lo

    def kind(self, u):
        return u

    def slot_views(self, buf, S):
        out = {}
        for u in S:
            v = {}
            for name, (off, shape) in self.lay.items():
                if name in self.fields:
                    v[name] = _field(buf, off - self.lo, shape)
                elif off + _nbytes(shape) <= self.lo:
                    v[name] = _field(self.res_pre[u], off, shape)
                elif off >= self.hi:
                    v[name] = _field(self.res_suf[u], off - self.hi, shape)
                else:
                    raise RuntimeError(f"resident field {name} overlaps the streamed range")
            out[u] = v
        return out

    def free(self):
        self.res_pre = None
        self.res_suf = None
        self.host = None
        self.empty_cache()


# ----------------------------------------------------------------- measurements

def split_check(bench, obj, Wv, wl):
    """Bitwise check: all-resident forward pass versus streaming through two split slots."""
    L, nb = bench.L, obj.part_bytes
    st = {"x": wl["x0"]}
    for u in range(L):
        bench.compute(u, Wv[u], st, wl)
    ref = st["x"]

    slots = [torch.empty(nb, dtype=torch.uint8, device=bench.dev) for _ in range(2)]
    st = {"x": wl["x0"]}
    for u in range(L):
        buf = slots[u % 2]
        buf[:nb].copy_(obj.host[u])
        bench.sync()
        obj.compute(u, obj.slot_views(buf, [u])[u], st, wl)
    bench.sync()
    equal = torch.equal(ref.view(torch.int16), st["x"].view(torch.int16))
    finite = float(torch.isfinite(ref).float().mean())   # a comparison of non-finite values would prove little
    del slots, ref
    return equal, finite


def measure_part(bench, obj, slot, spec):
    """Copy time of the streamed part of every layer (kind h2d_part)."""
    f = {}
    for u in range(bench.L):
        sb.set_stage(f"{bench.name} {spec}: h2d part r={obj.r} {obj.uname(u)}")
        med, samples = obj.time_h2d_alone(u, slot)
        f[u] = med
        sb.emit(dict(kind="h2d_part", model=bench.name, workload=spec, r=obj.r, r_ref=obj.r_ref,
                     fields=list(obj.fields), unit=obj.uname(u), unit_index=u, bytes=obj.ubytes(u),
                     f_ms=sb.rnd(med), durations_ms=[sb.rnd(x) for x in samples]))
    return f


def split_run(bench, wl, run, session, f_part, c_map, slot, timeline=False):
    """One timed split run; same record shape as rb.robust_run."""
    obj = SplitBench.build(bench, run["r_ref"])
    try:
        N = obj.N
        S = list(range(N))
        m = len(S)
        pl = run["placement"]
        sb.set_stage(f"{bench.name} {wl['name']} {pl} r={obj.r} k={run['k']} rep={run['rep']} m={m}")
        probe = slot is not None and bool(S) and not bench.dry
        link_pre = rb.link_probe(obj, S[0], slot) if probe else None
        w = sb.Window()
        with w:
            out = obj.run_stream([], run["k"], wl, wl["n_iters"], wl["warmup"], timeline=timeline)
        link_post = rb.link_probe(obj, S[0], slot) if probe else None
        lb = max(sum(c_map[u] for u in range(N)), sum(f_part[u] for u in S))
        rec = dict(exp="robust", model=bench.name, kind="stream", workload=wl["name"], placement=pl,
                   r=obj.r, k=out["k"], k_req=run["k"], resident=[], streamed=S, m=m,
                   n_iters=wl["n_iters"], warmup=wl["warmup"], rep=run["rep"], session=session,
                   r_ref=obj.r_ref, fields=list(obj.fields), part_bytes=obj.part_bytes)
        if probe:
            rec.update(link_unit=S[0], link_pre_ms=out["link_settled"] or link_pre, link_post_ms=link_post,
                       settle_s=sb.SETTLE_S)
        rec.update(sb.stream_fields(out, lb))
        rec.update(w.stats())
        sb.emit(rec)
    finally:
        obj.free()


# ----------------------------------------------------------------- run list

def valid_refs(L, rs):
    """Reference budgets whose scaled whole-layer count lies strictly inside 0..L."""
    out = []
    for r_ref in rs:
        r = sb.scale_r(r_ref, L)
        if r < 1 or r >= L:
            sb.NOTES.append(f"skipped r_ref={r_ref} (scaled r={r}, L={L})")
            continue
        out.append(r_ref)
    return out


def build_runs(L, refs, ks, reps):
    """Every (r, placement, rep, k) combination, in a fixed order before shuffling."""
    runs = []
    for r_ref in refs:
        r = sb.scale_r(r_ref, L)
        for pl in PLACEMENTS:
            for rep in range(reps):
                for k in ks:
                    runs.append(dict(r=r, r_ref=r_ref, placement=pl, rep=rep, seed=None, k=k))
    return runs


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

    refs = valid_refs(L, rs)
    placements_note = (f"{len(PLACEMENTS)} placements x {args.reps} reps x k={ks}, r_ref={refs}")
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

        for u in range(N):
            sb.set_stage(f"{name} {spec}: h2d loaded {bench.uname(u)}")
            med, samples = bench.time_h2d_alone(u, slot)
            sb.emit(dict(kind="h2d_loaded", model=name, workload=spec, unit=bench.uname(u), unit_index=u,
                         bytes=bench.ubytes(u), f_ms=sb.rnd(med), durations_ms=[sb.rnd(x) for x in samples]))

        # Split configurations: correctness check (before any timed run), then the copy time of
        # the streamed part of every layer under the loaded GPU state.
        part_f = {}
        for r_ref in refs:
            obj = SplitBench.build(bench, r_ref)
            try:
                sb.set_stage(f"{name} {spec}: split check r={obj.r}")
                equal, finite = split_check(bench, obj, Wv, wl)
                sb.emit(dict(kind="split_check", model=name, workload=spec, r=obj.r, r_ref=r_ref,
                             fields=list(obj.fields), part_bytes=obj.part_bytes, equal=equal, finite=finite))
                if not equal:
                    raise RuntimeError(f"split r_ref={r_ref} on {spec}: streamed output differs from "
                                       f"the all-resident output")
                part_f[r_ref] = measure_part(bench, obj, slot, spec)
            finally:
                obj.free()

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

        all_start = rb.all_resident_record(bench, wl, gpu_all, c_map, "allres")

        runs = build_runs(L, refs, ks, args.reps)
        random.Random(args.session_id).shuffle(runs)
        sb.say(f"{name} {spec}: {len(runs)} runs in shuffled order (session {args.session_id})")
        for run in runs:
            if sb.over_budget():
                sb.NOTES.append(f"budget reached inside workload {spec} of {name}")
                break
            if run["placement"] == "split":
                split_run(bench, wl, run, args.session_id, part_f[run["r_ref"]], c_map, slot, args.timeline)
            else:
                rb.robust_run(bench, wl, run, args.session_id, f_alone, c_map, slot, args.timeline)

        all_end = rb.all_resident_record(bench, wl, gpu_all, c_map, "allres_end")
        sb.say(f"{name} {spec}: all-resident drift end/start = {all_end / all_start:.4f}"
               if all_start else f"{name} {spec}: all-resident drift not computed")

        del Wv, gpu_all, wl
        bench.empty_cache()

    del slot
    bench.free_host()
    return {"L": L, "N": N, "attn_mode": bench.attn_mode, "slab_bytes": bench.slab_bytes}


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Whole-layer versus split resident placement (weight streaming).")
    ap.add_argument("--model", default="llama3.2-3b", choices=sorted(sb.MODELS))
    ap.add_argument("--workloads", default=DEFAULT_WORKLOADS, help="pre:T or dec:B:ctx, comma-separated")
    ap.add_argument("--rs", default=DEFAULT_RS,
                    help="resident budgets as layer counts of the reference L=28 model; must be 7, 14 or 21")
    ap.add_argument("--ks", default=DEFAULT_KS, help="streaming slot counts")
    ap.add_argument("--reps", type=int, default=3, help="repetitions of every placement")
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

    if args.reps < 1:
        sys.exit("--reps must be >= 1")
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
    bad = [r for r in rs if r not in SPLIT_FIELDS]
    if bad:
        sys.exit(f"--rs values must be 7, 14 or 21 (split fields are defined for these), got {bad}")
    ks = [int(x) for x in sb.split_list(args.ks)]
    if any(k < 1 for k in ks):
        sys.exit("ks must be >= 1")
    lock_default, lock_map = rb.parse_lock(args.lock, dry)

    threading.Thread(target=sb.heartbeat, daemon=True).start()
    clocks = rb.Clocks(dry)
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
               f"session={args.session_id} lock={args.lock} warm={0.0 if dry else args.warm}s dry={dry}")
        models_out[args.model] = run_model(args, dry, workloads, lock_default, lock_map, clocks, rs, ks)
    finally:
        sb.stop_sampler(sampler)
        clocks.reset()

    result = dict(device=info, clocks=sb.CLOCKS, models=models_out, records=sb.RECORDS, notes=sb.NOTES,
                  budget_s=args.budget, elapsed_s=round(sb.elapsed(), 1),
                  session_id=args.session_id, reps=args.reps)
    print("JSON_BEGIN", flush=True)
    print(json.dumps(result), flush=True)
    print("JSON_END", flush=True)


if __name__ == "__main__":
    main()
