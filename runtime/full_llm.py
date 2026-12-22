#!/usr/bin/env python3
"""Weight streaming on a complete Hugging Face causal language model.

The forward passes run the unmodified transformers implementation (rotary
embeddings, grouped-query attention, a real per-layer key/value cache that is
appended to, final norm, LM head). Only where the decoder-layer weights live
changes: some layers stay in GPU memory, the others are streamed from
page-locked host memory through k GPU slots.

Event protocol (same as runtime/stream_bench.py):
  copy of streamed visit g (slot g % k) waits for the compute-done event of
  streamed visit g - k; the compute of streamed visit g waits for its copy.
Forward hooks on every decoder layer bind the layer's weights before the
layer runs and issue the next copy after it. model(...) is called unmodified.
Transfers are numbered globally, so prefetching continues across forward calls.

Host synchronisation points: none inside the timed loops. Known ones outside
them: Streamer.begin (drains the previous phase), argmax-free timing windows
end with one torch.cuda.synchronize. transformers may compute attention masks
with host checks for padded inputs; no attention mask is passed here, so the
causal path without padding is used.

Examples (GPU):
  colab run --gpu T4 --timeout 1800 runtime/full_llm.py --model unsloth/Llama-3.2-3B-Instruct
CPU control-flow check (tiny random Llama, no CUDA, no download):
  python3 runtime/full_llm.py --dry
"""

import argparse
import gc
import inspect
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from collections import namedtuple
from contextlib import nullcontext

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_bench as sb  # noqa: E402  (same directory; guards its main)

EXP = "full_llm"
FP16 = torch.float16
ALIGN = 256
DEFAULT_MODEL = "unsloth/Llama-3.2-3B-Instruct"
DEFAULT_WORKLOADS = "pre:256,pre:1024,pre:2048,dec:16:512,dec:64:512"
DEFAULT_RS = "7,14,21"
DEFAULT_KS = "2,3"
DEFAULT_NRAND = 3
DEFAULT_REPS = 3
SHUFFLE_SEED = 7331
CHECK_PROMPT = 64
CHECK_NEW = 32
F_REP, F_WARM = 9, 2                 # host-to-device timing: median of 7 after 2 warm-up copies
BASE_MARGIN = 512 << 20              # GPU bytes kept free beyond weights, cache and activations
DRY_LLAMA = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)

TEXT = """The market in the valley opened before the sun cleared the eastern ridge. Farmers carried baskets of late apples, squash and dark green beans down the narrow road, and the first buyers were already waiting by the well with their coins tied in cloth. Nobody hurried. The bargaining followed a pattern that everyone knew: a high price named with a smile, a low price offered with a sigh, and then a slow walk toward the middle while the children tried to sell eggs from the back of a cart.

Near the church a clockmaker had set up a folding table under a faded umbrella. He repaired pocket watches for travellers who had lost time somewhere on the road, and he kept a notebook in which he wrote the name of every person who brought him a broken instrument. Some of the names were familiar to him, others were not. He said that a town could be understood by the things its people were willing to carry for miles, and that most of them carried either worry or hope, and that watches were a little of both.

In the afternoon the wind changed direction and brought rain down from the hills. The stalls were covered with sheets of oiled canvas, and the square emptied quickly except for a group of students who had come from the city to study the old irrigation channels. They unrolled their maps on a bench and argued about the slope of the land, about where the water had once flowed and where it had been diverted by a dam that nobody living could remember building. One of them measured distances with a length of string. Another wrote figures on the back of a receipt. A third simply watched the rain run along the gutters and tried to imagine the valley as it had looked three hundred years earlier, when the fields were smaller and the forest reached almost to the walls.

When the rain stopped, the light was low and golden. The market packed up slowly. Carts were pulled back toward the farms, baskets were stacked in the shade of the old walnut tree, and the clockmaker closed his notebook and wiped his lenses with a soft cloth. He had sold two watches that day and repaired one clock with a broken spring. It was not a great income, but it was enough, and he thought that enough was a rare thing to have in a place where so many people measured their days by the arrival of the trucks from the coast.

That evening the bakery on the corner kept its door open late. The smell of bread drifted across the square, and a few neighbours sat on the steps to talk about the harvest, the price of fuel, the new school roof, and the strange lights that some of them claimed to have seen above the hills during the summer. Opinions differed. The baker said it was only the reflection of the factory furnaces on the low clouds. The schoolteacher said she did not know. The clockmaker said nothing at all, but he looked up at the sky for a long time before he went home.
"""

DRY = False
COMP = None            # compute stream
CPY = None             # copy stream
LOGITS_KW = None       # "logits_to_keep" or "num_logits_to_keep" or None
CACHE_KW = "past_key_values"   # "cache" in newer transformers, "past_key_values" in older
Field = namedtuple("Field", "name sub pname off shape nbytes")


# ----------------------------------------------------------------- small helpers

def ev(timing=False):
    return sb.DryEvent() if DRY else torch.cuda.Event(enable_timing=timing)


def sctx(stream):
    return nullcontext() if DRY else torch.cuda.stream(stream)


def sync():
    if not DRY:
        torch.cuda.synchronize()


def dev():
    return "cpu" if DRY else "cuda"


def init_streams():
    global COMP, CPY
    if COMP is None:
        COMP = sb.DryStream() if DRY else torch.cuda.Stream()
        CPY = sb.DryStream() if DRY else torch.cuda.Stream()


def gpu_free():
    """Free device bytes after returning cached blocks (inf in dry mode)."""
    if DRY:
        return float("inf")
    gc.collect()
    torch.cuda.empty_cache()
    return float(torch.cuda.mem_get_info()[0])


def jnum(x):
    return None if x is None or not math.isfinite(x) else int(x)


def record(kind, **fields):
    sb.emit(dict(exp=EXP, kind=kind, **fields))


def _align(x, a=ALIGN):
    return (x + a - 1) // a * a


def _assign(binds):
    for sub, pname, p in binds:
        sub._parameters[pname] = p


def bind(unit, buf):
    """Parameter objects whose data are views of buf (a uint8 buffer holding the unit)."""
    out = []
    for f in unit.fields:
        v = buf[f.off:f.off + f.nbytes].view(FP16).view(f.shape)
        out.append((f.sub, f.pname, nn.Parameter(v, requires_grad=False)))
    return out


class ByteTokenizer:
    """Offline stand-in used only by --dry (ids are byte values + 1)."""

    def encode(self, text):
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(int(i) - 1 for i in ids if 1 <= int(i) <= 256).decode("utf-8", errors="replace")


class Unit:
    """One decoder layer: its parameters packed into one page-locked host tensor."""

    def __init__(self, index, layer, host, fields):
        self.index = index
        self.layer = layer
        self.host = host
        self.fields = fields
        self.nbytes = host.numel()
        self.meta = [(f.sub, f.pname, nn.Parameter(torch.empty(f.shape, dtype=FP16, device="meta"),
                                                   requires_grad=False)) for f in fields]


def pack_units(model):
    """Pack every decoder layer into its own pinned tensor and free the CPU parameters."""
    units = []
    for u, layer in enumerate(model.model.layers):
        if any(True for _ in layer.buffers()):
            raise RuntimeError(f"decoder layer {u} has buffers, which this streamer does not handle")
        params = dict(layer.named_parameters())
        fields, off = [], 0
        for name, p in params.items():
            off = _align(off)
            sub_name, pname = name.rsplit(".", 1)
            sub = layer.get_submodule(sub_name)
            nb = p.numel() * 2
            fields.append(Field(name, sub, pname, off, tuple(p.shape), nb))
            off += nb
        host = torch.empty(_align(off), dtype=torch.uint8, pin_memory=not DRY)
        if not DRY:
            assert host.is_pinned(), "host unit is not page-locked"
        for f in fields:
            host[f.off:f.off + f.nbytes].view(FP16).view(f.shape).copy_(params[f.name].detach())
        unit = Unit(u, layer, host, fields)
        _assign(unit.meta)            # drop the CPU parameters now
        del params
        units.append(unit)
    gc.collect()
    return units


def move_nonlayer(model, device):
    """Embedding, final norm, rotary buffers and LM head go to the device and stay there."""
    for name, child in model.named_children():
        if name != "model":
            child.to(device)
    for name, child in model.model.named_children():
        if name != "layers":
            child.to(device)
    for n, p in model.named_parameters():
        if not n.startswith("model.layers.") and p.device.type != device:
            raise RuntimeError(f"parameter {n} not moved")
    for n, b in model.named_buffers():
        if not n.startswith("model.layers.") and b.device.type != device:
            raise RuntimeError(f"buffer {n} not moved")


# ----------------------------------------------------------------- the streamer

class Streamer:
    """Weight streaming for the decoder layers in `resident` set; the rest share k GPU slots.

    Streamed layers are visited in ascending order in every forward, so streamed
    visit g (global counter) is layer S[g % m] and uses slot g % k.
    """

    def __init__(self, units, resident, k, timing=False, capture=False):
        init_streams()
        self.units = units
        self.L = len(units)
        self.res = sorted(set(resident))
        res_set = set(self.res)
        self.S = [u for u in range(self.L) if u not in res_set]
        self.streamed = set(self.S)
        self.m = len(self.S)
        self.k = min(k, self.m) if self.m else 0
        self.timing = timing
        self.capture = {} if capture else None
        self.slot_bytes = max((units[u].nbytes for u in self.S), default=0)
        self.handles = []
        self.res_buf = {}
        self.slot_buf = []
        self.slot_binds = []
        self.gcount = 0
        self.limit = 0
        self.cur_g = -1
        self.comp_done = {}
        self.copy_done = {}
        self.tl = []
        self._ts = None
        self._L0 = 0
        try:
            for u in self.res:
                buf = torch.empty(units[u].nbytes, dtype=torch.uint8, device=dev())
                buf.copy_(units[u].host)
                self.res_buf[u] = buf
                _assign(bind(units[u], buf))
            self.slot_buf = [torch.empty(self.slot_bytes, dtype=torch.uint8, device=dev())
                             for _ in range(self.k)]
            self.slot_binds = [{u: bind(units[u], b) for u in self.S} for b in self.slot_buf]
            self._register()
            sync()
        except BaseException:
            self.close()
            raise

    def _register(self):
        for u, unit in enumerate(self.units):
            if u in self.streamed or self.timing or self.capture is not None:
                self.handles.append(unit.layer.register_forward_pre_hook(self._pre(u), with_kwargs=True))
                self.handles.append(unit.layer.register_forward_hook(self._post(u), with_kwargs=True))

    def _pre(self, u):
        def hook(module, args, kwargs):
            if self.capture is not None:
                if u == 0:
                    key = cache_key(kwargs)
                    pkv = kwargs[key] if key is not None else None
                    self._L0 = pkv.get_seq_length() if pkv is not None else 0
                self.capture[u] = (args, dict(kwargs), self._L0)
            if u in self.streamed:
                g = self.gcount
                self.gcount += 1
                self.cur_g = g
                assert self.S[g % self.m] == u, "streamed visits out of order"
                COMP.wait_event(self.copy_done.pop(g))
                _assign(self.slot_binds[g % self.k][u])
            if self.timing:  # after the wait, so that a streamed layer's time is computation only
                self._ts = ev(True)
                self._ts.record(COMP)
        return hook

    def _post(self, u):
        def hook(module, args, kwargs, output):
            if u in self.streamed:
                g = self.cur_g
                done = ev()
                done.record(COMP)
                self.comp_done[g] = done
                if g + self.k < self.limit:
                    self._issue(g + self.k)
                for old in [x for x in self.comp_done if x < g - self.k]:
                    del self.comp_done[old]
            if self.timing:
                e = ev(True)
                e.record(COMP)
                self.tl.append((u, self._ts, e))
        return hook

    def _issue(self, g):
        u = self.S[g % self.m]
        nb = self.units[u].nbytes
        with sctx(CPY):
            if (g - self.k) in self.comp_done:
                CPY.wait_event(self.comp_done[g - self.k])
            self.slot_buf[g % self.k][:nb].copy_(self.units[u].host, non_blocking=True)
            d = ev()
            d.record(CPY)
        self.copy_done[g] = d

    def begin(self, n_forwards):
        """Start a phase of n_forwards full forward calls; prefetch the first k copies."""
        sync()
        self.comp_done, self.copy_done, self.tl = {}, {}, []
        self.limit = self.gcount + n_forwards * self.m
        if self.m:
            for g in range(self.gcount, min(self.gcount + self.k, self.limit)):
                self._issue(g)

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        for unit in self.units:
            _assign(unit.meta)
        self.res_buf, self.slot_buf, self.slot_binds = {}, [], []
        self.copy_done, self.comp_done = {}, {}
        gc.collect()
        if not DRY:
            torch.cuda.empty_cache()


# ----------------------------------------------------------------- forward passes

def forward(model, ids, cache):
    kw = {"input_ids": ids, CACHE_KW: cache, "use_cache": True}
    if LOGITS_KW:
        kw[LOGITS_KW] = 1
    return model(**kw)


def run_phase(model, wl, st, n_iters, warm):
    """Timed sequence of full forwards.

    pre: n_iters independent prefill passes (fresh cache each).
    dec: one prefill of B x ctx tokens (untimed) then n_iters greedy decode steps
         that append to the same cache; argmax stays on the device.
    Iteration end events are recorded on the compute stream after every forward.
    """
    first = 0 if wl["kind"] == "pre" else 1
    F = first + n_iters
    if st is not None:
        st.begin(F)
    E = [ev(True)]
    E[0].record(COMP)
    enq, nxt, cache = [], None, None
    for f in range(F):
        if wl["kind"] == "pre" or f == 0:
            cache = DynamicCache()
            inp = wl["ids"]
        else:
            inp = nxt
        t = time.perf_counter()
        with sctx(COMP):
            out = forward(model, inp, cache)
            if wl["kind"] == "dec":
                nxt = out.logits[:, -1:].argmax(dim=-1)
            e = ev(True)
            e.record(COMP)
        enq.append((time.perf_counter() - t) * 1000.0)
        E.append(e)
        del out
    sync()
    kept = F - first - warm
    durs = [E[f].elapsed_time(E[f + 1]) for f in range(first, F)]
    res = dict(
        period=E[first + warm].elapsed_time(E[F]) / kept,
        durations=durs,
        kept=durs[warm:],
        host_enqueue_ms=statistics.mean(enq[first + warm:]),
        n_forwards=F,
    )
    if st is not None and st.timing:
        L = st.L
        rows = []
        for f in range(first + warm, F):
            rows.append([s.elapsed_time(e) for (_, s, e) in st.tl[f * L:(f + 1) * L]])
        res["layer_ms"] = rows
    return res


def generate(model, st, ids, n_new):
    """Greedy generation (batch 1) with a growing cache; returns token ids and prefill logits."""
    st.begin(n_new)
    cache = DynamicCache()
    toks = []
    with sctx(COMP):
        out = forward(model, ids, cache)
        logits0 = out.logits[:, -1].float().clone()
        nxt = out.logits[:, -1:].argmax(dim=-1)
        toks.append(nxt)
        for _ in range(n_new - 1):
            out = forward(model, nxt, cache)
            nxt = out.logits[:, -1:].argmax(dim=-1)
            toks.append(nxt)
    sync()
    return torch.cat(toks, dim=1)[0].tolist(), logits0[0].cpu()


# ----------------------------------------------------------------- workloads and tokens

def token_stream(tok, need):
    base = tok.encode(TEXT)
    ids = (base * math.ceil(need / max(1, len(base))))[:need]
    return torch.tensor(ids, dtype=torch.long, device=dev())


def required_tokens(specs):
    need = CHECK_PROMPT
    for s in specs:
        p = s.split(":")
        if p[0] == "pre":
            need = max(need, int(p[1]))
        else:
            need = max(need, 7 * (int(p[1]) - 1) + int(p[2]))
    return need + 8


def make_wl(spec, stream_ids):
    p = spec.split(":")
    if p[0] == "pre":
        T = int(p[1])
        return dict(name=spec, kind="pre", B=1, ctx=T, ids=stream_ids[:T].unsqueeze(0),
                    n_iters=sb.PRE_ITERS, warmup=sb.PRE_WARM, kv_tokens=T, peak_tokens=T)
    B, ctx = int(p[1]), int(p[2])
    rows = torch.stack([stream_ids[b * 7:b * 7 + ctx] for b in range(B)])
    return dict(name=spec, kind="dec", B=B, ctx=ctx, ids=rows,
                n_iters=sb.DEC_ITERS, warmup=sb.DEC_WARM,
                kv_tokens=ctx + sb.DEC_ITERS + sb.WARM_ITERS + 1, peak_tokens=B * ctx)


def weight_budget(G, wl):
    """Bytes available for streamed or resident decoder weights during this workload."""
    kv = 2 * G["L"] * G["nkv"] * G["hd"] * 2 * wl["B"] * wl["kv_tokens"]
    act = wl["peak_tokens"] * (3 * G["ff"] + 6 * G["d"]) * 2 * 1.5
    return gpu_free() - kv - act - BASE_MARGIN


# ----------------------------------------------------------------- correctness

def correctness_check(M, stream_ids):
    model, units, G = M["model"], M["units"], M["G"]
    L = G["L"]
    ids = stream_ids[:CHECK_PROMPT].unsqueeze(0)
    fits = (not M["fallback"]) and G["layer_total"] <= weight_budget(G, dict(
        B=1, kv_tokens=CHECK_PROMPT + CHECK_NEW, peak_tokens=CHECK_PROMPT))
    if fits:
        ref_name = "all_resident"
        ref = Streamer(units, range(L), 0)
    else:
        ref_name = "r0_k2"
        ref = Streamer(units, [], 2)
    try:
        ref_toks, ref_logits = generate(model, ref, ids, CHECK_NEW)
    finally:
        ref.close()
    text = M["tok"].decode(ref_toks, skip_special_tokens=True)
    ok_all = True
    for pl, r, k in [("balanced", L // 2, 2), ("contiguous_first", L // 2, 3)]:
        st = Streamer(units, sb.layer_set(pl, L, r), k)
        try:
            toks, logits = generate(model, st, ids, CHECK_NEW)
            k_used = st.k
        finally:
            st.close()
        match = toks == ref_toks
        first_bad = next((i for i, (a, b) in enumerate(zip(toks, ref_toks)) if a != b), None)
        diff = float((logits - ref_logits).abs().max().item())
        ok_all = ok_all and match
        record("check", model=M["name"], reference=ref_name, config=f"{pl}_r{r}_k{k}",
               placement=pl, r=r, k=k_used, n_new=CHECK_NEW, prompt_tokens=CHECK_PROMPT,
               token_match=bool(match), first_mismatch=first_bad,
               max_logit_diff=sb.rnd(diff, 6), text=text)
    M["check_ok"] = ok_all
    return ok_all


# ----------------------------------------------------------------- measurements

def measure_f(M):
    """Copy time of every decoder layer alone (median of 7 after 2 warm-up copies)."""
    units = M["units"]
    buf = torch.empty(max(u.nbytes for u in units), dtype=torch.uint8, device=dev())
    f_map = {}
    for unit in units:
        nb = unit.nbytes
        w = sb.Window()
        samples = []
        with w:
            for _ in range(F_REP):
                a, b = ev(True), ev(True)
                with sctx(CPY):
                    a.record(CPY)
                    buf[:nb].copy_(unit.host, non_blocking=True)
                    b.record(CPY)
                CPY.synchronize()
                samples.append(a.elapsed_time(b))
        f_map[unit.index] = statistics.median(samples[F_WARM:])
        record("h2d", model=M["name"], unit=f"layer{unit.index}", unit_index=unit.index,
               bytes=nb, f_ms=sb.rnd(f_map[unit.index]),
               durations_ms=[sb.rnd(x) for x in samples], **w.stats())
    del buf
    return f_map


def probe_link(st, n=4):
    """Durations of n isolated copies of the first streamed layer into slot 0 (None if nothing streams).

    Taken before and after each run, outside the timed region: the host-to-device path of a
    shared cloud host can lose bandwidth to other tenants, and this shows when it did.
    """
    if not st.S:
        return None
    unit = st.units[st.S[0]]
    out = []
    sync()
    for _ in range(n):
        a, b = ev(True), ev(True)
        with sctx(CPY):
            a.record(CPY)
            st.slot_buf[0][:unit.nbytes].copy_(unit.host, non_blocking=True)
            b.record(CPY)
        CPY.synchronize()
        out.append(sb.rnd(a.elapsed_time(b)))
    return out


def warm_resident(M, wl, seconds):
    if seconds <= 0:
        return
    st = Streamer(M["units"], range(M["G"]["L"]), 0)
    passes = 0
    w = sb.Window()
    try:
        with w:
            t_end = time.time() + seconds
            while time.time() < t_end:
                run_phase(M["model"], wl, st, 1, 0)
                passes += 1
    finally:
        st.close()
    record("warmup", model=M["name"], workload=wl["name"], seconds=seconds, passes=passes, **w.stats())


def calib_resident(M, wl, timing):
    """All layers resident. timing=True puts events around every layer in the hooks."""
    st = Streamer(M["units"], range(M["G"]["L"]), 0, timing=timing)
    try:
        run_phase(M["model"], wl, st, sb.WARM_ITERS, 0)
        return run_phase(M["model"], wl, st, wl["n_iters"], wl["warmup"])
    finally:
        st.close()


def costs_from_timing(res, L):
    rows, kept = res["layer_ms"], res["kept"]
    c_map = {u: statistics.median(r[u] for r in rows) for u in range(L)}
    c_other = statistics.median(d - sum(r) for d, r in zip(kept, rows))
    return c_map, c_other, rows


def cache_key(kw):
    for key in ("past_key_values", "cache"):
        if key in kw:
            return key
    return None


def replay_layer(M, u, cap):
    """Median compute time of layer u alone, replaying its captured inputs (one GPU buffer)."""
    unit = M["units"][u]
    args, kw, L0 = cap[u]
    buf = torch.empty(unit.nbytes, dtype=torch.uint8, device=dev())
    buf.copy_(unit.host)
    sync()
    _assign(bind(unit, buf))
    samples = []
    try:
        for _ in range(sb.WARM_ITERS + 7):
            kw2 = dict(kw)
            key = cache_key(kw)
            if L0 == 0:
                kw2[key] = DynamicCache()
            elif key is not None and kw[key] is not None:
                extra = kw[key].get_seq_length() - L0   # drop tokens appended by the previous replay
                if extra > 0:
                    kw[key].crop(-extra)                # negative crop: accepted by all versions
            a, b = ev(True), ev(True)
            with sctx(COMP):
                a.record(COMP)
                unit.layer(*args, **kw2)
                b.record(COMP)
            sync()
            samples.append(a.elapsed_time(b))
    finally:
        _assign(unit.meta)
        del buf
    return statistics.median(samples[sb.WARM_ITERS:]), samples


def costs_from_replay(M, wl):
    """Fallback when all layers do not fit: capture the inputs of one real forward, replay each layer."""
    units, model = M["units"], M["model"]
    L = M["G"]["L"]
    st = Streamer(units, [], 2, capture=True)
    try:
        run_phase(model, wl, st, sb.WARM_ITERS, 0)
        cap = dict(st.capture)
    finally:
        st.close()
    c_map, samples_map = {}, {}
    for u in range(L):
        c_map[u], samples_map[u] = replay_layer(M, u, cap)
    other = []
    for _ in range(sb.WARM_ITERS + 7):
        ids = wl["ids"] if wl["kind"] == "pre" else wl["ids"][:, :1]
        a, b = ev(True), ev(True)
        with sctx(COMP):
            a.record(COMP)
            h = model.model.norm(model.model.embed_tokens(ids))
            model.lm_head(h[:, -1:])
            b.record(COMP)
        sync()
        other.append(a.elapsed_time(b))
    c_other = statistics.median(other[sb.WARM_ITERS:])
    return c_map, c_other, samples_map, other


# ----------------------------------------------------------------- configurations

def build_jobs(L, rs, placements, ks):
    jobs, seen = [], set()
    for r_ref in rs:
        r = sb.scale_r(r_ref, L)
        if r < 0 or r > L:
            sb.NOTES.append(f"skipped r_ref={r_ref} (scaled r={r}, L={L})")
            continue
        for pl in (["none"] if r == 0 else placements):
            res = [] if pl == "none" else sb.layer_set(pl, L, r)
            for k in ks:
                m = L - len(res)
                key = (tuple(sorted(res)), min(k, m) if m else 0)
                if key in seen:
                    continue
                seen.add(key)
                jobs.append((pl, res, k))
    return jobs


def run_config(M, wl, job, rep, f_map, c_map, c_other):
    units, G = M["units"], M["G"]
    L = G["L"]
    pl, res, k = job
    res_set = set(res)
    S = [u for u in range(L) if u not in res_set]
    keff = min(k, len(S)) if S else 0
    need = sum(units[u].nbytes for u in res)
    if S:
        need += keff * max(units[u].nbytes for u in S)
    avail = weight_budget(G, wl)
    base = dict(model=M["name"], workload=wl["name"], placement=pl, r=len(res), k=k, rep=rep,
                m=len(S))
    if need > avail:
        record("skip", reason="does not fit in GPU memory", need_bytes=int(need),
               avail_bytes=jnum(avail), **base)
        return
    st = None
    try:
        st = Streamer(units, res, k, timing=M["inrun"])
        run_phase(M["model"], wl, st, sb.WARM_ITERS, 0)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < sb.SETTLE_S:
            run_phase(M["model"], wl, st, sb.WARM_ITERS, 0)
        link_pre = probe_link(st)
        w = sb.Window()
        with w:
            out = run_phase(M["model"], wl, st, wl["n_iters"], wl["warmup"])
        layer_run = None
        if M["inrun"]:  # per-layer compute times from two further iterations, outside the timed window
            extra = run_phase(M["model"], wl, st, wl["warmup"] + 2, wl["warmup"])
            layer_run = [sb.rnd(statistics.mean(col)) for col in zip(*extra["layer_ms"])]
        link_post = probe_link(st)
        lb = max(sum(c_map.values()) + c_other, sum(f_map[u] for u in S))
        period = out["period"]
        fields = dict(base, k=st.k, k_req=k, resident=res, streamed=S, slot_bytes=st.slot_bytes,
                      period_ms=sb.rnd(period), period_median_ms=sb.rnd(statistics.median(out["kept"])),
                      mean_ms=sb.rnd(statistics.mean(out["kept"])), min_ms=sb.rnd(min(out["kept"])),
                      max_ms=sb.rnd(max(out["kept"])),
                      durations_ms=[sb.rnd(x) for x in out["durations"]],
                      host_enqueue_ms=sb.rnd(out["host_enqueue_ms"]),
                      n_iters=wl["n_iters"], warmup=wl["warmup"],
                      lb_ms=sb.rnd(lb), period_over_lb=sb.rnd(period / lb),
                      link_unit=(S[0] if S else None), link_pre_ms=link_pre, link_post_ms=link_post,
                      layer_run_ms=layer_run, settle_s=sb.SETTLE_S)
        fields.update(w.stats())
        record("stream", **fields)
    except getattr(torch, "OutOfMemoryError", RuntimeError) as exc:
        record("skip", reason=f"out of memory: {str(exc)[:120]}", need_bytes=int(need),
               avail_bytes=jnum(avail), **base)
    finally:
        if st is not None:
            st.close()


def run_workload_rep(M, wl, wi, rep, f_map):
    G, name = M["G"], M["name"]
    L = G["L"]
    budget = weight_budget(G, wl)
    fits = (not M["fallback"]) and G["layer_total"] <= budget
    record("workload", model=name, workload=wl["name"], rep=rep, fits_all=fits,
           layer_total_bytes=G["layer_total"], budget_bytes=jnum(budget),
           timing_mode="resident_hooks" if fits else "layer_replay")
    if fits:
        warm_resident(M, wl, sb.WARM_SECONDS if not DRY else 0.0)
        tm = calib_resident(M, wl, timing=True)
        c_map, c_other, rows = costs_from_timing(tm, L)
        mode = "resident_hooks"
        samples = {u: [r[u] for r in rows] for u in range(L)}
    else:
        c_map, c_other, samples, other = costs_from_replay(M, wl)
        mode = "layer_replay"
    for u in range(L):
        record("compute", model=name, workload=wl["name"], unit=f"layer{u}", unit_index=u,
               c_ms=sb.rnd(c_map[u]), durations_ms=[sb.rnd(x) for x in samples[u]], mode=mode)
    record("compute", model=name, workload=wl["name"], unit="other", unit_index=None,
           c_ms=sb.rnd(c_other), mode=mode)
    if fits:
        ar = calib_resident(M, wl, timing=False)
        lb_all = sum(c_map.values()) + c_other
        record("stream", resident=list(range(L)), streamed=[], k=0, k_req=0, slot_bytes=0,
               placement="all_resident", r=L, m=0, rep=rep, model=name, workload=wl["name"],
               period_ms=sb.rnd(ar["period"]), period_median_ms=sb.rnd(statistics.median(ar["kept"])),
               mean_ms=sb.rnd(statistics.mean(ar["kept"])), min_ms=sb.rnd(min(ar["kept"])),
               max_ms=sb.rnd(max(ar["kept"])), durations_ms=[sb.rnd(x) for x in ar["durations"]],
               host_enqueue_ms=sb.rnd(ar["host_enqueue_ms"]), n_iters=wl["n_iters"],
               warmup=wl["warmup"], lb_ms=sb.rnd(lb_all), period_over_lb=sb.rnd(ar["period"] / lb_all))
    else:
        record("skip", model=name, workload=wl["name"], placement="all_resident", r=L, k=0,
               rep=rep, m=0,
               reason=("fallback timing requested; period not measured" if M["fallback"]
                       else "all layers do not fit in GPU memory; period not measured"),
               need_bytes=int(G["layer_total"]), avail_bytes=jnum(budget))
    jobs = build_jobs(L, M["rs"], M["placements"], M["ks"])
    random.Random(SHUFFLE_SEED + 1000 * rep + wi).shuffle(jobs)
    for job in jobs:
        if sb.over_budget():
            sb.NOTES.append(f"budget reached inside {name} {wl['name']} rep {rep}")
            return
        run_config(M, wl, job, rep, f_map, c_map, c_other)


# ----------------------------------------------------------------- model driver

def load_tokenizer(name):
    return ByteTokenizer() if DRY else AutoTokenizer.from_pretrained(name)


def load_model(name):
    if DRY:
        from transformers import LlamaConfig
        torch.manual_seed(0)
        cfg = LlamaConfig(**DRY_LLAMA)
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").to(FP16)
    else:
        kw = dict(attn_implementation="sdpa", low_cpu_mem_usage=True)
        try:  # newer transformers
            model = AutoModelForCausalLM.from_pretrained(name, dtype=FP16, **kw)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=FP16, **kw)
        if next(model.parameters()).dtype != FP16:
            model = model.to(FP16)
    model.eval()
    model.requires_grad_(False)
    return model


def logits_kw(model):
    params = inspect.signature(model.forward).parameters
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            return key
    return None


def cache_kw(model):
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def run_model(args, specs, rs, placements, ks, reps):
    global LOGITS_KW, CACHE_KW
    name = args.model
    tok = load_tokenizer(name)
    model = load_model(name)
    LOGITS_KW = logits_kw(model)
    CACHE_KW = cache_kw(model)
    cfg = model.config
    L = len(model.model.layers)
    nh = cfg.num_attention_heads
    nkv = getattr(cfg, "num_key_value_heads", None) or nh
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    sb.say(f"{name}: packing {L} decoder layers into pinned host units")
    units = pack_units(model)
    move_nonlayer(model, dev())
    G = dict(L=L, nh=nh, nkv=nkv, hd=hd, d=cfg.hidden_size, ff=cfg.intermediate_size,
             layer_total=sum(u.nbytes for u in units))
    record("model", model=name, dry=DRY, L=L, d=G["d"], n_heads=nh, n_kv=nkv, head_dim=hd,
           ff=G["ff"], vocab=cfg.vocab_size, layer_bytes=units[0].nbytes,
           layer_total_bytes=G["layer_total"], attn_implementation=cfg._attn_implementation,
           logits_kw=LOGITS_KW, pinned=not DRY)
    M = dict(inrun=args.inrun or args.lock_clocks == "none", name=name, model=model, tok=tok, units=units, G=G, rs=rs, placements=placements,
             ks=ks, fallback=args.fallback_timing, check_ok=None)
    stream_ids = token_stream(tok, required_tokens(specs))
    wls = [make_wl(s, stream_ids) for s in specs]

    if not sb.over_budget():
        sb.say(f"{name}: correctness check")
        check_ok = correctness_check(M, stream_ids)
        if not check_ok:
            sb.NOTES.append(f"{name}: correctness check FAILED; no timing measured")
            sb.say(f"{name}: correctness check FAILED")
    else:
        check_ok = False
        sb.NOTES.append("budget reached before the correctness check")

    if check_ok:
        for rep in range(reps):
            if sb.over_budget():
                sb.NOTES.append(f"budget reached before repetition {rep}")
                break
            sb.say(f"{name}: repetition {rep}")
            f_map = measure_f(M)
            for wi, wl in enumerate(wls):
                if sb.over_budget():
                    sb.NOTES.append(f"budget reached before workload {wl['name']} rep {rep}")
                    break
                sb.say(f"{name}: rep {rep} workload {wl['name']}")
                run_workload_rep(M, wl, wi, rep, f_map)

    summary = dict(L=L, layer_total_bytes=G["layer_total"], check_ok=check_ok)
    for u in units:
        u.host = None
    del units, M, wls, model
    gc.collect()
    return summary


# ----------------------------------------------------------------- entry point

def main():
    global DRY
    ap = argparse.ArgumentParser(description="Weight streaming on a complete causal language model.")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="Hugging Face model id (dry run uses a tiny random Llama and ignores it)")
    ap.add_argument("--workloads", default=None, help="pre:T and/or dec:B:ctx, comma separated")
    ap.add_argument("--rs", default=DEFAULT_RS, help="resident layer counts, reference L=28, scaled by L/28")
    ap.add_argument("--ks", default=DEFAULT_KS, help="GPU slot counts")
    ap.add_argument("--n-random", type=int, default=DEFAULT_NRAND, help="random placements seeds 0..n-1")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help="independent repetitions")
    ap.add_argument("--lock-clocks", default="none", help="none, auto or a MHz value")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="seconds after which no new measurement starts (0 = unlimited)")
    ap.add_argument("--dry", action="store_true", help="CPU control-flow check with a tiny random model")
    ap.add_argument("--settle", type=float, default=0.0,
                    help="seconds of untimed streaming directly before each timed run")
    ap.add_argument("--inrun", action="store_true",
                    help="also record per-layer compute times during streaming (for runs without a clock lock)")
    ap.add_argument("--fallback-timing", action="store_true",
                    help="measure layer compute by replay even when all layers fit (tests that path)")
    args = ap.parse_args()
    sb.SETTLE_S = args.settle

    DRY = args.dry
    sb.BUDGET = args.budget
    specs = []
    for s in sb.split_list(args.workloads or DEFAULT_WORKLOADS):
        s = sb.parse_workload(s)
        if DRY:
            s = sb.cap_spec(s)
        if s not in specs:
            specs.append(s)
    rs = [int(x) for x in sb.split_list(args.rs)]
    ks = [int(x) for x in sb.split_list(args.ks)]
    if any(k < 1 for k in ks):
        sys.exit("ks must be >= 1")
    placements = ["contiguous_first", "balanced"] + [f"random{s}" for s in range(args.n_random)]
    if not DRY and not torch.cuda.is_available():
        sys.exit("CUDA is not available; use --dry for a CPU control-flow check")

    threading.Thread(target=sb.heartbeat, daemon=True).start()
    sampler = None
    summary = {}
    info = {}
    try:
        sb.setup_clocks(args.lock_clocks, DRY)
        sampler = sb.start_sampler(DRY)
        info = sb.device_info(DRY)
        info["clocks"] = dict(sb.CLOCKS)
        sb.emit(dict(kind="device", exp=EXP, **info))
        sb.say(f"model={args.model} workloads={specs} rs={rs} ks={ks} placements={placements} "
               f"reps={args.reps} dry={DRY}")
        with torch.inference_mode():
            summary = run_model(args, specs, rs, placements, ks, args.reps)
    finally:
        sb.stop_sampler(sampler)
        sb.reset_clocks()

    result = dict(device=info, clocks=sb.CLOCKS, models={args.model: summary}, records=sb.RECORDS,
                  notes=sb.NOTES, budget_s=sb.BUDGET, elapsed_s=round(sb.elapsed(), 1))
    print("JSON_BEGIN", flush=True)
    print(json.dumps(result), flush=True)
    print("JSON_END", flush=True)


if __name__ == "__main__":
    main()
