"""Metric registry: each metric declares the truth it needs and how to compute it from a run output.

Rules (report §6.1.1): a *required* metric whose truth is missing for any item fails the run before
processing; an *optional* metric is recorded as N/A with the reason.

Output layout read here (contract with runners, architecture v2 §9):
  outputs/<item>/out.wav            NS/BF: 1 ch (or C ch for per-channel NS); AEC: M ch (M->M)
  outputs/<item>/shadow_<comp>.wav  optional: same processing applied to truth component <comp>
  outputs/<item>/doa.jsonl          DoA rows {sample, sources:[{az_deg, el_deg, conf}]}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable

import numpy as np

from mapoc.audio import read_wav
from mapoc.eval import metrics as M
from mapoc.manifest import Item


class Ctx:
    def __init__(self, item: Item, out_dir: Path, run_cfg: dict):
        self.item, self.out_dir, self.cfg = item, out_dir, run_cfg

    def ref(self, key: str) -> np.ndarray:
        x, _ = read_wav(self.item.path(self.item.references[key]))
        return x

    @cached_property
    def mic(self) -> np.ndarray:
        return read_wav(self.item.path(self.item.mic))[0]

    @cached_property
    def out(self) -> np.ndarray:
        return read_wav(self.out_dir / "out.wav")[0]

    def shadow(self, comp: str) -> np.ndarray | None:
        p = self.out_dir / f"shadow_{comp}.wav"
        return read_wav(p)[0] if p.exists() else None

    @property
    def fs(self) -> int:
        return self.item.runner_fs

    @property
    def ref_mic(self) -> int:
        return self.item.ref_mic or 0

    @cached_property
    def activity(self) -> dict | None:
        if not self.item.has("activity"):
            return None
        a = json.loads(self.item.path(self.item.references["activity"]).read_text())
        n = a["num_samples"]
        out = {}
        for k, runs in a.items():
            if k == "num_samples" or not isinstance(runs, list):
                continue                      # informational keys (notes, per-source dicts) are ignored
            m = np.zeros(n, bool)
            for s, e in runs:
                m[s:e] = True
            out[k] = m
        return out


class PipelineCtx(Ctx):
    """Full chain (AEC -> BF -> NS, 1 output channel aligned with the ref mic): the input and every per-mic truth
    are reduced to the ref-mic channel, so the AEC metrics (ERLE, near-end SI-SDR) and the NS metrics score the
    single output against the same channel."""

    @cached_property
    def mic(self) -> np.ndarray:
        x = read_wav(self.item.path(self.item.mic))[0]
        return x[[self.item.ref_mic or 0]]

    def ref(self, key: str) -> np.ndarray:
        x = super().ref(key)
        return x[[self.item.ref_mic or 0]] if x.shape[0] == self.item.num_mics and x.shape[0] > 1 else x

    @property
    def ref_mic(self) -> int:
        return 0


@dataclass
class Metric:
    name: str
    tasks: tuple[str, ...]
    needs: tuple[str, ...]
    fn: Callable[[Ctx], dict]
    note: str = ""


REGISTRY: dict[str, Metric] = {}


def metric(name, tasks, needs=(), note=""):
    def deco(fn):
        REGISTRY[name] = Metric(name, tuple(tasks), tuple(needs), fn, note)
        return fn
    return deco


def _ref1(ctx: Ctx) -> np.ndarray:
    return ctx.ref("clean_target")[0]


def _out1(ctx: Ctx) -> np.ndarray:
    """Output channel scored against the target: the ref-mic channel for M-channel outputs (NS), else channel 0
    (mono outputs: BF, and NS on single-channel items). Matches the input channel ctx.mic[ctx.ref_mic]."""
    return ctx.out[ctx.ref_mic] if ctx.out.shape[0] > 1 else ctx.out[0]


# ------------------------------------------------------------------ NS / BF

@metric("si_sdr_i", ("ns", "bf", "pipeline"), ("clean_target",))
def _si_sdr_i(ctx):
    t = _ref1(ctx)
    return {"si_sdr_i": M.si_sdr_i(_out1(ctx), ctx.mic[ctx.ref_mic], t),
            "si_sdr_in": M.si_sdr(ctx.mic[ctx.ref_mic], t)}


@metric("stoi", ("ns", "bf", "pipeline"), ("clean_target",))
def _stoi(ctx):
    return {"stoi": M.stoi(_out1(ctx), _ref1(ctx), ctx.fs)}


@metric("estoi", ("ns", "bf", "pipeline"), ("clean_target",))
def _estoi(ctx):
    return {"estoi": M.stoi(_out1(ctx), _ref1(ctx), ctx.fs, extended=True)}


@metric("pesq", ("ns", "bf", "pipeline"), ("clean_target",), note="wide-band PESQ at 16 kHz (48 kHz input is resampled)")
def _pesq(ctx):
    return {"pesq_wb": M.pesq_wb(_out1(ctx), _ref1(ctx), ctx.fs),
            "pesq_wb_in": M.pesq_wb(ctx.mic[ctx.ref_mic], _ref1(ctx), ctx.fs)}


@metric("dnsmos", ("ns", "bf", "aec", "pipeline"), (),
        note="non-intrusive DNSMOS P.835 on the ref-mic channel of the output and of the input (no truth needed)")
def _dnsmos(ctx):
    from mapoc.eval.dnsmos import dnsmos
    o = dnsmos(_out1(ctx), ctx.fs)
    i = dnsmos(ctx.mic[ctx.ref_mic], ctx.fs)
    r = dict(o)
    r.update({f"{k}_in": v for k, v in i.items()})
    r["dnsmos_ovrl_delta"] = o["dnsmos_ovrl"] - i["dnsmos_ovrl"]
    return r


@metric("bf_sd_nr", ("bf",), ("near_truth", "noise_truth"),
        note="shadow decomposition w.r.t. the ref-mic speech image: speech distortion index and noise reduction "
             "factor (Benesty et al.); independent of the target definition")
def _bf_sd_nr(ctx):
    sn, nn = ctx.shadow("near_truth"), ctx.shadow("noise_truth")
    if sn is None or nn is None:
        raise MissingTruth("runner produced no shadow outputs")
    x = ctx.ref("near_truth")[ctx.ref_mic]
    v = ctx.ref("noise_truth")[ctx.ref_mic]
    n = min(len(x), sn.shape[-1])
    e = sn[0, :n] - x[:n]
    return {"sdi_db": float(10 * np.log10(np.mean(e ** 2) / (np.mean(x[:n] ** 2) + 1e-20) + 1e-20)),
            "nr_db": float(10 * np.log10(np.mean(v[:n] ** 2) / (np.mean(nn[0, :n] ** 2) + 1e-20)))}


@metric("lsd_fullband", ("ns", "bf", "pipeline"), ("clean_target",), note="fullband fidelity; meaningful at 48 kHz")
def _lsd(ctx):
    t = _ref1(ctx)
    r = {"lsd": M.lsd(_out1(ctx), t, ctx.fs)}
    if ctx.fs >= 32000:
        r["lsd_hb"] = M.lsd(_out1(ctx), t, ctx.fs, f_lo=8000.0)
    return r


@metric("snr_gain_shadow", ("bf", "ns"), ("near_truth", "noise_truth"),
        note="needs shadow outputs: same weights applied to near / noise components")
def _snr_gain(ctx):
    sn, nn = ctx.shadow("near_truth"), ctx.shadow("noise_truth")
    if sn is None or nn is None:
        raise MissingTruth("runner produced no shadow outputs (method is not linear / shadow unsupported)")
    near_in, noise_in = ctx.ref("near_truth")[ctx.ref_mic], ctx.ref("noise_truth")[ctx.ref_mic]
    snr_in = 10 * np.log10(np.mean(near_in ** 2) / (np.mean(noise_in ** 2) + 1e-20))
    snr_out = 10 * np.log10(np.mean(sn[0] ** 2) / (np.mean(nn[0] ** 2) + 1e-20))
    t = _ref1(ctx)
    return {"snr_in": snr_in, "snr_out": snr_out, "snr_gain": snr_out - snr_in,
            "target_si_sdr": M.si_sdr(sn[0], t)}          # target distortion only (no noise in it)


# ------------------------------------------------------------------ AEC

def _far_st(ctx) -> np.ndarray | None:
    a = ctx.activity
    return None if a is None else a["far_st"]


@metric("erle_per_mic", ("aec", "pipeline"), ("render_ref",), note="far-end single-talk samples only")
def _erle(ctx):
    mask = _far_st(ctx)
    if mask is not None and not mask.any():
        raise MissingTruth("item has no far-end single-talk samples")
    e = M.erle(ctx.mic, ctx.out, mask)
    r = {f"erle_m{i}": float(v) for i, v in enumerate(e)}
    r["erle_mean"] = float(np.mean(e))
    return r


@metric("convergence_time", ("aec",), ("echo_truth", "noise_truth"),
        note="linear-subtractive AEC, far-end active from t=0 and no near-end before convergence")
def _conv(ctx):
    if not ctx.cfg.get("linear_subtractive", False):
        raise MissingTruth("convergence needs residual echo (linear-subtractive method)")
    if ctx.item.conditions.get("scenario") not in ("far_st", "far_st_then_dt", "far_st_path_change"):
        raise MissingTruth("scenario does not start with far-end single talk")
    n = ctx.out.shape[-1]
    echo = ctx.ref("echo_truth")[:, :n]
    resid = ctx.out - (ctx.ref("near_truth")[:, :n] if ctx.item.has("near_truth") else 0) - ctx.ref("noise_truth")[:, :n]
    tr = M.erle_track(echo, resid, ctx.fs, 0.1).mean(0)
    if ctx.item.conditions.get("scenario") == "far_st_then_dt":
        tr = tr[: len(tr) // 2]                     # converge on the far-end single-talk half only
    pc = ctx.item.conditions.get("path_change_sample")
    if pc:
        tr = tr[: int(pc / (0.1 * ctx.fs))]         # initial convergence: before the echo-path change
    return {"conv_time_s": M.convergence_time(tr, 0.1)}


@metric("reconvergence_time", ("aec",), ("echo_truth", "noise_truth"),
        note="linear-subtractive AEC; time from the echo-path change (conditions.path_change_sample) to steady state")
def _reconv(ctx):
    if not ctx.cfg.get("linear_subtractive", False):
        raise MissingTruth("re-convergence needs residual echo (linear-subtractive method)")
    pc = ctx.item.conditions.get("path_change_sample")
    if not pc:
        raise MissingTruth("item has no echo-path change")
    n = ctx.out.shape[-1]
    echo = ctx.ref("echo_truth")[:, :n]
    resid = ctx.out - (ctx.ref("near_truth")[:, :n] if ctx.item.has("near_truth") else 0) - ctx.ref("noise_truth")[:, :n]
    tr = M.erle_track(echo, resid, ctx.fs, 0.1).mean(0)
    k = int(pc / (0.1 * ctx.fs))
    return {"reconv_time_s": M.convergence_time(tr, 0.1, start=k),
            "erle_drop_db": float(np.median(tr[max(0, k - 10):k]) - np.min(tr[k:k + 10])) if k + 1 < len(tr) else float("nan")}


@metric("convergence_time_proxy", ("aec", "pipeline"), ("render_ref",),
        note="any AEC (incl. NLP): ERLE track from mic vs output, only on scenarios without near-end speech; "
             "measures echo reduction incl. suppression, not filter adaptation -> report apart from conv_time_s")
def _conv_proxy(ctx):
    sc = ctx.item.conditions.get("scenario")
    if sc not in ("far_st", "far_st_path_change"):
        raise MissingTruth("proxy needs a scenario with no near-end speech")
    n = ctx.out.shape[-1]
    tr = M.erle_track(ctx.mic[:, :n], ctx.out, ctx.fs, 0.1).mean(0)
    pc = ctx.item.conditions.get("path_change_sample")
    r = {"conv_time_proxy_s": M.convergence_time(tr[: int(pc / (0.1 * ctx.fs))] if pc else tr, 0.1)}
    if pc:
        r["reconv_time_proxy_s"] = M.convergence_time(tr, 0.1, start=int(pc / (0.1 * ctx.fs)))
    return r


@metric("erle_dt_linear", ("aec",), ("echo_truth", "noise_truth"),
        note="linear subtractive AEC only: residual echo = out - near - noise, valid during double talk")
def _erle_dt(ctx):
    if not ctx.cfg.get("linear_subtractive", False):
        raise MissingTruth("method is not purely linear-subtractive")
    a = ctx.activity
    echo = ctx.ref("echo_truth")
    n = ctx.out.shape[-1]
    near = ctx.ref("near_truth")[:, :n] if ctx.item.has("near_truth") else 0
    resid = ctx.out - near - ctx.ref("noise_truth")[:, :n]
    r = {}
    for k in ("double_talk", "far_st"):
        if a is not None and a[k].any():
            r[f"erle_{k}"] = float(np.mean(M.erle(echo, resid, a[k])))
    return r


@metric("near_si_sdr", ("aec", "pipeline"), ("near_truth",), note="near-end preservation on near-active samples")
def _near(ctx):
    a = ctx.activity
    near = ctx.ref("near_truth")
    m = (a["near_st"] | a["double_talk"]) if a is not None else np.ones(near.shape[-1], bool)
    if not m.any():
        raise MissingTruth("no near-end activity")
    n = min(near.shape[-1], ctx.out.shape[-1])
    m = m[:n]
    v = [M.si_sdr(ctx.out[c, :n][m], near[c, :n][m]) for c in range(near.shape[0])]
    r = {"near_si_sdr_mean": float(np.mean(v))}
    if a is not None and a["double_talk"][:n].any():
        d = a["double_talk"][:n]
        r["near_si_sdr_dt"] = float(np.mean([M.si_sdr(ctx.out[c, :n][d], near[c, :n][d]) for c in range(near.shape[0])]))
    return r


# ------------------------------------------------------------------ DoA

def _truth_frames(truth: dict, fs: int):
    """-> (samples [T] ascending, list of per-frame [(az, el), ...]) at ``fs``; static truth -> None."""
    if truth.get("static", False):
        return None
    scale = fs / float(truth.get("fs", fs))
    smp = np.asarray([f[0] for f in truth["frames"]], float) * scale
    src = [[(float(a), float(e)) for a, e in f[1]] for f in truth["frames"]]
    return smp, src


@metric("doa", ("doa",), ("doa_truth",),
        note="static or time-varying truth; frames scored only where the target is active (activity / truth frames)")
def _doa(ctx):
    truth = json.loads(ctx.item.path(ctx.item.references["doa_truth"]).read_text())
    rows = [json.loads(l) for l in (ctx.out_dir / "doa.jsonl").read_text().splitlines() if l.strip()]
    amb = ctx.cfg.get("ambiguity", "none")
    fold = lambda az: float(M.fold_ambiguity(az, amb))
    a = ctx.activity
    active = a.get("near_st") if a is not None else None
    if active is not None and "double_talk" in a:
        active = active | a["double_talk"]
    tf = _truth_frames(truth, ctx.fs)
    tol = ctx.cfg.get("doa_truth_tol_s", 0.1) * ctx.fs       # max age of the truth frame used for an estimate
    est, ref = [], []
    for r in rows:
        smp = int(r["sample"])
        if active is not None and not active[min(smp, len(active) - 1)]:
            continue
        if tf is None:
            src = [(s["az_deg"], s.get("el_deg", 0.0)) for s in truth["sources"]]
        else:
            k = int(np.searchsorted(tf[0], smp, side="right")) - 1
            if k < 0 or smp - tf[0][k] > tol:
                continue                                       # no truth for this time -> not scored
            src = tf[1][k]
            if not src and active is None:
                continue                                       # target silent per truth: skip (no activity mask)
        est.append([(fold(s["az_deg"]), s.get("el_deg", 0.0)) for s in r["sources"]])
        ref.append([(fold(az), el) for az, el in src])
    if not est:
        raise MissingTruth("no DoA estimate overlaps an active truth frame")
    s = M.doa_frame_scores(est, ref, threshold_deg=ctx.cfg.get("doa_threshold_deg", 20.0),
                           use_elevation=ctx.cfg.get("doa_use_elevation", False))
    return {f"doa_{k}": v for k, v in s.items()}


# ------------------------------------------------------------------ module facts reported by mapoc_run

def _run_item(ctx) -> dict:
    p = ctx.out_dir / "run_item.json"
    if not p.exists():
        raise MissingTruth("no run_item.json (python prototype or failed item)")
    return json.loads(p.read_text())


@metric("bf_wng", ("bf",), (), note="mean white-noise gain of the applied weights (dB, >=200 Hz), C++ BF only")
def _bf_wng(ctx):
    ri = _run_item(ctx)
    if "mean_wng_db" not in ri:
        raise MissingTruth("module did not report WNG")
    return {"wng_db": float(ri["mean_wng_db"])}


@metric("perf", ("ns", "doa", "bf", "aec", "pipeline"), (),
        note="offline per-block compute time of the module (C++ only); deadline = one native block of audio")
def _perf(ctx):
    ri = _run_item(ctx)
    out = {k: float(ri[k]) for k in ("us_mean", "us_p99", "us_max", "rtf") if k in ri}
    if "deadline_miss_blocks" in ri and ri.get("blocks"):
        out["deadline_miss_pct"] = 100.0 * ri["deadline_miss_blocks"] / ri["blocks"]
    return out


@metric("latency", ("ns", "doa", "bf", "aec", "pipeline"), (),
        note="algorithmic latency = declared latency_samples (verified by mapoc_latency); buffering = one native "
             "block; e2e_est = buffering + algorithmic + p99 compute (single-thread, this machine)")
def _latency(ctx):
    ri = _run_item(ctx)
    fs = ctx.fs
    blk = ri.get("block_samples") or ri.get("hop_samples")
    alg = 1000.0 * ri.get("latency_samples", 0) / fs
    buf = 1000.0 * blk / fs
    return {"alg_latency_ms": alg, "buffering_ms": buf, "e2e_est_ms": alg + buf + ri.get("us_p99", 0.0) / 1000.0}


class MissingTruth(Exception):
    pass


def check_required(items: list[Item], required: list[str], task: str) -> None:
    errs = []
    for name in required:
        if name not in REGISTRY:
            errs.append(f"unknown metric {name}")
            continue
        m = REGISTRY[name]
        if task not in m.tasks:
            errs.append(f"metric {name} not defined for task {task}")
        for it in items:
            missing = [k for k in m.needs if not it.has(k)]
            if missing:
                errs.append(f"{it.key}: required metric {name} needs {missing}")
                break
    if errs:
        raise SystemExit("pre-run check failed:\n  " + "\n  ".join(errs))
