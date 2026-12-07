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
            if k == "num_samples":
                continue
            m = np.zeros(n, bool)
            for s, e in runs:
                m[s:e] = True
            out[k] = m
        return out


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


# ------------------------------------------------------------------ NS / BF

@metric("si_sdr", ("ns", "bf"), ("clean_target",))
def _si_sdr(ctx):
    return {"si_sdr": M.si_sdr(ctx.out[0], _ref1(ctx))}


@metric("si_sdr_i", ("ns", "bf"), ("clean_target",))
def _si_sdr_i(ctx):
    t = _ref1(ctx)
    return {"si_sdr_i": M.si_sdr_i(ctx.out[0], ctx.mic[ctx.ref_mic], t),
            "si_sdr_in": M.si_sdr(ctx.mic[ctx.ref_mic], t)}


@metric("stoi", ("ns", "bf"), ("clean_target",))
def _stoi(ctx):
    return {"stoi": M.stoi(ctx.out[0], _ref1(ctx), ctx.fs)}


@metric("estoi", ("ns", "bf"), ("clean_target",))
def _estoi(ctx):
    return {"estoi": M.stoi(ctx.out[0], _ref1(ctx), ctx.fs, extended=True)}


@metric("lsd_fullband", ("ns", "bf"), ("clean_target",), note="fullband fidelity; meaningful at 48 kHz")
def _lsd(ctx):
    t = _ref1(ctx)
    r = {"lsd": M.lsd(ctx.out[0], t, ctx.fs)}
    if ctx.fs >= 32000:
        r["lsd_hb"] = M.lsd(ctx.out[0], t, ctx.fs, f_lo=8000.0)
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


@metric("erle_per_mic", ("aec",), ("render_ref",), note="far-end single-talk samples only")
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
    if ctx.item.conditions.get("scenario") not in ("far_st", "far_st_then_dt"):
        raise MissingTruth("scenario does not start with far-end single talk")
    n = ctx.out.shape[-1]
    echo = ctx.ref("echo_truth")[:, :n]
    resid = ctx.out - (ctx.ref("near_truth")[:, :n] if ctx.item.has("near_truth") else 0) - ctx.ref("noise_truth")[:, :n]
    tr = M.erle_track(echo, resid, ctx.fs, 0.1).mean(0)
    if ctx.item.conditions.get("scenario") == "far_st_then_dt":
        tr = tr[: len(tr) // 2]                     # converge on the far-end single-talk half only
    return {"conv_time_s": M.convergence_time(tr, 0.1)}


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


@metric("near_si_sdr", ("aec",), ("near_truth",), note="near-end preservation on near-active samples")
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

@metric("doa", ("doa",), ("doa_truth",), note="frames scored only where the target is active (if activity known)")
def _doa(ctx):
    truth = json.loads(ctx.item.path(ctx.item.references["doa_truth"]).read_text())
    rows = [json.loads(l) for l in (ctx.out_dir / "doa.jsonl").read_text().splitlines() if l.strip()]
    amb = ctx.cfg.get("ambiguity", "none")
    if not truth.get("static", False):
        raise MissingTruth("time-varying DoA truth: adapter must provide per-frame truth (TODO for LOCATA)")
    src = [(s["az_deg"], s.get("el_deg", 0.0)) for s in truth["sources"]]
    a = ctx.activity
    active = (a["near_st"] | a["double_talk"]) if a is not None else None
    est, ref = [], []
    for r in rows:
        if active is not None and not active[min(r["sample"], len(active) - 1)]:
            continue
        fold = lambda az: float(M.fold_ambiguity(az, amb))
        est.append([(fold(s["az_deg"]), s.get("el_deg", 0.0)) for s in r["sources"]])
        ref.append([(fold(az), el) for az, el in src])
    s = M.doa_frame_scores(est, ref, threshold_deg=ctx.cfg.get("doa_threshold_deg", 20.0))
    return {f"doa_{k}": v for k, v in s.items()}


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
