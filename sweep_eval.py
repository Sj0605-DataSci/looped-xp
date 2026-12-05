"""Loop-config sweep: one model load, baseline once, many damped-Euler variants.

Reuses loop_eval.py's lm-eval plumbing and paired bootstrap. Each arm is a config:
  layers  which decoder layers get looped
  alpha   step size per pass     (x <- x + alpha * (L(x) - x))
  k       passes per looped layer (reference: alpha=0.5, k=2 -> one full step total)

NOTE: picking the best arm on the ARC test sets is selection on test. Treat the
winner as a hypothesis; confirm it on a held-out task before claiming a gain.
"""
import argparse
import json
import random
from contextlib import contextmanager
from pathlib import Path

import torch
from lm_eval.tasks import TaskManager
from transformers import AutoModelForCausalLM, AutoTokenizer

import loop_eval as le


def attention_layers(config, n):
    """Indices of full softmax-attention layers in hybrid models, or None if all are."""
    cfg = getattr(config, "text_config", None) or config
    types = getattr(cfg, "layer_types", None)
    if types:
        idx = [i for i, t in enumerate(types) if "full" in t]
        return idx if len(idx) < n else None
    pattern = getattr(cfg, "hybrid_override_pattern", None)  # Nemotron-H: M=mamba, *=attn, -=mlp
    if pattern:
        return [i for i, c in enumerate(pattern) if c == "*"]
    return None


def make_arms(config, n):
    w = max(1, round(n * 4 / 28))
    s = round(n * 12 / 28)
    win = lambda start, width: tuple(range(max(0, start), min(n, start + width)))
    arms = {
        "mid": dict(layers=win(s, w), alpha=0.5, k=2),                    # reference setting
        "early": dict(layers=win(round(n * 0.2), w), alpha=0.5, k=2),
        "late": dict(layers=win(round(n * 0.65), w), alpha=0.5, k=2),
        "mid_1layer": dict(layers=win(s + w // 2, 1), alpha=0.5, k=2),
        "mid_2xwide": dict(layers=win(s - w // 2, 2 * w), alpha=0.5, k=2),
        "mid_a025_k2": dict(layers=win(s, w), alpha=0.25, k=2),           # half the total step
        "mid_a025_k4": dict(layers=win(s, w), alpha=0.25, k=4),           # same total step, finer
    }
    attn = attention_layers(config, n)
    if attn:
        centre = s + w / 2
        near = sorted(sorted(attn, key=lambda i: abs(i - centre))[: max(1, min(w, 2))])
        arms["attn_only_mid"] = dict(layers=tuple(near), alpha=0.5, k=2)
    return arms


def looped_forward(forward, alpha, k):
    def f(h, **kw):
        o = forward(h, **kw)
        return o[0] if isinstance(o, tuple) else o

    def looped(hidden_states, **kwargs):
        if kwargs.get("past_key_values") is not None and getattr(kwargs["past_key_values"], "get_seq_length", lambda: 0)():
            raise ValueError("Layer looping requires a cache-free forward.")
        x = hidden_states
        for _ in range(k):
            x = x + alpha * (f(x, **kwargs) - x)
        return x

    return looped


def install(model):
    @contextmanager
    def loop_middle(model_, cfg):
        layers = [le.decoder_layers(model_)[i] for i in cfg["layers"]]
        orig = [l.forward for l in layers]
        try:
            for l, fw in zip(layers, orig):
                l.forward = looped_forward(fw, cfg["alpha"], cfg["k"])
            yield
        finally:
            for l, fw in zip(layers, orig):
                l.forward = fw
    le.loop_middle = loop_middle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="arc_challenge,arc_easy")
    ap.add_argument("--arms", default="", help="comma list of arm names; default all")
    ap.add_argument("--max-docs", type=int, default=10**9, help="fixed-seed subsample above this size")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model = model.to("cuda").eval().requires_grad_(False)
    model.config.use_cache = False
    n = len(le.decoder_layers(model))
    arms = make_arms(model.config, n)
    if args.arms:
        arms = {k: v for k, v in arms.items() if k in args.arms.split(",")}
    le.emit("SWEEP_ARMS", {"model": args.model, "n_layers": n, "arms": arms})
    install(model)
    le.ARMS = {"baseline": None, **arms}   # evaluate_arm: None -> no loop, else cfg

    manager = TaskManager()
    out = {"model": args.model, "n_layers": n, "arms": arms, "tasks": {}}
    for name in args.tasks.split(","):
        if name in le.TEST_SIZES:
            task = manager.load_config({"task": name, "dataset_kwargs": {"revision": le.DATASET_REVISION}})[name]
        else:
            task = manager.load_config({"task": name})[name]
        docs = range(len(task.eval_docs))
        idx = list(docs) if len(docs) <= args.max_docs else sorted(random.Random(0).sample(docs, args.max_docs))
        size = len(idx)
        rows, times = le.score_task(model, tok, task, manager, idx, args.batch_size)
        res = {}
        for arm in le.ARMS:
            res[arm] = {"seconds": times[arm],
                        "correct": {m: sum(r[arm][i] for r in rows) for i, m in enumerate(le.METRICS)}}
            if arm != "baseline":
                res[arm]["vs_baseline"] = {
                    m: le.paired_stats([r["baseline"][i] for r in rows], [r[arm][i] for r in rows])
                    for i, m in enumerate(le.METRICS)}
        out["tasks"][name] = {"n": size, "arms": res}
        le.emit("SWEEP_TASK", {"task": name, **{a: {"acc_norm_dpp": v.get("vs_baseline", {}).get("acc_norm", {}).get("delta_pp"),
                                                   "sec": round(v["seconds"], 1)} for a, v in res.items()}})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
