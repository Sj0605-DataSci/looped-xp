"""HF reference for ./nemotron: NVIDIA-Nemotron-Nano-9B-v2-Base, fp32, CPU, greedy,
CACHE-FREE (the full sequence is recomputed every step, use_cache=False).

    CUDA_VISIBLE_DEVICES= ../.venv/bin/python -I gen_ref.py [-n 24] [--out ref.json]

Writes, per prompt and per mode (base, loop = arm `early`: blocks 11..18, alpha 0.5,
k 2, as sweep_eval.looped_forward), the prompt ids, the greedy ids and the top-5
logits at every step. Run once; verify.py compares ./nemotron against the file.
"""
import argparse, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "models", "Nemotron-Nano-9B-v2-Base")
PROMPTS = [
    "The capital of France is",
    "Alan Turing theorized that computers would one day become",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Here is a list of prime numbers: 2, 3, 5, 7,",
]
LOOP = dict(layers=tuple(range(11, 19)), alpha=0.5, k=2)


def looped_forward(forward, alpha, k):          # copied from ../sweep_eval.py
    def f(h, **kw):
        o = forward(h, **kw)
        return o[0] if isinstance(o, tuple) else o
    def looped(hidden_states, **kwargs):
        x = hidden_states
        for _ in range(k):
            x = x + alpha * (f(x, **kwargs) - x)
        return x
    return looped


def layers_of(model):
    for path in ("model.layers", "backbone.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            pass
    raise RuntimeError("no layers")


@torch.no_grad()
def greedy(model, ids, n):
    seq, out, tops = list(ids), [], []
    for _ in range(n):
        lg = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].float()
        t = int(torch.argmax(lg))
        v, i = torch.topk(lg, 5)
        tops.append([[int(a) for a in i], [float(b) for b in v]])
        out.append(t)
        seq.append(t)
    return out, tops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(HERE, "ref.json"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    model.config.use_cache = False
    layers = layers_of(model)
    print("layers", len(layers), "attn", model.config._attn_implementation,
          "threads", torch.get_num_threads(), flush=True)
    res = {"model": MODEL, "n": a.n, "loop": {"layers": list(LOOP["layers"]), "alpha": 0.5, "k": 2},
           "prompts": []}
    for p in PROMPTS:
        ids = tok.encode(p)
        ent = {"text": p, "ids": ids}
        for mode in ("base", "loop"):
            orig = [layers[i].forward for i in LOOP["layers"]]
            if mode == "loop":
                for i in LOOP["layers"]:
                    layers[i].forward = looped_forward(layers[i].forward, LOOP["alpha"], LOOP["k"])
            t0 = time.time()
            out, tops = greedy(model, ids, a.n)
            for i, fw in zip(LOOP["layers"], orig):
                layers[i].forward = fw
            ent[mode] = {"ids": out, "top5": tops}
            print(f"{mode} {p!r} {len(ids)} tok -> {tok.decode(out)!r} ({time.time()-t0:.0f}s)", flush=True)
        res["prompts"].append(ent)
        json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
