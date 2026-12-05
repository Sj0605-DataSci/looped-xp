"""Check ./qwen3 against Hugging Face Qwen3-0.6B-Base, fp32 on CPU, greedy.

    CUDA_VISIBLE_DEVICES= ../.venv/bin/python -I verify.py [-n 40] [-j 1] [--tok]

For each prompt: HF tokenizes it, HF runs a greedy loop (fp32, CPU, KV cache)
and ./qwen3 -i -t 0 runs on the same ids. Reports the number of matching
tokens. At a first divergence it prints the HF top-2 logit gap there, and
the gap between HF's choice and the asm's choice, to show whether it is a
near-tie. --tok also checks the asm tokenizer (./qwen3 -e) against HF's.
"""
import argparse, os, subprocess, sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen3-0.6B-Base"
PROMPTS = [
    "The capital of France is",
    "Alan Turing theorized that computers would one day become",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In 1969, Neil Armstrong",
    "Here is a list of prime numbers: 2, 3, 5, 7,",
    "Once upon a time, in a small village by the sea, there lived",
]
TOK_TESTS = PROMPTS + [
    "Hello, world! It's a TEST: don't we'll THEY'RE i'm 12345 abc123",
    "  two spaces,\tand a tab\n\nnew lines\r\n  indented  \n",
    "x=(a+b)*c;  // C++ ...?!  #tag @user $9.99 100%",
    "trailing spaces   ",
    "\n\n\nleading newlines and 'quotes' \"double\"",
]


def run_asm(args):
    r = subprocess.run([os.path.join(HERE, "qwen3")] + args, cwd=HERE,
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        sys.exit(f"qwen3 failed: {r.stderr}")
    return r.stdout, r.stderr


@torch.no_grad()
def hf_greedy(model, ids, n):
    out, steps = [], []
    x = torch.tensor([ids])
    past = None
    for _ in range(n):
        o = model(input_ids=x, past_key_values=past, use_cache=True)
        past = o.past_key_values
        logits = o.logits[0, -1].float()
        t = int(torch.argmax(logits))
        out.append(t)
        steps.append(logits)
        x = torch.tensor([[t]])
    return out, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("-j", type=int, default=1)
    ap.add_argument("--tok", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    ok_all = True
    if a.tok:
        bad = 0
        for s in TOK_TESTS:
            ref = tok.encode(s)
            got = [int(v) for v in run_asm(["-e", s])[0].split()]
            m = "OK" if got == ref else "MISMATCH"
            bad += got != ref
            print(f"tok {m}: {s!r}" + ("" if got == ref else f"\n  hf  {ref}\n  asm {got}"))
        print(f"tokenizer: {len(TOK_TESTS) - bad}/{len(TOK_TESTS)} strings identical\n")
        ok_all &= bad == 0

    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    print(f"HF {MODEL} fp32 CPU, attn={model.config._attn_implementation}, "
          f"torch threads={torch.get_num_threads()}\n")
    total = match_total = 0
    for p in PROMPTS:
        ids = tok.encode(p)
        ref, steps = hf_greedy(model, ids, a.n)
        so, se = run_asm(["-i", "-t", "0", "-n", str(a.n), "-j", str(a.j),
                          ",".join(map(str, ids))])
        lines = so.strip().split("\n")
        assert [int(v) for v in lines[0].split()] == ids, "prompt echo differs"
        got = [int(v) for v in lines[1].split()]
        k = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
        same = sum(x == y for x, y in zip(ref, got))
        total += a.n
        match_total += k
        status = "EXACT" if k == a.n else f"diverges at {k}"
        print(f"{p!r}\n  prompt {len(ids)} tok, match {k}/{a.n} ({status}), "
              f"same position-wise {same}/{a.n}   {se.strip().splitlines()[-1]}")
        print(f"  text: {tok.decode(ref)!r}")
        if k < a.n:
            lg = steps[k]
            top = torch.topk(lg, 2)
            print(f"  at step {k}: HF top-2 {top.indices.tolist()} logits "
                  f"{[round(v, 5) for v in top.values.tolist()]} gap {float(top.values[0]-top.values[1]):.5f}; "
                  f"asm chose {got[k]} (HF logit {float(lg[got[k]]):.5f}, "
                  f"gap to HF choice {float(lg[ref[k]] - lg[got[k]]):.5f})")
            ok_all = False
    print(f"\nTOTAL: {match_total}/{total} tokens before first divergence")
    print("ALL PASS" if ok_all else "NOT ALL EXACT")


if __name__ == "__main__":
    main()
