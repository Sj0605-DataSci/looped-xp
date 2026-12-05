"""Check ./nemotron against the saved HF reference (ref.json from gen_ref.py).

    python3 verify.py [--loop] [-j 10] [-p] [-q8] [-n 24]

No model is loaded here, so this never runs at the same time as an HF copy.
For each prompt: ./nemotron -i -t 0 on the HF ids, compared with HF's
cache-free fp32 greedy ids (mode base, or loop with --loop). Prints the match
count before the first divergence and, there, the HF top-2 logit gap (and
the HF logit of the token the asm chose, when it is in HF's top 5).
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("-q8", action="store_true")
    ap.add_argument("-p", action="store_true")
    ap.add_argument("-j", type=int, default=1)
    ap.add_argument("-n", type=int, default=24)
    ap.add_argument("--ref", default=os.path.join(HERE, "ref.json"))
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    mode = "loop" if a.loop else "base"
    flags = ["-i", "-t", "0", "-n", str(a.n), "-j", str(a.j)]
    flags += ["--loop"] * a.loop + ["-q8"] * a.q8 + ["-p"] * a.p
    print(f"./nemotron {' '.join(flags)}  vs  HF fp32 CPU cache-free greedy ({mode})")
    tot = good = 0
    for p in ref["prompts"]:
        ids, hf = p["ids"], p[mode]
        r = subprocess.run([os.path.join(HERE, "nemotron")] + flags + [",".join(map(str, ids))],
                           cwd=HERE, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            sys.exit(f"nemotron failed: {r.stderr}")
        lines = r.stdout.strip().split("\n")
        assert [int(v) for v in lines[0].split()] == ids, "prompt echo differs"
        got = [int(v) for v in lines[1].split()]
        n = min(a.n, len(hf["ids"]))
        k = next((i for i in range(n) if got[i] != hf["ids"][i]), n)
        same = sum(x == y for x, y in zip(got[:n], hf["ids"][:n]))
        tot += n
        good += k
        st = "EXACT" if k == n else f"diverges at {k}"
        print(f"{p['text']!r}\n  prompt {len(ids)} tok, match {k}/{n} ({st}), position-wise {same}/{n}"
              f"   {r.stderr.strip().splitlines()[-1]}")
        if k < n:
            ti, tv = hf["top5"][k]
            msg = f"  at step {k}: HF top-2 {ti[:2]} logits {[round(v, 4) for v in tv[:2]]} gap {tv[0]-tv[1]:.4f}; asm chose {got[k]}"
            if got[k] in ti:
                msg += f" (HF logit {tv[ti.index(got[k])]:.4f}, {tv[0]-tv[ti.index(got[k])]:.4f} below HF's choice)"
            else:
                msg += " (not in HF's top 5)"
            print(msg)
    print(f"\nTOTAL: {good}/{tot} tokens before first divergence")


if __name__ == "__main__":
    main()
