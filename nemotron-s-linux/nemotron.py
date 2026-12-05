"""Text wrapper for ./nemotron (the forward pass is pure asm; ONLY text <-> ids
is done here, with the HF tokenizer, because the Nemotron pre-tokenizer is a
Unicode-category regex (\\p{Lu}/\\p{Ll}/\\p{Lo}/\\p{M}/\\p{N} classes), not
something worth re-implementing in asm).

    python3 nemotron.py [nemotron flags...] "text prompt"
"""
import os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
tok = Tokenizer.from_file(os.path.join(HERE, "..", "models", "Nemotron-Nano-9B-v2-Base", "tokenizer.json"))
*flags, text = sys.argv[1:]
ids = tok.encode(text).ids            # post-processor adds <s> (id 1), as add_bos_token
r = subprocess.run([os.path.join(HERE, "nemotron"), "-i", *flags, ",".join(map(str, ids))],
                   cwd=HERE, stdout=subprocess.PIPE, text=True)
lines = r.stdout.strip().split("\n")
out = [int(v) for v in lines[1].split()] if len(lines) > 1 else []
print(text + tok.decode(out))
sys.exit(r.returncode)
