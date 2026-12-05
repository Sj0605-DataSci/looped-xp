#!/usr/bin/env bash
# Parallel ranged download of a whole HF repo (generalized inkling-speed/bench/pget.sh).
# Usage: pget_repo.sh <repo-id> <out-dir> [connections-per-file=6]
# Files are fetched one at a time, each with N resumable range chunks; rerun to resume.
set -euo pipefail
REPO=$1; OUT=$2; N=${3:-6}
TOK="${HF_TOKEN:-}"   # export HF_TOKEN for gated repos
mkdir -p "$OUT"; cd "$OUT"
curl -sfL -H "Authorization: Bearer $TOK" "https://huggingface.co/api/models/$REPO/tree/main?recursive=1" \
  | python3 -c 'import json,sys; [print(f["size"], f["path"]) for f in json.load(sys.stdin) if f["type"]=="file"]' > .files
while read -r TOTAL F; do
  [ -f "$F" ] && [ "$(stat -c %s "$F")" -eq "$TOTAL" ] && continue
  mkdir -p "$(dirname "$F")"
  URL="https://huggingface.co/$REPO/resolve/main/$F"
  if [ "$TOTAL" -lt 50000000 ]; then curl -sfL -H "Authorization: Bearer $TOK" -o "$F" "$URL"; echo "small $F"; continue; fi
  CH=$(( (TOTAL+N-1)/N )); pids=()
  for i in $(seq 0 $((N-1))); do
    a=$((i*CH)); b=$((a+CH-1)); [ $b -ge $TOTAL ] && b=$((TOTAL-1))
    ( until [ "$(stat -c %s "$F.c$i" 2>/dev/null || echo 0)" -ge $((b-a+1)) ]; do
        have=$(stat -c %s "$F.c$i" 2>/dev/null || echo 0)
        curl -sL --retry 10 --retry-all-errors --speed-limit 50000 --speed-time 30 \
          -H "Authorization: Bearer $TOK" -r $((a+have))-$b "$URL" >> "$F.c$i" || sleep 3
      done ) & pids+=($!)
  done
  ( while sleep 10; do t=$(cat "$F".c* 2>/dev/null | wc -c); echo "$(date +%T) $F $((t/1000000)) / $((TOTAL/1000000)) MB"; done ) & MON=$!
  wait "${pids[@]}"; kill $MON
  cat $(for i in $(seq 0 $((N-1))); do echo "$F.c$i"; done) > "$F.tmp" && rm "$F".c*
  [ "$(stat -c %s "$F.tmp")" -eq "$TOTAL" ] && mv "$F.tmp" "$F" && echo "done $F"
done < .files
echo REPO_DONE
