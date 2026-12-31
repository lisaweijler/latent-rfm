#!/usr/bin/env bash
# Download the released checkpoints into this directory and verify their sha256.
#
#   ./fetch_checkpoints.sh              # all three
#   ./fetch_checkpoints.sh riemannian   # one: riemannian | da3 | rgb_head
#
# The files come from https://huggingface.co/lisaweijler/latent-rfm; set BASE_URL to use a mirror:
#
#   BASE_URL=file:///mnt/share/latent-rfm ./fetch_checkpoints.sh
set -euo pipefail
cd "$(dirname "$0")"

BASE_URL="${BASE_URL:-https://huggingface.co/lisaweijler/latent-rfm/resolve/main}"

declare -A PATHS=(
  [riemannian]="riemannian.pt"
  [da3]="da3.pt"
  [rgb_head]="rgb_head_vitb.pt"
)

targets=("${@:-}")
if [[ -z "${targets[0]}" ]]; then targets=(riemannian da3 rgb_head); fi

for name in "${targets[@]}"; do
  rel="${PATHS[$name]:-}"
  if [[ -z "$rel" ]]; then
    echo "unknown checkpoint '$name' (expected one of: ${!PATHS[*]})" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$rel")"
  if [[ -f "$rel" ]]; then
    echo "[skip] $rel already present"
  else
    echo "[get ] $rel"
    curl -fL --progress-bar -o "$rel.part" "$BASE_URL/$rel"
    mv "$rel.part" "$rel"
  fi
done

echo "[check] sha256"
# Verify only the files that are actually here, so a partial fetch still checks out.
present=$(mktemp)
trap 'rm -f "$present"' EXIT
while read -r sum path; do
  [[ -f "$path" ]] && printf '%s  %s\n' "$sum" "$path" >> "$present"
done < SHA256SUMS
if [[ -s "$present" ]]; then
  sha256sum -c "$present"
else
  echo "nothing downloaded yet" >&2
  exit 1
fi
