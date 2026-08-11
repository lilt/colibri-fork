#!/usr/bin/env bash
#
# Download the pre-converted GLM-5.2 int4 (gs64 + int8 MTP) container for colibri.
#
#   ./download_model.sh [DEST]
#
# DEST defaults to /home/pks/glm52_i4. About 372 GB. Fully resumable: if the
# transfer dies, re-run the same command and it picks up where it stopped.
#
# Needs uv (https://docs.astral.sh/uv). The hf CLI runs via `uv tool run`, so
# nothing is installed into a project or system python.
#
# Overridable via environment, or by a .env next to this script:
#   COLI_MODEL_REPO   HuggingFace repo to pull      (default: the gs64 container)
#   MAX_ATTEMPTS      download retries              (default: 50)
#   HF_TOKEN          lifts the anonymous rate limit; required for gated repos
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# .env is gitignored and holds HF_TOKEN. Already-exported values win, so
# `HF_TOKEN=... ./download_model.sh` still overrides the file.
if [ -f "$HERE/.env" ]; then
    _pre_token="${HF_TOKEN:-}"
    # shellcheck disable=SC1091
    . "$HERE/.env"
    [ -n "$_pre_token" ] && HF_TOKEN="$_pre_token"
    export HF_TOKEN
fi

DEST="${1:-/home/pks/glm52_i4}"
REPO="${COLI_MODEL_REPO:-mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-50}"

# 372 GB payload; ask for 400 GB so the last shard and its .incomplete staging
# file both fit without a mid-download ENOSPC.
NEED_GB=400

log()  { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33m!!\033[0m %s\n'  "$*"; }
die()  { printf '\033[31mxx\033[0m %s\n'  "$*" >&2; exit 1; }

# --- preflight: disk ----------------------------------------------------------
mkdir -p "$DEST"
avail_gb=$(df -BG --output=avail "$DEST" | tail -1 | tr -dc '0-9')
log "destination: $DEST  (${avail_gb} GB free)"
[ "$avail_gb" -ge "$NEED_GB" ] || die "need ~${NEED_GB} GB free, have ${avail_gb} GB"

# Experts are streamed from disk at every token, so a rotational target turns
# into a permanent tok/s tax. Warn, do not block.
src=$(df --output=source "$DEST" | tail -1)
if [ "$(lsblk -no ROTA "$src" 2>/dev/null | head -1 | tr -d ' ')" = "1" ]; then
    warn "$DEST looks like a spinning disk — expert streaming will be slow"
fi

# --- preflight: hf CLI via uv -------------------------------------------------
command -v uv >/dev/null || die "uv not found — see https://docs.astral.sh/uv/#installation"

# `uv tool run` resolves into uv's own cache, so no venv to create or clean up.
# hf_xet is the Rust chunked transfer client that replaced hf_transfer in
# huggingface_hub 1.x; HF_XET_HIGH_PERFORMANCE uncaps its concurrency, which at
# 372 GB is the difference between hours and a day.
hf() { uv tool run --quiet --from "huggingface_hub[hf_xet]" hf "$@"; }
export HF_XET_HIGH_PERFORMANCE=1

log "warming the hf CLI"
hf version >/dev/null || die "could not run the hf CLI through uv"

if [ -n "${HF_TOKEN:-}" ]; then
    log "using HF_TOKEN (${#HF_TOKEN} chars) — authenticated, higher rate limit"
else
    warn "no HF_TOKEN — anonymous downloads are rate limited at this size"
fi

# --- download -----------------------------------------------------------------
# `hf download` is resumable per file, so a retry loop is enough to survive
# connection resets, HF 5xx and hf_transfer aborts.
attempt=1
while true; do
    log "download attempt $attempt/$MAX_ATTEMPTS  ($REPO)"
    if hf download "$REPO" --local-dir "$DEST"; then
        log "transfer complete"
        break
    fi
    [ "$attempt" -lt "$MAX_ATTEMPTS" ] || die "gave up after $MAX_ATTEMPTS attempts"
    backoff=$(( attempt < 6 ? attempt * 10 : 60 ))
    warn "attempt $attempt failed — retrying in ${backoff}s"
    sleep "$backoff"
    attempt=$(( attempt + 1 ))
done

# --- verify -------------------------------------------------------------------
# The MTP (draft) head must be int8. An int4 head measures 0% draft acceptance,
# which silently disables speculative decoding entirely (upstream issue #8).
# These are the known-good byte sizes of the int8 heads.
# Compare the TOTAL, not a per-file size list: the documented int8 sizes
# (3527131672 + 5366238584 + 1065950496) describe a 3-shard layout, but the gs64
# container ships the same head as one 9959321520-byte shard — the ~768-byte
# delta is just the merged safetensors headers. An int4 head is ~half the bytes,
# so the total separates the two cases unambiguously.
log "verifying int8 MTP head"
want=9959320752
floor=7000000000
mapfile -t mtp < <(find "$DEST" -maxdepth 2 -name 'out-mtp-*' -type f | sort)
if [ "${#mtp[@]}" -eq 0 ]; then
    warn "no out-mtp-* files found — speculative decoding will be off"
else
    got=$(stat -c%s "${mtp[@]}" | paste -sd+ | bc)
    delta=$(( got > want ? got - want : want - got ))
    if [ "$delta" -le 65536 ]; then
        log "MTP head is int8 ✓ (${#mtp[@]} shard(s), $got bytes)"
    elif [ "$got" -lt "$floor" ]; then
        warn "MTP head is only $got bytes across ${#mtp[@]} shard(s) — expected ~$want"
        warn "this looks like an int4 head: drafts get rejected ~100% of the time"
        warn "run with DRAFT=0, or re-fetch a container with int8 MTP heads"
    else
        warn "MTP head totals $got bytes, expected ~$want — unrecognised layout"
    fi
fi

if [ -n "$(find "$DEST" -name '*.incomplete' -print -quit)" ]; then
    warn "leftover *.incomplete files — transfer is not finished, re-run this script"
fi

total=$(du -shx "$DEST" | cut -f1)
log "on disk: $total"

# --- next steps ---------------------------------------------------------------
cat <<EOF

next:
  COLI_MODEL=$DEST $(dirname "$0")/c/coli doctor    # readiness check
  COLI_MODEL=$DEST $(dirname "$0")/c/coli plan      # placement across RAM/VRAM/disk
  COLI_MODEL=$DEST $(dirname "$0")/c/coli chat --topp 0.85
EOF

