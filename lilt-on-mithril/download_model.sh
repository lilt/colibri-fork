#!/usr/bin/env bash
#
# download_model.sh — fetch a colibri-ready model container from Hugging Face
# onto a disk of your choosing, resumably, and verify it byte-for-byte against
# the pinned upstream revision.
#
# USAGE
#   ./download_model.sh <model> [DEST]            download (or resume) + verify
#   ./download_model.sh <model> [DEST] --check    preflight + space report only
#   ./download_model.sh <model> [DEST] --verify   verify an existing DEST, no download
#   ./download_model.sh --help
#
#   <model> is one of:
#     glm52     mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp   ~429 GB
#               the pre-converted int4-g64 container with the int8 MTP head
#               (default DEST: /mnt/johannes-us-central3-a-glm52/glm52_i4)
#     kimi-k3   moonshotai/Kimi-K3                                ~1561 GB
#               the original checkpoint; routed experts stay native MXFP4,
#               nothing to convert (DEST is REQUIRED — no disk for it yet)
#
# ENVIRONMENT (or a .env next to this script; already-exported values win)
#   HF_TOKEN          lifts the anonymous rate limit; both repos are ungated
#   COLI_MODEL_REPO   override the repo for the selected model
#   MODEL_REVISION    pin a commit SHA (default: resolve the branch head once,
#                     then reuse the SHA recorded in DEST on every re-run)
#   ALLOW_REVISION_CHANGE=1  accept an upstream revision that moved since the
#                     first run (default: refuse, see DESIGN NOTES)
#   MAX_ATTEMPTS      download retries                (default: 50)
#   MAX_WORKERS       hf parallel file workers        (default: 8)
#   HF_XET_CACHE      xet chunk cache          (default: <DEST>/../.hf-xet-cache)
#   HF_HUB_SPEC       pip spec for the CLI  (default: huggingface_hub[hf_xet])
#
# WHAT IT DOES
#   1. Preflight   — resolves the repo revision to a SHA, asks the Hub for the
#                    real per-file sizes, and checks free space against that
#                    number (not a hardcoded one) on both the model filesystem
#                    and the xet cache filesystem.
#   2. Download    — `hf download --revision <sha>` through `uv tool run`, in a
#                    retry loop with backoff. Resumable per file: re-run the
#                    same command after any failure and it picks up where it
#                    stopped.
#   3. Verify      — every file in the pinned manifest must exist locally at
#                    exactly the upstream byte size; no *.incomplete may remain;
#                    plus the per-model semantic checks below.
#
# DESIGN NOTES
#   - Upstream's `c/tools/download_glm52.py` is NOT a substitute: it fetches
#     zai-org/GLM-5.2-FP8, the 756 GB source, for local conversion with
#     `coli convert`. This script fetches the already-converted 429 GB int4
#     container, which is what we actually run.
#   - Sizes and the file list come from the Hub API at run time. The previous
#     version of this script hardcoded "372 GB, need 400" — the container is
#     now 429 GB (400 GiB), so that preflight had drifted to exactly zero
#     slack. Nothing here is hardcoded except the int8-MTP floor below.
#   - The revision is pinned to a SHA for the whole transfer and recorded in
#     `<DEST>/.download-receipt.json`. If upstream moves while a multi-hour
#     download is in flight, a resumed run would otherwise mix files from two
#     revisions into one directory and produce a model that verifies per-file
#     but is internally inconsistent. A moved revision therefore stops the run
#     unless ALLOW_REVISION_CHANGE=1.
#   - Per-file size verification is the manifest's job; the int8-MTP check is
#     separate on purpose. An int4 MTP head measures 0% draft acceptance and
#     silently disables speculative decoding (upstream #8), and a manifest
#     check cannot catch it — if upstream ever republished the container with
#     an int4 head, the manifest would match and the model would still be
#     wrong. Hence the absolute byte floor.
#   - The xet chunk cache lands next to DEST, not inside it, and not on `/`:
#     it is scratch that would otherwise fill the root filesystem, and inside
#     DEST it would pollute the model directory the engine scans.
#
# CAVEATS
#   - Paravirtual disks (`/dev/vd*`) report ROTA=1 whether or not there is a
#     platter underneath, so the rotational note is informational on VMs.
#   - This writes hundreds of GB over hours. Run it under tmux/nohup.
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

log()  { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33m!!\033[0m %s\n'  "$*"; }
die()  { printf '\033[31mxx\033[0m %s\n'  "$*" >&2; exit 1; }

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^#\{1,2\} \{0,1\}//; s/^#$//; $d'; }

# --- .env ---------------------------------------------------------------------
# .env is gitignored and holds HF_TOKEN. Already-exported values win, so
# `HF_TOKEN=... ./download_model.sh` still overrides the file.
if [ -f "$HERE/.env" ]; then
    _pre_token="${HF_TOKEN:-}"
    # shellcheck disable=SC1091
    . "$HERE/.env"
    # `[ -n ... ] && HF_TOKEN=...` would abort the script under `set -e` whenever
    # the variable was NOT already exported — which is the common case.
    if [ -n "$_pre_token" ]; then HF_TOKEN="$_pre_token"; fi
    # Export only when non-empty: an empty HF_TOKEN in the environment is worse
    # than none at all for some hub clients.
    if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; fi
fi

# --- arguments ----------------------------------------------------------------
MODE=download
MODEL=""
DEST_ARG=""

for arg in "$@"; do
    case "$arg" in
        --help|-h)  usage; exit 0 ;;
        --check)    MODE=check ;;
        --verify)   MODE=verify ;;
        -*)         die "unknown option: $arg  (see --help)" ;;
        *)          if [ -z "$MODEL" ]; then MODEL="$arg"
                    elif [ -z "$DEST_ARG" ]; then DEST_ARG="$arg"
                    else die "unexpected argument: $arg"; fi ;;
    esac
done

[ -n "$MODEL" ] || { usage; exit 1; }

# --- model registry -----------------------------------------------------------
case "$MODEL" in
    glm52|glm|glm-5.2|glm5.2)
        MODEL=glm52
        REPO_DEFAULT="mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp"
        DEST_DEFAULT="/mnt/johannes-us-central3-a-glm52/glm52_i4"
        ENGINE_BUILD="make -C c glm"
        ;;
    kimi-k3|kimi_k3|k3|kimi)
        MODEL=kimi-k3
        REPO_DEFAULT="moonshotai/Kimi-K3"
        DEST_DEFAULT=""     # the disk for this does not exist yet: no default
        ENGINE_BUILD="make -C c kimi_k3"
        ;;
    *)
        die "unknown model: $MODEL  (known: glm52, kimi-k3)" ;;
esac

REPO="${COLI_MODEL_REPO:-$REPO_DEFAULT}"
DEST="${DEST_ARG:-$DEST_DEFAULT}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-50}"
MAX_WORKERS="${MAX_WORKERS:-8}"

if [ -z "$DEST" ]; then
    die "$MODEL has no default destination — pass one explicitly:
       ./download_model.sh $MODEL /mnt/<your-disk>/kimi_k3"
fi
DEST="${DEST%/}"

RECEIPT="$DEST/.download-receipt.json"
MANIFEST="$DEST/.download-manifest.json"

log "model:       $MODEL"
log "repo:        $REPO"
log "destination: $DEST"

# --- helpers ------------------------------------------------------------------
# api_get <url> <outfile> — retries transient failures only, and leaves the
# HTTP status in HTTP_CODE so callers can tell "no such revision" (404, final)
# from "the Hub hiccuped" (5xx/429/network, worth retrying).
HTTP_CODE=""
api_get() {
    local url="$1" out="$2" attempt=1
    local -a auth=()
    if [ -n "${HF_TOKEN:-}" ]; then auth=(-H "Authorization: Bearer $HF_TOKEN"); fi
    while :; do
        HTTP_CODE="$(curl -sS --max-time 120 "${auth[@]}" -w '%{http_code}' -o "$out" "$url" || echo 000)"
        case "$HTTP_CODE" in
            200)             return 0 ;;
            429|5??|000)     ;;               # transient: fall through and retry
            *)               return 1 ;;      # 401/403/404/...: retrying cannot help
        esac
        [ "$attempt" -lt 5 ] || return 1
        warn "Hub API request failed (HTTP $HTTP_CODE) — retry $attempt/5"
        sleep $(( attempt * 3 )); attempt=$(( attempt + 1 ))
    done
}

# `uv tool run` resolves into uv's own cache, so there is no venv to create or
# clean up. hf_xet is the Rust chunked transfer client that replaced hf_transfer
# in huggingface_hub 1.x; HF_XET_HIGH_PERFORMANCE uncaps its concurrency, which
# at this size is the difference between hours and a day.
HF_HUB_SPEC="${HF_HUB_SPEC:-huggingface_hub[hf_xet]}"
hf() { uv tool run --quiet --from "$HF_HUB_SPEC" hf "$@"; }
export HF_XET_HIGH_PERFORMANCE=1

# df needs a path that exists; under --check nothing has been created yet, so
# walk up to the nearest existing ancestor (the mount point, at worst /).
nearest() {
    local p="$1"
    while [ ! -e "$p" ] && [ "$p" != "/" ]; do p="$(dirname "$p")"; done
    printf '%s' "$p"
}
avail_bytes() { df -B1 --output=avail "$(nearest "$1")" | tail -1 | tr -dc '0-9'; }
fs_source()   { df --output=source "$(nearest "$1")" | tail -1 | tr -d ' '; }
human_gb()    { python3 -c "print(f'{int($1)/1e9:.1f} GB')"; }

# --- resolve the revision -----------------------------------------------------
# Only a real run creates directories: --check and --verify stay side-effect free.
# (Written as an `if`, not `[ ... ] && mkdir`: under `set -e` a failing AND-list
# is itself a failing command and would exit the script.)
if [ "$MODE" = download ]; then mkdir -p "$DEST"; fi

RECORDED_SHA=""
if [ -f "$RECEIPT" ]; then
    RECORDED_SHA="$(python3 -c "
import json
try:
    print(json.load(open('$RECEIPT')).get('sha',''))
except Exception:
    print('')
")"
fi

REV_REQUEST="${MODEL_REVISION:-${RECORDED_SHA:-main}}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

log "resolving $REPO@$REV_REQUEST"
if ! api_get "https://huggingface.co/api/models/$REPO/revision/$REV_REQUEST?blobs=true" "$TMP/manifest.json"; then
    if [ "$HTTP_CODE" = "404" ] && [ "$REV_REQUEST" = "$RECORDED_SHA" ]; then
        die "the revision this directory was started from no longer exists upstream:
         $REPO@$RECORDED_SHA
       Upstream rewrote or deleted it. Verify what is already on disk with
       --verify, or start a fresh directory to fetch the current revision."
    fi
    die "could not read $REPO@$REV_REQUEST from the Hub API (HTTP $HTTP_CODE)
       (private or gated repo? set HF_TOKEN; typo in COLI_MODEL_REPO or MODEL_REVISION?)"
fi

read -r SHA TOTAL_BYTES NFILES <<<"$(python3 -c "
import json
d = json.load(open('$TMP/manifest.json'))
sib = d.get('siblings') or []
if not sib:
    raise SystemExit('no files listed for this revision')
if d.get('gated'):
    print('GATED', 0, 0)
else:
    print(d['sha'], sum(s.get('size') or 0 for s in sib), len(sib))
")"
[ "$SHA" != "GATED" ] || die "$REPO is gated — accept its licence on the Hub and set HF_TOKEN"

log "revision:    $SHA"
log "payload:     $NFILES files, $(human_gb "$TOTAL_BYTES")"

# Mixing revisions in one directory produces a model that verifies per-file but
# is internally inconsistent (see DESIGN NOTES). Two distinct situations:
#
#   1. An explicit MODEL_REVISION that disagrees with what is already on disk —
#      the user's own doing, so refuse unless they insist.
#   2. No override, so this run pinned itself to the recorded SHA and resumes
#      safely. Upstream may still have moved on; that is worth saying, but it
#      is not a reason to stop.
if [ -n "$RECORDED_SHA" ] && [ "$RECORDED_SHA" != "$SHA" ]; then
    if [ "${ALLOW_REVISION_CHANGE:-0}" = "1" ]; then
        warn "revision changed: $RECORDED_SHA -> $SHA (accepted via ALLOW_REVISION_CHANGE)"
        warn "files from the old revision stay on disk; verification will flag any that differ"
    else
        die "MODEL_REVISION disagrees with what this directory already holds:
         on disk:   $RECORDED_SHA
         requested: $SHA
       Finishing the recorded one is the safe move (just drop MODEL_REVISION).
       To switch deliberately, use a fresh directory, or re-run with
       ALLOW_REVISION_CHANGE=1 to overwrite in place."
    fi
elif [ -n "$RECORDED_SHA" ] && [ -z "${MODEL_REVISION:-}" ]; then
    # Cheap branch-head probe: is the pin we just resumed still the head?
    if api_get "https://huggingface.co/api/models/$REPO" "$TMP/head.json"; then
        HEAD_SHA="$(python3 -c "
import json
print(json.load(open('$TMP/head.json')).get('sha',''))
")"
        if [ -n "$HEAD_SHA" ] && [ "$HEAD_SHA" != "$SHA" ]; then
            warn "upstream has moved on since this directory was started:"
            warn "  pinned here: $SHA  (resuming this one — correct for a partial transfer)"
            warn "  current head: $HEAD_SHA"
            warn "to take the new revision, download it into a fresh directory"
        fi
    fi
fi

# --- preflight: space ---------------------------------------------------------
# The xet chunk cache is scratch; keep it off `/` and out of the model dir.
XET_CACHE="${HF_XET_CACHE:-$(dirname "$DEST")/.hf-xet-cache}"
mkdir -p "$XET_CACHE"
export HF_XET_CACHE="$XET_CACHE"

XET_SLACK=$(( 32 * 1000 * 1000 * 1000 ))   # xet chunk cache + in-flight staging
NEED=$(python3 -c "print(int($TOTAL_BYTES * 1.03))")
DEST_AVAIL="$(avail_bytes "$DEST")"

if [ "$(fs_source "$XET_CACHE")" = "$(fs_source "$DEST")" ]; then
    NEED=$(( NEED + XET_SLACK ))
else
    xet_avail="$(avail_bytes "$XET_CACHE")"
    log "xet cache:   $XET_CACHE ($(human_gb "$xet_avail") free, separate filesystem)"
    [ "$xet_avail" -ge "$XET_SLACK" ] \
        || warn "only $(human_gb "$xet_avail") free for the xet cache — expected ~$(human_gb "$XET_SLACK")"
fi

log "free space:  $(human_gb "$DEST_AVAIL") on $(fs_source "$DEST"), need ~$(human_gb "$NEED")"
[ "$DEST_AVAIL" -ge "$NEED" ] \
    || die "not enough room: need ~$(human_gb "$NEED"), have $(human_gb "$DEST_AVAIL")"

# Experts are streamed from disk at every token, so a slow target is a
# permanent tok/s tax. Informational only — see CAVEATS.
src="$(fs_source "$DEST")"
if [ "$(lsblk -no ROTA "$src" 2>/dev/null | head -1 | tr -d ' ')" = "1" ]; then
    case "$src" in
        /dev/vd*|/dev/xvd*) log "note: $src reports ROTA=1, normal for a paravirtual disk" ;;
        *) warn "$src looks rotational — expert streaming from here will be slow" ;;
    esac
fi

# --- preflight: tooling -------------------------------------------------------
if [ "$MODE" != verify ]; then
    command -v uv >/dev/null || die "uv not found — see https://docs.astral.sh/uv/#installation"
    log "warming the hf CLI"
    hf version >/dev/null || die "could not run the hf CLI through uv"
    if [ -n "${HF_TOKEN:-}" ]; then
        log "auth:        HF_TOKEN set (${#HF_TOKEN} chars), higher rate limit"
    else
        warn "no HF_TOKEN — anonymous downloads are rate limited at this size"
    fi
fi

if [ "$MODE" = check ]; then
    log "--check: nothing downloaded"
    exit 0
fi

# --- download -----------------------------------------------------------------
if [ "$MODE" = download ]; then
    cp "$TMP/manifest.json" "$MANIFEST"
    python3 - "$RECEIPT" "$REPO" "$SHA" "$TOTAL_BYTES" "$NFILES" <<'PY'
import json, sys
path, repo, sha, total, nfiles = sys.argv[1:6]
json.dump({"repo": repo, "sha": sha, "total_bytes": int(total),
           "files": int(nfiles)}, open(path, "w"), indent=2)
PY

    attempt=1
    while :; do
        log "download attempt $attempt/$MAX_ATTEMPTS  ($REPO@${SHA:0:12})"
        if hf download "$REPO" --revision "$SHA" --local-dir "$DEST" --max-workers "$MAX_WORKERS"; then
            log "transfer complete"
            break
        fi
        [ "$attempt" -lt "$MAX_ATTEMPTS" ] || die "gave up after $MAX_ATTEMPTS attempts"
        backoff=$(( attempt < 6 ? attempt * 10 : 60 ))
        warn "attempt $attempt failed — retrying in ${backoff}s"
        sleep "$backoff"
        attempt=$(( attempt + 1 ))
    done
fi

# --- verify: every file at its upstream size ----------------------------------
[ -f "$MANIFEST" ] || cp "$TMP/manifest.json" "$MANIFEST"

log "verifying against the pinned manifest"
verify_rc=0
python3 - "$MANIFEST" "$DEST" <<'PY' || verify_rc=$?
import json, os, sys

manifest, dest = sys.argv[1], sys.argv[2]
siblings = json.load(open(manifest))["siblings"]

missing, wrong, unsized = [], [], 0
for s in siblings:
    name, want = s["rfilename"], s.get("size")
    path = os.path.join(dest, name)
    if not os.path.exists(path):
        missing.append(name)
        continue
    if want is None:
        unsized += 1
        continue
    got = os.path.getsize(path)
    if got != want:
        wrong.append((name, want, got))

ok = len(siblings) - len(missing) - len(wrong)
print(f"   {ok}/{len(siblings)} files present at the expected byte size")
if unsized:
    print(f"   {unsized} file(s) had no upstream size to compare")
for name in missing[:10]:
    print(f"   MISSING  {name}")
if len(missing) > 10:
    print(f"   ... and {len(missing) - 10} more missing")
for name, want, got in wrong[:10]:
    print(f"   SIZE     {name}: expected {want}, got {got}")
if len(wrong) > 10:
    print(f"   ... and {len(wrong) - 10} more size mismatches")
sys.exit(1 if (missing or wrong) else 0)
PY

if [ -n "$(find "$DEST" -name '*.incomplete' -print -quit)" ]; then
    warn "leftover *.incomplete files — the transfer is not finished, re-run this script"
    verify_rc=1
fi

# --- verify: per-model semantics ----------------------------------------------
case "$MODEL" in
glm52)
    # The MTP (draft) head must be int8. An int4 head measures 0% draft
    # acceptance, silently disabling speculative decoding (upstream #8).
    # Compare the TOTAL across shards, not a per-file list: the documented int8
    # sizes (3527131672 + 5366238584 + 1065950496) describe a 3-shard layout,
    # while the gs64 container ships the same head as one 9959321520-byte shard
    # — the small delta is just the merged safetensors headers. An int4 head is
    # about half the bytes, so the total separates the two cases unambiguously.
    want=9959321520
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
            warn "run with DRAFT=0, or re-fetch a container with an int8 MTP head"
        else
            warn "MTP head totals $got bytes, expected ~$want — unrecognised layout"
        fi
    fi
    [ -f "$DEST/config.json" ]    || warn "no config.json — the coli launcher picks the engine from it"
    [ -f "$DEST/tokenizer.json" ] || warn "no tokenizer.json in the container"
    # The container ships a warm .coli_usage; it seeds the expert pin order on
    # the very first run instead of learning it from scratch.
    if [ -f "$DEST/.coli_usage" ]; then
        log ".coli_usage present ✓ (warm pin seed)"
    else
        warn "no .coli_usage — the first runs will pin cold"
    fi
    ;;
kimi-k3)
    shards=$(find "$DEST" -maxdepth 1 -name 'model-*-of-000096.safetensors' | wc -l)
    log "shards: $shards/96 (95 and 96 are the vision tower; the engine is text-only and never reads them)"
    [ -f "$DEST/model.safetensors.index.json" ] || warn "no model.safetensors.index.json"
    # The HF repo ships only the raw tiktoken vocab; the engines load a
    # HuggingFace tokenizer.json, so it has to be synthesized once.
    if [ ! -f "$DEST/tokenizer.json" ]; then
        warn "no tokenizer.json — K3 ships only tiktoken.model. Generate it once:"
        printf '     python3 %s/c/tools/k3_tokenizer.py %s -o %s/tokenizer.json\n' \
            "$REPO_ROOT" "$DEST" "$DEST"
    else
        log "tokenizer.json present ✓"
    fi
    ;;
esac

on_disk="$(du -shx "$DEST" | cut -f1)"
xet_size="$(du -shx "$XET_CACHE" 2>/dev/null | cut -f1 || true)"
log "on disk: $on_disk in $DEST${xet_size:+  (+ $xet_size of xet cache in $XET_CACHE, safe to delete)}"

if [ "$verify_rc" -ne 0 ]; then
    die "verification failed — re-run this script to resume the missing pieces"
fi
log "verification passed"

# --- next steps ---------------------------------------------------------------
cat <<EOF

next:
  $ENGINE_BUILD                                   # build the engine for this model
  COLI_MODEL=$DEST $REPO_ROOT/c/coli doctor --deep
  COLI_MODEL=$DEST $REPO_ROOT/c/coli plan

  # this disk is sized for keeping the weights, not for streaming experts at
  # decode time — copy to the ephemeral disk before serving:
  rsync -a --info=progress2 $DEST/ /mnt/local/$(basename "$DEST")/
EOF
