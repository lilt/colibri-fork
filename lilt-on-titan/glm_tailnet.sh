#!/usr/bin/env bash
#
# glm-tailnet.sh — bring up GLM-5.2 (744B MoE, int4 g64) under the colibri
# engine and publish its OpenAI-compatible API to the Tailscale network.
#
# USAGE
#   ./glm-tailnet.sh              start engine + tailscale serve, print client setup
#   ./glm-tailnet.sh --check      run preflight + plan only, start nothing
#   ./glm-tailnet.sh --status     show what is currently running
#   ./glm-tailnet.sh --stop       shut down engine and withdraw from the tailnet
#   ./glm-tailnet.sh --local-only start the engine, skip tailscale (localhost test)
#   ./glm-tailnet.sh --help       print this header
#
# FIRST-TIME SETUP (optional, once)
#   Publishing to the tailnet needs root, because no Tailscale operator user is
#   configured on this node — so a plain run stops to prompt for a sudo password
#   partway through, *after* the model has already spent minutes loading. To make
#   the run unattended, grant your user operator rights once:
#
#       sudo tailscale set --operator=$USER
#
#   After that `tailscale serve` works without sudo and this script never prompts.
#   Skipping this is fine — just be around to type your password when it asks.
#
# WHAT IT DOES
#   1. Preflight  — validates the model dir and engine binary, refuses if the port
#                   is already serving, checks the GPUs are idle (warns + 10 s
#                   grace rather than blocking), confirms `.coli_usage` exists for
#                   the pin seed, and prints a fresh `coli plan`.
#   2. API key    — reads $KEY_FILE, generating a 32-char key at mode 600 if
#                   absent. An existing COLI_API_KEY in the environment wins.
#   3. Engine     — `coli serve --auto-tier --host 127.0.0.1`, detached via
#                   setsid+nohup, logging to $LOG_FILE. Polls /health with a
#                   spinner up to $READY_TIMEOUT, and fails fast with a log tail
#                   if the process dies instead of burning the whole timeout.
#   4. Publish    — sudo tailscale serve --bg --yes --https=443 -> 127.0.0.1:PORT.
#   5. Prints the client commands to run on the other machine (OpenAI env vars,
#      curl, Python SDK, aider, Claude Code) with the real key and FQDN filled in.
#
# DESIGN NOTES
#   - Nothing about the tiering is hardcoded. `--auto-tier` recomputes the plan
#     against whatever RAM/VRAM is free at launch and sets COLI_CUDA, COLI_GPUS,
#     CUDA_EXPERT_GB, PIN_GB, RAM_GB, OMP_NUM_THREADS, plus the planner's own
#     DRAFT=0 and COLI_CUDA_PIPE=2 — all via setdefault (resource_plan.py:505-528).
#     A stale hardcoded plan would be worse than no plan. Re-run --check right
#     before launching to confirm the plan has not shifted.
#   - This script therefore only sets what --auto-tier will not: CUDA_RELEASE_HOST,
#     PIN, DIRECT, PIPE, URING. Each is overridable from the environment, e.g.
#     `URING=0 ./glm-tailnet.sh` if the kernel refuses io_uring.
#   - SCRIPT NAME: do not rename this to anything containing "serve" preceded by a
#     space. `coli stop` kills every process whose cmdline holds both "coli" and
#     " serve" (c/coli:889) — and this repo's path already supplies "coli". An
#     earlier name of `serve-tailnet.sh` made `bash serve-tailnet.sh` self-match,
#     so `--stop` would SIGKILL the invoking shell. Liveness here therefore reads
#     `coli serve`'s own pidfile rather than that heuristic. The residual risk is
#     upstream's: `coli stop` still uses it, so avoid leaving unrelated shells
#     whose command line mentions this directory plus a space-prefixed "serve".
#   - Deliberately does NOT touch the GPU power cap: the A6000s are capped to
#     100 W during the day and lift automatically at night. Never `nvidia-smi -pl`.
#   - The engine binds 127.0.0.1 only; `tailscale serve` terminates TLS and
#     proxies from the tailnet, so no raw port is ever exposed. COLI_API_KEY is
#     always set — this is a corporate tailnet with hundreds of devices.
#   - Teardown uses `coli stop`, not pkill: the engine re-execs itself for OMP
#     tuning, so its comm is `exe`, not `glm`, and `pkill -x glm` matches nothing.
#   - Exports COLI_ALLOWED_HOSTS=<this node's FQDN> before launch. The engine's
#     DNS-rebinding guard rejects any Host that isn't loopback, and Tailscale
#     forwards the client's original Host, so without it every proxied request
#     is a 403 while localhost still works. Read once at startup — changing it
#     requires a restart. Needs the patch in c/openai_server.py (upstream has
#     no allowlist knob); on a fresh clone, re-apply it or expect 403s.
#
# CAVEATS
#   - `--stop` runs `tailscale serve reset`, which clears ALL serve config on this
#     node. Verified safe when written (serve status was empty); if anything else
#     is ever served from this host, narrow that call first.
#   - The publish step needs sudo (no OperatorUser is configured), so it prompts
#     for a password mid-run. If sudo fails the engine keeps running on localhost
#     and the exact command to finish by hand is printed. To avoid the prompt:
#     `sudo tailscale set --operator=$USER` once, beforehand.
#   - Ctrl-C DURING THE LOAD stops the engine for you (it is setsid-detached, so
#     the signal would otherwise never reach it and it would keep holding ~97 GB
#     VRAM and up to 215 GB RAM unattended). Ctrl-C AFTER "engine ready" only
#     detaches your terminal — the API keeps serving. Use --stop to shut down.
#   - Expect low single-digit tok/s: ~71% projected expert residency means roughly
#     one expert access in three reaches disk. The API serves ONE generation at a
#     time; concurrent requests queue FIFO (max 8) and then 429.
#
# ENVIRONMENT OVERRIDES
#   COLI_MODEL (model dir)   PORT (8000)          HTTPS_PORT (443)
#   COLI_MODEL_ID            COLI_API_KEY         COLI_KEY_FILE
#   COLI_LOG_FILE            READY_TIMEOUT (2400) DIRECT / PIPE / URING
#   CUDA_RELEASE_HOST        PIN                  COLI_ALLOWED_HOSTS

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${COLI_MODEL:-$REPO/glm52_i4}"
PORT="${PORT:-8000}"
# Self-describing: the id is a free-form label, not read from the weights, and
# it is what clients must send -- so it should say which container is loaded
# (744B MoE, int4 group-64) rather than just "glm". Changing it breaks clients
# still sending the old name: the server enforces the id (404 model_not_found).
MODEL_ID="${COLI_MODEL_ID:-glm-5.2-744b-int4g64}"
HTTPS_PORT="${HTTPS_PORT:-443}"

KEY_FILE="${COLI_KEY_FILE:-$HOME/.config/colibri/api-key}"
LOG_FILE="${COLI_LOG_FILE:-$REPO/serve-$PORT.log}"
READY_TIMEOUT="${READY_TIMEOUT:-2400}"        # 40 min; a cold 429 GB load is slow

# I/O path for cold expert streaming off the NVMe. URING=1 implies PIPE=1 and is
# incompatible with COLI_MMAP=1. Override with URING=0 if the kernel refuses
# io_uring (the engine fails loudly rather than silently degrading).
export DIRECT="${DIRECT:-1}"
export PIPE="${PIPE:-1}"
export URING="${URING:-1}"

# VRAM becomes extra pinned capacity at zero RAM cost; the engine rematerializes
# from disk if the CPU path later needs a released expert.
export CUDA_RELEASE_HOST="${CUDA_RELEASE_HOST:-1}"

# Seed the hot store from the model dir's live .coli_usage, which is appended
# after every turn -- residency improves across restarts as it learns the real
# workload. PIN_GB is left to --auto-tier's plan.
export PIN="${PIN:-auto}"

# Everything else -- COLI_CUDA, COLI_GPUS, CUDA_EXPERT_GB, PIN_GB, RAM_GB,
# OMP_NUM_THREADS, DRAFT=0, COLI_CUDA_PIPE=2 -- comes from `--auto-tier`, which
# recomputes the plan against whatever RAM/VRAM is actually free at launch.
# Do not hardcode them: a stale plan is worse than no plan.

c_red=$'\033[31m'; c_grn=$'\033[32m'; c_yel=$'\033[33m'
c_blu=$'\033[34m'; c_dim=$'\033[2m'; c_b=$'\033[1m'; c_r=$'\033[0m'
say()  { printf '%s==>%s %s\n'  "$c_blu$c_b" "$c_r" "$*"; }
ok()   { printf '%s  ok%s %s\n' "$c_grn" "$c_r" "$*"; }
warn() { printf '%swarn%s %s\n' "$c_yel" "$c_r" "$*" >&2; }
die()  { printf '%sfail%s %s\n' "$c_red" "$c_r" "$*" >&2; exit 1; }

# tailscale serve needs root here (no operator user is configured).
TS_SUDO=()
if [[ $EUID -ne 0 ]]; then TS_SUDO=(sudo); fi

tailnet_fqdn() {
    tailscale status --json 2>/dev/null \
        | python3 -c 'import json,sys; print((json.load(sys.stdin).get("Self") or {}).get("DNSName","").rstrip("."))' \
        2>/dev/null || true
}

serve_pid() {
    # Read the pidfile `coli serve` writes at startup and unlinks on exit
    # (c/coli:821). Authoritative and self-reported.
    #
    # Deliberately NOT `coli stop --dry-run`: that matches any process whose
    # cmdline contains both "coli" and " serve" (c/coli:889), which a shell
    # invoked as `bash <name>-serve.sh` from this repo path satisfies by
    # accident. See the SCRIPT NAME note in the header.
    local pf="${TMPDIR:-/tmp}/coli-serve-$PORT.pid"
    local pid
    pid="$(awk 'NR==1{print $1}' "$pf" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && printf '%s\n' "$pid"
}

# ---------------------------------------------------------------- subcommands

do_status() {
    say "engine"
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" -o /dev/null 2>/dev/null; then
        ok "responding on 127.0.0.1:$PORT"
        curl -fsS "http://127.0.0.1:$PORT/health" | python3 -m json.tool 2>/dev/null | sed 's/^/     /'
    else
        warn "no engine answering on 127.0.0.1:$PORT"
        local pid; pid="$(serve_pid || true)"
        [[ -n "$pid" ]] && warn "but pid $pid holds the serve pidfile -- still loading, or wedged"
    fi
    say "tailscale serve"
    tailscale serve status 2>&1 | sed 's/^/     /'
}

do_stop() {
    say "withdrawing from the tailnet"
    # `reset` clears ALL serve config on this node. Verified safe here: there was
    # no pre-existing serve config when this script was written. If you later add
    # other served endpoints on titan2, narrow this before running --stop.
    if tailscale serve status 2>/dev/null | grep -q .; then
        "${TS_SUDO[@]}" tailscale serve reset && ok "serve config cleared" \
            || warn "could not clear serve config (try: sudo tailscale serve reset)"
    else
        ok "nothing was served"
    fi
    say "stopping engine"
    "$REPO/c/coli" stop --port "$PORT" || true
    ok "done -- RAM and VRAM released"
}

preflight() {
    say "preflight"
    [[ -d "$MODEL_DIR" ]]        || die "model dir not found: $MODEL_DIR"
    [[ -r "$MODEL_DIR/config.json" ]] || die "no config.json in $MODEL_DIR"
    [[ -x "$REPO/c/coli" ]]      || die "engine CLI missing: $REPO/c/coli"
    ok "model $MODEL_DIR"

    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" -o /dev/null 2>/dev/null; then
        die "something is already serving on port $PORT (use --status, or --stop first)"
    fi

    # Courtesy check: this box is shared. Warn, don't block -- but do make it loud.
    if command -v nvidia-smi >/dev/null; then
        local busy used pid
        # Restarting right after --stop used to trip this: the driver had not
        # finished reclaiming our own VRAM and nvidia-smi still listed the dead
        # pid. Count only pids that still exist, and if nothing is alive but the
        # memory total is high, give the driver a moment before believing it.
        for _ in 1 2 3; do
            busy=0
            while read -r pid; do
                [[ -n "$pid" && -d "/proc/$pid" ]] && busy=$((busy + 1))
            done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
            used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | paste -sd+ | bc || echo 0)"
            (( busy == 0 && ${used:-0} > 2000 )) || break
            sleep 3
        done
        if [[ "${busy:-0}" -gt 0 || "${used:-0}" -gt 2000 ]]; then
            warn "GPUs are NOT idle: $busy compute process(es), ${used} MiB VRAM in use."
            warn "someone else may be working on this machine. Ctrl-C now, or wait 10s to continue."
            sleep 10
        else
            ok "GPUs idle"
        fi
    fi

    [[ -f "$MODEL_DIR/.coli_usage" ]] \
        && ok "PIN=auto has a usage seed ($(du -h "$MODEL_DIR/.coli_usage" | cut -f1))" \
        || warn "no .coli_usage yet -- first run gets no pinned hot store, so it will be slower"

    say "resource plan"
    ( cd "$REPO/c" && ./coli plan --model "$MODEL_DIR" 2>&1 | sed 's/^/     /' ) \
        || warn "coli plan failed; continuing anyway"
}

load_key() {
    if [[ -n "${COLI_API_KEY:-}" ]]; then
        ok "using COLI_API_KEY from the environment"
    elif [[ -r "$KEY_FILE" ]]; then
        COLI_API_KEY="$(tr -d '[:space:]' < "$KEY_FILE")"
        ok "API key loaded from $KEY_FILE"
    else
        mkdir -p "$(dirname "$KEY_FILE")"
        COLI_API_KEY="coli-$(head -c 24 /dev/urandom | base64 | tr -d '/+=' | head -c 32)"
        umask 077; printf '%s\n' "$COLI_API_KEY" > "$KEY_FILE"
        ok "generated a new API key -> $KEY_FILE (mode 600)"
    fi
    [[ -n "$COLI_API_KEY" ]] || die "empty API key"
    export COLI_API_KEY
}

stop_on_interrupt() {
    # The engine is setsid-detached so it outlives this script on the SUCCESS
    # path (close the terminal, the API keeps serving). The cost is that Ctrl-C
    # during the load does NOT reach it: it keeps streaming shards and holding
    # ~97 GB VRAM + up to 215 GB RAM with nobody watching. On a shared box that
    # is the worst possible failure mode, so tear it down on interrupt.
    trap - INT TERM
    printf '\n'
    warn "interrupted during load -- the engine is detached and will not exit on its own."
    warn "stopping it so it does not sit on RAM/VRAM..."
    "$REPO/c/coli" stop --port "$PORT" || \
        warn "could not stop cleanly -- check: $0 --status"
    exit 130
}

allow_tailnet_host() {
    # The engine's DNS-rebinding guard (#SEC-7, c/openai_server.py:_check_host)
    # only accepts a Host of loopback or the bind address. `tailscale serve`
    # forwards the client's ORIGINAL Host -- the MagicDNS FQDN -- untouched, so
    # without this every proxied request is answered 403 "Host header not
    # allowed." while localhost keeps working.
    #
    # Allowlisting exactly this node's FQDN does not weaken the guard: rebinding
    # needs a name the attacker controls pointed at 127.0.0.1, and they do not
    # control *.ts.net. Must be set before launch -- it is read once at startup.
    local fqdn; fqdn="$(tailnet_fqdn)"
    if [[ -n "$fqdn" ]]; then
        export COLI_ALLOWED_HOSTS="${COLI_ALLOWED_HOSTS:-$fqdn}"
        ok "Host allowlist: $COLI_ALLOWED_HOSTS"
    elif (( ! LOCAL_ONLY )); then
        warn "could not read the tailnet FQDN -- proxied requests will 403."
        warn "set it by hand: COLI_ALLOWED_HOSTS=<fqdn> $0"
    fi
}

start_engine() {
    say "starting engine (this takes minutes -- 429 GB across VRAM/RAM/disk)"
    allow_tailnet_host
    : > "$LOG_FILE"
    (
        cd "$REPO/c"
        COLI_MODEL="$MODEL_DIR" \
        setsid nohup ./coli serve \
            --auto-tier \
            --host 127.0.0.1 --port "$PORT" \
            --model-id "$MODEL_ID" \
            >> "$LOG_FILE" 2>&1 &
    )   # no pid bookkeeping needed: `coli serve` writes its own pidfile in
        # $TMPDIR and `coli stop --port N` finds both it and the re-exec'd engine.
    ok "log: $LOG_FILE"

    # Armed only for the load window. Once the API is up, Ctrl-C should just
    # detach the terminal and leave the server running -- that is the point.
    trap stop_on_interrupt INT TERM

    local waited=0 spin='|/-\'
    while (( waited < READY_TIMEOUT )); do
        if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" -o /dev/null 2>/dev/null; then
            printf '\r'; trap - INT TERM; ok "engine ready after ${waited}s"; return 0
        fi
        # Fail fast if it died instead of burning the full timeout.
        if [[ -z "$(serve_pid || true)" ]] && (( waited > 20 )); then
            printf '\r'
            printf '%s\n' "$c_dim--- last 30 lines of $LOG_FILE ---$c_r" >&2
            tail -30 "$LOG_FILE" >&2
            die "engine exited during load. If it complains about io_uring, retry with URING=0 $0"
        fi
        printf '\r  %s loading... %ds  %s' "${spin:waited%4:1}" "$waited" "$c_dim(Ctrl-C aborts)$c_r"
        sleep 5; waited=$((waited + 5))
    done
    printf '\r'
    tail -30 "$LOG_FILE" >&2
    die "engine did not answer /health within ${READY_TIMEOUT}s"
}

publish() {
    say "publishing to the tailnet"
    local fqdn; fqdn="$(tailnet_fqdn)"
    [[ -n "$fqdn" ]] || die "could not read this node's tailnet name (is tailscaled up?)"

    # Warn before the prompt, not after: the model has already been loading for
    # minutes at this point, so an unexpected password prompt is easy to miss.
    if (( ${#TS_SUDO[@]} )) && ! sudo -n true 2>/dev/null; then
        warn "about to run 'tailscale serve' via sudo -- it will ask for your password."
        warn "to skip this prompt on future runs: sudo tailscale set --operator=$USER"
    fi

    if ! "${TS_SUDO[@]}" tailscale serve --bg --yes --https="$HTTPS_PORT" \
            "http://127.0.0.1:$PORT" >/dev/null; then
        warn "tailscale serve failed -- the engine is still running on localhost."
        warn "run this yourself, then re-run '$0 --status':"
        warn "  sudo tailscale serve --bg --https=$HTTPS_PORT http://127.0.0.1:$PORT"
        return 1
    fi
    ok "https://$fqdn -> 127.0.0.1:$PORT (TLS terminated by Tailscale)"
    printf '%s\n' "$fqdn" > "$REPO/.serve-$PORT.fqdn"
}

client_instructions() {
    local fqdn base
    fqdn="$(cat "$REPO/.serve-$PORT.fqdn" 2>/dev/null || tailnet_fqdn)"
    base="https://$fqdn"

    cat <<EOF

${c_grn}${c_b}================ GLM-5.2 is live on the tailnet ================${c_r}

Run these on the ${c_b}other${c_r} machine (any tailnet device, MagicDNS enabled):

${c_b}1. Point an OpenAI client at it${c_r}

  export OPENAI_BASE_URL="$base/v1"
  export OPENAI_API_KEY="$COLI_API_KEY"

${c_b}2. Smoke-test${c_r}

  curl -s "\$OPENAI_BASE_URL/models" -H "Authorization: Bearer \$OPENAI_API_KEY"

  curl -N "\$OPENAI_BASE_URL/chat/completions" \\
    -H "Authorization: Bearer \$OPENAI_API_KEY" \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"$MODEL_ID",
         "messages":[{"role":"user","content":"Explain MoE routing in two sentences."}],
         "max_tokens":200,"stream":true}'

${c_b}3. Python (openai SDK)${c_r}

  from openai import OpenAI
  client = OpenAI(base_url="$base/v1", api_key="$COLI_API_KEY")
  r = client.chat.completions.create(model="$MODEL_ID",
        messages=[{"role":"user","content":"hi"}], max_tokens=100)
  print(r.choices[0].message.content)

${c_b}4. aider${c_r}

  export OPENAI_API_BASE="$base/v1"
  export OPENAI_API_KEY="$COLI_API_KEY"
  aider --model "openai/$MODEL_ID"

${c_b}5. Claude Code${c_r} (same port also speaks the Anthropic Messages API)

  export ANTHROPIC_BASE_URL="$base"
  export ANTHROPIC_API_KEY="$COLI_API_KEY"
  export ANTHROPIC_MODEL="$MODEL_ID"
  claude

${c_dim}Notes
  - ${c_r}${c_b}One generation at a time.${c_r}${c_dim} Concurrent requests queue (FIFO, max 8) and
    return OpenAI-shaped 429s when saturated. This is a single-user endpoint.
  - Expect low single-digit tok/s: ~70% projected expert residency means about
    one expert access in three reaches disk. First token lags on long prompts.
  - No MagicDNS on the client? Use https://$fqdn anyway, or fall back to
    http://100.77.142.110:$PORT/v1 only if you also restart with
    --host 100.77.142.110 (plaintext, whole tailnet -- prefer the HTTPS path).
  - Tools, images, stop sequences, logprobs and penalties are refused explicitly
    rather than ignored. Text only.
  - Server log: $LOG_FILE
  - Shut down:  $0 --stop${c_r}

EOF
}

# --------------------------------------------------------------------- driver

LOCAL_ONLY=0; CHECK_ONLY=0
case "${1:-}" in
    --stop)       do_stop; exit 0 ;;
    --status)     do_status; exit 0 ;;
    --local-only) LOCAL_ONLY=1 ;;
    --check)      CHECK_ONLY=1 ;;
    "")           ;;
    # print the header block only: stop at the first line that isn't a comment
    -h|--help)    awk 'NR>1 && !/^#/{exit} NR>1{sub(/^# ?/,""); print}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)            die "unknown argument: $1 (try --help)" ;;
esac

preflight
load_key

if (( CHECK_ONLY )); then
    say "--check: preflight only, nothing started"
    ok  "when the box is free, run: $0"
    exit 0
fi

start_engine

if (( LOCAL_ONLY )); then
    say "--local-only: skipping tailscale"
    ok  "test with: curl -s localhost:$PORT/v1/models -H 'Authorization: Bearer \$(cat $KEY_FILE)'"
    ok  "stop with:  $0 --stop"
else
    publish || true
    client_instructions
fi

