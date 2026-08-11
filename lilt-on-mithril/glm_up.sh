#!/usr/bin/env bash
#
# glm_up.sh — bring GLM-5.2 (744B MoE, int4 g64) up under the colibri engine and
# make its OpenAI-compatible API available on this node.
#
# Same API surface as the old titan glm_tailnet.sh — same model id, same key
# file, same endpoints — but node-local: the engine binds 127.0.0.1 and nothing
# is published to the tailnet. Adding `tailscale serve` back later is one
# function; see the note at the end of DESIGN NOTES.
#
# USAGE
#   ./glm_up.sh                 stage if needed, start the engine, print client setup
#   ./glm_up.sh --check         preflight + plan only, start nothing
#   ./glm_up.sh --stage         copy the weights to the fast disk, then stop
#   ./glm_up.sh --no-stage      serve straight off the persistent disk (slow)
#   ./glm_up.sh --status        show what is running and what is staged
#   ./glm_up.sh --stop          shut the engine down, save the routing cache
#   ./glm_up.sh --help          print this header
#
# WHAT IT DOES
#   1. Stage     — the weights live on $MODEL_SRC, a disk sized for keeping them,
#                  not for streaming experts at every token. Unless --no-stage,
#                  they are rsync'd to $MODEL_DIR on the ephemeral disk and the
#                  copy is verified by a second (dry-run) rsync pass. Skipped
#                  when the copy is already complete, so a re-run is cheap; the
#                  ephemeral disk is wiped by a host restart, so expect the copy
#                  to happen again after one.
#   2. Build     — builds c/colibri if missing. With nvcc present it builds
#                  CUDA=1 CUDA_ARCH=native; without, it builds CPU-only and says
#                  so loudly, because on this box that leaves 2 A100s idle.
#   3. Preflight — model dir, engine, port free, GPUs idle (warn + grace, not a
#                  block), `.coli_usage` pin seed, and a fresh `coli plan`.
#   4. API key   — reads $KEY_FILE, generating a 32-char key at mode 600 if
#                  absent. An existing COLI_API_KEY in the environment wins.
#   5. Engine    — `coli serve --auto-tier --host 127.0.0.1`, detached via
#                  setsid+nohup, logging to $LOG_FILE. Polls /health with a
#                  spinner up to $READY_TIMEOUT, failing fast with a log tail if
#                  the process dies instead of burning the whole timeout.
#   6. Prints the client commands (OpenAI env vars, curl, Python SDK, aider,
#      Claude Code) with the real key filled in.
#
# DESIGN NOTES
#   - Nothing about the tiering is hardcoded. `--auto-tier` recomputes the plan
#     against whatever RAM/VRAM is free at launch and sets COLI_CUDA, COLI_GPUS,
#     CUDA_EXPERT_GB, PIN_GB, RAM_GB, OMP_NUM_THREADS, COLI_NUMA and friends via
#     setdefault (resource_plan.py:environment_for_plan). A stale hardcoded plan
#     would be worse than no plan. Re-run --check right before launching to
#     confirm the plan has not shifted.
#   - This script therefore only sets what --auto-tier will not: CUDA_RELEASE_HOST,
#     PIN, DIRECT, PIPE, URING. Each is overridable from the environment, e.g.
#     `URING=0 ./glm_up.sh` if the kernel refuses io_uring.
#   - PIN_GB IS SIZED FROM VRAM, NOT RAM. `resource_plan.py:702` does
#         if result.get("PIN"): result.setdefault("PIN_GB", vram_budget)
#     so setting PIN=auto (we do) makes the planner ask RAM to hold a VRAM-sized
#     pinned hot store. On titan that was fine (97 GB VRAM, 215+ GB RAM). On a
#     host where VRAM is large relative to RAM it is not: measured here, an 83.1 GB
#     VRAM budget produced a 130.4 GB resident set on a 92.4 GB box, and the engine
#     refused to start rather than be OOM-killed mid-generation — correctly.
#     `coli plan` does NOT catch this; only the engine's own preflight does. So
#     start_engine detects that refusal and retries with PIN_GB sized against real
#     MemAvailable (35%, then 20%), at most twice. An explicit PIN_GB in the
#     environment is honored verbatim and never retried. On mithril (160 GB VRAM,
#     380 GB RAM) the plan's value should fit and no retry is expected — but
#     --check prints the projection so you can see it before committing.
#   - `.coli_usage` is the learning cache: the engine appends to it every turn and
#     pins the hottest experts from it at startup, so residency improves across
#     restarts. It lives in the model dir — i.e. on the EPHEMERAL copy while
#     serving — so --stop copies it back to $MODEL_SRC. Without that, every host
#     restart would throw away the accumulated routing history.
#   - Teardown uses `coli stop`, not pkill: the engine re-execs itself for OMP
#     tuning, so its comm is `exe`, not `colibri`, and `pkill -x colibri` matches
#     nothing.
#   - SCRIPT NAME: `coli stop` kills every process whose cmdline contains both
#     "coli" and " serve" (c/coli:1189), and this repo's path already supplies
#     "coli". Never rename this to anything with a SPACE before "serve" — on the
#     old box a name of `serve-tailnet.sh` made the script's own shell a match,
#     so --stop SIGKILLed the invoking terminal. `glm_up.sh` is safe (underscore,
#     no space), and liveness here reads `coli serve`'s pidfile rather than that
#     heuristic.
#   - No COLI_ALLOWED_HOSTS needed: the engine's DNS-rebinding guard already
#     accepts loopback, and nothing proxies to us. That was only required when
#     `tailscale serve` forwarded an external Host header. If this node is ever
#     published again, set COLI_ALLOWED_HOSTS=<fqdn> before launch (the knob is
#     upstream now, at c/openai_server.py:2840 — the old patch is not needed).
#   - COLI_API_KEY is set even though we bind loopback: this box is shared, and a
#     key keeps another local user from driving the endpoint by accident.
#
# CAVEATS
#   - Ctrl-C DURING THE LOAD stops the engine for you (it is setsid-detached, so
#     the signal would otherwise never reach it and it would keep holding VRAM
#     and a large RAM budget unattended). Ctrl-C AFTER "engine ready" only
#     detaches your terminal — the API keeps serving. Use --stop to shut down.
#   - The API serves ONE generation at a time; concurrent requests queue FIFO
#     (max 8) and then return OpenAI-shaped 429s. Single-user endpoint.
#   - Staging moves ~429 GB. It is resumable (rsync), but run it in tmux.
#
# ENVIRONMENT OVERRIDES
#   COLI_MODEL_SRC (persistent weights)   COLI_MODEL (serving copy)
#   PORT (8000)                           COLI_MODEL_ID
#   COLI_API_KEY / COLI_KEY_FILE          COLI_LOG_FILE
#   READY_TIMEOUT (2400)                  DIRECT / PIPE / URING
#   CUDA_RELEASE_HOST / PIN               MAKE_JOBS / CUDA_ARCH
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

# Where the weights are kept, and where they are served from. The persistent
# disk exists to hold them; the ephemeral disk is what decode reads at speed.
MODEL_SRC="${COLI_MODEL_SRC:-/mnt/johannes-us-central3-a-glm52/glm52_i4}"
MODEL_DIR="${COLI_MODEL:-/mnt/local/glm52_i4}"

PORT="${PORT:-8000}"
# Self-describing, and unchanged from the titan setup so existing clients keep
# working: the id is a free-form label, not read from the weights, and the server
# enforces it (404 model_not_found on a mismatch).
MODEL_ID="${COLI_MODEL_ID:-glm-5.2-744b-int4g64}"

KEY_FILE="${COLI_KEY_FILE:-$HOME/.config/colibri/api-key}"
LOG_FILE="${COLI_LOG_FILE:-$HERE/serve-$PORT.log}"
READY_TIMEOUT="${READY_TIMEOUT:-2400}"        # 40 min; a cold 429 GB load is slow
MAKE_JOBS="${MAKE_JOBS:-$(nproc)}"

# I/O path for cold expert streaming. URING=1 implies PIPE=1 and is incompatible
# with COLI_MMAP=1. Override with URING=0 if the kernel refuses io_uring (the
# engine fails loudly rather than silently degrading). DIRECT is drive-dependent
# — worth an A/B with `coli tune` / iobench on this host.
export DIRECT="${DIRECT:-1}"
export PIPE="${PIPE:-1}"
export URING="${URING:-1}"

# VRAM becomes extra pinned capacity at zero RAM cost; the engine rematerializes
# from disk if the CPU path later needs a released expert.
export CUDA_RELEASE_HOST="${CUDA_RELEASE_HOST:-1}"

# Seed the hot store from the model dir's live .coli_usage. PIN_GB is normally
# left to --auto-tier's plan — but see the PIN_GB note in DESIGN NOTES: because
# PIN is set, the planner sizes the RAM-side pin from VRAM, which does not fit on
# every host. An explicit PIN_GB is honored as-is and never retried.
export PIN="${PIN:-auto}"
PIN_GB_EXPLICIT="${PIN_GB:-}"
if [[ -n "$PIN_GB_EXPLICIT" ]]; then export PIN_GB; fi

c_red=$'\033[31m'; c_grn=$'\033[32m'; c_yel=$'\033[33m'
c_blu=$'\033[34m'; c_dim=$'\033[2m'; c_b=$'\033[1m'; c_r=$'\033[0m'
say()  { printf '%s==>%s %s\n'  "$c_blu$c_b" "$c_r" "$*"; }
ok()   { printf '%s  ok%s %s\n' "$c_grn" "$c_r" "$*"; }
warn() { printf '%swarn%s %s\n' "$c_yel" "$c_r" "$*" >&2; }
die()  { printf '%sfail%s %s\n' "$c_red" "$c_r" "$*" >&2; exit 1; }

# ------------------------------------------------------------------- helpers

serve_pid() {
    # Read the pidfile `coli serve` writes at startup and unlinks on exit
    # (c/coli:1142). Authoritative and self-reported. Deliberately NOT
    # `coli stop --dry-run`, whose cmdline heuristic can match unrelated shells
    # — see the SCRIPT NAME note in the header.
    local pf="${TMPDIR:-/tmp}/coli-serve-$PORT.pid"
    local pid
    pid="$(awk 'NR==1{print $1}' "$pf" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then printf '%s\n' "$pid"; fi
}

# Locate nvcc the way c/Makefile does, and then some. The Makefile defaults to
# CUDA_HOME=/usr/local/cuda and NVCC=$(CUDA_HOME)/bin/nvcc (c/Makefile:184), so
# `command -v nvcc` is the WRONG gate: on a stock CUDA install nvcc is not on
# PATH at all, and gating on it would silently produce a CPU-only build on a box
# with two A100s. Echoes "<nvcc path>|<cuda home>", or nothing if there is none.
find_nvcc() {
    local c
    if [[ -n "${NVCC:-}" && -x "${NVCC:-}" ]]; then
        printf '%s|%s\n' "$NVCC" "${CUDA_HOME:-$(dirname "$(dirname "$NVCC")")}"; return 0
    fi
    if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
        printf '%s|%s\n' "$CUDA_HOME/bin/nvcc" "$CUDA_HOME"; return 0
    fi
    if c="$(command -v nvcc 2>/dev/null)"; then
        printf '%s|%s\n' "$c" "$(dirname "$(dirname "$c")")"; return 0
    fi
    # /usr/local/cuda is usually a symlink to the active toolkit; fall back to the
    # highest-versioned sibling that actually ships a compiler (a runtime-only
    # package such as cuda-12.8 here has no bin/nvcc).
    for c in /usr/local/cuda /usr/local/cuda-*; do
        [[ -x "$c/bin/nvcc" ]] || continue
        printf '%s|%s\n' "$c/bin/nvcc" "$c"
    done | sort -Vr | head -1 | grep . || return 1
}

engine_has_cuda() {
    # Same test coli uses (c/coli:316): a CUDA build links libcudart (or libamdhip64
    # for HIP). The "not found" exclusion matters — a binary whose runtime is
    # missing links the name but cannot use the GPU.
    [[ -x "$REPO/c/colibri" ]] || return 1
    ldd "$REPO/c/colibri" 2>/dev/null \
        | grep -E 'libcudart|libamdhip64' | grep -qv 'not found'
}

health_ok() { curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" -o /dev/null 2>/dev/null; }

# Files rsync would still need to copy from SRC to DEST. Empty output == the
# staged copy is complete. `rsync -a` preserves mtimes, so this metadata-only
# pass is an exact completeness check rather than a guess.
stage_pending() {
    [[ -d "$MODEL_DIR" ]] || { printf 'not-staged\n'; return; }
    rsync -an --out-format='%n' --exclude='.cache/' --exclude='.coli_kv*' \
        "$MODEL_SRC/" "$MODEL_DIR/" 2>/dev/null | grep -v '/$' || true
}

# ---------------------------------------------------------------- subcommands

do_status() {
    say "staging"
    if [[ ! -d "$MODEL_DIR" ]]; then
        warn "no serving copy at $MODEL_DIR (run --stage, or use --no-stage)"
    else
        local pending; pending="$(stage_pending)"
        if [[ -z "$pending" ]]; then
            ok "$MODEL_DIR complete ($(du -shx "$MODEL_DIR" 2>/dev/null | cut -f1))"
        else
            warn "$MODEL_DIR incomplete — $(printf '%s\n' "$pending" | wc -l) file(s) still to copy"
        fi
    fi

    say "engine"
    if health_ok; then
        ok "responding on 127.0.0.1:$PORT"
        curl -fsS "http://127.0.0.1:$PORT/health" | python3 -m json.tool 2>/dev/null | sed 's/^/     /'
    else
        warn "no engine answering on 127.0.0.1:$PORT"
        local pid; pid="$(serve_pid || true)"
        if [[ -n "$pid" ]]; then warn "but pid $pid holds the serve pidfile — still loading, or wedged"; fi
    fi
}

save_usage() {
    # The routing history the engine learned lives on the ephemeral copy. Bring
    # it home so a host restart does not reset the pin order to cold.
    [[ "$MODEL_DIR" != "$MODEL_SRC" ]] || return 0
    [[ -f "$MODEL_DIR/.coli_usage" ]]  || return 0
    [[ -d "$MODEL_SRC" ]]              || return 0
    if cp -p "$MODEL_DIR/.coli_usage" "$MODEL_SRC/.coli_usage.tmp" 2>/dev/null &&
       mv -f "$MODEL_SRC/.coli_usage.tmp" "$MODEL_SRC/.coli_usage"; then
        ok "routing cache saved to $MODEL_SRC/.coli_usage ($(du -h "$MODEL_SRC/.coli_usage" | cut -f1))"
    else
        rm -f "$MODEL_SRC/.coli_usage.tmp"
        warn "could not save .coli_usage back to $MODEL_SRC (is it mounted read-only?)"
    fi
}

do_stop() {
    say "stopping engine"
    "$REPO/c/coli" stop --port "$PORT" || true
    save_usage
    ok "done — RAM and VRAM released"
}

stage_model() {
    say "staging weights to the fast disk"
    [[ -d "$MODEL_SRC" ]] || die "persistent weights not found: $MODEL_SRC"
    command -v rsync >/dev/null || die "rsync not found (apt install rsync)"

    local pending; pending="$(stage_pending)"
    if [[ -z "$pending" ]]; then
        ok "already staged: $MODEL_DIR"
        return 0
    fi

    local need avail
    need="$(du -sbx --exclude='.cache' "$MODEL_SRC" | cut -f1)"
    mkdir -p "$MODEL_DIR"
    avail="$(df -B1 --output=avail "$MODEL_DIR" | tail -1 | tr -dc '0-9')"
    # Already-copied bytes count toward avail, so compare against what is left
    # rather than the whole payload.
    local have; have="$(du -sbx "$MODEL_DIR" 2>/dev/null | cut -f1 || echo 0)"
    local remaining=$(( need > have ? need - have : 0 ))
    say "$(python3 -c "print(f'{$remaining/1e9:.1f} GB to copy, {$avail/1e9:.1f} GB free on the target')")"
    (( avail > remaining )) || die "not enough room on $(df --output=target "$MODEL_DIR" | tail -1)"

    # .cache/ is hf-download bookkeeping, not model data. .coli_kv* is a resumable
    # KV cache that belongs to the machine that wrote it.
    rsync -a --human-readable --info=progress2 \
        --exclude='.cache/' --exclude='.coli_kv*' \
        "$MODEL_SRC/" "$MODEL_DIR/"

    pending="$(stage_pending)"
    if [[ -n "$pending" ]]; then
        printf '%s\n' "$pending" | head -5 | sed 's/^/     /' >&2
        die "staging incomplete after rsync — re-run --stage"
    fi
    ok "staged and verified: $MODEL_DIR ($(du -shx "$MODEL_DIR" | cut -f1))"
}

build_engine() {
    local found nvcc="" cuda_home=""
    if found="$(find_nvcc)"; then
        nvcc="${found%%|*}"; cuda_home="${found##*|}"
    fi

    # `--check` promises to start nothing, so it only reports what a real run
    # would build rather than compiling as a side effect.
    if (( CHECK_ONLY )) && [[ ! -x "$REPO/c/colibri" ]]; then
        warn "engine not built — a real run would build it now:"
        if [[ -n "$nvcc" ]]; then
            warn "  make -C c glm CUDA=1 CUDA_HOME=$cuda_home CUDA_ARCH=${CUDA_ARCH:-native} -j$MAKE_JOBS"
        else
            warn "  make -C c glm -j$MAKE_JOBS   (CPU-ONLY: no nvcc found, GPUs unused)"
        fi
        return 0
    fi

    if [[ -x "$REPO/c/colibri" ]]; then
        if engine_has_cuda; then
            ok "engine built with CUDA"
        elif [[ -n "$nvcc" ]]; then
            warn "c/colibri is a CPU-ONLY build but nvcc is available — the GPUs will sit idle."
            warn "rebuild with: make -C c glm CUDA=1 CUDA_HOME=$cuda_home CUDA_ARCH=native -j$MAKE_JOBS"
            warn "(delete c/colibri first, or make will consider it up to date)"
        else
            ok "engine built (CPU-only; no nvcc found)"
        fi
        return 0
    fi

    say "building the engine"
    if [[ -n "$nvcc" ]]; then
        ok "nvcc $("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p') at $nvcc"
        # CUDA_ARCH=native targets the GPU in this machine (sm_80 on an A100).
        # Building on a host without the target GPU? Use CUDA_ARCH=portable.
        make -C "$REPO/c" glm CUDA=1 CUDA_HOME="$cuda_home" \
            CUDA_ARCH="${CUDA_ARCH:-native}" -j"$MAKE_JOBS" \
            || die "CUDA build failed. Retry CPU-only with: make -C c glm -j$MAKE_JOBS"
        engine_has_cuda || die "build finished but c/colibri does not link libcudart"
        ok "built with CUDA (CUDA_ARCH=${CUDA_ARCH:-native}, CUDA_HOME=$cuda_home)"
    else
        warn "no nvcc found — building CPU-ONLY. Any GPU on this node will go unused."
        warn "install the CUDA toolkit, then rebuild with CUDA=1."
        make -C "$REPO/c" glm -j"$MAKE_JOBS" || die "build failed"
        ok "built (CPU-only)"
    fi
}

preflight() {
    say "preflight"
    [[ -d "$MODEL_DIR" ]]             || die "model dir not found: $MODEL_DIR (run --stage)"
    [[ -r "$MODEL_DIR/config.json" ]] || die "no config.json in $MODEL_DIR"
    [[ -x "$REPO/c/coli" ]]           || die "engine CLI missing: $REPO/c/coli"
    ok "model $MODEL_DIR"

    if health_ok; then
        die "something is already serving on port $PORT (use --status, or --stop first)"
    fi

    # Courtesy check: this box is shared. Warn, don't block — but do make it loud.
    if command -v nvidia-smi >/dev/null; then
        local busy used pid
        # Restarting right after --stop used to trip this: the driver had not
        # finished reclaiming our own VRAM and nvidia-smi still listed the dead
        # pid. Count only pids that still exist, and if nothing is alive but the
        # memory total is high, give the driver a moment before believing it.
        for _ in 1 2 3; do
            busy=0
            while read -r pid; do
                if [[ -n "$pid" && -d "/proc/$pid" ]]; then busy=$((busy + 1)); fi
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

    if [[ -f "$MODEL_DIR/.coli_usage" ]]; then
        ok "PIN=auto has a usage seed ($(du -h "$MODEL_DIR/.coli_usage" | cut -f1))"
    else
        warn "no .coli_usage yet — first run gets no pinned hot store, so it will be slower"
    fi

    say "resource plan"
    local plan
    plan="$( cd "$REPO/c" && ./coli plan --model "$MODEL_DIR" 2>&1 )" \
        || warn "coli plan failed; continuing anyway"
    printf '%s\n' "$plan" | sed 's/^/     /'

    # The plan's VRAM hot tier is also what the planner will hand to PIN_GB when
    # PIN is set, and that pin lives in RAM. Say so up front when it looks too big
    # to fit — the engine would otherwise refuse only after minutes of loading.
    if [[ -z "$PIN_GB_EXPLICIT" ]]; then
        local hot avail
        hot="$(printf '%s\n' "$plan" | sed -n 's/.*VRAM  *\([0-9.]*\) GB hot tier.*/\1/p' | head -1)"
        avail="$(mem_available_gb)"
        if [[ -n "$hot" ]] && (( $(python3 -c "print(1 if $hot > 0.40 * $avail else 0)") )); then
            warn "PIN_GB will be set to the VRAM budget (${hot} GB) but lives in RAM,"
            warn "and only ${avail} GB is available — the engine will likely refuse the"
            warn "first start. This script retries with a RAM-sized PIN_GB automatically."
        fi
    fi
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
    # VRAM plus a large RAM budget with nobody watching. On a shared box that is
    # the worst possible failure mode, so tear it down on interrupt.
    trap - INT TERM
    printf '\n'
    warn "interrupted during load — the engine is detached and will not exit on its own."
    warn "stopping it so it does not sit on RAM/VRAM..."
    "$REPO/c/coli" stop --port "$PORT" || warn "could not stop cleanly — check: $0 --status"
    exit 130
}

mem_available_gb() { awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo; }

# Did the engine refuse to start because the pinned hot store does not fit in RAM?
# The engine checks this itself and declines rather than risk an OOM kill
# mid-generation, which is the right call — see the PIN_GB note in DESIGN NOTES.
ram_refusal() { grep -qa "refusing to start" "$LOG_FILE" 2>/dev/null; }

# Launch, then wait for /health. 0 = ready, 1 = the process died, 2 = timed out.
wait_ready() {
    local waited=0 spin='|/-\'
    while (( waited < READY_TIMEOUT )); do
        if health_ok; then printf '\r'; ok "engine ready after ${waited}s"; return 0; fi
        # Fail fast if it died instead of burning the full timeout.
        if [[ -z "$(serve_pid || true)" ]] && (( waited > 20 )); then printf '\r'; return 1; fi
        printf '\r  %s loading... %ds  %s' "${spin:waited%4:1}" "$waited" "$c_dim(Ctrl-C aborts)$c_r"
        sleep 5; waited=$((waited + 5))
    done
    printf '\r'; return 2
}

start_engine() {
    # Armed only for the load window. Once the API is up, Ctrl-C should just
    # detach the terminal and leave the server running — that is the point.
    trap stop_on_interrupt INT TERM

    local attempt=1 avail pin
    while :; do
        say "starting engine (this takes minutes — 429 GB across VRAM/RAM/disk)"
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

        # Call it directly, never via $(...): command substitution would run
        # wait_ready in a subshell and swallow the spinner into the captured
        # string, so the exit code could never be matched. The `if` also keeps
        # `set -e` from treating a non-zero return as a fatal error.
        local rc=0
        if wait_ready; then rc=0; else rc=$?; fi
        case "$rc" in
            0) trap - INT TERM; return 0 ;;
            2) tail -30 "$LOG_FILE" >&2
               die "engine did not answer /health within ${READY_TIMEOUT}s" ;;
        esac

        # It died. A PIN_GB that does not fit is the one failure worth retrying,
        # because the plan's value is derived from VRAM rather than RAM and the
        # engine tells us so explicitly. Shrink it against real RAM and retry —
        # bounded to two reductions, and never against an explicit PIN_GB.
        if ram_refusal && (( attempt <= 2 )) && [[ -z "$PIN_GB_EXPLICIT" ]]; then
            avail="$(mem_available_gb)"
            pin="$(python3 -c "print(max(8, int($avail * (0.35 if $attempt == 1 else 0.20))))")"
            grep -a "WARNING\|refusing to start" "$LOG_FILE" | head -2 | sed 's/^/     /' >&2
            warn "the planned pin does not fit in RAM (${avail} GB available)."
            warn "retrying with PIN_GB=$pin — set PIN_GB yourself to pin this down."
            export PIN_GB="$pin"
            attempt=$(( attempt + 1 ))
            continue
        fi

        printf '%s\n' "$c_dim--- last 30 lines of $LOG_FILE ---$c_r" >&2
        tail -30 "$LOG_FILE" >&2
        if ram_refusal; then
            die "engine refuses to start: the resident set does not fit in RAM.
       Lower PIN_GB (currently ${PIN_GB:-plan-derived}) or RAM_GB, or drop PIN=."
        fi
        die "engine exited during load. If it complains about io_uring, retry with URING=0 $0"
    done
}

client_instructions() {
    local base="http://127.0.0.1:$PORT"
    cat <<EOF

${c_grn}${c_b}================ GLM-5.2 is live on this node ================${c_r}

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

${c_b}6. Dashboard${c_r}  $base/  (browse from this node, or forward the port:
   ssh -N -L $PORT:127.0.0.1:$PORT <this-host>)

${c_dim}Notes
  - ${c_r}${c_b}One generation at a time.${c_r}${c_dim} Concurrent requests queue (FIFO, max 8) and
    return OpenAI-shaped 429s when saturated. This is a single-user endpoint.
  - Serving off $MODEL_DIR. Tools, images, stop sequences, logprobs and
    penalties are refused explicitly rather than ignored. Text only.
  - Server log: $LOG_FILE
  - Shut down:  $0 --stop   (also saves the learned routing cache)${c_r}

EOF
}

# --------------------------------------------------------------------- driver

NO_STAGE=0; CHECK_ONLY=0; STAGE_ONLY=0
case "${1:-}" in
    --stop)     do_stop; exit 0 ;;
    --status)   do_status; exit 0 ;;
    --stage)    STAGE_ONLY=1 ;;
    --no-stage) NO_STAGE=1 ;;
    --check)    CHECK_ONLY=1 ;;
    "")         ;;
    # print the header block only: stop at the first line that isn't a comment
    -h|--help)  awk 'NR>1 && !/^#/{exit} NR>1{sub(/^# ?/,""); print}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)          die "unknown argument: $1 (try --help)" ;;
esac

if (( NO_STAGE )); then
    MODEL_DIR="$MODEL_SRC"
    warn "--no-stage: serving straight off $MODEL_SRC, which is not sized for"
    warn "expert streaming. Expect materially worse tok/s than a staged run."
elif (( CHECK_ONLY )); then
    # Report the staging state instead of copying — --check must stay cheap. The
    # plan is still worth having, so fall back to planning against the source.
    say "staging"
    if [[ -d "$MODEL_DIR" ]] && [[ -z "$(stage_pending)" ]]; then
        ok "already staged: $MODEL_DIR"
    else
        warn "not staged yet — a real run would copy ~$(du -shx --exclude='.cache' "$MODEL_SRC" 2>/dev/null | cut -f1) to $MODEL_DIR"
        warn "planning against $MODEL_SRC instead (the plan is disk-agnostic)"
        MODEL_DIR="$MODEL_SRC"
    fi
else
    stage_model
    if (( STAGE_ONLY )); then
        ok "--stage: weights ready at $MODEL_DIR, nothing started"
        exit 0
    fi
fi

build_engine
preflight
load_key

if (( CHECK_ONLY )); then
    say "--check: preflight only, nothing started"
    ok  "when the box is free, run: $0"
    exit 0
fi

start_engine
client_instructions
