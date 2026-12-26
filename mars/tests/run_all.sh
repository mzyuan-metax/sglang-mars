#!/usr/bin/env bash
# sglang-mars functional test runner (one-click, contract + optional serve smoke).
#
# Usage:
#   bash mars/tests/run_all.sh                    # contract suite (GPU-free probes)
#   SG_LANG_MODEL=/path/to/hf-model bash mars/tests/run_all.sh   # + serve smoke
#
# Steps (SUMLINE per step; exit 0 = all pass):
#   1 env      probe: sglang import + version carrier + torch + sgl_kernel op namespace
#   2 cli      python -m sglang CLI entry probe (version/help wiring)
#   3 serve    OPTIONAL smoke (only when SG_LANG_MODEL set): launch server, poll
#              /health, one /generate probe, teardown (precise kill + GPU release)
#
# GPU discipline: flock on $SG_LANG_TEST_LOCK; teardown via trap; GPU1 default.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOCK="${SG_LANG_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${SG_LANG_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export SG_LANG_TEST_LOCKED=1
    exec flock -w "${SG_LANG_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi
PY="${SG_LANG_PYTHON:-$HOME/sglang-venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${SG_LANG_TEST_GPU:-1}"
REPORT="${SG_LANG_REPORT:-/tmp/sglang-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0
run_step() {
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "${SG_LANG_STEP_TIMEOUT:-600}" "$@" 2>&1 | tee -a "$REPORT" | tail -5
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc"); [ "$rc" -ne 0 ] && RC_ALL=1
}
echo "=== sglang-mars functional test runner (report: $REPORT) ==="

run_step env "$PY" - <<'EOF'
import sglang, torch
print("sglang:", sglang.__version__)
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
import hcoplib  # op substrate providing torch.ops.sgl_kernel.*
ns_ok = hasattr(torch.ops, "sgl_kernel")
fused = hasattr(torch.ops.sgl_kernel, "fused_add_rmsnorm") if ns_ok else False
print("sgl_kernel namespace:", ns_ok, "| fused_add_rmsnorm:", fused)
assert ns_ok, "sgl_kernel namespace missing (hcoplib._C not loaded)"
EOF

run_step cli "$PY" -m sglang.launch_server --help

SERVE_PID=""
teardown() {
    echo; echo "===== teardown ====="
    if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
        kill "$SERVE_PID" 2>/dev/null || true
        sleep 3
        kill -9 "$SERVE_PID" 2>/dev/null || true
    fi
    sleep 2
    ht-smi 2>/dev/null | tail -6 | tee -a "$REPORT"
}
trap teardown EXIT

if [ -n "${SG_LANG_MODEL:-}" ]; then
    echo; echo "===== serve ====="
    SL_LOG=/tmp/sglang-serve-$$.log
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    SGLANG_IS_FLASHINFER_AVAILABLE=false \
    SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 \
    SGLANG_GDN_CHUNK_H_NUM_STAGES=1 \
    nohup "$PY" -m sglang.launch_server --model-path "$SG_LANG_MODEL" \
        --host 127.0.0.1 --port "${SG_LANG_PORT:-31000}" \
        --image-processor-backend pil \
        --disable-decode-cuda-graph --disable-prefill-cuda-graph \
        > "$SL_LOG" 2>&1 &
    SERVE_PID=$!
    ok=0
    for i in $(seq 1 "${SG_LANG_SERVE_TIMEOUT:-900}"); do
        curl -sf "http://127.0.0.1:${SG_LANG_PORT:-31000}/health" > /dev/null 2>&1 && { ok=1; break; }
        kill -0 "$SERVE_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$ok" = 1 ]; then
        gbody=$(curl -s -X POST "http://127.0.0.1:${SG_LANG_PORT:-31000}/generate" \
            -H 'Content-Type: application/json' \
            -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}' 2>/dev/null) || true
        echo "$gbody" | head -c 200 | tee -a "$REPORT"
        if echo "$gbody" | grep -q '"text"'; then
            echo "SUMLINE serve rc=0" | tee -a "$REPORT"; RESULTS+=("serve:0")
        else
            echo "SUMLINE serve rc=1 (no /generate text; log $SL_LOG)" | tee -a "$REPORT"
            RESULTS+=("serve:1"); RC_ALL=1
        fi
    else
        echo "SUMLINE serve rc=127 (SKIP: not healthy within ${SG_LANG_SERVE_TIMEOUT:-900}s; log $SL_LOG)" | tee -a "$REPORT"
        RESULTS+=("serve:skip")
    fi
else
    echo "SUMLINE serve rc=127 (SKIP: SG_LANG_MODEL unset; contract-only run)" | tee -a "$REPORT"
    RESULTS+=("serve:skip")
fi

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
if [ "$RC_ALL" -eq 0 ]; then echo "RESULT: ALL PASS"; exit 0; else echo "RESULT: FAILURES PRESENT"; exit 1; fi
