#!/usr/bin/env bash
# ============================================================================
#  matrix.sh — финальная проверка 4 комбинаций без двойного резерва VRAM
#  Ключевой вывод из замеров: НЕЛЬЗЯ одновременно --cpu-moe и MoE-кэш,
#  и НЕЛЬЗЯ auto-MTP + --n-cpu-moe: два резерва складываются -> OOM.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$Q4_ROOT/bin/linux-cuda/llama-server"
M="$Q4_ROOT/models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
P="$Q4_ROOT/models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf"
OUT="$Q4_ROOT/results/matrix.csv"
echo "вариант,tok_s" > "$OUT"
PORT=8210

t() {
    local label="$1"; shift
    pkill -9 -f "llama-server.*--port $PORT" 2>/dev/null; sleep 3
    for _ in $(seq 1 20); do
        f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "${f:-0}" -gt 5500 ] && break; sleep 1
    done

    # Q4_NO_AUTOTUNE=1 везде: исключаем двойные резервы, всё задаём явно
    Q4_NO_AUTOTUNE=1 "$BIN" -m "$M" --ple "$P" --port $PORT \
        -ngl 999 -fa on -ctk q8_0 -ctv q8_0 \
        --lazy-mode on --load-mode none --no-warmup --jinja "$@" \
        > "/tmp/mx-$label.log" 2>&1 &
    local PID=$!
    local ok=0
    for _ in $(seq 1 100); do grep -q "listening on" "/tmp/mx-$label.log" 2>/dev/null && { ok=1; break; }; sleep 1; done

    if [ "$ok" = 0 ]; then
        echo "  $label: OOM"
        kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; return
    fi

    local v
    v=$(python3 - "$PORT" <<'PY' 2>/dev/null
import json,sys,time,urllib.request
url=f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
def c(p,n):
    b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}).encode()
    r=urllib.request.Request(url,data=b,headers={"Content-Type":"application/json"})
    t=time.time(); o=json.loads(urllib.request.urlopen(r,timeout=900).read()); return o["usage"],time.time()-t
c("привет",4)
vals=[]
for _ in range(3):
    u,dt=c("Объясни подробно, как работает MoE в нейросетях.",200)
    vals.append(u["completion_tokens"]/dt)
print(round(max(vals),1))
PY
)
    kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 4
    echo "  $label: ${v:-FAIL} tok/s"
    [ -n "$v" ] && echo "$label,$v" >> "$OUT"
    PORT=$((PORT+1))
}

export Q4_NO_AUTOTUNE=1
# ПРОВЕРКА НАДЁЖНОСТИ лидера: 5 прогонов подряд
B0="--cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling -t 8 -tb 8 -b 2048"
t "R1" $B0 -ub 4
t "R2" $B0 -ub 4
t "R3" $B0 -ub 4
t "R4" $B0 -ub 8
t "R5" $B0 -ub 8
t "R6" $B0 -ub 8
# и ближайший конкурент для сравнения
B1="--cpu-moe --moe-cache-mib 4096 --moe-cache-cpu-share 0.95 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling -t 8 -tb 8 -b 2048"
t "S1_share95_ub512" $B1 -ub 512
t "S2_share95_ub512" $B1 -ub 512
t "S3_share95_ub512" $B1 -ub 512

# Ищем флаг лаунчера, убивающий скорость (73.8 в матрице vs 57.8 в лаунчере)
B="--cpu-moe --moe-cache-mib 3584 --moe-cache-cpu-share 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling -t 8 -tb 8 -b 2048 -ub 8 -c 32768"
t "l0_clean"     $B
t "l1_ctxcp"     $B --ctx-checkpoints 8
t "l2_reuse"     $B --cache-reuse 256
t "l3_noshift"   $B --no-context-shift
t "l4_metrics"   $B --metrics --slots
t "l5_par1"      $B --parallel 1
t "l6_all"       $B --ctx-checkpoints 8 --cache-reuse 256 --no-context-shift --metrics --slots --parallel 1

# Ищем, какой флаг лаунчера убивает скорость (матрица 73.8 vs лаунчер 57.8)
B="--cpu-moe --moe-cache-mib 3584 --moe-cache-cpu-share 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling -t 8 -tb 8 -b 2048 -ub 8 -c 32768"
t "l0_clean"     $B
t "l1_ctxcp"     $B --ctx-checkpoints 8
t "l2_reuse"     $B --cache-reuse 256
t "l3_noshift"   $B --no-context-shift
t "l4_metrics"   $B --metrics --slots
t "l5_parallel1" $B --parallel 1
t "l7_all"       $B --ctx-checkpoints 8 --cache-reuse 256 --no-context-shift --metrics --slots --parallel 1 --jinja

echo
echo "=== ИТОГ ==="
sort -t, -k2 -rn "$OUT" | head -10 | column -s, -t
