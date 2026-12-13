#!/usr/bin/env bash
# ============================================================================
#  tune.sh — подбор оптимума под ТВОЙ ПК
#  Методика найдена в обсуждениях llama.cpp: владелец точно такой же RTX 4060
#  получил 62.3 tok/s на Qwen4 с конфигом ниже. Главные идеи:
#   • --moe-cache-cpu-share 0.95 — при промахе считать на CPU, не тащить по PCIe
#   • --spec-draft-n-max 1 — на offload-MoE глубокий draft вредит
#   • --load-mode none — убирает mmap-накладные при смешанном размещении
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"

BIN="$Q4_ROOT/bin/linux-cuda/llama-server"
[ -x "$BIN" ] || { echo "нет CUDA-сборки"; exit 1; }
DIR="$Q4_ROOT/models/$Q4_QUANT"
FIRST=$(find "$DIR" -maxdepth 1 -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -1)
SECOND=$(find "$DIR" -maxdepth 1 -name '*-00002-of-*.gguf' 2>/dev/null | sort | head -1)
[ -n "$FIRST" ] || { echo "нет модели"; exit 1; }

CTX="${1:-16384}"
REPS="${2:-5}"
OUT="$Q4_ROOT/results/tune-$(date +%Y%m%d-%H%M).csv"
echo "вариант,tg_медиана,tg_все,ctx,cache_mib" > "$OUT"
PORT=8180

# Один сервер = N замеров (загрузка модели занимает ~20с, не тратим её зря)
one() {
    local label="$1" cache="2" ctx="3"; shift 3
    pkill -9 -f "llama-server.*--port $PORT" 2>/dev/null; sleep 3
    for _ in $(seq 1 20); do
        local f; f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "${f:-0}" -gt 5500 ] && break; sleep 1
    done

    Q4_NO_AUTOTUNE=0 "$BIN" -m "$FIRST" ${SECOND:+--ple "$SECOND"} \
        --port "$PORT" -c "$ctx" -ngl 99 -fa on \
        -ctk q8_0 -ctv q8_0 --lazy-mode on --load-mode none \
        --no-warmup --jinja --host 127.0.0.1 "$@" > /tmp/tune-$label.log 2>&1 &
    local PID=$!

    local ok=0
    for _ in $(seq 1 120); do
        grep -q "listening on" /tmp/tune-$label.log 2>/dev/null && { ok=1; break; }
        kill -0 $PID 2>/dev/null || break; sleep 1
    done
    if [ "$ok" = 0 ]; then
        echo "  $label: OOM/FAIL"
        kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; return
    fi

    local vals=()
    for _ in $(seq 1 "$REPS"); do
        local v
        v=$(python3 - "$PORT" <<'PY' 2>/dev/null
import json,sys,time,urllib.request
url=f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
def call(p,n):
    b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}).encode()
    q=urllib.request.Request(url,data=b,headers={"Content-Type":"application/json"})
    t=time.time(); o=json.loads(urllib.request.urlopen(q,timeout=900).read())
    return o["usage"]["completion_tokens"], time.time()-t
call("привет",4)           # прогрев
n,t=call("Объясни подробно принцип работы Mixture of Experts в нейросетях.",200)
print(f"{n/t:.1f}")
PY
)
        [ -n "$v" ] && vals+=("$v")
    done

    kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 3
    if [ ${#vals[@]} -eq 0 ]; then echo "  $label: нет данных"; return; fi

    local med
    med=$(printf '%s\n' "${vals[@]}" | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
    printf '  %-18s %6s tok/s   [%s]\n' "$label" "$med" "${vals[*]}"
    echo "$label,$med,\"${vals[*]}\",$ctx,$cache" >> "$OUT"
    PORT=$((PORT+1))
}

echo "Подбор: ctx=$CTX, повторов на вариант=$REPS"
echo

# --- серия 1: размер MoE-кэша (все с проверенным cpu-share + MTP depth 1) ---
for C in 0 2048 3072 3584 4096 4608 5120; do
    if [ "$C" = 0 ]; then
        one "cache0" 0 "$CTX" -cmoe --moe-cache-cpu-share 0.95 --spec-type draft-mtp --spec-draft-n-max 1
    else
        one "cache$C" "$C" "$CTX" -cmoe --moe-cache-mib "$C" --moe-cache-cpu-share 0.95 --spec-type draft-mtp --spec-draft-n-max 1
    fi
done

echo
echo "=== ИТОГ ==="
python3 "$OUT" <<'PY'
import csv,sys
rows=[r for r in csv.DictReader(open(sys.argv[1]))]
rows.sort(key=lambda r: -float(r['tg_медиана']))
print(f"{'вариант':<14}{'tok/s':>9}")
for r in rows: print(f"{r['вариант']:<14}{float(r['tg_медиана']):>9.1f}")
if rows:
    print(f"\n★ ЛУЧШИЙ: {rows[0]['вариант']} = {rows[0]['tg_медиана']} tok/s (ctx {rows[0]['ctx']})")
PY
echo "CSV: $OUT"