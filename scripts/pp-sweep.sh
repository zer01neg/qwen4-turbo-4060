#!/usr/bin/env bash
# ============================================================================
#  pp-sweep.sh — подобрать --ubatch-pp под свой контекст и MoE-кэш
#
#  Зачем: prefill упирается не в вычисления, а в ЧИСЛО ЗАПУСКОВ ГРАФА.
#  При -ub 8 на 1700 токенов движок строит ~200 графов и получает ~210 t/s.
#  При --ubatch-pp 512 — несколько штук и ~800 t/s.
#  Но большой ubatch резервирует большой compute-буфер в VRAM, а он отнимается
#  у MoE-кэша экспертов. На ctx 32k + кэш 3584 pp512 уже даёт CUDA OOM.
#  Этот скрипт находит максимум pp, который ещё влезает.
#
#  Использование:  ./scripts/pp-sweep.sh [CTX] [CACHE_MIB]
#  Пример:         ./scripts/pp-sweep.sh 32768 3072
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"; . "$Q4_ROOT/lib/hw.sh"; . "$Q4_ROOT/lib/plan.sh"; . "$Q4_ROOT/lib/profiles.sh"

CTX="${1:-32768}"
CACHE="${2:-auto}"
PORT=8144
BIN=""; for c in "$Q4_ROOT/bin/linux-cuda" "$Q4_ROOT/engine/build-cuda/bin"; do [ -x "$c/llama-server" ] && { BIN="$c"; break; }; done
[ -n "$BIN" ] || { echo "нет llama-server, сначала ./q4 build"; exit 1; }
MODEL=$(q4_model_files) || { echo "нет модели, сначала ./q4 fetch"; exit 1; }

if [ "$CACHE" = "auto" ]; then
    if   [ "$CTX" -ge 49152 ]; then CACHE=2048
    elif [ "$CTX" -ge 32768 ]; then CACHE=3072
    else CACHE=4096
    fi
fi

echo "ctx=$CTX  кэш=$CACHE  порт=$PORT"
printf "%-8s %-12s %-12s %s\n" "pp" "prefill" "decode" "VRAM"

for PP in 0 64 128 256 384 512 768 1024; do
    pkill -f "port $PORT" 2>/dev/null; sleep 3
    "$BIN/llama-server" -m "$MODEL" -c "$CTX" -ub "${Q4_UBATCH:-8}" -b 2048 \
        $( [ "$PP" != 0 ] && echo "--ubatch-pp $PP" ) \
        --cpu-moe --moe-cache-mib "$CACHE" --moe-cache-cpu-share "$( [ "$PP" != 0 ] && echo 0.95 || echo 0 )" \
        -t "${Q4_THREADS:-8}" -ngl 999 -fa on --host 127.0.0.1 --port $PORT --no-warmup \
        > /tmp/ppsweep_$PP.log 2>&1 &

    ok=0
    for _ in $(seq 1 90); do curl -s --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok && { ok=1; break; }; sleep 2; done
    if [ $ok = 0 ]; then printf "%-8s %s\n" "$PP" "OOM / не поднялся"; continue; fi

    R=$(python3 - "$PORT" <<'PY'
import json,urllib.request,sys
port=sys.argv[1]
# прогрев: pstate GPU стабилизируется только после нескольких запросов
for _ in range(3):
    b={"prompt":"Tell me about the ocean. ","n_predict":120,"temperature":0,"cache_prompt":False,"ignore_eos":True}
    r=urllib.request.Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    urllib.request.urlopen(r,timeout=900).read()
pre=open("/tmp/varied.txt").read()[:11000]
b={"prompt":pre,"n_predict":120,"temperature":0,"cache_prompt":False,"ignore_eos":True}
r=urllib.request.Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
t=json.load(urllib.request.urlopen(r,timeout=1800)).get("timings",{})
print(f"{t.get('prompt_per_second',0):.0f} t/s    {t.get('predicted_per_second',0):.1f} t/s")
PY
) 2>/dev/null
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)
    printf "%-8s %s  (%s)\n" "$PP" "${R:-ошибка}" "$VRAM"
done
pkill -f "port $PORT" 2>/dev/null
echo
echo "Бери наибольший pp, который влез и не просадил decode больше чем на ~5%."
