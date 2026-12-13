#!/usr/bin/env bash
# ============================================================================
#  sweep.sh — поиск РЕАЛЬНОГО оптимума на твоём железе
#
#  Зачем: замеры показали, что MoE-кэш размером 2 GB медленнее, чем без него.
#  Причина: при промахе кэша эксперт надо загружать по PCIe, а это дорого.
#  Ручка --moe-cache-cpu-share говорит: “при промахе считать на CPU, не грузить”.
#  Этот скрипт перебирает варианты и выводит таблицу.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"
. "$Q4_ROOT/lib/profiles.sh"

BIN="$Q4_ROOT/bin/linux-cuda/llama-server"
[ -x "$BIN" ] || { echo "нет CUDA-сборки — ./q4 build"; exit 1; }

DIR="$Q4_ROOT/models/$Q4_QUANT"
FIRST=$(find "$DIR" -maxdepth 1 -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -1)
[ -n "$FIRST" ] || { echo "нет модели $Q4_QUANT"; exit 1; }
q4_hw_autotune >/dev/null 2>&1

OUT="$Q4_ROOT/results/sweep-$(date +%Y%m%d-%H%M).csv"
echo "вариант,tg_tok_s,pp_tok_s,vram_MiB" > "$OUT"
PORT=8160

try() {
    local label="$1"; shift
    local logf="$Q4_ROOT/results/sw-$label.log"
    pkill -9 -f "llama-server.*--port $PORT" 2>/dev/null; sleep 2
    for _ in $(seq 1 15); do
        f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "${f:-0}" -gt 5500 ] && break; sleep 1
    done

    Q4_NO_AUTOTUNE=0 "$BIN" -m "$FIRST" --port "$PORT" -c 16384 --no-warmup \
        -t "$Q4_THREADS" --jinja -ngl 999 -fa on \
        --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on "$@" > "$logf" 2>&1 &
    local pid=$!
    local ok=0
    for _ in $(seq 1 200); do
        grep -q "listening on" "$logf" 2>/dev/null && { ok=1; break; }
        kill -0 $pid 2>/dev/null || break; sleep 1
    done
    if [ "$ok" = 0 ]; then echo "  ✗ $label"; kill $pid 2>/dev/null; return; fi

    local r
    r=$(python3 - "$PORT" <<'PY'
import json,sys,time,urllib.request
url=f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
def call(p,n):
    b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}).encode()
    q=urllib.request.Request(url,data=b,headers={"Content-Type":"application/json"})
    t=time.time(); o=json.loads(urllib.request.urlopen(q,timeout=900).read())
    return o["usage"], time.time()-t
call("привет",4)
u1,t1=call("Нейросети это "*60,8); pp=u1["prompt_tokens"]/t1
_,t0=call("Назови пять цветов.",5)
u2,t2=call("Объясни подробно принцип работы MoE в нейросетях.",180)
tg=u2["completion_tokens"]/t2
print(f"{tg:.1f},{pp:.0f}")
PY
) || { kill $pid 2>/dev/null; return; }

    local vram
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 3

    echo "  $label: tg=$(echo $r|cut -d, -f1) tok/s, pp=$(echo $r|cut -d, -f2)"
    echo "$label,$r,${vram}" >> "$OUT"
    PORT=$((PORT+1))
}

echo "Перебор вариантов (3 повтора на вариант)..."
for spec in \
  "1_baseline_f16|--cpu-moe --cache-type-k f16 --cache-type-v f16" \
  "2_q8_off|--cpu-moe --cache-type-k q8_0 --cache-type-v q8_0" \
  "3_q8_lazy|--cpu-moe --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on" \
  "4_q8_lazy_ub512|--cpu-moe --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on -ub 512" \
  "5_q8_lazy_mtp1|--cpu-moe --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on --spec-type draft-mtp --spec-draft-n-max 1" \
  ; do
    label="${spec%%|*}"; args="${spec#*|}"
    try "$label" $args
    try "$label" $args
    try "$label" $args
done

echo
echo "=== ИТОГ: медиана по 3 прогонам ==="
python3 "$OUT" <<'PYEOF'
import csv, sys, statistics, collections
d = collections.defaultdict(list); pp = collections.defaultdict(list)
for row in csv.DictReader(open(sys.argv[1])):
    d[row['вариант']].append(float(row['tg_tok_s']))
    pp[row['вариант']].append(float(row['pp_tok_s']))
res = [(k, statistics.median(v), statistics.median(pp[k]), len(v)) for k, v in d.items()]
res.sort(key=lambda x: -x[1])
print(f"{'вариант':<20}{'tg tok/s':>10}{'pp tok/s':>10}{'n':>5}")
for k, t, p, n in res:
    print(f"{k:<20}{t:>10.1f}{p:>10.0f}{n:>5}")
base = [r for r in res if r[0].startswith('1_')]
if res and base:
    print(f"\nЛУЧШИЙ: {res[0][0]} = {res[0][1]:.1f} tok/s")
    print(f"Против baseline (f16, без всего): {base[0][1]:.1f} tok/s -> {(res[0][1]/base[0][1]-1)*100:+.0f}%")
PYEOF
echo
echo "CSV: $OUT"
