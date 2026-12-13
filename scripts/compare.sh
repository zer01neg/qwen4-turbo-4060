#!/usr/bin/env bash
# ============================================================================
#  compare.sh — ГЛАВНОЕ: дефолт vs форк, на одном железе и одном кванте
#
#  Запуск конфигураций:
#    baseline  — как запустил бы обычный пользователь llama.cpp:
#                всё на GPU как влезет, f16 KV, без MoE-кэша, без MTP,
#                без --lazy-mode, без точного n-cpu-moe
#    turbo     — то, что даёт этот форк
#
#  Меряется то, что чувствует пользователь:
#    pp  — скорость чтения промпта (prefill)
#    tg  — скорость генерации (decode) — вот тут разница
#    ttft — время до первого токена
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"
. "$Q4_ROOT/lib/plan.sh"
. "$Q4_ROOT/lib/profiles.sh"

BIN="$Q4_ROOT/bin/linux-cuda/llama-server"
[ -x "$BIN" ] || { echo "нет CUDA-сборки — ./q4 build"; exit 1; }

DIR="$Q4_ROOT/models/$Q4_QUANT"
FIRST=$(find "$DIR" -maxdepth 1 -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -1)
[ -n "$FIRST" ] || { echo "нет модели $Q4_QUANT — ./q4 fetch"; exit 1; }

q4_hw_autotune >/dev/null 2>&1
TOTAL=$(q4_mib_of "$DIR"); ENGRAM=$(q4_engram_mib_of "$DIR")
q4_plan_compute "$Q4_DETECTED_VRAM" "$Q4_DETECTED_RAM" 32768 "$TOTAL" "$ENGRAM"
AUTO_NCMOE=$(q4_plan_n_cpu_moe $(( TOTAL - ENGRAM )) "$Q4_PLAN_GPU_MOE")

OUT="$Q4_ROOT/results/compare-$(date +%Y%m%d-%H%M).csv"
echo "конфиг,pp_tok_s,tg_tok_s,ttft_s,загрузка_с,vram_pik_MiB" > "$OUT"
PORT=8140

# Чистим зависшие серверы от прошлых прогонов — иначе порт занят и всё падает
q4_kill_servers() {
    pkill -9 -f "llama-server.*--port $1" 2>/dev/null || true
    sleep 3
}

q4_measure() {
    local label="$1"; shift
    local logf="$Q4_ROOT/results/cmp-$label.log"
    echo "▶ $label"

    q4_kill_servers "$PORT"
    # ждём, пока VRAM освободится (драйвер не сразу возвращает память)
    for _ in $(seq 1 20); do
        local free
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
        [ "${free:-0}" -gt 5000 ] && break
        sleep 1
    done

    # AUTOTUNE=0 — отключить вшитый тюнер (для честного baseline)
    Q4_NO_AUTOTUNE="${AUTOTUNE:-1}" \
    "$BIN" -m "$FIRST" --port "$PORT" -c 32768 --no-warmup \
        -t "$Q4_THREADS" --jinja "$@" > "$logf" 2>&1 &
    local pid=$!

    local t0=$SECONDS ok=0
    for _ in $(seq 1 400); do
        grep -q "listening on" "$logf" 2>/dev/null && { ok=1; break; }
        kill -0 $pid 2>/dev/null || break
        sleep 1
    done
    local load_s=$(( SECONDS - t0 ))
    if [ "$ok" = 0 ]; then
        echo "  ✗ не запустился (смотри $logf)"; kill $pid 2>/dev/null; return 1
    fi

    local res
    res=$(python3 - "$PORT" <<'PY'
import json, sys, time, urllib.request
port = sys.argv[1]
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def call(prompt, ntok):
    body = json.dumps({"messages":[{"role":"user","content":prompt}],
                       "max_tokens":ntok, "temperature":0}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type":"application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return r["usage"], time.time() - t

# прогрев (первый запрос всегда медленнее: аллокации, кэши)
call("привет", 4)

# prefill: длинный промпт, мало генерации
u1, t1 = call("Опиши нейросети. " * 250, 8)
pp = u1["prompt_tokens"] / t1

# decode: короткий промпт, длинная генерация (замер tg)
u2, t2 = call("Подробно объясни, как работает Mixture of Experts, на 200 слов.", 200)
tg = u2["completion_tokens"] / t2

# ttft: время до первого токена (по стримингу)
body = json.dumps({"messages":[{"role":"user","content":"Назови три цвета"}],
                   "max_tokens":8, "stream":True}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type":"application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=300) as r:
    for line in r:
        if line.strip().startswith(b'data:') and b'content' in line:
            break
ttft = time.time() - t0

print(f"{pp:.1f},{tg:.1f},{ttft:.2f}")
PY
    ) || { echo "  ✗ не удалось замерить"; kill $pid 2>/dev/null; return 1; }

    local vram
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 4

    echo "  pp=${res%%,*}  tg=$(echo $res | cut -d, -f2) tok/s  ttft=$(echo $res | cut -d, -f3)s  загрузка ${load_s}s  VRAM ${vram} MiB"
    echo "$label,$res,${load_s},${vram}" >> "$OUT"
    PORT=$((PORT+1))
}

# --- BASELINE: дефолтный llama.cpp, БЕЗ автотюнера и без наших знаний ---
echo
echo "=== BASELINE (как дефолтный llama.cpp) ==="
AUTOTUNE=0 q4_measure baseline -ngl 999 -fa on \
    --cpu-moe \
    --cache-type-k f16 --cache-type-v f16

# --- TURBO: автотюнер + все знания форка ---
echo
echo "=== TURBO (форк) ==="
AUTOTUNE=1 q4_measure turbo -ngl 999 -fa on \
    --cpu-moe \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --lazy-mode on

# --- MTP отдельно, чтобы видеть его вклад ---
if [ "$(q4_model_has_mtp "$FIRST")" = 1 ]; then
    echo
echo "=== TURBO + MTP ==="
    AUTOTUNE=1 q4_measure turbo_mtp -ngl 999 -fa on \
        --cpu-moe \
        --cache-type-k q8_0 --cache-type-v q8_0 \
        --lazy-mode on \
        --spec-type draft-mtp --spec-draft-n-max 2
fi

echo
echo "=== ИТОГ ==="
column -s, -t "$OUT" 2>/dev/null || cat "$OUT"
echo
echo "CSV: $OUT"
