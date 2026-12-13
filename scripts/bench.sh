#!/usr/bin/env bash
# ============================================================================
#  bench.sh — честное сравнение конфигураций
#
#  ПОЧЕМУ ЧЕРЕЗ СЕРВЕР, А НЕ llama-bench:
#  llama-bench не знает части флагов Qwen4 (--moe-cache-mib, --lazy-mode),
#  поэтому мерить им именно наш случай нельзя — получишь не те цифры.
#  Зато сервер принимает всё, и меряется ровно то, что будет у тебя в работе.
#
#  Что важно: pp (prefill) упирается в GPU, tg (decode) — в полосу RAM.
#  Главный параметр — сколько горячих экспертов в VRAM.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"
. "$Q4_ROOT/lib/profiles.sh"
BIN=""
for c in "$Q4_ROOT/bin/linux-cuda" "$Q4_ROOT/bin/linux-cpu"; do
    [ -x "$c/llama-server" ] && BIN="$c/llama-server" && break
done
[ -n "$BIN" ] || { echo "нет llama-server — сначала ./q4 build"; exit 1; }

MODEL_DIR="$Q4_ROOT/models/$Q4_QUANT"
FIRST=$(find "$MODEL_DIR" -maxdepth 1 -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -1)
[ -n "$FIRST" ] || FIRST=$(find "$MODEL_DIR" -maxdepth 1 -name '*.gguf' ! -name 'mmproj*' 2>/dev/null | sort | head -1)
[ -n "$FIRST" ] || { echo "нет модели $Q4_QUANT — ./q4 fetch"; exit 1; }

OUT="$Q4_ROOT/results/bench-$(date +%Y%m%d-%H%M).csv"
echo "конфиг,prefill_tok_s,decode_tok_s,время_загрузки_с" > "$OUT"

q4_hw_autotune >/dev/null 2>&1
PORT=8123

measure() {
    local label="$1"; shift
    local extra=("$@")
    echo "▶ $label"

    local logf="$Q4_ROOT/results/bench-$label.log"
    # --moe-cache-mib работает только на GPU и только на MoE-моделях
    local -a extra=("$@")
    local moe_ok=1
    [ "$(q4_model_is_moe "$FIRST")" = "1" ] || moe_ok=0
    if ! "$BIN" --list-devices 2>/dev/null | grep -qi 'cuda\|vulkan\|metal'; then
        moe_ok=0   # CPU-сборка: MoE-кеш принципиально невозможен
    fi
    if [ "$moe_ok" = 0 ]; then
        local -a filtered=() skip=0 a
        for a in "${extra[@]}"; do
            if [ "$skip" = 1 ]; then skip=0; continue; fi
            [ "$a" = "--moe-cache-mib" ] && { skip=1; continue; }
            filtered+=("$a")
        done
        extra=("${filtered[@]}")
    fi
    "$BIN" -m "$FIRST" --port "$PORT" -c 4096 --no-warmup \
        -t "$Q4_THREADS" --jinja "${extra[@]}" > "$logf" 2>&1 &
    local pid=$!

    # ждём готовности (макс 180с — модель большая)
    local t0=$SECONDS
    for _ in $(seq 1 180); do
        grep -q "listening on" "$logf" 2>/dev/null && break
        kill -0 $pid 2>/dev/null || { echo "  ✗ упал, смотри $logf"; return 1; }
        sleep 1
    done
    local load_s=$(( SECONDS - t0 ))

    # замер: длинный промпт -> prefill, длинная генерация -> decode
    local res
    res=$(python3 - "$PORT" <<'PY'
import json, urllib.request, time, sys
port = sys.argv[1]
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def call(prompt, ntok):
    body = json.dumps({"messages":[{"role":"user","content":prompt}],
                       "max_tokens":ntok, "temperature":0}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type":"application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return r["usage"], time.time() - t

# prefill: большой промпт, 1 токен ответа
u1, t1 = call("Повтори слово 'тест'. " * 400, 8)
pp = u1["prompt_tokens"] / t1

# decode: короткий промпт, 128 токенов
u2, t2 = call("Напиши подробный список из 20 пунктов про нейросети.", 128)
tg = u2["completion_tokens"] / t2
print(f"{pp:.1f},{tg:.1f}")
PY
    ) || { kill $pid 2>/dev/null; return 1; }

    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    echo "  pp=${res%,*} tok/s  tg=${res#*,} tok/s  (загрузка ${load_s}s)"
    echo "$label,${res},${load_s}" >> "$OUT"
}

# кандидаты: сколько экспертов в RAM / сколько VRAM под кеш
for NCMOE in 40 28 24 20 16 12; do
    measure "ncmoe$NCMOE" --n-cpu-moe "$NCMOE" -ngl 999 -fa on \
        --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on
    PORT=$((PORT+1))
done

for CACHE in 1024 2048 3072; do
    measure "ncmoe20_cache$CACHE" --n-cpu-moe 20 --moe-cache-mib "$CACHE" -ngl 999 -fa on \
        --cache-type-k q8_0 --cache-type-v q8_0 --lazy-mode on
    PORT=$((PORT+1))
done

echo
echo "Результаты: $OUT"
column -s, -t "$OUT" 2>/dev/null || cat "$OUT"
