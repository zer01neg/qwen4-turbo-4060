#!/usr/bin/env bash
# ============================================================================
#  fetch.sh — загрузка кванта
#  Важное про Qwen4: квант = ДВА файла (веса + engram), качать оба.
#  Под 8GB VRAM есть смысл только UD-IQ2_* / UD-Q2_K_XL / UD-IQ3_XXS.
#
#  Улучшения:
#   • докачка (-C -) — прерывание не убивает прогресс
#   • проверка размера после загрузки (усечённый файл = битый GGUF)
#   • параллельная загрузка двух шардов (быстрее)
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"

QUANT="${1:-$Q4_QUANT}"
REPO="${Q4_REPO}"
DST="$Q4_ROOT/models/$QUANT"
mkdir -p "$DST"
BASE="https://huggingface.co/${REPO}/resolve/main"

# Ожидаемые размеры в байтах (с HF API) — чтобы ловить обрывы
q4_expected_size() {
    python3 - "$REPO" "$1" <<'PY' 2>/dev/null || echo 0
import json, sys, urllib.request
repo, path = sys.argv[1], sys.argv[2]
url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
try:
    for e in json.loads(urllib.request.urlopen(url, timeout=40).read()):
        if e.get('path') == path:
            print(e.get('size', 0)); break
    else:
        print(0)
except Exception:
    print(0)
PY
}

case "$QUANT" in
    UD-IQ1_S|UD-IQ1_M|UD-IQ2_XXS|UD-IQ2_XS|UD-IQ2_S|UD-IQ2_M|UD-Q2_K_XL|UD-IQ3_XXS|UD-IQ3_S|UD-Q3_K_XL|UD-IQ4_XS|UD-IQ4_NL|UD-Q4_K_S|UD-Q4_K_M|UD-Q4_K_XL|UD-Q5_K_S|UD-Q5_K_M|UD-Q5_K_XL|UD-Q6_K|UD-Q6_K_XL|UD-Q8_K_XL)
        PATHS=(
          "${QUANT}/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
          "${QUANT}/Qwen4-35B-A3B-${QUANT}-00002-of-00002.gguf"
        ) ;;
    *) echo "Неизвестный квант: $QUANT"; echo "Доступно: UD-IQ2_M, UD-IQ3_XXS, UD-Q2_K_XL ..."; exit 1 ;;
esac

echo "[fetch] $QUANT -> $DST"

# Проверяем, что уже есть
NEED=()
for f in "${PATHS[@]}"; do
    out="$DST/$(basename "$f")"
    if [ -s "$out" ]; then
        want=$(q4_expected_size "$f")
        have=$(stat -c %s "$out" 2>/dev/null || echo 0)
        if [ "$want" -gt 0 ] && [ "$have" -lt "$want" ]; then
            echo "  ~ недокачан $(basename "$out") ($(( have/1048576 )) из $(( want/1048576 )) MiB)"
            NEED+=("$f")
        else
            echo "  ✓ уже есть: $(basename "$out") ($(numfmt --to=iec "$have" 2>/dev/null || echo $have))";
        fi
    else
        NEED+=("$f")
    fi
done

[ ${#NEED[@]} -eq 0 ] && { echo "[fetch] всё на месте. Проверь: ./q4 doctor"; exit 0; }

# Качаем параллельно — два шарда с разных соединений заметно быстрее
PIDS=()
for f in "${NEED[@]}"; do
    out="$DST/$(basename "$f")"
    echo "  ↓ $(basename "$f")"
    curl -L --fail --retry 5 --retry-delay 3 -C - -o "$out" "$BASE/$f" &
    PIDS+=($!)
done

FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
[ "$FAIL" = 1 ] && { echo "ОШИБКА: часть файлов не докачалась. Запусти ещё раз — докачает с места обрыва."; exit 1; }

# Финальная проверка размеров
echo "[fetch] проверяю целостность..."
for f in "${PATHS[@]}"; do
    out="$DST/$(basename "$f")"
    want=$(q4_expected_size "$f"); have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if [ "$want" -gt 0 ] && [ "$have" -ne "$want" ]; then
        echo "  ✗ $(basename "$out"): $have != $want — файл битый, перекачай"
        exit 1
    fi
    echo "  ✓ $(basename "$out")"
done

echo "[fetch] готово. Дальше: ./q4 build && ./q4 run"
