#!/usr/bin/env bash
# ============================================================================
#  install.sh — один шаг для переноса на твой ПК
#  Создаёт папку на Рабочем столе и настраивает всё под твоё железо.
# ============================================================================
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Находим Рабочий стол (русская и английская локаль)
DESK="${Q4_DESK:-}"
if [ -z "$DESK" ]; then
    for d in "$HOME/Desktop" "$HOME/Рабочий стол" "$HOME/Рабочий_стол"; do
        [ -d "$d" ] && DESK="$d" && break
    done
fi
if [ -z "$DESK" ]; then
    command -v xdg-user-dir >/dev/null 2>&1 && DESK=$(xdg-user-dir DESKTOP 2>/dev/null)
fi
[ -n "$DESK" ] && [ -d "$DESK" ] || { echo "Не нашёл Рабочий стол. Укажи вручную: Q4_DESK=/путь ./install.sh"; exit 1; }

DST="$DESK/qwen4-turbo-4060"
echo "Куда ставим: $DST"

if [ "$SRC" = "$DST" ]; then
    echo "Уже на месте."
else
    mkdir -p "$DST"
    # копируем всё, кроме собранных артефактов и модели
    rsync -a --exclude 'engine/build-*' --exclude 'models/*' \
          --exclude 'results/*.log' "$SRC"/ "$DST"/ 2>/dev/null \
      || cp -a "$SRC"/. "$DST"/
    echo "Скопировано."
fi

chmod +x "$DST/q4" 2>/dev/null || true
for f in "$DST"/scripts/*.sh "$DST"/patches/*.sh; do chmod +x "$f" 2>/dev/null || true; done

cd "$DST"
echo
echo "=== Диагностика ==="
./q4 doctor 2>&1 | head -25
echo
echo "Готово. Дальше:"
echo "  cd \"$DST\""
echo "  ./q4 fetch && ./q4 build && ./q4 run"
