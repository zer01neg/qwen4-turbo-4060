#!/usr/bin/env bash
# ============================================================================
#  panic.sh — АВАРИЙНЫЙ СТОП: убить всё, что я запустил
#
#  Зачем: тесты поднимают llama-server, который греет карту. Если надо
#  срочно вс„ остановить (стало шумно, страшно, надо отдать карту) —
#  одна кнопка вместо поиска PID по ps.
#
#  Что убивает:
#    - llama-server (любой: CUDA, Vulkan, из любой папки)
#    - llama-cli и прочие бинарники проекта
#    - мои бенчмарки и скрипты из этой папки
#
#  Чего НЕ трогает: Unsloth Studio, Xorg, браузер, твои приложения.
#
#  Использование:
#     ./panic.sh           убить всё
#     ./panic.sh status    только показать, что запущено
#
#  Можно закрепить в доке/на панели или повесить на горячую клавишу.
# ============================================================================
set -uo pipefail

Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# что считаем «своим» — по имени процесса
PATTERNS=(
    "llama-server"
    "llama-cli"
    "llama-bench"
    "llama-perplexity"
    "llama-embedding"
    "gpu-burn"
    "glxgears"
)

list_procs() {
    local p
    for p in "${PATTERNS[@]}"; do
        pgrep -af "$p" 2>/dev/null | grep -v "panic.sh" | grep -v pgrep
    done | grep -v '^$'
}

count=
count=$(list_procs | wc -l)

if [ "${1:-}" = "status" ]; then
    if [ "$count" -eq 0 ]; then
        echo "[ok] ничего не запущено"
    else
        echo "Запущено процессов: $count"
        list_procs
    fi
    exit 0
fi

if [ "$count" -eq 0 ]; then
    echo "[ok] нечего останавливать — процессов нет"
else
    echo "Останавливаю $count процесс(ов):"
    list_procs | sed 's/^/  /'

    # сначала мягко: SIGTERM, чтобы сервер успел освободить VRAM
    for p in "${PATTERNS[@]}"; do pkill -TERM -f "$p" 2>/dev/null; done
    sleep 3

    # кто не умер — добиваем
    left=$(list_procs | wc -l)
    if [ "$left" -gt 0 ]; then
        echo "  добиваю $left упрямых (SIGKILL)"
        for p in "${PATTERNS[@]}"; do pkill -9 -f "$p" 2>/dev/null; done
        sleep 1
    fi
fi

# --- отчёт по видеокарте ---
noch() { cat "$1" 2>/dev/null || echo 0; }
HW=""
for h in /sys/class/drm/card*/device/hwmon/hwmon*; do
    [ "$(cat "$h/name" 2>/dev/null)" = "amdgpu" ] && { HW="$h"; break; }
done

if [ -n "$HW" ]; then
    P=$(( $(noch "$HW/power1_average") / 1000000 ))
    T=$(( $(noch "$HW/temp1_input") / 1000 ))
    TJ=$(( $(noch "$HW/temp2_input") / 1000 ))
    FAN=$(noch "$HW/fan1_input")
    echo
    echo "Видеокарта: ${P}W, ${T}°C (junction ${TJ}°C), вентилятор ${FAN} об/мин"
    [ "$P" -le 40 ] && echo "  [ok] карта в холостом ходу" || echo "  [!] питание ещё высокое — подожди пару секунд и повтори ./panic.sh status"
else
    # NVIDIA
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,power.draw,temperature.gpu --format=csv,noheader 2>/dev/null | sed 's/^/Видеокарта: /'
    fi
fi

remaining=$(list_procs | wc -l)
if [ "$remaining" -eq 0 ]; then
    echo
    echo "[ok] всё остановлено"
else
    echo
    echo "[!] осталось $remaining — возможно, нужен root: sudo ./panic.sh"
fi
