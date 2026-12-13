# ============================================================================
#  lib/hw.sh — определение железа и выбор оптимального профиля
#  Стиль: чистый bash, без зависимостей. Пишет set-переменные наружу.
# ============================================================================

q4_hw_gpu_info() {
    # Печатает: NAME|VRAM_MB|COMPUTE_CAP|DRIVER  (или none|0|0.0|0)
    command -v nvidia-smi >/dev/null 2>&1 || { echo "none|0|0.0|0"; return 1; }

    local out
    out=$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version \
            --format=csv,noheader,nounits 2>/dev/null | head -1)

    # Если строка не похожа на "GPU, 8188, 8.9, 550.54" — драйвер не работает
    if ! printf '%s' "$out" | grep -qE '[:,][[:space:]]*[0-9]'; then
        echo "none|0|0.0|0"; return 2
    fi

    local name vram cc drv
    IFS=',' read -r name vram cc drv <<< "$out"
    name=$(printf '%s' "$name" | sed 's/^ *//;s/ *$//')
    vram=$(printf '%s' "$vram" | tr -dc '0-9');  [ -z "$vram" ] && vram=0
    cc=$(printf '%s'   "$cc"   | tr -dc '0-9.'); [ -z "$cc" ] && cc="8.9"
    drv=$(printf '%s'  "$drv"  | tr -dc '0-9.'); [ -z "$drv" ] && drv="0"
    echo "${name:-gpu}|${vram}|${cc}|${drv}"
}

q4_hw_ram_mb() {
    awk '/MemTotal/{printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0
}

q4_hw_threads() {
    nproc 2>/dev/null || echo 1
}

# Определяет класс машины и выставляет профиль по умолчанию.
# Классы: s8_32 (8GB VRAM + 32GB RAM) — целевая машина
q4_hw_autotune() {
    local gpu vram cc driver ram threads
    IFS='|' read -r gpu vram cc driver <<< "$(q4_hw_gpu_info)"
    ram=$(q4_hw_ram_mb); threads=$(q4_hw_threads)

    # если драйвер не отдал данные — считаем, что VRAM достаточно (доверяем дефолту)
    case "$vram" in ''|*[!0-9]*) vram=0 ;; esac
    [ "$gpu" = "none" ] && gpu="нет (драйвер не отвечает)"

    Q4_DETECTED_GPU="$gpu"; Q4_DETECTED_VRAM="$vram"; Q4_DETECTED_CC="${cc:-8.9}"
    Q4_DETECTED_DRIVER="${driver:-0}"; Q4_DETECTED_RAM="$ram"; Q4_DETECTED_THREADS="$threads"

    if   [ "$vram" -ge 22000 ]; then Q4_AUTO_PROFILE="max_quality"
    elif [ "$vram" -ge 15000 ]; then Q4_AUTO_PROFILE="quality"
    elif [ "$vram" -ge 7000  ]; then Q4_AUTO_PROFILE="balanced"   # RTX 4060 8GB = наш случай
    elif [ "$vram" -gt 0     ]; then Q4_AUTO_PROFILE="lean"
    else                             Q4_AUTO_PROFILE="offline"    # VRAM неизвестен
    fi

    # ВАЖНО: НЕ переопределяем потоки автоматически.
    # Замерено: 8 потоков дают на 20-40% больше tok/s, чем 11/12, потому что
    # на offload-MoE потоки дерутся за FPU. Значение живёт в config/config.sh.
    # Если нужно переопределить на месте: Q4_THREADS_LOCK=1 ./q4 run

    export Q4_DETECTED_GPU Q4_DETECTED_VRAM Q4_DETECTED_CC Q4_DETECTED_DRIVER \
           Q4_DETECTED_RAM Q4_DETECTED_THREADS Q4_AUTO_PROFILE
}

q4_hw_report() {
    cat <<EOF
--- Железо ---
GPU      : ${Q4_DETECTED_GPU:-?} (${Q4_DETECTED_VRAM:-?} MB, cc ${Q4_DETECTED_CC:-?}, драйвер ${Q4_DETECTED_DRIVER:-?})
RAM      : ${Q4_DETECTED_RAM:-?} MB (~$((${Q4_DETECTED_RAM:-0}/1024)) GB)
CPU      : ${Q4_DETECTED_THREADS:-?} потоков
Профиль  : ${Q4_PROFILE:-?} (авто: ${Q4_AUTO_PROFILE:-?})
Квант    : ${Q4_QUANT:-?}
EOF
}
