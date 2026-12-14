# ============================================================================
#  lib/hw.sh — определение железа и выбор оптимального профиля
#  Стиль: чистый bash, без зависимостей. Пишет set-переменные наружу.
# ============================================================================

q4_hw_gpu_info() {
    # Печатает: NAME|VRAM_MB|COMPUTE_CAP|DRIVER  (или none|0|0.0|0)
    # Умеет NVIDIA (nvidia-smi) и AMD/любой Vulkan (sysfs + vulkaninfo).

    # --- NVIDIA ---
    if command -v nvidia-smi >/dev/null 2>&1; then
        local out
        out=$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version \
                --format=csv,noheader,nounits 2>/dev/null | head -1)
        if printf '%s' "$out" | grep -qE '[:,][[:space:]]*[0-9]'; then
            local name vram cc drv
            IFS=',' read -r name vram cc drv <<< "$out"
            name=$(printf '%s' "$name" | sed 's/^ *//;s/ *$//')
            vram=$(printf '%s' "$vram" | tr -dc '0-9');  [ -z "$vram" ] && vram=0
            cc=$(printf '%s'   "$cc"   | tr -dc '0-9.'); [ -z "$cc" ] && cc="8.9"
            drv=$(printf '%s'  "$drv"  | tr -dc '0-9.'); [ -z "$drv" ] && drv="0"
            echo "${name:-gpu}|${vram}|${cc}|${drv}"
            return 0
        fi
    fi

    # --- AMD (amdgpu через sysfs) ---
    local h
    for h in /sys/class/drm/card*/device/hwmon/hwmon*; do
        [ "$(cat "$h/name" 2>/dev/null)" = "amdgpu" ] || continue
        local dev vram=0 name="AMD GPU"
        dev="$(dirname "$(dirname "$h")")"
        # VRAM: в байтах, /1e6 -> MB как у nvidia-smi
        local v
        v=$(cat "$dev/mem_info_vram_total" 2>/dev/null)
        [ -n "$v" ] && vram=$(( v / 1048576 ))
        # точное имя модели из vulkaninfo, если он есть
        if command -v vulkaninfo >/dev/null 2>&1; then
            local n
            n=$(vulkaninfo --summary 2>/dev/null | grep -m1 'deviceName' | cut -d= -f2- | sed 's/^ *//')
            [ -n "$n" ] && name="$n"
        fi
        local drv; drv=$(cat "$dev/driver/module/version" 2>/dev/null)
        echo "${name}|${vram}|0.0|${drv:-0}"
        return 0
    done

    echo "none|0|0.0|0"; return 2
}

# Какой бэкенд использовать: cuda | vulkan | cpu
# auto = по факту наличия карты (NVIDIA приоритетнее).
q4_hw_detect_backend() {
    case "${Q4_BACKEND:-auto}" in
        cuda|vulkan|cpu) echo "$Q4_BACKEND"; return ;;
    esac
    if command -v nvidia-smi >/dev/null 2>&1 && \
       nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
        echo cuda; return
    fi
    if [ -d /sys/module/amdgpu ] && ls /dev/dri/renderD* >/dev/null 2>&1; then
        echo vulkan; return
    fi
    echo cpu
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

    # Бэкенд: cuda | vulkan | cpu — от него зависит и бинарь, и дефолты.
    Q4_DETECTED_BACKEND="$(q4_hw_detect_backend)"
    export Q4_DETECTED_BACKEND
    # VRAM из драйвера, если пользователь не вписал число вручную
    case "${Q4_GPU_VRAM_MB:-auto}" in
        auto|'') [ "$vram" -gt 0 ] && Q4_GPU_VRAM_MB="$vram" ;;
    esac
    export Q4_GPU_VRAM_MB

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
