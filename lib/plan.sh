# ============================================================================
#  lib/plan.sh — планировщик памяти
#  Считает, сколько экспертов MoE держать в VRAM, сколько в RAM, где живёт
#  engram-таблица и какой реальный потолок контекста. Формулы — из архитектуры
#  Qwen4: 40 слоёв, 2 KV-головы, head_dim 256, и размеров шардов UD-IQ2_M.
# ============================================================================

q4_mib_of() { find "$1" -name '*.gguf' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{printf "%d", s/1048576}'; }
q4_engram_mib_of() { find "$1" -name '*-00002-of-*.gguf' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{printf "%d", s/1048576}'; }

# KV-кэш на токен (байт).
#
# ВАЖНО: KV-кэш есть только у слоёв ПОЛНОГО ВНИМАНИЯ, а не у всех.
# У Qwen4-35B-A3B из 41 слоя только 11 имеют KV-кэш (индексы 3,7,11,15,19,23,
# 27,31,35,39,40 — те, где attention.recurrent_layers=false). Остальные 30 —
# рекуррентные (SSM): у них состояние фиксированного размера, от длины
# контекста оно НЕ зависит.
#
# Раньше здесь стояло 40 слоёв -> цифры по KV были завышены в 3.6 раза,
# и планировщик зря урезал контекст.
Q4_KV_ATTN_LAYERS=11     # слоёв с полным вниманием (переопределяется из GGUF)
q4_kv_bytes_per_tok() {
    local dtype=${1:-q8_0}
    # 11 слоёв * 2 KV-головы * (256 key_len + 256 value_len)
    local base=$(( Q4_KV_ATTN_LAYERS * 2 * 512 ))   # элементов на токен
    case "$dtype" in
        f16)   echo $(( base * 2 )) ;;
        q8_0)  echo $(( base * 33 / 32 )) ;;    # 32 значения + 1 scale (fp16) на 32
        q4_0)  echo $(( base * 18 / 32 )) ;;
        *)     echo $(( base * 2 )) ;;
    esac
}

# q4_plan_compute VRAM_MB RAM_MB CTX WANTED TOTAL_MIB ENGRAM_MIB
q4_plan_compute() {
    local vram=$1 ram=$2 ctx=$3 total=$4 engram=$5
    local headroom=$(( vram * 10 / 100 ))        # 10% на CUDA-граф, фрагментацию, UI
    local usable=$(( vram - headroom ))

    # --- где живёт engram (per_layer_token_embd) ---
    local engram_in_vram=0
    if [ $(( engram + 1500 )) -lt "$usable" ]; then engram_in_vram=1; fi

    # --- не-экспертная часть: внимание/нормы/роутер/эмбеддинги ---
    # из реального профиля IQ2_M: total 25745, engram 10732 -> non_moe 15013,
    # из них эксперты ~ 11.9G, внимание+прочее ~ 3.1G (12%) -> берём 15% запаса
    local non_moe=$(( total - engram ))
    local attn_est=$(( non_moe * 15 / 100 ))
    local moe_all=$(( non_moe - attn_est ))

    local budget=$(( usable - attn_est ))
    [ $engram_in_vram -eq 1 ] && budget=$(( budget - engram ))

    # --- сколько экспертных весов влезает в VRAM ---
    # ВАЖНО: KV-кэш — это обязательная плата за контекст, его нельзя
    # вытеснять экспертами. Сначала резервируем KV под желаемый контекст,
    # остаток VRAM отдаём экспертам. Иначе получаем ctx=2048 — бесполезно.
    local want_ctx=${3:-32768}
    local kvpt; kvpt=$(q4_kv_bytes_per_tok q8_0)
    local kv_need_mib=$(( want_ctx * kvpt / 1048576 ))

    local gpu_moe=$(( budget - kv_need_mib ))
    if [ $gpu_moe -lt 0 ]; then
        # VRAM не хватает даже на KV — ужимаем контекст до реально возможного
        gpu_moe=0
        kv_need_mib=$budget
        want_ctx=$(( kv_need_mib * 1048576 / kvpt ))
        [ $want_ctx -lt 2048 ] && want_ctx=2048
    fi
    [ $gpu_moe -gt $moe_all ] && gpu_moe=$moe_all
    local ram_moe=$(( moe_all - gpu_moe ))
    [ $ram_moe -lt 0 ] && ram_moe=0

    # --- проверка: потолок контекста при таком резерве ---
    local kv_budget=$(( budget - gpu_moe ))
    [ $kv_budget -lt 0 ] && kv_budget=0
    local ctx_ceiling=$(( kv_budget * 1048576 / kvpt ))
    [ $ctx_ceiling -lt 2048 ] && ctx_ceiling=2048

    Q4_PLAN_VRAM=$vram
    Q4_PLAN_USABLE=$usable
    Q4_PLAN_ATTN=$attn_est
    Q4_PLAN_GPU_MOE=$gpu_moe
    Q4_PLAN_RAM_MOE=$ram_moe
    Q4_PLAN_ENGRAM_IN_VRAM=$engram_in_vram
    Q4_PLAN_CTX_MAX=$ctx_ceiling
    Q4_PLAN_KV_PER_TOK=$kvpt
    export Q4_PLAN_VRAM Q4_PLAN_USABLE Q4_PLAN_ATTN Q4_PLAN_GPU_MOE Q4_PLAN_RAM_MOE \
           Q4_PLAN_ENGRAM_IN_VRAM Q4_PLAN_CTX_MAX Q4_PLAN_KV_PER_TOK
}

# Сколько слоёв MoE оставить в CPU. --n-cpu-moe N оставляет экспертов первых N слоёв в RAM
q4_plan_n_cpu_moe() {
    local moe_all=${1:-12000} gpu=${2:-7000}
    # VRAM неизвестен/нет или модель без MoE -> ничего не выносим в CPU
    [ "${moe_all:-0}" -le 0 ] && { echo 0; return; }
    [ "${gpu:-0}" -le 0 ] && { echo 0; return; }
    local ratio=$(( (moe_all - gpu) * 100 / moe_all ))
    [ "$ratio" -lt 0 ] && ratio=0
    local n=$(( 40 * ratio / 100 ))
    [ "$n" -gt 40 ] && n=40
    [ "$n" -lt 0 ] && n=0
    echo "$n"
}

q4_plan_report() {
    cat <<EOF
--- План памяти ---------------------------------------------
VRAM всего            : ${Q4_PLAN_VRAM:-?} MB (полезно ~${Q4_PLAN_USABLE:-?})
Внимание+нормы на GPU : ${Q4_PLAN_ATTN:-?} MB (всегда на GPU)
MoE эксперты в VRAM   : ${Q4_PLAN_GPU_MOE:-?} MB
MoE эксперты в RAM    : ${Q4_PLAN_RAM_MOE:-?} MB
Engram                : $([ "${Q4_PLAN_ENGRAM_IN_VRAM:-0}" = 1 ] && echo "VRAM" || echo "CPU/SSD (mmap + --lazy-mode on)")
KV-кэш                : $(( ${Q4_PLAN_KV_PER_TOK:-0} / 1024 )) KB/токен @ q8_0
Потолок контекста     : ~${Q4_PLAN_CTX_MAX:-0} токенов
-------------------------------------------------------------
EOF
}
