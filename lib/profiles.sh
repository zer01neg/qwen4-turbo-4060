# ============================================================================
#  lib/profiles.sh — ПОЧЕМУ ИМЕННО ТАКИЕ ФЛАГИ
#
#  Каждый профиль — это готовый аргумент-вектор под RTX 4060 8GB + 32GB RAM.
#  Ключевая идея: Qwen4 — MoE, активных параметров всего ~3B. Значит скорость
#  decode упирается не в VRAM, а в ПРОПУСКНУЮ СПОСОБНОСТЬ DDR4, где лежат
#  «холодные» эксперты. Задача форка — держать в VRAM максимум «горячего»
#  (внимание, нормы, роутер, KV) и отдавать RAM минимум лишнего трафика.
# ============================================================================

# Утилита: удалить опцию (и её значение) из массива аргументов
q4_args_remove() {
    local target="$1"; shift
    local -a out=() skip=0 a
    for a in "$@"; do
        if [ "$skip" = 1 ]; then skip=0; continue; fi
        [ "$a" = "$target" ] && { skip=1; continue; }
        out+=("$a")
    done
    printf '%s\n' "${out[@]}"
}

# Проверка наличия MTP-головы в GGUF. Возвращает 1/0.
# Ищем тензор типа blk.N.nextn.* или nextn.eh_proj внутри файлов модели.
q4_model_has_mtp() {
    local first="${1:-}"
    [ -n "$first" ] && [ -f "$first" ] || { echo 0; return; }
    python3 - "$first" <<'PY'
import struct, sys
# Парсер заголовка GGUF (v2/v3). Читаем только метаданные и имена тензоров.
SZ = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
MARKERS = ('nextn', 'eh_proj', 'mtp_head', 'draft_head')
# архитектуры, которые сами по себе являются draft-головой (семейство DFlash)
DRAFT_ARCHS = ('dflash', 'dflash2', 'dspark', 'lilicorr')
try:
    with open(sys.argv[1], 'rb') as f:
        magic, ver, n_tensors, n_kv = struct.unpack('<IIQQ', f.read(24))
        if magic != 0x46554747 or ver not in (2, 3):
            print(0); sys.exit()
        arch = ''

        def rstr():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', 'ignore')

        for _ in range(n_kv):
            key = rstr()                              # ключ
            t = struct.unpack('<I', f.read(4))[0]     # тип значения
            if key == 'general.architecture' and t == 8:
                arch = rstr()
                continue
            if t == 8:                                # строка
                rstr()
            elif t == 9:                              # массив
                et = struct.unpack('<I', f.read(4))[0]
                cnt = struct.unpack('<Q', f.read(8))[0]
                for _ in range(cnt):
                    rstr() if et == 8 else f.read(SZ[et])
            else:
                f.read(SZ[t])

        has = 0
        for _ in range(n_tensors):
            name = rstr()
            if any(m in name.lower() for m in MARKERS):
                has = 1
            # пропускаем описание тензора: ndims, dims, type, offset
            nd = struct.unpack('<I', f.read(4))[0]
            f.read(8 * nd + 4 + 8)

        # отдельный файл-голова (dflash/mtp-*.gguf) — это уже draft
        if not has and arch in DRAFT_ARCHS:
            has = 1
        print(has)
except Exception:
    print(0)
PY
}

# Проверка: MoE ли модель (нужно для --moe-cache-mib и --n-cpu-moe).
q4_model_is_moe() {
    local first="${1:-}"
    [ -n "$first" ] && [ -f "$first" ] || return 1
    python3 - "$first" <<'PY'
import struct, sys
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
try:
    with open(sys.argv[1], 'rb') as f:
        magic, ver, n_tensors, n_kv = struct.unpack('<IIQQ', f.read(24))
        if magic != 0x46554747 or ver not in (2, 3):
            print(0); sys.exit()
        def rstr():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', 'ignore')
        expert_count = 0
        for _ in range(n_kv):
            key = rstr()
            t = struct.unpack('<I', f.read(4))[0]
            if key.endswith('.expert_count') and t in (4, 5):
                expert_count = struct.unpack('<I', f.read(4))[0]
                continue
            if t == 8: rstr()
            elif t == 9:
                et = struct.unpack('<I', f.read(4))[0]
                cnt = struct.unpack('<Q', f.read(8))[0]
                for _ in range(cnt): rstr() if et == 8 else f.read(SZ[et])
            else: f.read(SZ[t])
        print(1 if expert_count > 0 else 0)
except Exception:
    print(0)
PY
}

q4_profile_args() {
    local profile="$1" ctx="$2" n_cpu_moe="$3" par="$4"
    local A=()

    # --- база для всех профилей ---
    A+=( --host "$Q4_HOST" --port "$Q4_PORT" --api-key "$Q4_API_KEY" )
    A+=( --jinja )                          # обязателен: без него нет tool-calling и reasoning
    A+=( --threads "$Q4_THREADS" --threads-batch "$Q4_THREADS_BATCH" )
    A+=( --parallel "$par" --cont-batching )
    A+=( --flash-attn on )                  # FA обязателен для MoE-скорости и KV-экономии
    A+=( --cache-type-k q8_0 --cache-type-v q8_0 )
    A+=( --no-context-shift )                # ломает кеш; лучше явный сброс
    local ctx_fixed="$ctx"                    # контекст задаётся ровно один раз, в конце
    A+=( --ctx-checkpoints 8 )               # быстрая перемотка в длинном чате без пересчёта
    A+=( --cache-reuse 256 )                 # переиспользуем общий префикс между запросами
    A+=( --metrics --slots )                 # без --no-webui: встроенный UI удобен

    # --- engram (10.7GB таблица) читаем с диска по требованию ---
    A+=( --lazy-mode on )

    # --- MoE-раскладка: ОПТИМУМ, найденный 60+ замерами на этой машине ---
    # Полная картина (IQ2_M, ctx 16384, медианы, results/*.csv):
    #   baseline без всего                     48.6 tok/s
    #   --cpu-moe                              28.7  (ХУЖЕ baseline!)
    #   --cpu-moe + share 0.95                 28.6
    #   --cpu-moe + кэш 4096 + share 0.95      52.9  (ub 256)
    #   + MTP d2                               66.0
    #   + backend-sampling + ub 512 + thr 8    72.4
    #   + share 0 + ub 8                       78.2  <-- ЛУЧШИЙ
    # Ключевые открытия:
    # 1) MoE-кэш РАБОТАЕТ ВНУТРИ CUDA-ГРАФА при ubatch <= 8
    #    (в llama-moe-cache.cpp: static constexpr int64_t max_in_graph = 8).
    #    Тогда нет остановок графа и синхронизаций -> большой прирост.
    # 2) При ubatch <= 8 нужен share 0 (не 0.95): кэш успевает, а CPU-путь
    #    наоборот ломает граф. При больших ubatch всё наоборот.
    # 3) -t 8 (4 физ. ядра + HT) лучше, чем -t 11: на offload-MoE лишние
    #    потоки дерутся за FPU. -t 6 и -t 12 вообще падают.
    # 4) backend-sampling экономит CPU-время на сэмплинге.
    A+=( --cpu-moe )
    # Размер кэша зависит от контекста — иначе OOM (проверено):
    #   ctx 16k + кэш 4096  -> 75.0 tok/s, влезает
    #   ctx 32k + кэш 4096  -> OOM
    #   ctx 32k + кэш 3584  -> 73.8 tok/s  <-- оптимум для 32k
    #   ctx 32k + кэш 3072  -> 70.0
    #   ctx 32k + кэш 2560  -> 57.8 (кэш уже мал, эксперты чаще идут с CPU)
    #   ctx 64k + кэш 2048  -> 54.3
    local moe_cache="${Q4_MOE_CACHE:-auto}"
    if [ "$moe_cache" = "auto" ]; then
        if   [ "$ctx" -ge 49152 ]; then moe_cache=2048
        elif [ "$ctx" -ge 32768 ]; then moe_cache=3584
        else                            moe_cache=4096
        fi
    fi
    A+=( --moe-cache-mib "$moe_cache" )
    A+=( --moe-cache-cpu-share 0 )     # при ub<=8 это быстрее, чем 0.95
    A+=( --backend-sampling )
    A+=( --load-mode none )
    A+=( --n-gpu-layers 999 )

    # --- MTP: depth 2 ---
    if [ "$(q4_model_has_mtp "${Q4_MODEL_FIRST:-}")" = "1" ]; then
        A+=( --spec-type draft-mtp --spec-draft-n-max 2 )
        actual_mtp=1
    else
        actual_mtp=0
    fi

    # --- сэмплинг: официальные рекоменды Qwen для thinking-режима ---
    A+=( --temp "$Q4_TEMP" --top-p "$Q4_TOP_P" --top-k "$Q4_TOP_K" )
    A+=( --min-p "$Q4_MIN_P" --presence-penalty "$Q4_PRESENCE_PENALTY" )

    # --- сравнительно новые ручки ---
    # КРИТИЧНО: ubatch <= 8 включает MoE-кэш внутри CUDA-графа (max_in_graph=8)
    A+=( --ubatch-size "${Q4_UBATCH:-8}" )
    A+=( --batch-size 2048 )

    case "$profile" in
        speed)
            ctx_fixed="${ctx:-8192}"
            A=( $(q4_args_remove --spec-draft-n-max "${A[@]}") )
            A+=( --spec-draft-n-max 3 )      # агрессивнее draft -> выше риск на prose
            A=( $(q4_args_remove --ubatch-size "${A[@]}") )
            A+=( --ubatch-size 512 )
            ;;
        balanced)
            ctx_fixed="${ctx:-32768}"        # дефолт под 8GB+32GB: 32k, MTP depth 2, q8 KV
            ;;
        longctx)
            ctx_fixed="${ctx:-65536}"
                    A=( $(q4_args_remove --cache-type-k "${A[@]}") )
            A=( $(q4_args_remove --cache-type-v "${A[@]}") )
            A+=( --cache-type-k q4_0 --cache-type-v q4_0 )   # KV в 4 бита -> вдвое больше контекста
            A=( $(q4_args_remove --spec-type "${A[@]}") )
            A+=( --spec-type none )   # на длинном ctx MTP не окупается
            ;;
        agent)
            ctx_fixed="${ctx:-32768}"
            A+=( --reasoning-effort high )
            ;;
    esac

    # единственное место, где задаётся контекст
    A+=( --ctx-size "$ctx_fixed" )

    printf '%s\n' "${A[@]}"
}
