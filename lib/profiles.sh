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
    A+=( --host "$Q4_HOST" --port "$Q4_PORT" )
    # ключ только если он явно задан: на петле авторизация не нужна,
    # а лишний --api-key ломает подключение из Studio (401)
    [ -n "${Q4_API_KEY:-}" ] && A+=( --api-key "$Q4_API_KEY" )
    # имя модели в /v1/models: по нему Studio находит модель в провайдере
    [ -n "${Q4_ALIAS:-}" ] && A+=( --alias "$Q4_ALIAS" )
    A+=( --jinja )                          # обязателен: без него нет tool-calling и reasoning
    A+=( --threads "$Q4_THREADS" --threads-batch "$Q4_THREADS_BATCH" )
    A+=( --parallel "$par" --cont-batching )
    A+=( --flash-attn on )                  # FA обязателен для MoE-скорости и KV-экономии
    A+=( --no-context-shift )                # ломает кеш; лучше явный сброс

    # Реальный контекст нужен ДО выбора KV и MoE-кэша, иначе они считаются
    # от пустого значения. Здесь та же логика дефолтов, что и в case ниже;
    # сам case её потом только уточняет (там те же числа).
    local ctx_fixed="$ctx"                    # контекст задаётся ровно один раз, в конце
    # Дефолтный контекст зависит от объёма VRAM, потому что на RX 6800
    # потолок жёсткий: замерено на IQ2_M с ВСЕМИ экспертами на GPU:
    #   ctx 16384  -> 60.7 tok/s   VRAM 16078
    #   ctx 19456  -> 61.1 tok/s   VRAM 16153   <-- последний "быстрый"
    #   ctx 20480  -> 41.3 tok/s   VRAM 16029   <-- уже выплёскивается
    #   ctx 24576  -> 41.4 tok/s
    #   ctx 32768 (q8 KV) -> 40.6
    # С 4-битным KV тот же 32k работает нормально:
    #   ctx 32768 (q4 KV) -> 57.6 tok/s   VRAM 16055
    #   ctx 49152 (q4 KV) -> 39.3         <-- опять выплеснулось
    # Поэтому на 16 GB: 32k + q4_0 KV = лучший компромисс.
    local vram_ctx="${Q4_DETECTED_VRAM:-8188}"
    if [ "$vram_ctx" -ge 15000 ]; then
        local ctx_big="${Q4_CTX_16G:-32768}"
        case "$profile" in
            speed)   ctx_fixed="${ctx:-8192}"        ;;
            longctx) ctx_fixed="${ctx:-49152}"       ;;
            studio)  ctx_fixed="${ctx:-$ctx_big}"    ;;
            *)       ctx_fixed="${ctx:-$ctx_big}"    ;;
        esac
    else
        case "$profile" in
            speed)    ctx_fixed="${ctx:-8192}"   ;;
            longctx)  ctx_fixed="${ctx:-65536}"  ;;
            studio)   ctx_fixed="${ctx:-32768}"  ;;
            *)        ctx_fixed="${ctx:-32768}"  ;;
        esac
    fi

    # KV-тип: от длины контекста зависит напрямую.
    # Цена KV у этой модели низкая (KV-кэш только у 11 слоёв из 41):
    #   q8_0: 11.3 KiB/токен -> 32k = 363 MiB, 128k = 1452 MiB
    #   q4_0:  6.2 KiB/токен -> 32k = 198 MiB, 128k =  792 MiB
    # На 8 GB до 64k хватает q8_0; выше — ужимаем.
    # На 16 GB порог другой: VRAM забит экспертами почти под край, поэтому
    # 32k с q8_0 там уже не влезает (40.6 tok/s), а с q4_0 — влезает (57.6).
    local kv_thresh=98304
    [ "$vram_ctx" -ge 15000 ] && kv_thresh=16384
    if [ "$ctx_fixed" -ge "$kv_thresh" ]; then
        A+=( --cache-type-k q4_0 --cache-type-v q4_0 )
    else
        A+=( --cache-type-k q8_0 --cache-type-v q8_0 )
    fi
    A+=( --ctx-checkpoints 8 )               # быстрая перемотка в длинном чате без пересчёта
    A+=( --cache-reuse 256 )                 # переиспользуем общий префикс между запросами
    A+=( --metrics --slots )                 # без --no-webui: встроенный UI удобен

    # --- engram (10.7GB таблица) читаем с диска по требованию ---
    A+=( --lazy-mode on )

    # --- MoE-раскладка ---
    #
    # ДВА РЕЖИМА, и выбор зависит от объёма VRAM. Это главное открытие
    # на RX 6800: схема с --cpu-moe, оптимальная для 8 GB, на 16 GB
    # РЕЖЕТ СКОРОСТЬ ПОЧТИ ВДВОЕ.
    #
    # Замерено на RX 6800 16 GB (Vulkan, ctx 8192, медианы):
    #   --cpu-moe + кэш 12000      34.6 tok/s   GPU busy 71%  84W
    #   --n-cpu-moe 20            25.9 tok/s   GPU busy 60%  55W
    #   --n-cpu-moe 12            27.8 tok/s   GPU busy 64%  67W
    #   --n-cpu-moe 0  (всё GPU)  60.9 tok/s   GPU busy 85%  136W  <-- ЛУЧШИЙ
    #
    # Почему: --cpu-moe гонит 36 из 40 слоёв экспертов на CPU. На 8 GB
    # это вынужденно (там эксперты не влезают), на 16 GB — просто простой
    # видеокарты. Видно по gpu_busy_percent: 71% против 85%.
    #
    # Для 8 GB оставляем старую схему: она там выигрывала 60+ замерами
    # (см. историю ниже). Для >=15 GB — всё на GPU.
    #   baseline без всего                     48.6 tok/s   (RTX 4060)
    #   --cpu-moe                              28.7  (ХУЖЕ baseline!)
    #   --cpu-moe + кэш 4096 + share 0.95      52.9
    #   + MTP d2                               66.0
    #   + backend-sampling + ub 512 + thr 8    72.4
    #   + share 0 + ub 8                       78.2  <-- ЛУЧШИЙ для 8 GB
    local vram_moe="${Q4_DETECTED_VRAM:-8188}"
    local all_on_gpu=0
    [ "$vram_moe" -ge 15000 ] && all_on_gpu=1

    if [ "$all_on_gpu" = "1" ]; then
        # Все эксперты в VRAM, MoE-кэш не нужен вообще.
        A+=( --n-cpu-moe 0 )
    else
        A+=( --cpu-moe )
    fi
    # Размер кэша зависит от контекста — иначе OOM (проверено):
    #   ctx 16k + кэш 4096  -> 75.0 tok/s, влезает
    #   ctx 32k + кэш 4096  -> OOM
    #   ctx 32k + кэш 3584  -> 73.8 tok/s  <-- оптимум для 32k
    #   ctx 32k + кэш 3072  -> 70.0
    #   ctx 32k + кэш 2560  -> 57.8 (кэш уже мал, эксперты чаще идут с CPU)
    #   ctx 64k + кэш 2048  -> 54.3
    # Размер MoE-кэша. ВАЖНО: отдельный --ubatch-pp резервирует компьютерный буфер
    # под большой ubatch (у нас +443 MiB при pp 512), и этот кусок VRAM отнимается
    # у MoE-кэша. На ctx 32k сумма уже упирается в потолок, поэтому:pp512 требует
    # ужать кэш с 3584 до 3072 (−7% tg), иначе CUDA OOM.
    # Замерено на 4060 (ctx 32k, pp512): кэш 3584 -> OOM; 3072 -> tg 87.7, pp 772.
    #
    # ctx здесь ещё может быть ПУСТЫМ: если пользователь не задал --ctx,
    # реальный размер выбирает сам профиль ниже, в case. Поэтому берём
    # дефолт из Q4_CTX_FALLBACK, чтобы не сравнивать пустоту с числом.
    local ctx_eff="$ctx_fixed"
    local moe_cache="${Q4_MOE_CACHE:-auto}"
    local pp_req="${Q4_UBATCH_PP:-0}"
    [ "$pp_req" != "0" ] || pp_req=0
    if [ "$moe_cache" = "auto" ]; then
        # Бюджет VRAM зависит от карты. Цифры — сколько MiB оставить
        # MoE-кэшу экспертов после контекста и compute-буфера.
        local vram="${Q4_DETECTED_VRAM:-8188}"
        if [ "$vram" -ge 15000 ]; then
            # 16 GB (RX 6800 и подобные): экспертов можно держать почти вс„
            case "$ctx_eff" in
                *) [ "$ctx_eff" -ge 98304 ] && moe_cache=11264 || moe_cache=12288 ;;
            esac
            # всё равно оставляем запас: Vulkan резервирует больше, чем CUDA
            [ "$pp_req" -ge 256 ] && moe_cache=$(( moe_cache - 1024 ))
        else
            # 8 GB (RTX 4060): тесно, каждый MiB на счёту
            if   [ "$ctx_eff" -ge 98304 ]; then moe_cache=1536
            elif [ "$ctx_eff" -ge 49152 ]; then moe_cache=2048
            elif [ "$ctx_eff" -ge 32768 ]; then
                if [ "$pp_req" -ge 256 ]; then moe_cache=3072; else moe_cache=3584; fi
            else                            moe_cache=4096
            fi
        fi
    fi
    # При большом pp на длинном ctx кэш надо ужать — но только на 8 GB.
    # На 16 GB (RX 6800) места хватает, и ужимать там бессмысленно.
    local vram_all="${Q4_DETECTED_VRAM:-8188}"
    if [ "$pp_req" -ge 256 ] && [ "$ctx_eff" -ge 32768 ] && \
       [ "$moe_cache" -gt 3072 ] && [ "$vram_all" -lt 15000 ]; then
        echo "  [!] ctx=$ctx_eff + ubatch-pp=$pp_req: ужимаю MoE-кэш $moe_cache -> 3072 (иначе OOM)" >&2
        moe_cache=3072
    fi
    if [ "$all_on_gpu" = "1" ]; then
        # Кэш экспертов не нужен: все эксперты уже в VRAM.
        # Флаг --moe-cache-mib здесь только резервирует память зря.
        :
    else
        A+=( --moe-cache-mib "$moe_cache" )
        # При ub<=8 share 0 быстрее, чем 0.95. Но с большим --ubatch-pp граф перестаёт
        # быть целиком "маленьким", и выгоднее отдавать часть промахов CPU-пути.
        if [ "$pp_req" -ge 256 ]; then
            A+=( --moe-cache-cpu-share 0.95 )
        else
            A+=( --moe-cache-cpu-share 0 )
        fi
    fi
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

    # --- Мышление (thinking / reasoning) ---------------------------------
    # ГЛАВНОЕ ПРАВИЛО: сервер не должен навязывать режим мышления.
    #
    # Шаблон Qwen4 падает с HTTP 500 при ПРОТИВОРЕЧИИ настроек:
    #   enable_thinking=false  вместе с  reasoning_effort=high
    #   ("Conflicting thinking settings")
    #
    # А Studio управляет thinking сама: когда ты выключаешь его в интерфейсе,
    # она шлёт enable_thinking=false на каждый запрос. Если сервер при старте
    # жёстко прописал reasoning_effort=high, получается ровно то противоречие
    # -> каждый запрос падает 500, и «thinking не настраивается».
    #
    # Поэтому по умолчанию 'default' (сервер молчит, решает шаблон и клиент).
    #
    # Шаблон Qwen4 принимает РОВНО четыре значения:
    #     xhigh | high | low | off
    # Всё остальное (medium, minimal, max, none) шаблон отвергает исключением —
    # именно поэтому в Studio видно 4 варианта. Похожие написания приводим.
    local eff="${Q4_REASONING_EFFORT:-default}"
    case "$eff" in
        xhigh|high|low|off|default) ;;
        medium)  eff=high  ;;   # medium ближе к high по количеству рассуждений
        minimal) eff=low   ;;
        max)     eff=xhigh ;;
        none)    eff=off   ;;
        *)       eff=default ;;
    esac
    [ -n "$eff" ] && A+=( --reasoning-effort "$eff" )

    # Формат: deepseek -> рассуждения в отдельном поле reasoning_content,
    # не смешиваются с ответом. none -> остаются в тексте.
    [ -n "${Q4_REASONING_FORMAT:-}" ] && A+=( --reasoning-format "$Q4_REASONING_FORMAT" )

    # Бюджет на размышление: -1 безлимит, 0 сразу закончить, N токенов
    [ -n "${Q4_THINK_BUDGET:-}" ] && A+=( --reasoning-budget "$Q4_THINK_BUDGET" )
    [ -n "${Q4_THINK_BUDGET_MSG:-}" ] && A+=( --reasoning-budget-message "$Q4_THINK_BUDGET_MSG" )

    # enable_thinking / preserve_thinking шаблон принимает только через kwargs.
    # Собираем JSON надёжно, а не sed-ом.
    local send_enable="${Q4_ENABLE_THINKING:-}"
    local send_preserve="${Q4_PRESERVE_THINKING:-}"

    # КРИТИЧНО: llama.cpp по умолчанию подставляет enable_thinking=true.
    # Шаблон Qwen4 падает с ошибкой 500, если enable_thinking=true при
    # reasoning_effort=off. Поэтому при off шлём false явно.
    if [ "$eff" = "off" ]; then
        send_enable="false"
    fi

    if [ -n "$send_enable" ] || [ -n "$send_preserve" ]; then
        local kw
        kw=$(python3 - "$send_enable" "$send_preserve" <<'PYEOF'
import json, sys
e, p = sys.argv[1], sys.argv[2]
d = {}
if e in ("true", "false"):
    d["enable_thinking"] = (e == "true")
if p in ("true", "false"):
    d["preserve_thinking"] = (p == "true")
print(json.dumps(d))
PYEOF
)
        A+=( --chat-template-kwargs "$kw" )
    fi

    # Если thinking выключен — сэмплинг должен быть не-thinking (рекомендация Qwen).
    # thinking: temp 1.0, top_p 0.95 | non-thinking: 0.7, 0.80, presence 1.5
    local t="$Q4_TEMP" tp="$Q4_TOP_P" pp="$Q4_PRESENCE_PENALTY"
    if [ "$eff" = "off" ] || [ "${Q4_ENABLE_THINKING:-}" = "false" ]; then
        t="${Q4_TEMP_NOTHINK:-0.7}"
        tp="${Q4_TOP_P_NOTHINK:-0.80}"
        pp="${Q4_PRESENCE_PENALTY_NOTHINK:-1.5}"
    fi

    # --- сэмплинг ---
    A+=( --temp "$t" --top-p "$tp" --top-k "$Q4_TOP_K" )
    A+=( --min-p "$Q4_MIN_P" --presence-penalty "$pp" )

    # --- сравнительно новые ручки ---
    # КРИТИЧНО: ubatch <= 8 включает MoE-кэш внутри CUDA-графа (max_in_graph=8)
    A+=( --ubatch-size "${Q4_UBATCH:-8}" )
    A+=( --batch-size 2048 )
    # Отдельный ubatch НА ПРОМПТ (патч форка --ubatch-pp):
    # prefill упирается в число запусков графа, а не в FLOPs.
    # Замерено: 208 t/s -> 807 t/s, ценой -3% decode и +443 MiB VRAM.
    # На ctx 32k бюджет VRAM жёстче, чем на 8k: там pp 512 уже не влезает
    # вместе с кэшем 3584, поэтому значение подбирается профилем ниже.
    if [ "${Q4_UBATCH_PP:-0}" != "0" ]; then
        A+=( --ubatch-pp "$Q4_UBATCH_PP" )
    fi

    case "$profile" in
        speed)
            ctx_fixed="${ctx:-$([ "$vram_ctx" -ge 15000 ] && echo 8192 || echo 8192)}"
            A=( $(q4_args_remove --spec-draft-n-max "${A[@]}") )
            A+=( --spec-draft-n-max 3 )      # агрессивнее draft -> выше риск на prose
            A=( $(q4_args_remove --ubatch-size "${A[@]}") )
            A+=( --ubatch-size 512 )
            ;;
        balanced)
            ctx_fixed="${ctx:-32768}"        # дефолт под 8GB+32GB: 32k, MTP depth 2, q8 KV
            ;;
        longctx)
            ctx_fixed="${ctx:-$([ "$vram_ctx" -ge 15000 ] && echo 49152 || echo 65536)}"
                    A=( $(q4_args_remove --cache-type-k "${A[@]}") )
            A=( $(q4_args_remove --cache-type-v "${A[@]}") )
            A+=( --cache-type-k q4_0 --cache-type-v q4_0 )   # KV в 4 бита -> вдвое больше контекста
            A=( $(q4_args_remove --spec-type "${A[@]}") )
            A+=( --spec-type none )   # на длинном ctx MTP не окупается
            ;;
        agent)
            ctx_fixed="${ctx:-32768}"
            # здесь effort можно жать до high: профиль agent для работы без Studio
            # (агенты/скрипты). Для Studio оставляй default, иначе получишь 500
            # на каждый запрос с выключенным thinking.
            A=( $(q4_args_remove --reasoning-effort "${A[@]}") )
            A+=( --reasoning-effort high )
            ;;
        studio)
            # специально ничего не навязываем: thinking полностью управляется
            # из интерфейса Studio (reasoning_effort / enable_thinking в запросе)
            #
            # На 8 GB: 128k почти ничего не стоит, потому что KV-кэш есть только
            # у 11 слоёв из 41, а остальные 30 — рекуррентные (SSM).
            # На 16 GB — наоборот: VRAM забит экспертами, и потолок жёсткий
            # (замерено: 19k = 61 tok/s, 20k = 41 tok/s), поэтому там 32k.
            # На 8 GB: 32k — замеренный оптимум для studio (75.0 tok/s при
            # кэше 4096). 128k там оставлял кэшу всего 1536 MiB, и скорость
            # падала до 54. Кому нужен большой контекст — профиль longctx
            # или явный --ctx.
            ctx_fixed="${ctx:-$([ "$vram_ctx" -ge 15000 ] && echo 32768 || echo 32768)}"
            A=( $(q4_args_remove --cache-type-k "${A[@]}") )
            A=( $(q4_args_remove --cache-type-v "${A[@]}") )
            A+=( --cache-type-k q4_0 --cache-type-v q4_0 )
            ;;
    esac

    # единственное место, где задаётся контекст
    A+=( --ctx-size "$ctx_fixed" )

    printf '%s\n' "${A[@]}"
}
