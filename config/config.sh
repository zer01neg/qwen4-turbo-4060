# ============================================================================
#  qwen4-turbo-4060 — единая точка правды для всех настроек
#  Всё, что зависит от ТВОЕГО железа, живёт здесь. Правишь тут -> меняется всё.
#  Цель: Qwen4-35B-A3B (MoE 3B active) на i5-12400 + 32GB DDR4 + RTX 4060 8GB
# ============================================================================

# --- Железо (можно переопределить через окружение) -------------------------
#
# БЭКЕНД: два режима, переключаются одной переменной.
#   cuda   — NVIDIA (RTX 4060, 8 GB). Основной режим проекта.
#   vulkan — AMD или любая карта через Vulkan (сейчас RX 6800, 16 GB).
#   cpu    — без GPU.
# auto = определить по факту, какая карта в системе.
export Q4_BACKEND="${Q4_BACKEND:-auto}"                 # auto | cuda | vulkan | cpu

export Q4_GPU_VRAM_MB="${Q4_GPU_VRAM_MB:-auto}"        # auto = прочитать из драйвера

# Значения ниже — дефолты для CUDA/8GB. Для Vulkan они подменяются
# автоматически в lib/hw.sh: там больше VRAM -> больше кэш и контекст.
export Q4_HOST_RAM_MB="${Q4_HOST_RAM_MB:-31000}"        # 32 GB минус ОС
# GB/s, пропускная способность DDR4 dual-channel. 3200 -> 51.2, 2666 -> 42.6
# ЗАМЕРЬ и впиши свой: scripts/bench_membw.sh  (это главный множитель tg t/s)
export Q4_RAM_BW_GBS="${Q4_RAM_BW_GBS:-48}"

# i5-12400: 6 P-ядер / 12 потоков, БЕЗ E-ядер -> 12 потоков это честный выбор
# ЗАМЕРЕНО: 8 потоков лучше 11 и 12 на offload-MoE (лишние дерутся за FPU).
# -t 6 и -t 12 вообще приводят к падению. 8 = 4 физ.ядра + HT.
export Q4_THREADS="${Q4_THREADS:-8}"
export Q4_THREADS_BATCH="${Q4_THREADS_BATCH:-8}"
# ubatch <= 8 включает MoE-кэш ВНУТРИ CUDA-графа (max_in_graph=8 в движке).
# Это главный источник прироста: без остановок графа и синхронизаций.
export Q4_UBATCH="${Q4_UBATCH:-8}"
# ОТДЕЛЬНЫЙ ubatch ДЛЯ ПРОМПТА (форк: --ubatch-pp).
# Prefill упирается не в вычисления, а в запуски графа: при ub 8 движок строит
# ~200 графов на 1700 токенов и получает ~210 t/s, при ub 512 — несколько штук
# и 807 t/s. Но decode от большого ubatch ПРОИГРЫВАЕТ (MoE-кэш перестаёт
# помещаться в граф). Поэтому: -ub 8 на генерацию, --ubatch-pp 512 на промпт.
# Замерено на 4060: prefill 208 -> 807 t/s (3.9x), decode -2.9%, VRAM +443 MiB.
# 0 = выключено (как в апстриме). Подбирай: scripts/pp-sweep.sh
export Q4_UBATCH_PP="${Q4_UBATCH_PP:-512}"
# Размер MoE-кэша экспертов в VRAM. auto = подобрать под контекст.
# Зависимость (замерено): ctx 16k -> 4096; ctx 32k -> 3584 (4096 даёт OOM);
# ctx 64k -> 2048. Можно задать числом, чтобы перебить авто.
export Q4_MOE_CACHE="${Q4_MOE_CACHE:-auto}"
export Q4_CPU_MASK="${Q4_CPU_MASK:-}"                   # пусто = авто; для 12400 не нужно

# --- Модель ---------------------------------------------------------------
export Q4_REPO="${Q4_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
export Q4_QUANT="${Q4_QUANT:-UD-IQ2_M}"                # дефолт под 8GB+32GB, см. профили
export Q4_MODEL_DIR="$Q4_ROOT/models"

# --- Зрение (mmproj) ------------------------------------------------------
# Без mmproj модель физически не может читать картинки и отвечает:
#   "image input is not supported ... you may need to provide the mmproj"
# Сам шаблон Qwen4 умеет картинки (в нём есть image/image_url), т.е. дело
# именно в отсутствующем файле-проекторе.
#
# Файл большой: BF16 ~860 MiB. В 8 GB VRAM ему тесно, а работает он только
# при явной отправке картинки, поэтому по умолчанию считаем его на CPU
# (--no-mmproj-offload): RAM это тянет, VRAM остаётся экспертам и контексту.
export Q4_MMPROJ="${Q4_MMPROJ:-auto}"          # auto | путь | off
export Q4_MMPROJ_CPU="${Q4_MMPROJ_CPU:-1}"      # 1 = зрение на CPU (не ест VRAM)

# --- Профиль --------------------------------------------------------------
export Q4_PROFILE="${Q4_PROFILE:-balanced}"

# --- Токенайзер / сэмплинг (официальные рекомендации Qwen) ----------------
# thinking: temp 1.0, top_p 0.95, top_k 20 | non-thinking: 0.7 / 0.80 / 20 / pp 1.5
export Q4_TEMP="1.0"
export Q4_TOP_P="0.95"
export Q4_TOP_K="20"
export Q4_MIN_P="0.0"
export Q4_PRESENCE_PENALTY="0.0"
# --- Мышление (thinking) ------------------------------------------------
# Шаблон Qwen4 принимает три независимых параметра:
#   reasoning_effort   xhigh|high|low|off   — сколько думать
#   enable_thinking    true|false           — включено ли вообще
#   preserve_thinking  true|false           — хранить ли рассуждения между ходами
#
# effort=off  ==  thinking выключен (это один и тот же режим, два способа задать)
# preserve_thinking=true расходует больше токенов, но модель «помнит» ход мысли
# в многошаговых задачах (агенты, отладка).
export Q4_REASONING_EFFORT="${Q4_REASONING_EFFORT:-default}"
export Q4_ENABLE_THINKING="${Q4_ENABLE_THINKING:-}"       # пусто = не задавать
export Q4_PRESERVE_THINKING="${Q4_PRESERVE_THINKING:-}"   # пусто = по умолчанию шаблона
export Q4_REASONING_FORMAT="${Q4_REASONING_FORMAT:-deepseek}"  # deepseek|none
export Q4_THINK_BUDGET="${Q4_THINK_BUDGET:-}"             # -1 безлимит, 0 выкл, N токенов
export Q4_THINK_BUDGET_MSG="${Q4_THINK_BUDGET_MSG:-}"      # текст при исчерпании бюджета

# --- Сервер ---------------------------------------------------------------
# ВАЖНО про Unsloth Studio: Studio — обычный процесс на этой же машине,
# в том же сетевом пространстве имён (проверено: net:[4026531833] у обоих).
# Значит ему достаточно 127.0.0.1, и порт НЕ надо выставлять в локальную сеть.
#
# Почему раньше «в Studio не настраивалось»: лаунчер поднимал сервер
# с --api-key, а в провайдере Studio ключ не был прописан -> 401 на каждый
# запрос. Теперь по умолчанию сервер слушает только петлю и ключа не требует.
#
# Нужен доступ из Docker или с другого устройства? Тогда:
#   Q4_HOST=0.0.0.0 Q4_API_KEY=sk-local-qwen4 ./q4 run
# и этот же ключ вписать в Studio (Providers -> твоё подключение -> API key).
export Q4_HOST="${Q4_HOST:-127.0.0.1}"
export Q4_PORT="${Q4_PORT:-8080}"
# пусто = без авторизации (безопасно, т.к. слушаем только петлю)
export Q4_API_KEY="${Q4_API_KEY:-}"
# Имя модели, которое увидит Studio в /v1/models. Без него там будет длинное
# имя файла .gguf, и провайдер в Studio не найдёт модель.
export Q4_ALIAS="${Q4_ALIAS:-qwen4}"
export Q4_LOG_DIR="$Q4_ROOT/results"
