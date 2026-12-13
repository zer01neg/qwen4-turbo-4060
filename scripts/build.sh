#!/usr/bin/env bash
# ============================================================================
#  build.sh — сборка движка под RTX 4060 (sm_89)
#  Главное: -DCMAKE_CUDA_ARCHITECTURES=89 вместо дефолтного «всё подряд».
#  Дефолтная сборка llama.cpp компилирует под много архитектур -> дольше
#  и толще бинарник. Нам нужна РОВНО одна: Ada, sm_89.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"

MODE="${1:-cuda}"
ENGINE="$Q4_ROOT/engine"
JOBS=$(nproc)

q4_hw_autotune >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
#  prebuilt — запасной путь без компиляции
# ---------------------------------------------------------------------------
q4_build_prebuilt() {
    local arch_cuda=""
    # Подбираем бинарник под драйвер: старые драйверы не потянут CUDA 13.x
    local major
    major=$(printf '%s' "${Q4_DETECTED_DRIVER:-0}" | cut -d. -f1 | tr -dc '0-9')
    if [ -n "$major" ] && [ "$major" -ge 580 ] 2>/dev/null; then
        arch_cuda="13.5"
    else
        arch_cuda="12.8"
    fi
    echo "[build] готовые бинарники: CUDA $arch_cuda (драйвер ${Q4_DETECTED_DRIVER:-?})"

    local tag url tmp
    tag=$(python3 -c "
import json,urllib.request
r=urllib.request.Request('https://api.github.com/repos/ggml-org/llama.cpp/releases/latest',
                         headers={'User-Agent':'curl'})
print(json.loads(urllib.request.urlopen(r,timeout=30).read())['tag_name'])
") || { echo "не удалось узнать последний релиз"; return 1; }

    url="https://github.com/ggml-org/llama.cpp/releases/download/${tag}/llama-${tag}-bin-ubuntu-cuda-${arch_cuda}-x64.tar.gz"
    tmp="$Q4_ROOT/results/prebuilt"
    mkdir -p "$tmp"
    echo "  скачиваю $tag (CUDA $arch_cuda, ~220 MB)..."
    curl -L --fail --retry 3 -o "$tmp/llama.tar.gz" "$url" || return 1

    rm -rf "$tmp/ex" && mkdir -p "$tmp/ex"
    tar -xzf "$tmp/llama.tar.gz" -C "$tmp/ex"

    mkdir -p "$Q4_ROOT/bin/linux-cuda"
    # копируем всё содержимое (там могут быть подкаталоги)
    find "$tmp/ex" -type f \( -name 'llama-*' -o -name '*.so*' \) -exec cp -a {} "$Q4_ROOT/bin/linux-cuda/" \;
    chmod +x "$Q4_ROOT/bin/linux-cuda/llama-"* 2>/dev/null
    rm -rf "$tmp"

    if [ -x "$Q4_ROOT/bin/linux-cuda/llama-server" ]; then
        echo "[build] готово -> bin/linux-cuda/ (без нашей поддержки MTP-автотюнера)"
        return 0
    fi
    echo "[build] в архиве не нашлось llama-server"; return 1
}

if [ "$MODE" = "prebuilt" ]; then
    q4_build_prebuilt && exit 0 || exit 1
fi

if [ "$MODE" = "cuda" ]; then
    ARCH="89"
    case "${Q4_DETECTED_CC:-8.9}" in
        8.9) ARCH=89 ;;
        8.6) ARCH=86 ;;
        8.0) ARCH=80 ;;
        7.5) ARCH=75 ;;
        0.0|0|'') ARCH=89 ;;
        *)   ARCH=$(printf '%s' "${Q4_DETECTED_CC:-8.9}" | tr -d '.')
            case "$ARCH" in ''|0|00) ARCH=89 ;; esac ;;
    esac
    echo "[build] CUDA, архитектура sm_${ARCH}, потоков: $JOBS"

    # CUDA 12.0 не знает gcc 13 — находим gcc-12 или включаем override
    HOSTCC=""; HOSTCXX=""
    if command -v g++-12 >/dev/null 2>&1; then HOSTCXX=/usr/bin/g++-12; HOSTCC=/usr/bin/gcc-12; fi

    CMAKE_ARGS=(
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_CUDA=ON
        -DGGML_CUDA_F16=ON                 # fp16-пути для Ada: быстрее на attn/im2col
        -DCMAKE_CUDA_ARCHITECTURES="$ARCH"  # только наша арх -> компактнее и быстрее сборка
        -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=ON
        -DGGML_NATIVE=ON                   # -march=native для i5-12400
    )
    [ -n "$HOSTCXX" ] && CMAKE_ARGS+=( -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" )

    cmake -B "$ENGINE/build-cuda" -S "$ENGINE" "${CMAKE_ARGS[@]}" || exit 1

    # Сборка идёт 10-20 минут. Показываем прогресс, а не пустой экран,
    # и не теряем ошибки при обрыве.
    LOGF="$Q4_ROOT/results/build-cuda.log"
    mkdir -p "$Q4_ROOT/results"
    echo "[build] лог: $LOGF"
    cmake --build "$ENGINE/build-cuda" -j "$JOBS" \
          --target llama-server llama-cli llama-bench 2>&1 | \
        tee "$LOGF" | \
        grep --line-buffered -E "^\[[ 0-9]+%\].*Built target|error:|Error [0-9]|Linking" || true

    # проверяем результат по факту, а не по коду последней команды конвейера
    if [ ! -x "$ENGINE/build-cuda/bin/llama-server" ]; then
        echo "[build] ОШИБКА: llama-server не собрался. Смотри: $LOGF"
        grep -E "error:" "$LOGF" | head -10
        exit 1
    fi

    mkdir -p "$Q4_ROOT/bin/linux-cuda"
    cp -a "$ENGINE/build-cuda/bin/"*.so* "$ENGINE/build-cuda/bin/llama-server" \
          "$ENGINE/build-cuda/bin/llama-cli" "$ENGINE/build-cuda/bin/llama-bench" \
          "$Q4_ROOT/bin/linux-cuda/" 2>/dev/null
    echo "[build] готово -> bin/linux-cuda/"
else
    echo "[build] CPU-only (для проверки логики без GPU)"
    cmake -B "$ENGINE/build-cpu" -S "$ENGINE" \
        -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF || exit 1
    cmake --build "$ENGINE/build-cpu" -j "$JOBS" --target llama-server llama-cli llama-bench || exit 1
    mkdir -p "$Q4_ROOT/bin/linux-cpu"
    cp -a "$ENGINE/build-cpu/bin/"*.so* "$ENGINE/build-cpu/bin/llama-server" \
          "$ENGINE/build-cpu/bin/llama-cli" "$ENGINE/build-cpu/bin/llama-bench" \
          "$Q4_ROOT/bin/linux-cpu/" 2>/dev/null
    echo "[build] готово -> bin/linux-cpu/"
fi
