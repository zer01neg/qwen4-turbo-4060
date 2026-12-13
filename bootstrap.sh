#!/usr/bin/env bash
# ============================================================================
#  bootstrap.sh — первичная настройка после клонирования репозитория
#
#  В репозитории нет движка и модели (это десятки гигабайт):
#    engine/  — клонируется с GitHub нужного коммита
#    models/  — качается через ./q4 fetch
#  Этот скрипт делает первый шаг сам.
# ============================================================================
set -euo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$Q4_ROOT"

# Коммит llama.cpp, на котором проверялся этот форк
PIN_COMMIT="a96a04d"

say() { printf '\033[1;36m[bootstrap]\033[0m %s\n' "$*"; }
ok()  { printf '\033[1;32m[ok]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[err]\033[0m %s\n' "$*" >&2; }

need() { command -v "$1" >/dev/null 2>&1 || { err "не найдено: $1"; exit 1; }; }
need git
need cmake
need gcc

# --- движок ---
if [ -f engine/common/arg.cpp ]; then
    ok "engine/ уже на месте"
else
    say "клонирую llama.cpp (коммит $PIN_COMMIT)..."
    tmpd=$(mktemp -d)
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$tmpd/llama.cpp"
    (
        cd "$tmpd/llama.cpp"
        git checkout "$PIN_COMMIT" 2>/dev/null || {
            err "коммит $PIN_COMMIT не найден — беру master (поведение может отличаться)"
            git checkout master
        }
    )
    mkdir -p engine
    tar -cf - -C "$tmpd/llama.cpp" --exclude=.git . | tar -xf - -C engine
    rm -rf "$tmpd"
    ok "engine/ готов ($(du -sh engine | cut -f1))"
fi

# --- применяем патчи ---
say "применяю патчи движка..."
for p in patches/*.sh; do
    [ -x "$p" ] || chmod +x "$p"
    bash "$p"
done

# --- права на лаунчеры ---
chmod +x q4 install.sh 2>/dev/null || true
for f in scripts/*.sh; do chmod +x "$f" 2>/dev/null || true; done

ok "готово. Дальше:"
echo
./q4 doctor
echo
echo "  ./q4 fetch     # скачать модель (~26 GB)"
echo "  ./q4 build     # собрать под свою GPU"
echo "  ./q4 run       # запустить"
