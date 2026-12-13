#!/usr/bin/env bash
# ============================================================================
#  memtest.sh — замерить реальную пропускную способность RAM
#
#  Зачем: в Qwen4 на 8GB VRAM большая часть экспертов живёт в DDR4. Скорость
#  decode прямо пропорциональна полосе RAM. Если у тебя память работает на
#  2666 вместо 3200 — это -17% tok/s просто так.
# ============================================================================
set -uo pipefail

cat <<'EOF'
Замер полосы памяти (нужен stress-ng или обойдёмся dd-подобным методом)
EOF

if command -v stress-ng >/dev/null 2>&1; then
    echo "Использую stress-ng..."
    stress-ng --memrate 1 --memrate-bytes 2G --timeout 8s 2>&1 | \
        grep -iE 'read|write|memrate' | head -8
else
    echo "stress-ng не найден, пробую numpy-метод"
    python3 - <<'PY'
try:
    import numpy as np
except ImportError:
    print("  numpy нет — поставь: pip install numpy (или stress-ng)")
    raise SystemExit

# 1 GB буфер: больше размера L3, чтобы реально мерить RAM, а не кеш
SIZE = 1024 * 1024 * 1024
arr = np.ones(SIZE, dtype=np.uint8)
dst = np.empty_like(arr)

# ПОСЛЕДОВАТЕЛЬНАЯ копия — канонический тест полосы (1 чтение + 1 запись)
import time
for _ in range(3):                      # прогрев
    np.copyto(dst, arr)
best = 1e9
for _ in range(3):
    t = time.perf_counter()
    np.copyto(dst, arr)
    best = min(best, time.perf_counter() - t)
bw = 2 * SIZE / best / 1e9            # читаем + пишем
print(f"  копия 1 GB: {bw:.1f} GB/s суммарно (чтение+запись)")
print(f"  ≈ {bw/2:.1f} GB/s в одну сторону")
print()
print("  Ориентиры DDR4 dual-channel:")
print("    2666 MT/s ≈ 42 GB/s   (GC4-21300)")
print("    3200 MT/s ≈ 51 GB/s   (PC4-25600)")
print("  Впиши полученное значение в config/config.sh: Q4_RAM_BW_GBS")
PY
fi

echo
echo "Проверить фактическую частоту памяти:"
echo "  sudo dmidecode -t 17 | grep -E 'Speed|Type:'"
