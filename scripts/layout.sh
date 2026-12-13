#!/usr/bin/env bash
# ============================================================================
#  layout.sh — точный план размещения под RTX 4060 8GB
#
#  Основано на архитектуре Qwen4-35B-A3B, считанной из GGUF:
#    block_count        41   (40 слоёв + 1 MTP)
#    expert_count      256   экспертов в слое
#    expert_used_count   8   активны на токен
#    expert_ffn        512   длина FFN эксперта
#    head_count_kv       2   -> KV-кэш очень маленький (41 KB/токен)
#    indexer_top_k    2048   QSA: разреженное внимание
#    compress_ratios   [0,0,0,4,...] — часть слоёв сжатая
#    hyper_connection   4    гипер-связи (влияет на активации)
#
#  Ключевой вывод: KV жрёт мало, а эксперты — 12.7 GiB. Значит выгодно
#  отдать VRAM именно экспертам, а контекст делать длинным.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"
. "$Q4_ROOT/lib/hw.sh"

q4_hw_autotune >/dev/null 2>&1
VRAM=${Q4_DETECTED_VRAM:-8188}

# Измеренные на этой машине значения (см. results/)
ATTN_WEIGHTS=2900      # веса внимания+норм+роутер+гипер-связей на GPU
CUDA_GRAPHS=600        # графы/контекст CUDA
MOE_TOTAL=12761        # все эксперты, MiB
KV_PER_TOK=41          # KiB на токен при q8_0 (из 40 слоёв * 2 головы * 256)

free_vram=$(( VRAM - 570 - 300 ))   # минус десктоп и запас на фрагментацию
echo "=== ПЛАН РАЗМЕЩЕНИЯ ДЛЯ RTX 4060 8GB ==="
echo "Всего VRAM:      ${VRAM} MiB"
echo "Занято десктопом:  570 MiB"
echo "Доступно модели: ${free_vram} MiB"
echo
echo "Фиксированные расходы:"
echo "  веса внимания/норм/роутера: ${ATTN_WEIGHTS} MiB (всегда на GPU)"
echo "  графы CUDA:                 ${CUDA_GRAPHS} MiB"
echo
echo "Остаток на KV + экспертов: $(( free_vram - ATTN_WEIGHTS - CUDA_GRAPHS )) MiB"
echo
echo "Максимальный контекст при --cpu-moe (все эксперты в RAM):"
kv_avail=$(( free_vram - ATTN_WEIGHTS - CUDA_GRAPHS ))
echo "  KV-бюджет: ${kv_avail} MiB -> $(( kv_avail * 1024 / KV_PER_TOK )) токенов"
echo
echo "Сколько экспертов влезает при разных контекстах:"
printf "%-10s %-12s %-14s %s\n" "ctx" "KV, MiB" "под эксперты" "слоёв в VRAM"
for ctx in 4096 8192 16384 32768 65536; do
    kv=$(( ctx * KV_PER_TOK / 1024 ))
    avail=$(( kv_avail - kv ))
    [ $avail -lt 0 ] && avail=0
    layers=$(( avail * 40 / MOE_TOTAL ))
    printf "%-10s %-12s %-14s %s\n" "$ctx" "$kv" "${avail} MiB" "$layers из 40"
done
echo
echo "Совет: контекст здесь дешёвый (41 KiB/токен вместо типичных 160+),"
echo "поэтому нет смысла резать его ради лишних 2-3 слоёв экспертов."
