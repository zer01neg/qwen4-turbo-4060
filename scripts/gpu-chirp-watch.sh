# ============================================================================
#  gpu-chirp-watch.sh — поймать «чириканье» видеокарты с фактами
#
#  Зачем: прерывистый звук почти невозможно описать словами, а вот данные
#  покажут точно, что его вызывает: вентилятор, скачки частоты или импульсы
#  питания. Запусти под sudo во время «чирика», потом пришли лог.
#
#  Использование:
#     sudo ./scripts/gpu-chirp-watch.sh            # следить, пока не Ctrl+C
#     sudo ./scripts/gpu-chirp-watch.sh 600        # 10 минут
#
#  Результат: results/chirp-<время>.csv
# ============================================================================
set -uo pipefail

Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SECS="${1:-0}"          # 0 = пока не прервут

if [ "$(id -u)" != "0" ]; then
    echo "Нужен root: sudo $0 $*" >&2
    exit 1
fi

# Ищем hwmon именно от amdgpu (у Intel/i915 свой)
HW=""
for h in /sys/class/drm/card*/device/hwmon/hwmon*; do
    [ "$(cat "$h/name" 2>/dev/null)" = "amdgpu" ] && { HW="$h"; break; }
done
[ -n "$HW" ] || { echo "hwmon amdgpu не найден" >&2; exit 1; }

DEV="$(dirname "$(dirname "$HW")")"        # .../cardN/device — тут pp_dpm_sclk
mkdir -p "$Q4_ROOT/results"
OUT="$Q4_ROOT/results/chirp-$(date +%Y%m%d-%H%M%S).csv"

rd() { cat "$1" 2>/dev/null || echo ""; }
# текущая частота из таблицы pp_dpm_sclk (строка со звёздочкой)
sclk_now() { rd "$DEV/pp_dpm_sclk" | awk '/\*/{print $2; exit}'; }
mclk_now() { rd "$DEV/pp_dpm_mclk" | awk '/\*/{print $2; exit}'; }

printf 'time,power_W,temp_C,junction_C,mem_C,fan_rpm,pwm,busy_pct,sclk,mclk,events\n' > "$OUT"
echo "Пишу в $OUT"
echo "Следи за звуком и запоминай время. Ctrl+C для остановки."
echo

EVENTS=0
START=$(date +%s)
LAST_FAN=$(rd "$HW/fan1_input")
LAST_SCLK=$(sclk_now)

echo "  время |  мощь | t   | tjun | fan | pwm |  sclk  | события"
echo "--------+-------+-----+------+-----+-----+--------+-------------------------"

while :; do
    P=$(rd "$HW/power1_average");  P=$(( ${P:-0} / 1000000 ))
    T=$(rd "$HW/temp1_input");     T=$(( ${T:-0} / 1000 ))
    TJ=$(rd "$HW/temp2_input");    TJ=$(( ${TJ:-0} / 1000 ))
    TM=$(rd "$HW/temp3_input");    TM=$(( ${TM:-0} / 1000 ))
    FAN=$(rd "$HW/fan1_input");    FAN=${FAN:-0}
    PWM=$(rd "$HW/pwm1");          PWM=${PWM:-0}
    BUSY=$(rd "$HW/gpu_busy_percent"); BUSY=${BUSY:-}
    SCLK=$(sclk_now); MCLK=$(mclk_now)

    NOTE=""
    # самое интересное: вентилятор дёргается туда-сюда (zero-RPM гистерезис)
    if [ -n "$LAST_FAN" ] && [ "$FAN" != "$LAST_FAN" ]; then
        NOTE="${NOTE}FAN ${LAST_FAN}->${FAN} "
    fi
    # скачок частоты (переход P-state) — тоже даёт щелчок/чирик
    if [ -n "$LAST_SCLK" ] && [ "$SCLK" != "$LAST_SCLK" ]; then
        NOTE="${NOTE}SCLK ${LAST_SCLK}->${SCLK} "
    fi
    [ -n "$NOTE" ] && EVENTS=$((EVENTS+1))

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$(date +%H:%M:%S.%3N)" "$P" "$T" "$TJ" "$TM" "$FAN" "$PWM" "$BUSY" "$SCLK" "$MCLK" "$NOTE" >> "$OUT"

    if [ -n "$NOTE" ]; then
        printf '%s | %4sW | %3sC | %4sC | %4s | %3s | %-8s | %s\n' \
            "$(date +%H:%M:%S)" "$P" "$T" "$TJ" "$FAN" "$PWM" "$SCLK" "$NOTE"
    fi

    LAST_FAN=$FAN; LAST_SCLK=$SCLK

    [ "$SECS" -gt 0 ] && [ $(( $(date +%s) - START )) -ge "$SECS" ] && break
    sleep 0.2
done

echo
echo "Готово. Событий (смена вентилятора/частоты): $EVENTS"
echo "Лог: $OUT"
