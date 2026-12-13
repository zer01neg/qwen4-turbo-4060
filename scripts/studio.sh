#!/usr/bin/env bash
# ============================================================================
#  studio.sh — проверить связку форка с Unsloth Studio
#
#  Studio — обычный процесс на этой же машине и в том же сетевом
#  пространстве имён, поэтому ему достаточно 127.0.0.1.
#
#  Что раньше ломалось («в Studio не настраивается»):
#    1) лаунчер поднимал сервер с ключом авторизации, а в провайдере Studio
#       ключ не был прописан -> каждый запрос получал 401. Теперь по умолчанию
#       сервер слушает только петлю и авторизация не нужна.
#    2) сервер отдавал в /v1/models длинное имя файла .gguf вместо короткого
#       qwen4, и провайдер не находил модель. Теперь есть --alias qwen4.
#    3) thinking по умолчанию включён, и Studio получала рассуждения вместо
#       ответа. Управляется через reasoning_effort / enable_thinking.
#
#  Использование:  ./q4 studio
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$Q4_ROOT/config/config.sh"

CK=$'\033[1;36m'; OK=$'\033[1;32m'; ER=$'\033[1;31m'; WR=$'\033[1;33m'; N=$'\033[0m'
BASE="http://$Q4_HOST:$Q4_PORT"
PY=python3

printf '%s=== Проверка связки с Unsloth Studio ===%s\n' "$CK" "$N"
printf 'сервер: %s   (авторизация: %s)\n' "$BASE" "${Q4_API_KEY:-не требуется}"

if ! curl -sf --max-time 3 "$BASE/health" >/dev/null 2>&1; then
    printf '%s[x]%s сервер не отвечает. Запусти в другом терминале:  ./q4 run\n' "$ER" "$N"
    exit 1
fi
printf '%s[v]%s /health отвечает\n' "$OK" "$N"

MODELS=$(curl -sf --max-time 5 "$BASE/v1/models" 2>/dev/null)
MID=$(printf '%s' "$MODELS" | $PY -c '
import json,sys
try: print(json.load(sys.stdin)["data"][0]["id"])
except Exception: print("")
' 2>/dev/null)
if [ -z "$MID" ]; then
    printf '%s[x]%s /v1/models не отдал модель\n' "$ER" "$N"
    exit 1
fi
if [ "$MID" = "$Q4_ALIAS" ]; then
    printf '%s[v]%s /v1/models -> "%s"  (совпадает с Q4_ALIAS)\n' "$OK" "$N" "$MID"
else
    printf '%s[!]%s /v1/models -> "%s", а в Studio прописано "%s"\n' "$WR" "$N" "$MID" "$Q4_ALIAS"
fi

NCTX=$(printf '%s' "$MODELS" | $PY -c '
import json,sys
try: print(json.load(sys.stdin)["data"][0]["meta"]["n_ctx"])
except Exception: print("?")
' 2>/dev/null)
printf '    контекст: %s токенов\n' "$NCTX"

RES=$(printf '%s' "$BASE|$MID" | $PY -c '
import json,sys,urllib.request
base,mid=sys.stdin.read().split("|")
b={"model":mid,"messages":[{"role":"user","content":"Say OK"}],
   "max_tokens":8,"temperature":0,"stream":False,
   "chat_template_kwargs":{"enable_thinking":False}}
r=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps(b).encode(),
    headers={"Content-Type":"application/json"})
try:
    d=json.load(urllib.request.urlopen(r,timeout=300))
    print("OK|"+(d["choices"][0]["message"].get("content") or "")[:20])
except Exception as e:
    print("ERR|"+str(e))
' 2>&1)
case "$RES" in
    OK\|*) printf '%s[v]%s /v1/chat/completions работает (ответ: %s)\n' "$OK" "$N" "${RES#OK|}" ;;
    *)     printf '%s[x]%s chat/completions: %s\n' "$ER" "$N" "${RES#ERR|}" ;;
esac

RES2=$(printf '%s' "$BASE|$MID" | $PY -c '
import json,sys,urllib.request
base,mid=sys.stdin.read().split("|")
b={"model":mid,"messages":[{"role":"user","content":"Name one color."}],
   "max_tokens":10,"temperature":0,"stream":True,
   "stream_options":{"include_usage":True},
   "chat_template_kwargs":{"enable_thinking":False}}
r=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps(b).encode(),
    headers={"Content-Type":"application/json"})
usage=None
try:
    for raw in urllib.request.urlopen(r,timeout=300):
        line=raw.decode().strip()
        if not line.startswith("data: "): continue
        pay=line[6:]
        if pay=="[DONE]": break
        d=json.loads(pay)
        if d.get("usage"): usage=d["usage"]
    print("OK|%s" % (usage.get("completion_tokens") if usage else "нет"))
except Exception as e:
    print("ERR|%s" % e)
' 2>&1)
case "$RES2" in
    OK\|*) printf '%s[v]%s стриминг + учёт токенов (завершено: %s)\n' "$OK" "$N" "${RES2#OK|}" ;;
    *)     printf '%s[!]%s стриминг: %s\n' "$WR" "$N" "${RES2#ERR|}" ;;
esac

IK=/home/blbl-linux-blxbl/AI/llama.cpp/ik/build/bin/llama-server
if [ -x "$IK" ]; then
    if "$IK" --help 2>&1 | grep -q 'ubatch-pp'; then
        printf '%s[v]%s Studio грузит GGUF нашим движком (%s)\n' "$OK" "$N" "$IK"
    else
        printf '%s[!]%s Studio грузит GGUF СТАРЫМ движком:\n' "$WR" "$N"
        printf '      %s  (без --ubatch-pp и остальных патчей)\n' "$IK"
        printf '      а) Settings -> llama.cpp path -> %s/engine\n' "$Q4_ROOT"
        printf '      б) или ходить в форк как в OpenAI-провайдер (ниже)\n'
    fi
fi

printf '\n%sКак подключить в Studio:%s\n' "$CK" "$N"
printf '  1. Запусти сервер:  ./q4 run   (в отдельном терминале)\n'
printf '  2. Studio -> Providers -> новое подключение:\n'
printf '       тип:      OpenAI-совместимый / Custom (Chat Completions)\n'
printf '       base URL: %s/v1\n' "$BASE"
printf '       авторизация: оставить пустой\n'
printf '       модель:   %s\n' "$Q4_ALIAS"
printf '  3. Проверить:  ./q4 studio\n'
printf '\n%sВажно:%s Studio не передаёт в llama-server флаг --ubatch-pp.\n' "$CK" "$N"
printf '  При загрузке GGUF силами Studio prefill ~210 t/s вместо ~800.\n'
printf '  Полная скорость — когда сервер поднят через ./q4 run.\n'
