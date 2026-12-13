#!/usr/bin/env bash
# ============================================================================
#  ctxsweep.sh — как размер контекста влияет на скорость
#  Обнаружено: ctx 32768 неожиданно дал 11-14 tok/s вместо 61.7 при 16384.
#  Проверяем, где перелом.
# ============================================================================
set -uo pipefail
Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$Q4_ROOT/bin/linux-cuda/llama-server"
M="$Q4_ROOT/models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
P="$Q4_ROOT/models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf"
PORT=8201

for CTX in 8192 16384 24576 32768 65536; do
    pkill -9 -f "llama-server.*--port $PORT" 2>/dev/null; sleep 3
    for _ in $(seq 1 15); do
        f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "${f:-0}" -gt 5500 ] && break; sleep 1
    done

    "$BIN" -m "$M" --ple "$P" --port $PORT -c $CTX -ngl 999 -fa on \
        -ctk q8_0 -ctv q8_0 --lazy-mode on --load-mode none \
        --cpu-moe --moe-cache-cpu-share 0.95 \
        --spec-type draft-mtp --spec-draft-n-max 1 \
        --no-warmup > "/tmp/cs_$CTX.log" 2>&1 &
    PID=$!
    ok=0
    for _ in $(seq 1 100); do grep -q "listening on" "/tmp/cs_$CTX.log" 2>/dev/null && { ok=1; break; }; sleep 1; done

    if [ "$ok" = 1 ]; then
        V=$(python3 - "$PORT" <<'PY' 2>/dev/null
import json,sys,time,urllib.request
url=f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
def c(p,n):
    b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}).encode()
    r=urllib.request.Request(url,data=b,headers={"Content-Type":"application/json"})
    t=time.time(); o=json.loads(urllib.request.urlopen(r,timeout=900).read()); return o["usage"],time.time()-t
c("привет",4)
v=[]
for _ in range(2):
    u,dt=c("Объясни подробно, как работает MoE.",200); v.append(u["completion_tokens"]/dt)
print(round(max(v),1))
PY
)
        VR=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        echo "ctx=$CTX  $V tok/s  VRAM ${VR} MiB"
    else
        echo "ctx=$CTX  FAIL"
    fi
    kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 5
done
echo END