#!/bin/bash
cd "$HOME/qwen4-turbo-4060"
M=models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
P=models/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf
BASE="-m $M --ple $P -c 32768 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode on --load-mode none --cpu-moe --moe-cache-mib 3584 --moe-cache-cpu-share 0 --backend-sampling -t 8 -tb 8 -b 2048 -ub 8 --spec-type draft-mtp --spec-draft-n-max 2 --no-warmup"

run() {
  local label="$1"; local port="$2"; shift 2
  pkill -9 -f "port $port" 2>/dev/null
  sleep 3
  Q4_NO_AUTOTUNE=1 ./bin/linux-cuda/llama-server $BASE --port $port "$@" > /tmp/iso_$label.log 2>&1 &
  local PID=$!
  for i in $(seq 1 120); do grep -q listening /tmp/iso_$label.log 2>/dev/null && break; sleep 1; done
  local V
  V=$(python3 -c "
import json,urllib.request,time
def c(p,n):
    b=json.dumps({'messages':[{'role':'user','content':p}],'max_tokens':n,'temperature':0}).encode()
    r=urllib.request.Request('http://127.0.0.1:$port/v1/chat/completions',data=b,headers={'Content-Type':'application/json','Authorization':'Bearer test123'})
    t=time.time(); o=json.loads(urllib.request.urlopen(r,timeout=900).read()); return o['usage'],time.time()-t
c('hi',4)
v=[]
for _ in range(3):
    u,dt=c('Explain MoE in detail.',200); v.append(u['completion_tokens']/dt)
print(round(max(v),1))
" 2>/dev/null)
  echo "$label -> ${V:-FAIL}"
  kill -9 $PID 2>/dev/null
  wait $PID 2>/dev/null
  sleep 4
}

run clean   8240
run jinja   8241 --jinja
run apikey  8242 --api-key test123
run ctxcp   8243 --ctx-checkpoints 8
run reuse   8244 --cache-reuse 256
run metrics 8245 --metrics --slots
