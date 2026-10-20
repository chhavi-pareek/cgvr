#!/bin/zsh
# Round 14 (pre-registered in STATE.md): D, the count-cap baseline (K 1, 2, 4, 8) against PARITY in the settings where the cap
# binds; config F+R as round 11; PARITY itself rerun in every job (it must reproduce its earlier runs field for field).
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
L=bench/logs/ieee/r14/run.log
J=bench/logs/ieee/r14/jobs; rm -f $J/*.sh(N); k=0
POL='"parity/risk strict reh wait 30" "parity/count 1 strict reh wait 30" "parity/count 2 strict reh wait 30" "parity/count 4 strict reh wait 30" "parity/count 8 strict reh wait 30"'
BASE="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --prefetch 30 60 120 --revise 60 --rev-aware charge --count 1 2 4 8"
job() {  # out model N seeds extra...
  local out=bench/logs/ieee/r14/$1 m=$2 n=$3 S=$4; shift 4
  grep -q "runs written" $out.log 2>/dev/null && return
  k=$((k+1))
  print -r -- "cd \"$PWD\"; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario museum_mem --model $m $BASE $* --agents $n --seconds 900 --seeds $S --policies $POL --csv $out.csv > $out.log 2>&1" > $J/job_$(printf %02d $k).sh
}
S0=$(seq -s ' ' 0 29); S3=$(seq -s ' ' 30 59)
job count_gran16_museum_mem_gemma2_N1000 gemma2:9b 1000 "$S3" --granular 16
job count_gran16_museum_mem_qwen2.5_N1000 qwen2.5:7b 1000 "$S3" --granular 16
job count_half_museum_mem_gemma2_N2000 gemma2:9b 2000 "$S0" --speed 0.5
job count_museum_mem_gemma2_N2000 gemma2:9b 2000 "$S3"
job count_museum_mem_gemma2_N1000 gemma2:9b 1000 "$S3"
echo "$(date +%H:%M) start, $k jobs" >> $L
ls $J/job_*.sh | xargs -P 5 -n 1 zsh
echo "$(date +%H:%M) r14 done" >> $L
