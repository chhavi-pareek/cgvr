#!/bin/zsh
# Round 22 (pre-registered in STATE.md): the two-exit room against human choices, bf16 tables from the A100. Seeds 240-269.
# Standard (std) and prefetch + revision (FR): 4 models x N 200/1000, options order-free. Finished jobs are skipped, so rerun to resume.
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r22; J=$D/jobs; L=$D/run.log
mkdir -p $J; rm -f $J/*.sh(N); k=0
S=$(seq -s " " 240 269)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored --order-free"
STD='"cascade/reh 0.2" "cascade" "view_lod" "round_robin"'
REV="\"parity/risk strict reh wait 30\" $STD \"cascade/rev-aware\" \"cascade/rev-aware reh 0.2\""
# on battery below 25%, wait for the charger before starting the next job
GUARD='while pmset -g batt | grep -q "Battery Power" && (( $(pmset -g batt | grep -Eo "[0-9]+%" | tr -d %) < 25 )); do sleep 60; done'
job() {  # stage scenario model N extra...
  local stage=$1 scn=$2 m=$3 n=$4; shift 4
  local sec=900
  for cfg in FR std; do
    local out=$D/${stage}_${cfg}_${scn}_${m%%:*}_N$n X="" POL=$STD
    [[ $cfg == FR ]] && { X="--prefetch 30 60 120 --revise 60 --rev-aware charge"; POL=$REV; }
    grep -q "runs written" $out.log 2>/dev/null && continue
    k=$((k+1))
    print -r -- "cd \"$PWD\"; $GUARD; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario $scn --model $m $COM $X $* --agents $n --seconds $sec --seeds $S --policies $POL --csv $out.csv > $out.log 2>&1" > $J/job_$(printf %02d $k).sh
  done
}
for m in qwen2.5:7b gemma2:9b llama3.1:8b mistral:7b; do
  for n in 200 1000; do job val exits $m $n; done
done
echo "$(date '+%F %H:%M') start, $k jobs, $(git rev-parse --short HEAD)" >> $L
ls $J/job_*.sh | xargs -P 6 -n 1 zsh
echo "$(date '+%F %H:%M') r22 done, $(grep -l 'runs written' $D/*.log | wc -l | tr -d ' ') of 16 jobs" >> $L
