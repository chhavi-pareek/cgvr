#!/bin/zsh
# Round 20 (pre-registered in STATE.md): C-rev with rehearsal against C-rev, PARITY and cascade with rehearsal. Seeds 180-209, never run before.
# Prefetch + revision only: 24 settings at x1, then 12 pairs at x0.5. Finished jobs are skipped, so rerun to resume.
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r20; J=$D/jobs; L=$D/run.log
mkdir -p $J; rm -f $J/*.sh(N); k=0
S=$(seq -s " " 180 209)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored"
STD='"cascade/reh 0.2" "cascade" "view_lod" "round_robin"'
REV="\"parity/risk strict reh wait 30\" \"cascade/reh 0.2\" \"cascade/rev-aware\" \"cascade/rev-aware reh 0.2\""
# on battery below 25%, wait for the charger before starting the next job
GUARD='while pmset -g batt | grep -q "Battery Power" && (( $(pmset -g batt | grep -Eo "[0-9]+%" | tr -d %) < 25 )); do sleep 60; done'
job() {  # stage scenario model N extra...
  local stage=$1 scn=$2 m=$3 n=$4; shift 4
  local sec=900; [[ $scn == station_mem ]] && sec=1800
  for cfg in FR; do
    local out=$D/${stage}_${cfg}_${scn}_${m%%:*}_N$n X="" POL=$STD
    [[ $cfg == FR ]] && { X="--prefetch 30 60 120 --revise 60 --rev-aware charge"; POL=$REV; }
    grep -q "runs written" $out.log 2>/dev/null && continue
    k=$((k+1))
    print -r -- "cd \"$PWD\"; $GUARD; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario $scn --model $m $COM $X $* --agents $n --seconds $sec --seeds $S --policies $POL --csv $out.csv > $out.log 2>&1" > $J/job_$(printf %02d $k).sh
  done
}
for scn in station_mem airport_mem museum_mem; do
  for m in qwen2.5:7b gemma2:9b llama3.1:8b mistral:7b; do
    for n in 1000 2000; do job val $scn $m $n; done
  done
done
for scn in station_mem airport_mem museum_mem; do
  for m in qwen2.5:7b gemma2:9b llama3.1:8b mistral:7b; do job half $scn $m 2000 --speed 0.5; done
done
echo "$(date '+%F %H:%M') start, $k jobs, $(git rev-parse --short HEAD)" >> $L
ls $J/job_*.sh | xargs -P 6 -n 1 zsh
echo "$(date '+%F %H:%M') r20 done, $(grep -l 'runs written' $D/*.log | wc -l | tr -d ' ') of 36 jobs" >> $L
