#!/bin/zsh
# Round 25 (pre-registered in STATE.md): crowds of 5000-20000. Seeds 300-329, never run before.
# Prefetch + revision only: Qwen and Gemma x three scenarios x N 5000/10000/20000 at x1, 18 jobs, largest first.
# Finished jobs are skipped, so rerun to resume.
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r25; J=$D/jobs; L=$D/run.log
mkdir -p $J; rm -f $J/*.sh(N); k=0
S=$(seq -s " " 300 329)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored"
X="--prefetch 30 60 120 --revise 60 --rev-aware charge"
POL='"parity/risk strict reh wait 30" "cascade/reh 0.2" "cascade" "view_lod" "round_robin" "cascade/rev-aware" "cascade/rev-aware reh 0.2"'
# on battery below 25%, wait for the charger before starting the next job
GUARD='while pmset -g batt | grep -q "Battery Power" && (( $(pmset -g batt | grep -Eo "[0-9]+%" | tr -d %) < 25 )); do sleep 60; done'
for n in 20000 10000 5000; do
  for scn in station_mem museum_mem airport_mem; do
    for m in qwen2.5:7b gemma2:9b; do
      sec=900; [[ $scn == station_mem ]] && sec=1800
      out=$D/val_FR_${scn}_${m%%:*}_N$n
      grep -q "runs written" $out.log 2>/dev/null && continue
      k=$((k+1))
      print -r -- "cd \"$PWD\"; $GUARD; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario $scn --model $m $COM $X --agents $n --seconds $sec --seeds $S --policies $POL --csv $out.csv > $out.log 2>&1" > $J/job_$(printf %02d $k).sh
    done
  done
done
echo "$(date '+%F %H:%M') start, $k jobs, $(git rev-parse --short HEAD)" >> $L
ls $J/job_*.sh | xargs -P 6 -n 1 zsh
echo "$(date '+%F %H:%M') r25 done, $(grep -l 'runs written' $D/*.log | wc -l | tr -d ' ') of 18 jobs" >> $L
