#!/bin/zsh
# Round 23 (pre-registered in STATE.md): Qwen2.5-32B tables (A100, AWQ), 3 scenarios with memory x N 1000/2000 x speed 1 and
# 0.301, standard (std) and prefetch + revision (FR), seeds 270-299. Finished jobs are skipped, so rerun to resume.
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r23; J=$D/jobs; L=$D/run.log
mkdir -p $J; rm -f $J/*.sh(N); k=0
S=$(seq -s " " 270 299)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored"
STD='"cascade/reh 0.2" "cascade" "view_lod" "round_robin" "parity/risk strict reh wait 30"'
REV="$STD \"cascade/rev-aware\" \"cascade/rev-aware reh 0.2\""
GUARD='while pmset -g batt | grep -q "Battery Power" && (( $(pmset -g batt | grep -Eo "[0-9]+%" | tr -d %) < 25 )); do sleep 60; done'
for scn in station_mem museum_mem airport_mem; do
  sec=900; [[ $scn == station_mem ]] && sec=1800
  for n in 2000 1000; do
    for sp in 1 0.301; do
      for cfg in FR std; do
        out=$D/val_${cfg}_${scn}_qwen2.5_32b_N${n}_x$sp X="" POL=$STD
        [[ $cfg == FR ]] && { X="--prefetch 30 60 120 --revise 60 --rev-aware charge"; POL=$REV; }
        grep -q "runs written" $out.log 2>/dev/null && continue
        k=$((k+1))
        print -r -- "cd \"$PWD\"; $GUARD; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario $scn --model qwen2.5:32b $COM $X --speed $sp --agents $n --seconds $sec --seeds $S --policies $POL --csv $out.csv > $out.log 2>&1" > $J/job_$(printf %02d $k).sh
      done
    done
  done
done
echo "$(date '+%F %H:%M') start, $k jobs, $(git rev-parse --short HEAD)" >> $L
ls $J/job_*.sh | xargs -P 6 -n 1 zsh
echo "$(date '+%F %H:%M') r23 done, $(grep -l 'runs written' $D/*.log | wc -l | tr -d ' ') of 24 jobs" >> $L
