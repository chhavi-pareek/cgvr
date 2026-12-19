#!/bin/zsh
# Round 27 (pre-registered in STATE.md): PARITY's parameters with revision. Seeds 360-389, never run before.
# Part B: nine one-at-a-time variants of PARITY in the Gemma museum, N 1000/2000 (18 short jobs, first).
# Part A: the cap at 5, 10 and 20 nats in all 24 settings, PARITY and the six rivals with revision (72 jobs).
# Finished jobs are skipped, so rerun to resume.
setopt sh_word_split
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r27; J=$D/jobs; L=$D/run.log
mkdir -p $J; rm -f $J/*.sh(N); k=0
S=$(seq -s " " 360 389)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored --prefetch 30 60 120 --revise 60 --rev-aware charge"
POL='"parity/risk strict reh wait 30" "cascade/reh 0.2" "cascade" "view_lod" "round_robin" "cascade/rev-aware" "cascade/rev-aware reh 0.2"'
# on battery below 25%, wait for the charger before starting the next job
GUARD='while pmset -g batt | grep -q "Battery Power" && (( $(pmset -g batt | grep -Eo "[0-9]+%" | tr -d %) < 25 )); do sleep 60; done'
job() {  # out, seconds, scenario, model, N, policies, extra flags (later flags override COM's)
  grep -q "runs written" $1.log 2>/dev/null && return
  k=$((k+1))
  print -r -- "cd \"$PWD\"; $GUARD; PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario $3 --model $4 $COM $7 --agents $5 --seconds $2 --seeds $S --policies $6 --csv $1.csv > $1.log 2>&1" > $J/job_$(printf %03d $k).sh
}
# Part B: variant name, extra flags, PARITY's condition name under them
for n in 2000 1000; do
  for v in "A0.1|--risk 0.1 0.5|parity/risk strict reh wait 30" "A0.4|--risk 0.4 0.5|parity/risk strict reh wait 30" \
           "X0.25|--risk 0.2 0.25|parity/risk strict reh wait 30" "rho0|--rehearse 0|parity/risk strict wait 30" \
           "rho0.4|--rehearse 0.4|parity/risk strict reh wait 30" "W15|--max-wait 15|parity/risk strict reh wait 15" \
           "W60|--max-wait 60|parity/risk strict reh wait 60" "tau0.25|--tau 0.25|parity/risk strict reh wait 30" \
           "tau1|--tau 1|parity/risk strict reh wait 30"; do
    IFS='|' read -r name flags pol <<< "$v"
    job $D/var_${name}_museum_mem_gemma2_N$n 900 museum_mem gemma2:9b $n "\"$pol\"" "$flags"
  done
done
# Part A: largest first (the station runs 1800 s)
for n in 2000 1000; do
  for scn in station_mem museum_mem airport_mem; do
    for m in qwen2.5:7b gemma2:9b llama3.1:8b mistral:7b; do
      sec=900; [[ $scn == station_mem ]] && sec=1800
      for cap in 5 10 20; do
        job $D/cap${cap}_${scn}_${m%%:*}_N$n $sec $scn $m $n "$POL" "--cap $cap"
      done
    done
  done
done
echo "$(date '+%F %H:%M') start, $k jobs, $(git rev-parse --short HEAD)" >> $L
ls $J/job_*.sh | xargs -P 6 -n 1 zsh
echo "$(date '+%F %H:%M') r27 done, $(grep -l 'runs written' $D/*.log | wc -l | tr -d ' ') of 90 jobs" >> $L
