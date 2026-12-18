#!/bin/zsh
setopt sh_word_split
# Round 24 screen (rule in STATE.md): the visit ledger on the development pair, Qwen museum with memory, seeds 0-29,
# prefetch + revision, N 1000 and 2000. PARITY and C-rev beside six variants (drain 0.005/0.01/0.02 nats/s x depth 10/20).
cd "/Users/user/Documents/Sem VII Notes/CGVR (CS373IA)/EL/cgvr"
D=bench/logs/ieee/r24; mkdir -p $D; L=$D/run.log
S=$(seq -s " " 0 29)
COM="--cache --fill --fixed-share --risk 0.2 0.5 --rehearse 0.2 --max-wait 30 --strict --kernel factored --prefetch 30 60 120 --revise 60 --rev-aware charge"
echo "$(date '+%F %H:%M') screen start, $(git rev-parse --short HEAD)" >> $L
for n in 1000 2000; do
  out=$D/screen_FR_museum_mem_qwen2.5_N$n
  grep -q "runs written" $out.log 2>/dev/null && continue
  PYTHONPATH=. .venv/bin/python -u -m bench.llm_agents --scenario museum_mem --model qwen2.5:7b $COM --visit 0.005 0.01 0.02 --visit-cap 10 20 \
    --agents $n --seconds 900 --seeds ${=S} --policies "parity/risk strict reh wait 30" "cascade/rev-aware" \
    "parity/visit 0.005 10 strict reh wait 30" "parity/visit 0.005 20 strict reh wait 30" "parity/visit 0.01 10 strict reh wait 30" \
    "parity/visit 0.01 20 strict reh wait 30" "parity/visit 0.02 10 strict reh wait 30" "parity/visit 0.02 20 strict reh wait 30" \
    --csv $out.csv > $out.log 2>&1 &
done
wait
echo "$(date '+%F %H:%M') screen done" >> $L
