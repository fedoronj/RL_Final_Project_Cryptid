#!/bin/bash
# DPPO comparison WITHOUT the Bayesian crutch.
# In run_dppo_comparison.sh DPPO could not help: (1) the belief input + belief bias
# (alpha * belief on the search logits) hand the agent the Bayesian policy at step 0,
# so the policy never collapses, and (2) against greedy/argmax opponents on 5,000
# reused boards the win rate rose every block, so DPPO only ever shrank C_H
# (0.01 -> 0.0022) and behaved like fixed 0.001.
# Here: --no-use-beliefs (no belief input, no belief bias), random opponents only,
# 200k-board pool (no memorisation), 500k steps (short proof of concept), 3 seeds per setting, LR annealing off.
cd "$(dirname "$0")/.."
P=/c/venvs/cryptid/Scripts/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
POOL=/c/cryptid_data/setups_4p_large
COMMON="--num-players 4 --no-use-beliefs --greedy-prob 0 --argmax-prob 0 --setups-dir $POOL
        --total-timesteps 500000 --no-anneal-lr --no-async-envs"
declare -A RUNS=(
  [fixed0.001]="--ent-coef 0.001"
  [fixed0.01]="--ent-coef 0.01"
  [fixed0.05]="--ent-coef 0.05"
  [dppo]="--dppo --ent-coef 0.01"
)
SEEDS="1 2 3"
for name in "${!RUNS[@]}"; do
  for s in $SEEDS; do
    $P ppo.py $COMMON ${RUNS[$name]} --seed $s --env-id Cryptid-4p-nb-$name \
       > logs/train_4p_nb_${name}_s$s.log 2>&1 &
  done
done
wait
echo "training done $(date)"

# Evaluate every model on the 500 held-out 4p setups (1,000 games each)
for name in "${!RUNS[@]}"; do
  for s in $SEEDS; do
    model=$(ls -td /c/cryptid_data/runs/Cryptid-4p-nb-${name}__ppo__${s}__* | head -1)/agent.pt
    for opp in random mixed; do
      $P evaluate.py --players 4 --model "$model" --opponent $opp --games 1000 --compare \
         > logs/eval_4p_nb_${name}_s${s}_vs_$opp.log 2>&1 &
    done
  done
  wait
done
# baselines once (same games)
for opp in random mixed; do
  $P evaluate.py --players 4 --model "$model" --opponent $opp --games 1000 --compare random greedy \
     > logs/eval_4p_nb_baselines_vs_$opp.log 2>&1 &
done
wait
echo "eval done $(date)"
