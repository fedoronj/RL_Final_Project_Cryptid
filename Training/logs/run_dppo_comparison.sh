#!/bin/bash
# DPPO comparison for the report: 3 fixed entropy coefficients vs DPPO.
# Same players, opponents, steps and seed; LR annealing off so C_H matters all run.
cd "$(dirname "$0")/.."
P=/c/venvs/cryptid/Scripts/python.exe
# one math thread per process: 4 trainers x 4 env workers already fill 16 cores,
# and multithreaded NumPy/PyTorch on top of that made each run ~4x slower
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COMMON="--num-players 4 --total-timesteps 1024000 --seed 1 --no-anneal-lr"
declare -A RUNS=(
  [fixed0.001]="--ent-coef 0.001"
  [fixed0.01]="--ent-coef 0.01"
  [fixed0.05]="--ent-coef 0.05"
  [dppo]="--dppo --ent-coef 0.01"
)
for name in "${!RUNS[@]}"; do
  $P ppo.py $COMMON ${RUNS[$name]} --env-id Cryptid-4p-ent-$name > logs/train_4p_ent_$name.log 2>&1 &
done
wait
echo "training done $(date)"
# Evaluate each model on the 500 held-out 4p setups
for name in "${!RUNS[@]}"; do
  model=$(ls -td /c/cryptid_data/runs/Cryptid-4p-ent-${name}__ppo__* | head -1)/agent.pt
  for opp in mixed greedy argmax; do
    $P evaluate.py --players 4 --model "$model" --opponent $opp --games 500 --compare > logs/eval_4p_ent_${name}_vs_$opp.log 2>&1 &
  done
done
wait
echo "eval done $(date)"
