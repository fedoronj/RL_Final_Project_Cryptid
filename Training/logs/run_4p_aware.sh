#!/bin/bash
# 4p PPO with opponent-aware beliefs (Belief.aware_beliefs) as the belief input.
# Identical to run_4p_antiargmax.sh (200k boards, 60% argmax / 20% greedy / 20% random
# seats, 2M steps from scratch, seed 1) except --aware-beliefs, so it is a clean ablation.
# Target to beat: AwareArgmaxPlayer, 55.0% vs 3 argmax on the 4p test set (eval_aware_4p_vs_argmax.log).
cd "$(dirname "$0")/.."
P=/c/venvs/cryptid/Scripts/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
POOL=/c/cryptid_data/setups_4p_large

$P ppo.py --num-players 4 --setups-dir "$POOL" --aware-beliefs \
   --greedy-prob 0.2 --argmax-prob 0.6 \
   --num-envs 12 --total-timesteps 2000000 --ent-coef 0.01 --seed 1 \
   --env-id Cryptid-4p-aware > logs/train_4p_aware.log 2>&1
echo "training done $(date)"

model=$(ls -td /c/cryptid_data/runs/Cryptid-4p-aware__ppo__* | head -1)/agent.pt
for opp in argmax greedy mixed random; do
  $P evaluate.py --players 4 --model "$model" --opponent $opp --games 1000 --compare \
     > logs/eval_4p_aware_vs_$opp.log 2>&1 &
done
for opp in argmax mixed; do
  $P evaluate.py --players 4 --model "$model" --setups "$POOL" --opponent $opp --games 1000 --compare \
     > logs/eval_4p_aware_vs_${opp}_TRAINSETUPS.log 2>&1 &
done
wait
echo "eval done $(date)"
