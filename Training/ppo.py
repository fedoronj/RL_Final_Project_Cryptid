# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# make project-root modules (Player, Cryptid, Agent, ...) importable when run from Training/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# --negated must take effect before Board is imported (it fixes the clue list)
if "--negated" in sys.argv:
    os.environ["CRYPTID_NEGATED"] = "1"

from Agent import Agent
from Player import RandomPlayer
from Player import GreedyBayesianPlayer
from Player import ArgmaxSearchPlayer
from Player import PPOPlayer
from Cryptid import Cryptid, RUNS_ROOT
from CryptidEnv import CryptidEnv
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "CartPole-v1"
    """the id of the environment"""
    total_timesteps: int = 5000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 4
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # Cryptid-specific arguments
    num_players: int = 3
    """players per game, 3-5 (the agent + num_players-1 opponents); trains on setups / setups_4p / setups_5p"""
    greedy_prob: float = 0.5
    """chance that each opponent seat is a GreedyBayesianPlayer, drawn per seat per game"""
    argmax_prob: float = 0.0
    """chance that each opponent seat is an ArgmaxSearchPlayer; the rest (1 - greedy - argmax) are RandomPlayers"""
    negated: bool = False
    """use negated clues too (48 clue types); trains on SETUPS_ROOT/setups_neg"""
    setups_dir: Optional[str] = None
    """folder of training setups; None = SETUPS_ROOT/setups[_4p|_5p] (5,000 setups)"""
    procedural_setups: bool = False
    """generate a brand-new setup every game instead of sampling the fixed setup folder
    (no board is seen twice, so the agent cannot memorise boards; ~50 ms extra per game)"""
    aware_beliefs: bool = False
    """belief input = opponent-aware beliefs (worlds weighted by where opponents searched,
    Belief.aware_beliefs) instead of plain token-consistent beliefs; same obs size"""
    use_beliefs: bool = True
    """append the Bayesian target probabilities to the observation; --no-use-beliefs
    removes them (and the belief bias), so the agent must learn deduction from raw tokens"""
    belief_bias: bool = True
    """add alpha * belief to the search logits (Agent.belief_bias); forced off without beliefs"""
    checkpoint_every: int = 250000
    """also save checkpoint_<step>.pt next to agent.pt every this many env steps (0 = only the final agent.pt);
    a stopped run can then be evaluated with evaluate.py --model .../checkpoint_<step>.pt"""
    async_envs: bool = True
    """run each env in its own process (AsyncVectorEnv) instead of one after another"""
    init_model: Optional[str] = None
    """agent.pt to start from (path, or 'latest' for the newest under RUNS_ROOT); None = fresh network"""

    # Dynamic PPO (DPPO) entropy coefficient. Off by default: C_H stays at ent_coef.
    # When on, ent_coef is only the starting value of C_H.
    dppo: bool = False
    """adjust the entropy coefficient C_H during training from the win rate (Dynamic PPO)"""
    dppo_window: int = 10
    """iterations per block: C_H is updated once per block, comparing this block's win rate to the last block's"""
    dppo_c_minus: float = 0.95
    """C-: C_H is multiplied by this when the win rate improved (< 1: explore less)"""
    dppo_c_plus: float = 1.05
    """C+: C_H is multiplied by this when the win rate did not improve (> 1: explore more)"""
    dppo_c_h_min: float = 0.001
    """C_H,min: fixed lower bound on C_H"""
    dppo_c_h_max: float = 0.05
    """C_H,max: fixed upper bound on C_H"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def mixed_opponent_factory(greedy_prob, argmax_prob=0.0):
    """Each opponent seat is independently greedy (prob greedy_prob), argmax
    (prob argmax_prob) or random (the rest). The choice comes from the per-seat
    seed, so a given env seed always produces the same opponents; with
    argmax_prob=0 the draw is identical to the old greedy/random mix."""
    if greedy_prob + argmax_prob > 1:
        raise ValueError(f"greedy_prob + argmax_prob = {greedy_prob + argmax_prob} > 1")
    def factory(eng, seat, seed):
        u = np.random.default_rng(seed).random()
        if u < greedy_prob:
            return GreedyBayesianPlayer(eng, seed=seed)
        if u < greedy_prob + argmax_prob:
            return ArgmaxSearchPlayer(eng, seed=seed)
        return RandomPlayer(seed=seed)
    return factory


def resolve_model_path(init_model):
    if init_model == "latest":
        models = sorted(RUNS_ROOT.glob("*/agent.pt"), key=lambda p: p.stat().st_mtime)
        if not models:
            raise FileNotFoundError(f"--init-model latest: no agent.pt under {RUNS_ROOT}")
        return models[-1]
    return Path(init_model)


def make_env(env_id, idx, capture_video, run_name, greedy_prob, num_players=3, argmax_prob=0.0,
             procedural=False, setups_dir=None, aware_beliefs=False, use_beliefs=True):

    def thunk():
        # setups folder (default one for this count if None), or a fresh random setup every game
        engine = Cryptid(n_players=num_players, setups_dir=setups_dir, procedural=procedural)
        env = CryptidEnv(engine, opponent_factory=mixed_opponent_factory(greedy_prob, argmax_prob),
                         use_beliefs=use_beliefs, aware_beliefs=aware_beliefs)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    return thunk

def dppo_entropy_coeff(p_cur, p_prev, c_h, c_minus, c_plus, c_h_min, c_h_max):
    """One DPPO update of the entropy coefficient C_H (equation 3).

    p_cur, p_prev:    performance metric P for this block and the previous one
                      (here: the agent's win rate over a block of iterations)
    c_h:              the current entropy coefficient
    c_minus, c_plus:  multipliers; c_minus < 1 shrinks C_H, c_plus > 1 grows it
    c_h_min, c_h_max: fixed bounds that C_H is clipped to

    Performance improved -> lower C_H (exploit what is working).
    Otherwise            -> raise C_H (explore more).
    """
    if p_cur > p_prev:
        return max(c_h * c_minus, c_h_min)
    return min(c_h * c_plus, c_h_max)

if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.num_players not in (3, 4, 5):
        raise ValueError(f"--num-players must be 3, 4 or 5, got {args.num_players}")
    # untouched default: name runs by player count
    if args.env_id == "CartPole-v1":                 
        args.env_id = f"Cryptid-{args.num_players}p"
    if not args.use_beliefs:
        # the bias reads the last n_hex obs values, which are only beliefs when use_beliefs is on
        args.belief_bias = False
        args.aware_beliefs = False
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(str(RUNS_ROOT / run_name))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    vec_env_cls = gym.vector.AsyncVectorEnv if args.async_envs else gym.vector.SyncVectorEnv
    envs = vec_env_cls(
        [make_env(args.env_id, i, args.capture_video, run_name, args.greedy_prob, args.num_players,
                  args.argmax_prob, args.procedural_setups, args.setups_dir, args.aware_beliefs,
                  args.use_beliefs)
         for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    n_actions = int(envs.single_action_space.n)
    agent = Agent(obs_dim, n_actions, belief_bias=args.belief_bias).to(device)
    if args.init_model:
        init_path = resolve_model_path(args.init_model)
        ckpt = torch.load(init_path, map_location=device)
        if ckpt.get("aware_beliefs", False) != args.aware_beliefs:
            print(f"Note: {init_path} was trained with aware_beliefs={ckpt.get('aware_beliefs', False)}; "
                  f"this run has aware_beliefs={args.aware_beliefs} (same input size, belief input changes)")
        if ckpt.get("negated", False) != args.negated:
            raise ValueError(f"{init_path} was trained with negated="
                             f"{ckpt.get('negated', False)}; this run has negated={args.negated}")
        if (ckpt["obs_dim"], ckpt["n_actions"]) != (obs_dim, n_actions):
            raise ValueError(f"{init_path} was trained with obs_dim={ckpt['obs_dim']}, "
                             f"n_actions={ckpt['n_actions']}; this env has "
                             f"obs_dim={obs_dim}, n_actions={n_actions}")
        # strict=False: an old checkpoint has no belief_alpha, so it keeps alpha_init
        agent.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Loaded initial weights from {init_path}")
        writer.add_text("init_model", str(init_path))
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    masks = torch.zeros((args.num_steps, args.num_envs, n_actions), dtype=torch.bool).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, infos = envs.reset(seed=args.seed)
    next_mask = torch.tensor(np.stack(infos["action_mask"]), dtype=torch.bool).to(device)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    def save_model(filename, step):
        """Save the network and everything PPOPlayer needs to rebuild its input."""
        save_path = RUNS_ROOT / run_name / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": agent.state_dict(),
                "obs_dim": obs_dim,
                "n_actions": n_actions,
                "negated": args.negated,
                "aware_beliefs": args.aware_beliefs,
                "use_beliefs": args.use_beliefs,
                "n_players": args.num_players,
                "global_step": step,
                "args": vars(args),
            },
            save_path,
        )
        print(f"Saved model to {save_path}")

    # Entropy coefficient C_H. Fixed at ent_coef unless --dppo is on.
    c_h = args.ent_coef
    # DPPO performance metric P = win rate. One win rate is about 200 games
    # per iteration, too noisy to compare directly (+-3 points by chance), so
    # the wins of `dppo_window` iterations are pooled into one block and
    # blocks are compared.
    block_wins = []          # 1/0 per finished game in the current block
    p_previous = None        # win rate of the previous block (None until one has finished)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            masks[step] = next_mask
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs, next_mask)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_mask = torch.tensor(np.stack(infos["action_mask"]), dtype=torch.bool).to(device)
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                        block_wins.append(float(np.asarray(info["episode"]["r"]).item() > 0))
                        # win (1) / loss (0) split by opponent mix, e.g. "2_greedy" or
                        # "1_greedy_1_argmax" (argmax count only shown when argmax is in the mix)
                        if "n_greedy" in info:
                            win = float(np.asarray(info["episode"]["r"]).item() > 0)
                            key = f"{info['n_greedy']}_greedy"
                            if args.argmax_prob > 0:
                                key += f"_{info['n_argmax']}_argmax"
                            writer.add_scalar(f"win_by_opponents/{key}", win, global_step)

        # DPPO: at the end of each block, compare its win rate with the previous
        # block's and update C_H. C_H then stays fixed for the next block.
        if args.dppo and iteration % args.dppo_window == 0 and block_wins:
            p_current = float(np.mean(block_wins))
            if p_previous is not None:
                c_h = dppo_entropy_coeff(p_current, p_previous, c_h,
                                         args.dppo_c_minus, args.dppo_c_plus,
                                         args.dppo_c_h_min, args.dppo_c_h_max)
            print(f"DPPO block ending iteration {iteration}: P_current={p_current:.3f}, "
                  f"P_previous={p_previous if p_previous is None else round(p_previous, 3)}, "
                  f"C_H -> {c_h:.5f}")
            writer.add_scalar("dppo/block_win_rate", p_current, global_step)
            p_previous = p_current
            block_wins = []
        writer.add_scalar("charts/ent_coef", c_h, global_step)

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_masks = masks.reshape((-1, n_actions))

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_masks[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                # c_h is args.ent_coef, or the DPPO value set at the last block boundary
                loss = pg_loss - c_h * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        # periodic checkpoint: crossed another multiple of checkpoint_every this iteration
        if (args.checkpoint_every > 0 and iteration < args.num_iterations
                and global_step // args.checkpoint_every
                > (global_step - args.batch_size) // args.checkpoint_every):
            save_model(f"checkpoint_{global_step}.pt", global_step)

    # final model (evaluate.py, PPOPlayer and --init-model latest look for agent.pt)
    save_model("agent.pt", global_step)
    
    envs.close()
    writer.close()