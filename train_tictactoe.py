"""Train MuZero on Tic-Tac-Toe by self-play until it plays perfectly.

    python train_tictactoe.py                # train, save checkpoints/tictactoe.msgpack
    python train_tictactoe.py --iterations 50
"""
import argparse
import json
import os
from dataclasses import replace

from games.tictactoe import TicTacToe
from games.tictactoe_solver import (all_positions, evaluate_policy, is_perfect,
                                    optimal_moves, policy_table)
from muzero import MuZeroConfig
from muzero.network import make_network
from muzero.trainer import make_agent, save_checkpoint, train

TTT_CONFIG = MuZeroConfig(
    hidden_size=64,
    width=128,
    num_simulations=50,
    num_parallel_games=128,
    temperature_moves=6,
    buffer_games=4000,
    unroll_steps=5,
    batch_size=256,
    learning_rate=3e-3,
    lr_decay_steps=64000,
    train_steps_per_iteration=32,
    max_iterations=2000,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=TTT_CONFIG.max_iterations)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many consecutive perfect evaluations")
    ap.add_argument("--out", default="checkpoints/tictactoe.msgpack")
    args = ap.parse_args()

    cfg = replace(TTT_CONFIG, max_iterations=args.iterations, seed=args.seed)
    game = TicTacToe()
    positions = all_positions()
    # Same architecture train() builds internally (flax modules are plain config).
    net = make_network(game.num_actions, game.obs_shape, cfg)
    mcts_act, policy_act = make_agent(game, net, cfg)
    # A deeper search exploits model errors on rare lines, so "perfect" must also hold there.
    deep_act, _ = make_agent(game, net, replace(cfg, num_simulations=4 * cfg.num_simulations))
    streak = [0]

    def evaluate(params):
        m = evaluate_policy(policy_table(lambda o, l: mcts_act(params, o, l), game, positions),
                            positions, random_games=0)
        deep = evaluate_policy(policy_table(lambda o, l: deep_act(params, o, l), game, positions),
                               positions, random_games=0)
        raw = policy_table(lambda o, l: policy_act(params, o, l), game, positions)
        perfect = is_perfect(m) and is_perfect(deep)
        streak[0] = streak[0] + 1 if perfect else 0
        out = {"opt_reach": m["optimal_reachable"], "opt_all": m["optimal_all"],
               "losses": m["exhaustive_as_X"][2] + m["exhaustive_as_O"][2],
               "deep_losses": deep["exhaustive_as_X"][2] + deep["exhaustive_as_O"][2],
               "raw_opt_all": float(sum(raw[b] in optimal_moves(b) for b in positions) / len(positions)),
               "perfect_streak": streak[0]}
        return out, streak[0] >= args.patience

    net, params, history = train(game, cfg, evaluate=evaluate, eval_every=args.eval_every)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_checkpoint(args.out, params, cfg)
    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
