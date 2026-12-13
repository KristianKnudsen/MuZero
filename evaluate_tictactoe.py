"""Prove a trained checkpoint plays perfect Tic-Tac-Toe.

    python evaluate_tictactoe.py [checkpoints/tictactoe.msgpack] [--sims N]

Checks, for the greedy MCTS agent (and the raw policy network for comparison):
  * exhaustive: agent as X and as O against EVERY possible opponent move sequence
  * optimal-move rate vs an exact minimax solver (all 4520 positions, and the
    positions the agent can actually reach)
  * agent vs itself, and 1000 games vs a random opponent
"""
import argparse
from dataclasses import replace

from games.tictactoe import TicTacToe
from games.tictactoe_solver import all_positions, evaluate_policy, is_perfect, policy_table
from muzero.network import make_network
from muzero.trainer import load_checkpoint, make_agent


def report(name, m):
    wx, dx, lx = m["exhaustive_as_X"]
    wo, do, lo = m["exhaustive_as_O"]
    w, d, l = m["vs_random"]
    print(f"\n== {name} ==")
    print(f"  optimal moves, all 4520 positions     : {100 * m['optimal_all']:.2f}%")
    print(f"  optimal moves, {m['reachable_positions']:4d} agent-reachable : {100 * m['optimal_reachable']:.2f}%")
    print(f"  vs every opponent line, as X (W/D/L)  : {wx}/{dx}/{lx}")
    print(f"  vs every opponent line, as O (W/D/L)  : {wo}/{do}/{lo}")
    print(f"  self-play result                      : {'draw' if m['selfplay_winner'] == 0 else 'decisive!'}")
    print(f"  vs random, 1000 games (W/D/L)         : {w}/{d}/{l}")
    print(f"  PERFECT: {is_perfect(m)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="checkpoints/tictactoe.msgpack")
    ap.add_argument("--sims", type=int, default=None, help="override number of MCTS simulations")
    args = ap.parse_args()

    params, cfg = load_checkpoint(args.checkpoint)
    if args.sims:
        cfg = replace(cfg, num_simulations=args.sims)
    game = TicTacToe()
    net = make_network(game.num_actions, game.obs_shape, cfg)
    mcts_act, policy_act = make_agent(game, net, cfg)
    positions = all_positions()

    mcts = evaluate_policy(policy_table(lambda o, l: mcts_act(params, o, l), game, positions), positions)
    report(f"MuZero + MCTS ({cfg.num_simulations} simulations)", mcts)
    raw = evaluate_policy(policy_table(lambda o, l: policy_act(params, o, l), game, positions), positions)
    report("Raw policy network (no search)", raw)


if __name__ == "__main__":
    main()
