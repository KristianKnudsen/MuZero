"""Play against the trained agent in the terminal.

    python play_tictactoe.py [checkpoints/tictactoe.msgpack] [--o]   (--o: you play O)
Cells are numbered 0-8:
    0 1 2
    3 4 5
    6 7 8
"""
import argparse

import jax.numpy as jnp

from games.tictactoe import TicTacToe, render
from muzero.network import make_network
from muzero.trainer import load_checkpoint, make_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="checkpoints/tictactoe.msgpack")
    ap.add_argument("--o", action="store_true", help="play as O (agent starts)")
    args = ap.parse_args()

    params, cfg = load_checkpoint(args.checkpoint)
    game = TicTacToe()
    mcts_act, _ = make_agent(game, make_network(game.num_actions, game.obs_shape, cfg), cfg)
    human = -1 if args.o else 1
    s = game.init()
    while not bool(s.done):
        print("\n" + render(s.board))
        if int(s.player) == human:
            legal = [i for i in range(9) if bool(game.legal_actions(s)[i])]
            a = None
            while a not in legal:
                try:
                    a = int(input(f"your move {legal}: "))
                except ValueError:
                    pass
        else:
            a = int(mcts_act(params, game.observation(s)[None], game.legal_actions(s)[None])[0])
            print(f"agent plays {a}")
        s, _, _ = game.step(s, jnp.int32(a))
    print("\n" + render(s.board))
    w = int(s.winner)
    print("draw" if w == 0 else ("you win!" if w == human else "agent wins"))


if __name__ == "__main__":
    main()
