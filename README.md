# MuZero (JAX / Flax)

A small, game-agnostic MuZero. Tic-Tac-Toe is the test bed: the agent learns it from
self-play alone and is then *proven* perfect against an exact minimax solver.

```
muzero/            game-agnostic core (never imports games/)
  game.py          Game protocol every game implements
  config.py        MuZeroConfig
  network.py       representation h, dynamics g, prediction f (Flax linen MLPs)
  mcts.py          jitted, vmappable MCTS over the learned model
  selfplay.py      batched self-play (vmap over games, scan over moves)
  replay.py        replay buffer + value/reward/policy targets
  trainer.py       loss, optimiser, train loop, checkpoints, greedy agent
games/
  tictactoe.py         pure-JAX Tic-Tac-Toe
  tictactoe_solver.py  exact minimax solver + perfect-play evaluation
train_tictactoe.py     train until perfect, save checkpoints/tictactoe.msgpack
evaluate_tictactoe.py  prove perfect play
play_tictactoe.py      play against the agent
tests/                 pytest suite
docs/                  original implementation notes
```

## Usage
```
pip install -r requirements.txt
python train_tictactoe.py            # stops automatically once play is perfect
python evaluate_tictactoe.py
python play_tictactoe.py             # add --o to play second
python -m pytest tests
```

## Adding a game
Implement the protocol in [muzero/game.py](muzero/game.py) with pure JAX functions on a
single, unbatched state:

| member | meaning |
|---|---|
| `num_actions`, `obs_shape`, `max_moves`, `num_players` (1 or 2) | static attributes |
| `init(key) -> state` | new episode |
| `step(state, action) -> (state, reward, done)` | reward is for the player who moved |
| `observation(state)` | from the POV of the player to move |
| `legal_actions(state)` | bool mask `[num_actions]` |
| `to_play(state)` | player index to move (0 for single-player) |

Then call `muzero.trainer.train(game, MuZeroConfig(...), evaluate=optional_fn)`.

## Conventions
* All values are from the POV of the player to move. In two-player games the search
  backs up `G = r + γ·(−G_child)`, and the value target signs each reward by who got it.
* With `td_steps=0` (default) the value target is the actual game outcome (Monte Carlo).
* Past the end of a game, unroll targets are absorbing: value 0, reward 0, no policy loss.
* Values and rewards are tanh scalars in [-1, 1] (enough for board games).
