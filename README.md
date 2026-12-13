# MuZero in JAX

A compact, game-agnostic implementation of [MuZero](https://arxiv.org/abs/1911.08265)
(Schrittwieser et al., 2020) in JAX/Flax. The agent is given only the legal moves and the
final result of each game; it learns a model of the game, a policy and a value function
purely through self-play.

Tic-Tac-Toe is the test bed. After about 130k self-play games (~13 minutes on a laptop
CPU) the agent plays **provably perfect** Tic-Tac-Toe: checked against an exact minimax
solver, it never loses against *any* sequence of opponent moves, as either player.

![Training progress](docs/training.png)

## Results

Greedy agent (no exploration noise) using the shipped model in `pretrained/`:

| | MCTS, 50 sims | MCTS, 200 sims | Network only (no search) |
|---|---|---|---|
| Losses vs every opponent line, as X | **0** / 129 | **0** / 123 | **0** / 122 |
| Losses vs every opponent line, as O | **0** / 553 | **0** / 531 | **0** / 545 |
| Optimal moves, positions it can reach | **100%** | **100%** | **100%** |
| Optimal moves, all 4,520 positions | 99.4% | 99.2% | 98.7% |
| vs random player, 1000 games (W/D/L) | 964 / 36 / 0 | 946 / 54 / 0 | 949 / 51 / 0 |
| Self-play | draw | draw | draw |

"Every opponent line" enumerates the full game tree: the agent's moves are fixed, the
opponent branches over every legal move. "Optimal" means the minimax solver gives the
chosen move the best possible game-theoretic value. The solver is used only for
evaluation and never during training.

## Quick start

```bash
pip install -r requirements.txt

python play_tictactoe.py           # play against the shipped model (add --o to move second)
python evaluate_tictactoe.py       # reproduce the table above
python train_tictactoe.py          # train from scratch; stops once play is perfect
python -m pytest                   # tests
```

Training writes `checkpoints/tictactoe.msgpack`, which the play and evaluate scripts
use in place of the shipped model once it exists.

## Project layout

```
muzero/                 game-agnostic core; never imports a game
  game.py               the Game interface
  config.py             MuZeroConfig (all hyperparameters)
  network.py            representation h, dynamics g, prediction f
  mcts.py               tree search over the learned model (jitted, vmappable)
  selfplay.py           many games in parallel (vmap over games, scan over moves)
  replay.py             replay buffer and training targets
  trainer.py            loss, optimiser, training loop, checkpoints, greedy agent
games/
  tictactoe.py          Tic-Tac-Toe in pure JAX
  tictactoe_solver.py   exact minimax solver and perfect-play evaluation
pretrained/             trained Tic-Tac-Toe model and its training log
docs/                   training plot (docs/plot_training.py) and design notes
tests/                  rules, solver, search, targets, end-to-end training
```

## How it works

**Networks.** Three small MLPs. *Representation* maps an observation to a latent state.
*Dynamics* maps (latent state, action) to the next latent state and a reward.
*Prediction* maps a latent state to move probabilities and a value. Latent states are
min-max scaled to [0, 1]. Value and reward are tanh scalars in [-1, 1].

**Search.** Each move runs MCTS inside the learned model: PUCT selection with min-max
normalised Q-values, Dirichlet noise at the root during self-play, and the real legal-move
mask at the root only. Deeper nodes rely on the model. For two-player games the value is
negated at every ply during backup: `G = r + γ · (−G_child)`. The tree lives in
fixed-size arrays, so one search is a single compiled function, vmapped across all games
being played.

**Self-play.** 128 games are played simultaneously in one jitted call. The first 6 moves
are sampled from the search's visit counts (for exploration); the rest are greedy.

**Training targets.** For a position *t* and unroll steps *k = 0…5*:

- *policy*: the search's visit distribution;
- *value*: the game outcome from the point of view of the player to move;
- *reward*: the reward for the move taken.

Past the end of a game the state is absorbing: value 0, reward 0, no policy loss. The
loss is cross-entropy plus two squared errors. Gradients into the latent state are halved
at each unroll step, and each unrolled step is weighted 1/K, as in the paper.

**Stopping rule.** Every 20 iterations the agent is checked against the solver, at 50 and
at 200 simulations. Training stops after three perfect checks in a row. A deeper search
exploits errors in the learned model on rare lines, so passing at 50 simulations alone is
not enough.

## Adding a game

Implement the interface in [`muzero/game.py`](muzero/game.py) with pure JAX functions
acting on a single, unbatched state:

| Member | Meaning |
|---|---|
| `num_actions`, `obs_shape`, `max_moves`, `num_players` | static attributes (1 or 2 players) |
| `init(key) -> state` | start a new game |
| `step(state, action) -> (state, reward, done)` | reward is for the player who just moved |
| `observation(state)` | what the player to move sees |
| `legal_actions(state)` | boolean mask of shape `[num_actions]` |
| `to_play(state)` | index of the player to move (0 in single-player games) |

Then train it:

```python
from muzero import MuZeroConfig
from muzero.trainer import train

net, params, history = train(MyGame(), MuZeroConfig(), evaluate=None)
```

`evaluate(params) -> (metrics, done)` is an optional game-specific hook; returning
`done=True` stops training early.
