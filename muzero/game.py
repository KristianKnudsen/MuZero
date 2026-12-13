"""The interface every game must implement to be trained by MuZero.

All methods must be pure JAX functions (jit- and vmap-able) operating on a single,
unbatched state. The MuZero core vmaps them itself.
"""
from typing import Any, Protocol, Tuple

import jax

State = Any


class Game(Protocol):
    num_actions: int          # size of the discrete action space
    obs_shape: Tuple[int, ...]
    max_moves: int            # upper bound on episode length
    num_players: int          # 1 (single agent) or 2 (alternating, zero-sum)

    def init(self, key: jax.Array) -> State:
        """Initial state of a new episode."""

    def step(self, state: State, action: jax.Array) -> Tuple[State, jax.Array, jax.Array]:
        """Apply `action`. Returns (next_state, reward, done).

        `reward` is from the point of view of the player who just moved.
        """

    def observation(self, state: State) -> jax.Array:
        """Observation from the point of view of the player to move."""

    def legal_actions(self, state: State) -> jax.Array:
        """Boolean mask of shape (num_actions,)."""

    def to_play(self, state: State) -> jax.Array:
        """Index of the player to move (always 0 for single-player games)."""
