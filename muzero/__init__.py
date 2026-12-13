"""Game-agnostic MuZero in JAX/Flax.

Nothing in this package knows about any specific game: games plug in through the
`Game` protocol in `muzero.game`.
"""
from muzero.config import MuZeroConfig
from muzero.game import Game

__all__ = ["MuZeroConfig", "Game"]
