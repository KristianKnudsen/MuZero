from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class MuZeroConfig:
    # --- Network ---
    hidden_size: int = 64          # size of the latent state
    width: int = 128               # width of the MLP layers

    # --- Search ---
    num_simulations: int = 50
    discount: float = 1.0
    pb_c_base: float = 19652.0     # c2 in the paper
    pb_c_init: float = 1.25        # c1 in the paper
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25

    # --- Self-play ---
    num_parallel_games: int = 128  # games played simultaneously per self-play batch
    temperature_moves: int = 4     # first N moves sampled from visit counts, then greedy

    # --- Replay / targets ---
    buffer_games: int = 4000
    td_steps: int = 0              # 0 = use the game's max_moves (Monte Carlo return)
    unroll_steps: int = 5

    # --- Training ---
    batch_size: int = 256
    learning_rate: float = 3e-3
    lr_decay_steps: int = 20000    # cosine decay length (in train steps)
    weight_decay: float = 1e-4
    train_steps_per_iteration: int = 32
    max_iterations: int = 2000
    seed: int = 0

    def to_dict(self):
        return asdict(self)
