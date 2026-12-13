from games.tictactoe import TicTacToe
from muzero.config import MuZeroConfig
from muzero.trainer import load_checkpoint, save_checkpoint, train


def test_short_training_reduces_loss(tmp_path):
    cfg = MuZeroConfig(hidden_size=32, width=64, num_simulations=8, num_parallel_games=32,
                       buffer_games=500, batch_size=64, train_steps_per_iteration=16,
                       max_iterations=12)
    _, params, hist = train(TicTacToe(), cfg, log=lambda *_: None)
    assert hist[-1]["total"] < hist[0]["total"]
    path = tmp_path / "ckpt.msgpack"
    save_checkpoint(path, params, cfg)
    _, cfg2 = load_checkpoint(path)
    assert cfg2 == cfg
