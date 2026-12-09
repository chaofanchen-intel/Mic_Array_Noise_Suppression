"""An output with NaN / inf samples is a failed item, never a number (python/mapoc/run.py:_eval_item)."""
import numpy as np

from mapoc.audio import write_wav
from mapoc.manifest import Item
from mapoc.run import _eval_item


def _item():
    return Item(dataset="t", release="r", split="test", item_id="a", license="-", real_or_sim="real", mic="x.wav",
                native_fs=16000, runner_fs=16000, num_mics=1)


def test_non_finite_output_is_failed(tmp_path):
    y = np.zeros((1, 1600), np.float32)
    write_wav(tmp_path / "out.wav", y, 16000)
    row, na, _ = _eval_item((_item(), tmp_path, {}, [], []))
    assert "failed" not in row and na == []
    y[0, 800] = np.nan
    write_wav(tmp_path / "out.wav", y, 16000)
    row, na, _ = _eval_item((_item(), tmp_path, {}, [], []))
    assert row["failed"] == 1 and na == [("t/test/a", "*", "non-finite output")]
