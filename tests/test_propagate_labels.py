from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.propagate_labels import _neighbor_support, _softmax_channels


def test_neighbor_support_center_seed() -> None:
    labels = np.full((5, 5), -1, dtype=np.int16)
    labels[2, 2] = 0
    valid = labels >= 0

    sup = _neighbor_support(labels_idx=labels, valid_mask=valid, n_classes=2)

    assert sup.shape == (2, 5, 5)
    assert sup[0, 2, 1] > 0.0
    assert sup[0, 1, 2] > 0.0
    assert sup[1].max() == 0.0


def test_softmax_channels_normalized() -> None:
    x = np.array(
        [
            [[1.0, 0.0], [0.5, 0.2]],
            [[0.0, 1.0], [0.5, 0.8]],
        ],
        dtype=np.float32,
    )
    p = _softmax_channels(x)
    assert np.allclose(p.sum(axis=0), 1.0, atol=1e-6)
    assert np.all((p >= 0.0) & (p <= 1.0))


if __name__ == "__main__":
    test_neighbor_support_center_seed()
    test_softmax_channels_normalized()
    print("test_propagate_labels: OK")
