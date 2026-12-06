import numpy as np

from experiments.phi2_selection_rerank_protocol import SELECTION, SHORTLIST, choose, shortlist


def test_rerank_can_reverse_discovery_preference():
    loss = np.arange(32, dtype=np.float64)
    indices = shortlist(loss)
    full = np.tile([3.0, 1.0, 0.0], (SELECTION, 1))
    logits = np.tile([1.0, 4.0, 0.0], (SELECTION, SHORTLIST, 1))
    logits[:, 9] = [2.0, 1.0, 0.0]
    logits[:, 11] = [3.0, 1.0, 0.0]
    assert indices[0] == 0
    assert choose(indices, loss, logits, full) == 11
    logits[:, 9] = logits[:, 11]
    assert choose(indices, loss, logits, full) == 9


def test_shortlist_breaks_identical_losses_stably():
    loss = np.zeros(2 * SHORTLIST)
    assert np.array_equal(shortlist(loss), np.arange(SHORTLIST))
