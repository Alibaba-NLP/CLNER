import numpy as np
import pytest

from algorithms.maximum_spanning_tree import decode_mst, decode_mst_with_coreference


@pytest.mark.parametrize("coreference", [False, True])
@pytest.mark.parametrize("readonly", [False, True])
def test_unlabeled_decoding_preserves_padded_scores(coreference, readonly):
    scores = np.array([[9., 5., 1., 8.], [1., 9., 7., 8.],
                       [1., 1., 9., 8.], [8., 8., 8., 9.]])
    original = scores.copy()
    scores.flags.writeable = not readonly
    if coreference:
        heads, labels = decode_mst_with_coreference(scores, [0, 1, 2], 3, has_labels=False)
    else:
        heads, labels = decode_mst(scores, 3, has_labels=False)
    np.testing.assert_array_equal(scores, original)
    np.testing.assert_array_equal(heads[1:3], [0, 1])
    assert labels is None
