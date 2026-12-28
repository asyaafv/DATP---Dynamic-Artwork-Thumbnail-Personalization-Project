import numpy as np

from datp.io import load_catalog, load_logged, load_oracle


def test_tiny_dataset_obeys_contract(tiny):
    cat, log, p = load_catalog(tiny), load_logged(tiny), load_oracle(tiny)
    imp = log.impressions
    valid = cat.slates[imp["movie_idx"]] >= 0
    assert np.array_equal(~np.isnan(p), valid)
    assert np.array_equal(valid.sum(1), imp["n_arms"])
    assert np.array_equal(cat.slates[imp["movie_idx"], imp["arm"]], imp["art_idx"])
    assert imp["timestamp"].is_monotonic_increasing
    assert np.array_equal(log.hist_movie == 0, log.hist_art == -1)
    assert set(imp["split"]) == {"train", "val", "test"}
