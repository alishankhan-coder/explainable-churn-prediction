import hashlib

import numpy as np
import pandas as pd
import pytest

from src.data.kkbox_sampling import hash_bucket, in_sample, sample_mask

IDS = pd.Series([f"user_{i:06d}=" for i in range(50_000)])


def test_bucket_matches_independent_md5():
    s = "waLDQMmcOu2jLDaV1ddDkgCrB/jl6sD66Xzs0Vqax1Y="
    assert hash_bucket(s) == int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100


def test_deterministic_across_calls():
    assert np.array_equal(sample_mask(IDS), sample_mask(IDS.copy()))


def test_vectorised_equals_scalar():
    sub = IDS.iloc[:2000]
    assert sample_mask(sub).tolist() == [in_sample(x) for x in sub]


def test_independent_of_order_and_chunking():
    shuffled = IDS.sample(frac=1, random_state=1)
    m_full = pd.Series(sample_mask(IDS), index=IDS)
    m_shuf = pd.Series(sample_mask(shuffled), index=shuffled)
    m_chunks = pd.concat([pd.Series(sample_mask(c), index=c) for c in np.array_split(IDS, 7)])
    assert m_full.equals(m_shuf.reindex(m_full.index)) and m_full.equals(m_chunks.reindex(m_full.index))


def test_rate_close_to_target():
    assert abs(sample_mask(IDS, 10).mean() - 0.10) < 0.006


def test_nested_samples():
    m5, m10 = sample_mask(IDS, 5), sample_mask(IDS, 10)
    assert not (m5 & ~m10).any()


def test_duplicate_ids_share_decision():
    dup = pd.Series(["a=", "b=", "a=", "a="])
    m = sample_mask(dup, 50)
    assert m[0] == m[2] == m[3]


@pytest.mark.parametrize("pct", [-1, 101])
def test_invalid_pct(pct):
    with pytest.raises(ValueError):
        sample_mask(IDS.iloc[:3], pct)
