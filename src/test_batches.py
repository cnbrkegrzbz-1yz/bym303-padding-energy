"""Checks the fairness assumptions of the design. Run: python src/test_batches.py"""
import numpy as np

from experiment import TokenData, make_batches, nested_subset

data = TokenData("bert", "train")
small, big = nested_subset(data.labels, 2500, 0), nested_subset(data.labels, 10000, 0)
assert set(small) < set(big) and data.labels[small].mean() == 0.5
assert len(set(nested_subset(data.labels, 25000, 0))) == 25000

idx = nested_subset(data.labels, 25000, 0)
width = {}
for policy in ("fixed", "dynamic", "bucket"):
    b = make_batches(data, idx, 512, 16, policy, np.random.default_rng(1000))
    assert sorted(np.concatenate(b)) == sorted(idx), "every example exactly once"
    assert len(b) == 1563, "same number of optimizer steps"
    width[policy] = sum(len(x) * (512 if policy == "fixed" else data.size(x, 512).max()) for x in b)
real = data.size(idx, 512).sum()
print({k: f"{real / v:.1%} useful, {1 - v / width['fixed']:.1%} fewer tokens" for k, v in width.items()})
