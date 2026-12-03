"""Minimal crash fix for dice_ml 0.12 DiceGenetic.find_counterfactuals with very small discrete action spaces.

The genetic loop de-duplicates its population (np.unique) and then draws parents with
random.randrange(int(len(population) / 2)). When the de-duplicated population has a single member (possible when a
user's feasible action space has only a few set-ups), this is randrange(0) and raises
"ValueError: empty range for randrange()" (398 of 1,200 genetic queries in the first full run).

Fix: inside the dice_genetic module only, `random` is replaced by a shim whose randrange(n) with n < 1 returns
randrange(1) = 0 (the single remaining member becomes the parent). Every other call is delegated unchanged to the
standard-library `random` module, so the random stream and the search are identical whenever the original code does
not crash (tested in tests/test_cf_kkbox.py).
"""
from __future__ import annotations

import random as _random


class _RandomShim:
    def __getattr__(self, name):
        return getattr(_random, name)

    @staticmethod
    def randrange(*args, **kwargs):
        if len(args) == 1 and not kwargs and args[0] < 1:
            return _random.randrange(1)
        return _random.randrange(*args, **kwargs)


def apply():
    from dice_ml.explainer_interfaces import dice_genetic
    if not isinstance(dice_genetic.random, _RandomShim):
        dice_genetic.random = _RandomShim()
