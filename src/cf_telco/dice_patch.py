"""Performance-only replacement for dice_ml 0.12 ``DiceGenetic.label_decode``.

The original decodes every categorical value with a separate ``LabelEncoder.inverse_transform`` call (about 174k
sklearn calls per query; about half of the genetic search's run time). This version does the same lookup in one
vectorised step per column. It must give identical values; tests/test_cf_telco.py checks equality against the
original on random inputs. Invalid labels raise ValueError, as inverse_transform does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_ORIGINAL = None


def fast_label_decode(self, labelled_input):
    arr = np.asarray(labelled_input, dtype=object)
    if arr.ndim == 1:
        arr = arr[None, :]
    names = self.data_interface.feature_names
    cats = set(self.data_interface.categorical_feature_names)
    cols = {}
    for i, f in enumerate(names):
        col = arr[:, i]
        if f in cats:
            classes = self.labelencoder[f].classes_
            idx = np.asarray(col.astype(float), dtype=np.int32)      # same cast as the original
            if idx.size and (idx.min() < 0 or idx.max() >= len(classes)):
                raise ValueError(f"y contains previously unseen labels: {sorted(set(idx[(idx < 0) | (idx >= len(classes))]))}")
            cols[f] = list(classes[idx])
        else:
            cols[f] = list(col)
    return pd.DataFrame(cols, columns=names)


def apply():
    global _ORIGINAL
    from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic
    if _ORIGINAL is None:
        _ORIGINAL = DiceGenetic.label_decode
    DiceGenetic.label_decode = fast_label_decode


def original():
    from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic
    return _ORIGINAL or DiceGenetic.label_decode
