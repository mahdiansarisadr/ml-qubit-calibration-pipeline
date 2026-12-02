"""Decoders behind one interface: syndromes (shots x detectors) -> predicted observable flips.

- `mwpm`: minimum-weight perfect matching (PyMatching 2, sparse blossom). Needs a matching graph:
  each error flips at most two detectors. True for surface codes under this noise, false for
  bivariate bicycle codes (each data qubit sits in three checks of each type).
- `uf`: union-find, general (matrix-solve) variant from the `ldpc` package; uses no priors.
- `bp`: belief propagation alone (product-sum), as used for classical LDPC codes in wireless.
- `bp_osd`: BP + ordered-statistics decoding, combination sweep of order 7 (the usual
  general-purpose qLDPC decoder).
- `bp_lsd`: BP + localised statistics decoding (30 BP iterations, as in the LSD paper).
- `belief_find`: BP + union-find.

Settings are fixed across codes and reported with the results. Decoders take per-mechanism priors;
stage 4b uses that to compare decoders with right and wrong noise estimates.
"""

from __future__ import annotations

import numpy as np
import pymatching
import stim
from ldpc import BeliefFindDecoder, BpDecoder, BpLsdDecoder, BpOsdDecoder, UnionFindDecoder

from qcal.qec.circuits import dem_matrices

DECODERS = ["mwpm", "uf", "bp", "bp_osd", "bp_lsd", "belief_find"]


class NotApplicable(Exception):
    pass


class Decoder:
    def __init__(self, name: str, dem: stim.DetectorErrorModel, priors: np.ndarray | None = None):
        """`priors` optionally replaces the DEM's own probabilities (same mechanism order as
        `dem_matrices`), to give the decoder a wrong or estimated noise model."""
        self.name = name
        self.h, self.o, true_priors = dem_matrices(dem)
        p = np.clip(true_priors if priors is None else priors, 1e-12, 0.5 - 1e-9)
        self.priors = p
        if name == "mwpm":
            if np.asarray(self.h.sum(axis=0)).max() > 2:
                raise NotApplicable("errors flip more than two detectors: no matching graph")
            weights = np.log((1 - p) / p)
            self._m = pymatching.Matching.from_check_matrix(self.h, weights=weights, faults_matrix=self.o)
            return
        common = dict(error_channel=list(p))
        if name == "uf":
            self._d = UnionFindDecoder(self.h, uf_method="inversion")
        elif name == "bp":
            self._d = BpDecoder(self.h, max_iter=100, bp_method="product_sum", **common)
        elif name == "bp_osd":
            self._d = BpOsdDecoder(
                self.h, max_iter=50, bp_method="product_sum", osd_method="osd_cs", osd_order=7, **common
            )
        elif name == "bp_lsd":
            self._d = BpLsdDecoder(self.h, max_iter=30, bp_method="product_sum", lsd_order=0, **common)
        elif name == "belief_find":
            self._d = BeliefFindDecoder(
                self.h, max_iter=30, bp_method="product_sum", uf_method="inversion", **common
            )
        else:
            raise ValueError(name)

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        if self.name == "mwpm":
            return self._m.decode_batch(syndromes)
        o = self.o.tocsr()
        out = np.zeros((syndromes.shape[0], o.shape[0]), dtype=np.uint8)
        for i, s in enumerate(syndromes):
            if not s.any():
                continue
            e = self._d.decode(s.astype(np.uint8))
            out[i] = (o @ e) % 2
        return out
