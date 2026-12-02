"""QEC layer: code constructions, memory circuits and decoders."""

import itertools

import numpy as np
import pytest

pytest.importorskip("stim")
pytest.importorskip("ldpc")

from qcal.qec.circuits import dem_matrices, memory_circuit
from qcal.qec.codes import BB_CODES, get_code, gf2_rank, rotated_surface_code
from qcal.qec.decoders import Decoder, NotApplicable


@pytest.mark.parametrize("name", list(BB_CODES))
def test_bivariate_bicycle_codes_match_the_published_table(name):
    code = get_code(name)
    n, k, _ = BB_CODES[name][4]
    assert (code.n, code.k) == (n, k)
    assert not ((code.h_x @ code.h_z.T) % 2).any()
    assert set(code.h_x.sum(axis=1)) == {6} and set(code.h_z.sum(axis=1)) == {6}  # weight-6 checks


def _min_weight_logical(code):
    """Brute-force distance of the Z logicals (small codes only)."""
    rs = gf2_rank(code.h_z)
    best = code.n
    for w in range(1, code.n + 1):
        for sup in itertools.combinations(range(code.n), w):
            v = np.zeros(code.n, np.uint8)
            v[list(sup)] = 1
            if ((code.h_x @ v) % 2).any():
                continue
            if gf2_rank(np.vstack([code.h_z, v])) > rs:
                return w
    return best


@pytest.mark.parametrize("d", [3, 5])
def test_surface_code_parameters(d):
    code = rotated_surface_code(d)
    assert (code.n, code.k, code.n_checks) == (d * d, 1, d * d - 1)
    if d == 3:
        assert _min_weight_logical(code) == 3


def test_matching_only_where_a_matching_graph_exists():
    for name, graphlike in [("surface_d3", True), ("bb_72", False)]:
        c = get_code(name)
        dem = memory_circuit(c.h_z, c.l_z, 2, 0.01, 0.01).detector_error_model()
        if graphlike:
            Decoder("mwpm", dem)
        else:
            with pytest.raises(NotApplicable):
                Decoder("mwpm", dem)


def test_dem_matrices_merge_identical_mechanisms():
    c = get_code("surface_d3")
    dem = memory_circuit(c.h_z, c.l_z, 3, 0.01, 0.01).detector_error_model()
    h, o, p = dem_matrices(dem)
    cols = {tuple(h[:, j].nonzero()[0]) + (-1,) + tuple(o[:, j].nonzero()[0]) for j in range(h.shape[1])}
    assert len(cols) == h.shape[1]  # no duplicate columns
    assert (p > 0).all() and (p < 0.5).all()


@pytest.mark.parametrize("decoder", ["mwpm", "bp_osd", "bp_lsd"])
def test_decoders_suppress_errors_below_threshold(decoder):
    # d = 5 surface code at p = 0.5%: logical failures well below the unencoded rate
    c = get_code("surface_d5")
    circ = memory_circuit(c.h_z, c.l_z, 5, 0.005, 0.005)
    det, obs = circ.compile_detector_sampler(seed=3).sample(2000, separate_observables=True)
    pred = Decoder(decoder, circ.detector_error_model()).decode_batch(det)
    assert (pred != obs).any(axis=1).mean() < 0.01


def test_bp_osd_decodes_a_bivariate_bicycle_code():
    c = get_code("bb_72")
    circ = memory_circuit(c.h_z, c.l_z, 6, 0.003, 0.003)
    det, obs = circ.compile_detector_sampler(seed=4).sample(500, separate_observables=True)
    pred = Decoder("bp_osd", circ.detector_error_model()).decode_batch(det)
    assert (pred != obs).any(axis=1).mean() < 0.01
