"""CSS codes: rotated surface codes and bivariate bicycle (quantum LDPC) codes.

A CSS code is two binary check matrices: H_X (X-type stabilisers, which detect Z errors) and
H_Z (Z-type stabilisers, which detect X errors), with H_X H_Z^T = 0. The logical operators are
computed here over GF(2) rather than typed in, and k is checked against the declared parameters.

Bivariate bicycle codes follow Bravyi et al., "High-threshold and low-overhead fault-tolerant
quantum memory", Nature 627, 778-782 (2024), arXiv:2308.07915, Table 3:
x = S_l (x) I_m, y = I_l (x) S_m, H_X = [A | B], H_Z = [B^T | A^T].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------- GF(2) linear algebra


def gf2_rref(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2); returns (matrix, pivot columns)."""
    a = (np.asarray(m) % 2).astype(np.uint8).copy()
    rows, cols = a.shape
    pivots, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(a[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            a[[r, p]] = a[[p, r]]
        others = np.nonzero(a[:, c])[0]
        others = others[others != r]
        a[others] ^= a[r]
        pivots.append(c)
        r += 1
    return a, pivots


def gf2_rank(m: np.ndarray) -> int:
    return len(gf2_rref(m)[1])


def gf2_nullspace(m: np.ndarray) -> np.ndarray:
    """Basis (rows) of {v : m v = 0} over GF(2)."""
    a, pivots = gf2_rref(m)
    n = a.shape[1]
    free = [c for c in range(n) if c not in set(pivots)]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.uint8)
        v[f] = 1
        for i, p in enumerate(pivots):
            v[p] = a[i, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), n)


def logical_operators(h_x: np.ndarray, h_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logical X and Z operators (k rows each), paired so that L_X L_Z^T = I over GF(2).

    Z logicals commute with every X stabiliser (lie in ker H_X) but are not Z stabilisers; X
    logicals likewise with the roles swapped. We pick representatives and then symplectically pair
    them by Gaussian elimination."""

    def independent_of(rowspace: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        chosen = []
        base = rowspace.copy()
        r0 = gf2_rank(base) if base.size else 0
        for v in candidates:
            test = np.vstack([base, v]) if base.size else v[None, :]
            if gf2_rank(test) > r0:
                chosen.append(v)
                base, r0 = test, r0 + 1
        return np.array(chosen, dtype=np.uint8)

    lz = independent_of(h_z, gf2_nullspace(h_x))
    lx = independent_of(h_x, gf2_nullspace(h_z))
    # pair them: make lx @ lz.T = identity
    k = lz.shape[0]
    lx, lz = lx.copy(), lz.copy()
    for i in range(k):
        overlap = (lx[i:] @ lz[i].T) % 2
        j = i + int(np.nonzero(overlap)[0][0])
        lx[[i, j]] = lx[[j, i]]
        for t in range(k):
            if t != i and (lx[t] @ lz[i]) % 2:
                lx[t] ^= lx[i]
        for t in range(k):
            if t != i and (lx[i] @ lz[t]) % 2:
                lz[t] ^= lz[i]
    assert np.array_equal((lx @ lz.T) % 2, np.eye(k, dtype=np.uint8))
    return lx, lz


# ---------------------------------------------------------------------- codes


@dataclass
class CSSCode:
    name: str
    h_x: np.ndarray
    h_z: np.ndarray
    d: int  # declared distance (from the construction or the cited source)
    family: str
    l_x: np.ndarray | None = None
    l_z: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.h_x = (self.h_x % 2).astype(np.uint8)
        self.h_z = (self.h_z % 2).astype(np.uint8)
        assert not ((self.h_x @ self.h_z.T) % 2).any(), "stabilisers must commute"
        if self.l_x is None:
            self.l_x, self.l_z = logical_operators(self.h_x, self.h_z)

    @property
    def n(self) -> int:
        return self.h_x.shape[1]

    @property
    def k(self) -> int:
        return self.l_z.shape[0]

    @property
    def n_checks(self) -> int:
        return self.h_x.shape[0] + self.h_z.shape[0]

    @property
    def qubits_per_logical(self) -> float:
        """Data plus one ancilla per stabiliser, per logical qubit."""
        return (self.n + self.n_checks) / self.k

    def __str__(self) -> str:
        return f"{self.name} [[{self.n},{self.k},{self.d}]]"


def rotated_surface_code(d: int) -> CSSCode:
    """Rotated surface code on a d x d grid of data qubits (n = d^2, k = 1)."""
    idx = lambda r, c: r * d + c  # noqa: E731
    xs, zs = [], []
    for r in range(-1, d):
        for c in range(-1, d):
            qs = [idx(rr, cc) for rr in (r, r + 1) for cc in (c, c + 1) if 0 <= rr < d and 0 <= cc < d]
            is_x = (r + c) % 2 == 0
            if len(qs) == 4:
                (xs if is_x else zs).append(qs)
            elif len(qs) == 2:
                # weight-2 boundary checks: X on top/bottom edges, Z on left/right edges
                if is_x and r in (-1, d - 1) and 0 <= c < d - 1:
                    xs.append(qs)
                elif not is_x and c in (-1, d - 1) and 0 <= r < d - 1:
                    zs.append(qs)

    def mat(checks):
        m = np.zeros((len(checks), d * d), dtype=np.uint8)
        for i, qs in enumerate(checks):
            m[i, qs] = 1
        return m

    return CSSCode(f"surface_d{d}", mat(xs), mat(zs), d=d, family="surface")


def _shift(n: int) -> np.ndarray:
    return np.roll(np.eye(n, dtype=np.uint8), 1, axis=1)


def bivariate_bicycle(ell: int, m: int, a_terms, b_terms, d: int, name: str | None = None) -> CSSCode:
    """BB code with A = sum of monomials a_terms and B = sum of b_terms. Monomials are ("x", p) or
    ("y", p), meaning x^p or y^p; ("1", 0) is the identity."""
    x = np.kron(_shift(ell), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(ell, dtype=np.uint8), _shift(m))

    def poly(terms):
        out = np.zeros((ell * m, ell * m), dtype=np.int64)
        for var, p in terms:
            base = {"x": x, "y": y, "1": np.eye(ell * m, dtype=np.uint8)}[var]
            out += np.linalg.matrix_power(base.astype(np.int64), p if var != "1" else 1)
        return (out % 2).astype(np.uint8)

    a, b = poly(a_terms), poly(b_terms)
    h_x = np.hstack([a, b])
    h_z = np.hstack([b.T, a.T])
    code = CSSCode(name or f"bb_{2 * ell * m}", h_x, h_z, d=d, family="bivariate_bicycle")
    return code


# Table 3 of Bravyi et al. (2024): (l, m, A, B, [[n, k, d]])
BB_CODES = {
    "bb_72": (6, 6, [("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)], (72, 12, 6)),
    "bb_90": (15, 3, [("x", 9), ("y", 1), ("y", 2)], [("1", 0), ("x", 2), ("x", 7)], (90, 8, 10)),
    "bb_108": (9, 6, [("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)], (108, 8, 10)),
    "bb_144": (12, 6, [("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)], (144, 12, 12)),
    "bb_288": (12, 12, [("x", 3), ("y", 2), ("y", 7)], [("y", 3), ("x", 1), ("x", 2)], (288, 12, 18)),
}


def bb_code(name: str) -> CSSCode:
    ell, m, a, b, (n, k, d) = BB_CODES[name]
    code = bivariate_bicycle(ell, m, a, b, d=d, name=name)
    assert code.n == n and code.k == k, f"{name}: got [[{code.n},{code.k}]], expected [[{n},{k}]]"
    return code


def get_code(name: str) -> CSSCode:
    if name.startswith("surface_d"):
        return rotated_surface_code(int(name.removeprefix("surface_d")))
    return bb_code(name)
