"""Cache the same shifted thermal2 system under several symmetric permutations."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import mmread
from scipy.sparse import eye
from scipy.sparse.csgraph import reverse_cuthill_mckee


data = Path(__file__).resolve().parent / "data"
K = mmread(data / "thermal2/thermal2.mtx", spmatrix=True).tocsr()
n = K.shape[0]
A = K + 0.1 * eye(n, format="csr")
A.sort_indices()
if A.shape != (1228045, 1228045) or A.nnz != 8580313:
    raise ValueError("unexpected thermal2 dimensions")
if (A != A.T).nnz or not np.all(A.diagonal() > 0) or not np.isfinite(A.data).all():
    raise ValueError("expected symmetric finite matrix with positive diagonal")
x = np.random.default_rng(42).standard_normal(n)
b = A @ x


def write(name, matrix, rhs, exact):
    matrix.check_format(full_check=True)
    if not matrix.has_canonical_format:
        raise ValueError("expected canonical CSR")
    np.testing.assert_allclose(matrix @ exact, rhs, rtol=1e-12, atol=1e-13)
    with (data / f"{name}.bin").open("wb") as f:
        for a in ([n, matrix.nnz], matrix.indptr, matrix.indices):
            np.asarray(a, dtype=np.int32).tofile(f)
        for a in (matrix.data, rhs, exact):
            np.asarray(a, dtype=np.float64).tofile(f)


def permute(name, p, start):
    matrix = A[p, :][:, p]
    matrix.sort_indices()
    rhs, exact = b[p], x[p]
    print(f"{name} permutation and application: {perf_counter() - start:.3f} s")
    inverse = np.argsort(p)
    if not np.array_equal(p[inverse], np.arange(n)) or (matrix[inverse, :][:, inverse] != A).nnz:
        raise ValueError("permutation changed the system")
    write(name, matrix, rhs, exact)


write("thermal", A, b, x)
start = perf_counter()
rcm = reverse_cuthill_mckee(A, symmetric_mode=True)
permute("rcm", rcm, start)

# Cluster equal-length rows locally to make the CSR inner loop predictable.
start = perf_counter()
window = 512
degree = np.diff(A.indptr)[rcm]
blocks = np.arange(n) // window
permute("grouped", rcm[np.lexsort((degree, blocks))], start)
