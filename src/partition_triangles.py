"""Optional, threaded exact enumeration for larger inputs (Numba CPU backend)."""

import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix


@njit(parallel=True, cache=False)
def _intersections(ptr, neighbors, counts, offsets, triples, write):
    for u in prange(len(counts)):
        num = 0
        for e in range(ptr[u], ptr[u + 1]):
            v = neighbors[e]
            a, b = ptr[u], ptr[v]
            while a < ptr[u + 1] and b < ptr[v + 1]:
                wa, wb = neighbors[a], neighbors[b]
                if wa < wb:
                    a += 1
                elif wa > wb:
                    b += 1
                else:
                    if write:
                        j = offsets[u] + num
                        triples[0, j], triples[1, j], triples[2, j] = u, v, wa
                    num += 1
                    a += 1
                    b += 1
        counts[u] = num


def enumerate_parallel(edges, degree, limit, threads):
    import numba

    u, v = edges
    n = len(degree)
    flip = (degree[u] > degree[v]) | ((degree[u] == degree[v]) & (u > v))
    forward = csr_matrix(
        (np.ones(len(u), dtype=np.int8), (np.where(flip, v, u), np.where(flip, u, v))),
        shape=(n, n),
    )
    forward.sort_indices()
    counts = np.zeros(n, dtype=np.int64)
    offsets = np.zeros_like(counts)
    triples = np.empty((3, 0), dtype=np.int64)
    previous = numba.get_num_threads()
    numba.set_num_threads(min(threads or previous, numba.config.NUMBA_NUM_THREADS))
    try:
        _intersections(forward.indptr, forward.indices, counts, offsets, triples, False)
        total = int(counts.sum())
        if total > limit:
            raise ValueError(
                f"exact triangle count {total} exceeds cap {limit}; increase --triangle-limit or use --cluster-mode off --w-cluster 0"
            )
        if total:
            offsets[1:] = np.cumsum(counts[:-1])
            triples = np.empty((3, total), dtype=np.int64)
            _intersections(
                forward.indptr, forward.indices, counts, offsets, triples, True
            )
    finally:
        numba.set_num_threads(previous)
    return triples
