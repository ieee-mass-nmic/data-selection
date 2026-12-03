"""Independent bounded-memory replay of exhaustive semantic nearest neighbors."""
from __future__ import annotations

import numpy as np


def replay_exact_topk(pool_embeddings, query_embeddings, *, k=20, batch_size=64):
    """Search every retained pool vector for each query; preserve pool-order cutoff ties.

    The pool is the validated normalized float32 embedding matrix. Queries are
    normalized again, matching the export's cosine definition. Each matrix
    multiply covers a query block and the full pool, rather than one query at a
    time. No exported score, candidate list or claimed search receipt is read.
    """
    pool = np.asarray(pool_embeddings)
    queries = np.asarray(query_embeddings, dtype=np.float32)
    if (pool.ndim != 2 or queries.ndim != 2 or pool.shape[1] != queries.shape[1]
            or type(k) is not int or not 1 <= k <= len(pool)
            or type(batch_size) is not int or not 1 <= batch_size <= 512):
        raise ValueError("exact semantic search requires aligned matrices and valid k/batch_size")
    if pool.dtype != np.float32 or not np.isfinite(queries).all():
        raise ValueError("exact semantic search requires float32 pool and finite queries")
    indices = np.empty((len(queries), k), dtype=np.int64)
    values = np.empty((len(queries), k), dtype=np.float32)
    for start in range(0, len(queries), batch_size):
        block = queries[start:start + batch_size]
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("exact semantic search requires nonzero queries")
        all_scores = (block / norms) @ pool.T
        for offset, scores in enumerate(all_scores):
            partial = np.argpartition(-scores, k - 1)[:k]
            cutoff = scores[partial].min()
            eligible = np.flatnonzero(scores >= cutoff)
            ordered = eligible[np.lexsort((eligible, -scores[eligible]))[:k]]
            indices[start + offset] = ordered
            values[start + offset] = scores[ordered]
    return indices, values
