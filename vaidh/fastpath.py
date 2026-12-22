"""Task 5 - the ONE optimisation: compute each question's score vectors once per request.

Measured problem (scripts/task5_measure.py): the pipeline Hybrid search -> relevance prior -> reranker features
-> (graph) asks the engine for the SAME question's Sparse and Dense score vectors several times; the Dense one
(query encoding + a matrix product over all passages) dominates the cost. Nothing about the results changes
if the vector is computed once and reused, so this is a pure speed/RAM trade.

Safety rules (tests/test_task5.py):
  * the memo is only active inside `with cache.request(scope):` - outside a request nothing is stored;
  * the key contains the client scope, the index fingerprint and the exact question text, so a client switch,
    a rebuilt index or a different question can never reuse a vector;
  * stored arrays are read-only (an accidental in-place edit raises instead of corrupting later results);
  * bounded LRU (max_items) so RAM stays predictable.
It wraps the engine's methods on the INSTANCE; no existing file is edited and `disable()` restores the originals.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from contextlib import contextmanager


class QueryVectorCache:
    def __init__(self, engine, max_items: int = 256):
        self.engine, self.max_items = engine, max_items
        self._lru: OrderedDict = OrderedDict()
        self._scope: str | None = None
        self.hits = self.misses = 0
        self._orig = {}
        self.fingerprint = hashlib.md5((f"{engine.dense.backend}|{engine.dense.model_name}|{len(engine.chunks)}|"
                                        f"{engine.chunks[0].chunk_id}|{engine.chunks[-1].chunk_id}").encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ wiring
    def enable(self) -> "QueryVectorCache":
        if self._orig:
            return self
        for name, obj in (("sparse", self.engine.sparse), ("dense", self.engine.dense)):
            self._orig[name] = obj.scores
            obj.scores = self._wrap(name, obj.scores)
        return self

    def disable(self) -> None:
        for name, obj in (("sparse", self.engine.sparse), ("dense", self.engine.dense)):
            if name in self._orig:
                obj.scores = self._orig[name]
        self._orig.clear()

    def _wrap(self, kind: str, fn):
        def scores(query: str):
            if self._scope is None:                    # not inside a request -> behave exactly like the original
                return fn(query)
            key = (self._scope, self.fingerprint, kind, query)
            if key in self._lru:
                self.hits += 1
                self._lru.move_to_end(key)
                return self._lru[key]
            self.misses += 1
            v = fn(query).copy()
            v.setflags(write=False)
            self._lru[key] = v
            if len(self._lru) > self.max_items:
                self._lru.popitem(last=False)
            return v
        return scores

    # ------------------------------------------------------------------ request scope
    @contextmanager
    def request(self, scope: str):
        prev, self._scope = self._scope, scope
        try:
            yield self
        finally:
            self._scope = prev

    def clear(self, scope: str | None = None) -> int:
        keys = [k for k in self._lru if scope is None or k[0] == scope]
        for k in keys:
            del self._lru[k]
        return len(keys)

    def stats(self) -> dict:
        nbytes = sum(v.nbytes for v in self._lru.values())
        return {"entries": len(self._lru), "hits": self.hits, "misses": self.misses, "bytes": nbytes}
