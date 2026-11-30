"""Independent, directed-edge accounting for a *single frozen* Potts context.

These are model scores, not pH, pKa, affinity or binding free energy. No gauge
conversion or reciprocal-edge half weighting is performed. The special self
slot is represented separately from directed pair edges.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import numpy as np

from ..identity import digest


def array_digest(value: np.ndarray) -> str:
    a = np.ascontiguousarray(value)
    if a.dtype.hasobject:
        raise ValueError("Object arrays have no canonical numerical identity")
    h = hashlib.sha256()
    h.update(digest({"schema": "trex.ndarray.v1", "dtype": a.dtype.str,
                     "shape": list(a.shape)}).encode())
    h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Center:
    position: int
    target: int
    alternatives: tuple[int, ...]


class DirectedPotts:
    """h[L,V], edges[E,2], J[E,V,V]; each stored directed edge is counted once."""

    def __init__(self, fields, edges, pairs):
        self.h = np.array(fields, copy=True)
        e = np.asarray(edges)
        if e.dtype.kind not in "iu":
            raise ValueError("Edge indices must be integers")
        self.edges = np.array(e, dtype=np.int64, copy=True).reshape(-1, 2)
        self.j = np.array(pairs, copy=True)
        if self.h.ndim != 2 or self.h.shape[0] == 0 or self.h.shape[1] < 2:
            raise ValueError("Invalid fields")
        self.length, self.vocab = self.h.shape
        if self.j.shape != (len(self.edges), self.vocab, self.vocab):
            raise ValueError("Pair shape mismatch")
        if not np.isfinite(self.h).all() or not np.isfinite(self.j).all():
            raise ValueError("Nonfinite Potts table")
        if (self.edges < 0).any() or (self.edges >= self.length).any():
            raise ValueError("Edge position out of range")
        if len(self.edges) and (self.edges[:, 0] == self.edges[:, 1]).any():
            raise ValueError("Self edges belong to h, not J")
        if len(set(map(tuple, self.edges.tolist()))) != len(self.edges):
            raise ValueError("Duplicate stored directed edge")
        for a in (self.h, self.edges, self.j):
            a.setflags(write=False)
        self.context_hash = digest({"schema": "trex.directed-potts.v1",
                                    "fields": array_digest(self.h),
                                    "edges": array_digest(self.edges),
                                    "pairs": array_digest(self.j)})

    @classmethod
    def from_native(cls, etab, indices):
        table, ix = np.asarray(etab), np.asarray(indices)
        if table.ndim == 5 and table.shape[0] == 1:
            table = table[0]
        if ix.ndim == 3 and ix.shape[0] == 1:
            ix = ix[0]
        if table.ndim != 4 or ix.shape != table.shape[:2] or ix.dtype.kind not in "iu":
            raise ValueError("Invalid native etab/E_idx")
        n, k, v, w = table.shape
        if v != w or k < 1 or not np.array_equal(ix[:, 0], np.arange(n)):
            raise ValueError("Native slot 0 is not the self slot")
        src = np.repeat(np.arange(n), k - 1)
        return cls(np.diagonal(table[:, 0], axis1=-2, axis2=-1),
                   np.stack((src, ix[:, 1:].reshape(-1)), axis=1),
                   table[:, 1:].reshape(-1, v, v))

    def sequence(self, sequence):
        s = np.asarray(sequence)
        if s.shape != (self.length,) or s.dtype.kind not in "iu":
            raise ValueError("Invalid token assignment")
        if (s < 0).any() or (s >= self.vocab).any():
            raise ValueError("Token out of range")
        return s

    def _positions(self, positions):
        p = list(positions)
        if any(type(i) is not int or not 0 <= i < self.length for i in p) or len(set(p)) != len(p):
            raise ValueError("Invalid/duplicate positions")
        return p

    def hamiltonian(self, sequence) -> float:
        s = self.sequence(sequence)
        src, dst = self.edges.T
        return float(np.sum(self.h[np.arange(self.length), s], dtype=np.float64) +
                     np.sum(self.j[np.arange(len(src)), s[src], s[dst]], dtype=np.float64))

    def stability(self, sequence, designable: Sequence[int]) -> float:
        """H_stab(D): fields in D plus every directed edge incident to D once."""
        s = self.sequence(sequence)
        d = np.zeros(self.length, dtype=bool)
        d[self._positions(designable)] = True
        src, dst = self.edges.T
        included = d[src] | d[dst]
        return float(np.sum(self.h[np.flatnonzero(d), s[d]], dtype=np.float64) +
                     np.sum(self.j[np.flatnonzero(included), s[src[included]],
                                   s[dst[included]]], dtype=np.float64))

    def conditional_parts(self, sequence, position: int, binder_positions):
        s = self.sequence(sequence)
        self._positions([position])
        binder = np.zeros(self.length, dtype=bool)
        binder[self._positions(binder_positions)] = True
        if not binder[position]:
            raise ValueError("Center must be on the binder")
        parts = {"self": self.h[position].astype(np.float64),
                 "binder_neighbors": np.zeros(self.vocab),
                 "target_neighbors": np.zeros(self.vocab)}
        for e, (src, dst) in enumerate(self.edges):
            if src == position:
                key = "binder_neighbors" if binder[dst] else "target_neighbors"
                parts[key] += self.j[e, :, s[dst]]
            elif dst == position:
                key = "binder_neighbors" if binder[src] else "target_neighbors"
                parts[key] += self.j[e, s[src], :]
        return parts

    def selective(self, sequence, centers: Sequence[Center], binder_positions) -> dict:
        s = self.sequence(sequence)
        self._positions([c.position for c in centers])
        if not centers:
            raise ValueError("A selective score requires centers")
        totals = dict(self=0.0, binder_neighbors=0.0, target_neighbors=0.0)
        per_center = []
        for c in centers:
            tokens = (c.target,) + tuple(c.alternatives)
            if (not c.alternatives or len(set(tokens)) != len(tokens) or
                    any(type(t) is not int or not 0 <= t < self.vocab for t in tokens)):
                raise ValueError("Invalid target/comparison token set")
            if s[c.position] != c.target:
                raise ValueError("Selective assignment is not pinned")
            parts = self.conditional_parts(s, c.position, binder_positions)
            values = {k: float(v[c.target] - np.mean(v[list(c.alternatives)]))
                      for k, v in parts.items()}
            per_center.append({"position": c.position, **values,
                               "selective_energy": sum(values.values())})
            for k in totals:
                totals[k] += values[k]
        return {"selective_energy": sum(totals.values()),
                "interface_linkage_diagnostic": totals, "per_center": per_center,
                "context_hash": self.context_hash,
                "interpretation": "conditional_model_preference_not_binding_energy"}

    def final_sequence_protonation_gap(self, sequence, binder_positions,
                                      canonical_tokens: Sequence[str], token_to_idx: dict) -> dict:
        """Whole-H simultaneous protonation contrast using the FINAL binder sequence."""
        s = self.sequence(sequence)
        if len(canonical_tokens) != self.vocab:
            raise ValueError("Canonical token map mismatch")
        pairs = {"H": ("HIS-P", "HIS-S"), "D": ("ASP-P", "ASP-D"),
                 "E": ("GLU-P", "GLU-D")}
        sp, sd = s.copy(), s.copy()
        positions = []
        for p in self._positions(binder_positions):
            aa = canonical_tokens[s[p]]
            if aa in pairs:
                a, b = pairs[aa]
                sp[p], sd[p] = token_to_idx[a], token_to_idx[b]
                positions.append(p)
        return {"final_sequence_binder_protonation_dH": self.hamiltonian(sp) - self.hamiltonian(sd),
                "titratable_positions": positions,
                "convention": "whole_H_simultaneous_protonated_minus_alternative_final_binder_only",
                "phenotype": "unmeasured"}
