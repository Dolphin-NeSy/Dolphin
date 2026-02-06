"""
DTKP_AM (Differentiable Top-K Proofs - Additive Multiplicative) provenance for JAX.

This provenance tracks the top-k most probable proofs for each derived fact.
It provides more accurate probability computation than DAMP by avoiding
double-counting of shared evidence.

Tag Structure:
    Tags are 4D tensors of shape (batch, num_symbols, k, num_facts) where:
    - k is the max number of proofs being tracked
    - num_facts is the number of input facts
    - Each proof T[i] is a DNF clause over input facts

Special Values:
    - NULL (1000.0): Fact not used in this proof
    - ZERO (-1000.0): Absent/invalid proof

For each fact f_j in proof T[i]:
    - If pos(f_j) in T[i]: T[i][j] = P(f_j)
    - If neg(f_j) in T[i]: T[i][j] = -(1 - P(f_j))
    - Else: T[i][j] = NULL

Probability calculation (naive addmult assumption):
    - All facts independent: P(T[i]) = prod_j |T[i][j]|
    - All proofs disjoint: P(T) = sum_i P(T[i])
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
from collections import Counter
import math
from typing import List, TYPE_CHECKING

from .provenance import Provenance, Tag, TagBatch

if TYPE_CHECKING:
    from ..distribution import Distribution


class DTKP_AM(Provenance):
    """
    Differentiable Top-K Proofs provenance with Additive-Multiplicative semantics.
    """
    
    _NULL = 1000.0
    _ZERO = -1000.0
    
    # Proof absorption settings
    _absorb_proofs_pre_topk = False
    _absorb_proofs_post_topk = False
    _absorb_proofs_addmult = True
    
    _mul_proofs_top_sqrtk = False

    def zero(self, batch_shape, device=None) -> Tag:
        """Return a zero tag (all proofs absent)."""
        return jnp.full(batch_shape[2:], self._ZERO)

    def one(self, batch_shape, device=None) -> Tag:
        """Return a one tag (single empty proof)."""
        ones = jnp.full(batch_shape[2:], self._NULL)
        # First proof is empty (all NULL), rest are absent (ZERO)
        ones = ones.at[1:].set(self._ZERO)
        return ones

    def zeros(self, shape, device=None) -> TagBatch:
        """Return a batch of zero tags."""
        return jnp.full(shape, self._ZERO)
    
    def __nulls(self, shape, device=None) -> TagBatch:
        """Return a batch of NULL values."""
        return jnp.full(shape, self._NULL)
    
    def __norm(self, tags):
        """
        Normalize tag values for probability computation.
        
        - Values < -1 (ZERO markers) -> 0
        - Values > 1 (NULL markers) -> 1
        - Otherwise -> absolute value
        """
        result = jnp.where(tags < -1, 0.0, tags)
        result = jnp.where(tags > 1, 1.0, result)
        return jnp.abs(result)
    
    def __union_proofs(self, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        """
        Compute union (conjunction) of two proofs.
        
        If both proofs have the same fact with same sign -> keep it
        If they conflict (different signs for same fact) -> result is ZERO
        Otherwise -> take the minimum (most specific)
        """
        # Conflict: both have actual values (|v| <= 1) but they differ
        conflict = (a != b) & (jnp.abs(a) <= 1) & (jnp.abs(b) <= 1)
        return jnp.where(conflict, self._ZERO, jnp.minimum(a, b))
    
    def __absorb_proofs(self, proofs: jnp.ndarray) -> jnp.ndarray:
        """
        Remove redundant proofs that are supersets of other proofs.
        
        In logical terms, if proof A subsumes proof B, we only need B.
        """
        k = proofs.shape[-2]
        
        # Count missing facts per proof (higher = more general)
        missing_facts = (jnp.abs(proofs) > 1).sum(axis=-1)
        
        # Create ordinal for stable sorting
        ordinal = k * missing_facts + jnp.arange(k)
        
        # Append ordinal as extra "fact" for comparison
        proofs_ord = jnp.concatenate([proofs, ordinal[..., None]], axis=-1)
        
        # Compare all pairs of proofs
        # a[i] repeated k times, b cycles through all k proofs
        repeat_shape = [1] * proofs.ndim
        repeat_shape[-2] = k
        
        a = jnp.repeat(proofs_ord, k, axis=-2)
        b = jnp.tile(proofs_ord, repeat_shape)
        
        # Check if a is superset of b (a contains b's literals)
        c = self.__union_proofs(a, b)
        is_supset = (a == c).all(axis=-1).reshape(list(proofs.shape[:-2]) + [k, k])
        
        # If a proof is superset of more than one proof (including itself), mark it
        mask_supset = is_supset.sum(axis=-1) > 1
        
        # Zero out redundant proofs
        return jnp.where(mask_supset[..., None], self._ZERO, proofs)
    
    def __topk_proofs(self, proofs: jnp.ndarray, k=None, batch=False) -> jnp.ndarray:
        """
        Keep only the top-k highest probability proofs.
        """
        if k is None:
            k = self.k
        
        if self._absorb_proofs_pre_topk:
            proofs = self.__absorb_proofs(proofs)
        
        # Compute probability of each proof
        probs = jnp.prod(self.__norm(proofs), axis=-1)
        
        # Get top-k indices
        if batch:
            # proofs shape: (batch, num_proofs, num_facts)
            # Get top-k for each batch element
            _, idxs = jax.lax.top_k(probs, k)
            
            # Gather the top-k proofs
            batch_size = proofs.shape[0]
            batch_indices = jnp.arange(batch_size)[:, None]
            result = proofs[batch_indices, idxs]
        else:
            # proofs shape: (num_proofs, num_facts)
            _, idxs = jax.lax.top_k(probs, k)
            result = proofs[idxs]
        
        if self._absorb_proofs_post_topk:
            result = self.__absorb_proofs(result)
        
        return result

    def add(self, a: Tag, b: Tag) -> Tag:
        """
        Disjunction: concatenate proofs and keep top-k.
        """
        combined = jnp.concatenate([a, b], axis=0)
        return self.__topk_proofs(combined)

    def mul(self, a: Tag, b: Tag) -> Tag:
        """
        Conjunction: compute pairwise unions of proofs and keep top-k.
        """
        k = self.k
        if self._mul_proofs_top_sqrtk:
            k = int(math.ceil(math.sqrt(self.k)))
            a = self.__topk_proofs(a, k=k)
            b = self.__topk_proofs(b, k=k)
        
        # Compute all pairwise unions
        a_expanded = jnp.repeat(a, k, axis=0)  # (k*k, num_facts)
        b_expanded = jnp.tile(b, (k, 1))       # (k*k, num_facts)
        
        unions = self.__union_proofs(a_expanded, b_expanded)
        return self.__topk_proofs(unions)

    def neg(self, a: Tag) -> Tag:
        """
        Negation using De Morgan's law.
        
        1) Negate each literal to get CNF form
        2) Convert CNF to DNF by taking top-k from each clause
        3) Compute product of all clause-tags
        """
        k = min(self.k, a.shape[1])
        
        # Get top-k literals by probability (1 - normalized value)
        _, idxs = jax.lax.top_k(1 - self.__norm(a), k)
        
        # Gather values at those indices
        vals = jnp.take_along_axis(a, idxs, axis=1)
        
        # Compute negated values
        signs = jnp.where(vals < 0, 1.0, -1.0)
        neg_vals = jnp.where(jnp.abs(vals) <= 1, (1 - jnp.abs(vals)) * signs, -vals)
        
        # Case 2a: If proof was absent (has NULL), set rest to ZERO
        has_null = (neg_vals > 1).any(axis=1, keepdims=True)
        neg_vals = jnp.where(
            has_null & (jnp.arange(k) >= 1),
            self._ZERO,
            neg_vals
        )
        
        # Build tags tensor: (k, k, num_facts)
        tags = self.__nulls((self.k, self.k, a.shape[1]))
        
        # Place negated values at appropriate positions
        for proof_idx in range(self.k):
            for lit_idx in range(k):
                fact_idx = idxs[proof_idx, lit_idx]
                tags = tags.at[proof_idx, lit_idx, fact_idx].set(neg_vals[proof_idx, lit_idx])
        
        # Case 2b: Mark excess positions as ZERO
        for proof_idx in range(self.k):
            for lit_idx in range(k, self.k):
                tags = tags.at[proof_idx, lit_idx, :].set(self._ZERO)
        
        # Fold with multiplication
        result = tags[0]
        for i in range(1, self.k):
            result = self.mul(result, tags[i])
        
        return result

    def add_batch(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """Batched disjunction."""
        assert a.shape == b.shape, "a and b must be of the same shape"
        
        # a, b shape: (batch, num_symbols, k, num_facts)
        batch_size, num_symbols, k, num_facts = a.shape
        
        # Flatten batch and symbol dimensions
        a_flat = a.reshape(-1, k, num_facts)
        b_flat = b.reshape(-1, k, num_facts)
        
        # Concatenate proofs
        c = jnp.concatenate([a_flat, b_flat], axis=1)
        
        # Apply top-k per element
        result = self.__topk_proofs(c, batch=True)
        
        return result.reshape(a.shape)

    def mul_batch(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """Batched conjunction."""
        assert a.shape == b.shape, "a and b must be of the same shape"
        
        batch_size, num_symbols, k, num_facts = a.shape
        
        # Flatten batch and symbol dimensions
        a_flat = a.reshape(-1, k, num_facts)
        b_flat = b.reshape(-1, k, num_facts)
        
        effective_k = k
        if self._mul_proofs_top_sqrtk:
            effective_k = int(math.ceil(math.sqrt(k)))
            a_flat = self.__topk_proofs(a_flat, k=effective_k, batch=True)
            b_flat = self.__topk_proofs(b_flat, k=effective_k, batch=True)
        
        # Expand for pairwise combinations
        # a: repeat each proof k times
        # b: tile all proofs k times
        flat_batch = a_flat.shape[0]
        
        a_expanded = jnp.repeat(a_flat, effective_k, axis=1)  # (flat_batch, k*k, num_facts)
        b_expanded = jnp.tile(b_flat, (1, effective_k, 1))    # (flat_batch, k*k, num_facts)
        
        # Compute unions
        unions = self.__union_proofs(a_expanded, b_expanded)
        
        # Apply top-k
        result = self.__topk_proofs(unions, batch=True)
        
        return result.reshape(a.shape)

    def neg_batch(self, a: TagBatch) -> TagBatch:
        """
        Batched negation.
        
        This is complex due to the CNF-to-DNF conversion required.
        """
        batch_size, num_symbols, num_proofs, num_facts = a.shape
        k = min(self.k, num_facts)
        
        # Get top-k literals by probability for negation
        _, idxs = jax.lax.top_k(1 - self.__norm(a), k)
        
        # Gather values
        # idxs shape: (batch, num_symbols, num_proofs, k)
        vals = jnp.take_along_axis(a, idxs, axis=3)
        
        # Compute negated values
        signs = jnp.where(vals < 0, 1.0, -1.0)
        neg_vals = jnp.where(jnp.abs(vals) <= 1, (1 - jnp.abs(vals)) * signs, -vals)
        
        # Case 2a: If has NULL, set rest to ZERO
        has_null = (neg_vals > 1).any(axis=3, keepdims=True)
        lit_indices = jnp.arange(k)
        neg_vals = jnp.where(
            has_null & (lit_indices >= 1),
            self._ZERO,
            neg_vals
        )
        
        # Build output tags
        # Shape: (k_proofs, batch, num_symbols, k_lits, num_facts)
        tags = self.__nulls((self.k, batch_size, num_symbols, self.k, num_facts))
        
        # This is a complex scatter operation - we need to place neg_vals
        # at positions determined by idxs
        # For simplicity, we'll use a loop (JAX will trace through it)
        for proof_idx in range(min(self.k, num_proofs)):
            for lit_idx in range(k):
                # Get the fact indices for this proof/literal across batch
                fact_idxs = idxs[:, :, proof_idx, lit_idx]
                vals_to_set = neg_vals[:, :, proof_idx, lit_idx]
                
                # Update tags at [proof_idx, batch, symbol, lit_idx, fact_idxs]
                for b in range(batch_size):
                    for s in range(num_symbols):
                        f_idx = fact_idxs[b, s]
                        tags = tags.at[proof_idx, b, s, lit_idx, f_idx].set(vals_to_set[b, s])
        
        # Case 2b: Mark excess lit positions as ZERO
        for proof_idx in range(self.k):
            for lit_idx in range(k, self.k):
                tags = tags.at[proof_idx, :, :, lit_idx, :].set(self._ZERO)
        
        # Fold with mul_batch
        result = tags[0]
        for i in range(1, self.k):
            result = self.mul_batch(result, tags[i])
        
        return result

    def reduce_symbols(self, prod: TagBatch, results):
        """
        Aggregate proofs for duplicate symbols using disjunction (top-k).
        """
        if len(results) == 0:
            return prod[:, :0], []
        
        batch_size, num_results, k, num_facts = prod.shape
        
        # Count unique symbols and max width
        result_counts = Counter(results)
        n = len(set(results))
        width = result_counts.most_common(1)[0][1]
        
        # Build index mapping
        sym_map = {}
        idx_mat = [[-1] * n for _ in range(width)]
        symbols = []
        i = 0
        for idx, r in enumerate(results):
            if r not in sym_map:
                sym_map[r] = [0, i]
                i += 1
                symbols.append(r)
            row, col = sym_map[r]
            idx_mat[row][col] = idx
            sym_map[r][0] += 1
        
        # Create padded product with ZERO column for missing indices
        zero_col = self.zeros((batch_size, 1, k, num_facts))
        prod_padded = jnp.concatenate([prod, zero_col], axis=1)
        
        # Gather columns according to idx_mat
        idx_mat_arr = jnp.array(idx_mat)  # (width, n)
        
        # Gather: prod_padded[:, idx_mat, :, :]
        # Result shape: (batch, width, n, k, num_facts)
        gathered = prod_padded[:, idx_mat_arr, :, :]
        
        # Reshape for top-k: merge width and k dimensions
        # (batch, n, width*k, num_facts)
        gathered = gathered.transpose(0, 2, 1, 3, 4)  # (batch, n, width, k, num_facts)
        gathered = gathered.reshape(batch_size, n, width * k, num_facts)
        
        # Flatten batch and symbol dims for top-k
        flat = gathered.reshape(batch_size * n, width * k, num_facts)
        
        # Apply top-k
        result = self.__topk_proofs(flat, batch=True)
        
        # Reshape back
        result = result.reshape(batch_size, n, k, num_facts)
        
        return result, symbols

    def cartesian_prod(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """
        Cartesian product using conjunction for combining.
        """
        batch_size = a.shape[0]
        na, nb = a.shape[1], b.shape[1]
        k, num_facts = a.shape[2], a.shape[3]
        
        # Expand a: repeat each symbol nb times
        a_expanded = jnp.repeat(a, nb, axis=1)
        
        # Expand b: tile all symbols na times
        b_expanded = jnp.tile(b, (1, na, 1, 1))
        
        return self.mul_batch(a_expanded, b_expanded)

    def probs_from_tags(self, tags: TagBatch) -> jnp.ndarray:
        """
        Compute probabilities from tags.
        
        P(tag) = sum_i(prod_j(|tag[i,j]|))
        """
        if self._absorb_proofs_addmult:
            tags = self.__absorb_proofs(tags)
        
        # Normalize, product across facts, sum across proofs
        normed = self.__norm(tags)
        proof_probs = jnp.prod(normed, axis=-1)
        total_prob = jnp.sum(proof_probs, axis=-1)
        
        return jnp.clip(total_prob, 0.0, 1.0)

    def tags_from_probs(self, probs: jnp.ndarray, disjunctions: List) -> TagBatch:
        """
        Convert probabilities to tags.
        
        Creates a single proof per symbol with the input probability.
        """
        batch_size, num_symbols = probs.shape
        num_disjunctions = len(disjunctions)
        
        # Initialize with NULL (no facts used)
        tags = self.__nulls((batch_size, num_symbols, self.k, num_disjunctions))
        
        # Build fact index map
        idx_map = {}
        for i, arr in enumerate(disjunctions):
            for sym in arr:
                idx_map[sym] = i
        
        # Set probabilities for first proof, mark rest as ZERO
        for sym_idx in range(num_symbols):
            fact_idx = idx_map.get(sym_idx, 0)
            # Set probability at first proof position
            tags = tags.at[:, sym_idx, 0, fact_idx].set(probs[:, sym_idx])
            # Mark remaining proofs as absent
            tags = tags.at[:, sym_idx, 1:, :].set(self._ZERO)
        
        return tags

    def combine_tag_sources(self, dist_a: 'Distribution', dist_b: 'Distribution'):
        """
        Combine tag sources from two distributions with different fact spaces.
        
        Expands both tag tensors to share a common fact space.
        """
        # Collect unique source distributions
        a_ids = {d.id for d in dist_a.src}
        ab_src = list(dist_a.src)
        for d in dist_b.src:
            if d.id not in a_ids:
                ab_src.append(d)
        
        # Build index mapping for combined fact space
        ab_idx_map = {}
        ab_facts = 0
        for dist in ab_src:
            dist_facts = dist.tags.shape[-1]
            ab_idx_map[dist] = list(range(ab_facts, ab_facts + dist_facts))
            ab_facts += dist_facts
        
        # Create expanded tag tensors
        batch_a, symbols_a, k_a, _ = dist_a.tags.shape
        batch_b, symbols_b, k_b, _ = dist_b.tags.shape
        
        a_tags = self.__nulls((batch_a, symbols_a, self.k, ab_facts))
        b_tags = self.__nulls((batch_b, symbols_b, self.k, ab_facts))
        
        # Map indices for each source
        def get_combined_indices(src):
            idxs = []
            for d in src:
                idxs.extend(ab_idx_map[d])
            return idxs
        
        a_idxs = get_combined_indices(dist_a.src)
        b_idxs = get_combined_indices(dist_b.src)
        
        # Copy original tags to expanded tensors
        a_tags = a_tags.at[:, :, :, a_idxs].set(dist_a.tags)
        b_tags = b_tags.at[:, :, :, b_idxs].set(dist_b.tags)
        
        return [a_tags, b_tags], ab_src
