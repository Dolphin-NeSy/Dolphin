"""
DMMP (Differentiable Max-Min Probabilities) provenance for JAX.

This provenance uses max-min fuzzy logic:
- Addition (disjunction): max(a, b)
- Multiplication (conjunction): min(a, b)
- Negation: 1 - a

This corresponds to Gödel t-norm / fuzzy logic semantics.
"""
from __future__ import annotations
import jax.numpy as jnp
import numpy as np
from typing import List, TYPE_CHECKING

from .provenance import Provenance, Tag, TagBatch

if TYPE_CHECKING:
    from ..distribution import Distribution


class DMMP(Provenance):
    """
    DMMP provenance: tags combined using max-min operations.
    
    This is useful for fuzzy logic interpretations where:
    - P(A or B) = max(P(A), P(B))
    - P(A and B) = min(P(A), P(B))
    """
    
    def zero(self, batch_shape, device=None) -> Tag:
        return 0.0

    def one(self, batch_shape, device=None) -> Tag:
        return 1.0
    
    def zeros(self, shape, device=None) -> TagBatch:
        return jnp.zeros(shape)
    
    def add(self, a: Tag, b: Tag) -> Tag:
        """Disjunction: max(a, b)"""
        return jnp.maximum(a, b)
    
    def mul(self, a: Tag, b: Tag) -> Tag:
        """Conjunction: min(a, b)"""
        return jnp.minimum(a, b)
    
    def neg(self, a: Tag) -> Tag:
        """Negation: 1 - a"""
        return 1 - a

    def add_batch(self, a: TagBatch, b: TagBatch = None) -> TagBatch:
        """
        Batched max operation.
        
        If b is provided: element-wise max of a and b.
        If b is None and a is a sequence: max across all elements.
        """
        if b is not None:
            return jnp.maximum(a, b)
        elif isinstance(a, (list, tuple)):
            # Max across a sequence of TagBatches
            result = a[0]
            for x in a[1:]:
                result = jnp.maximum(result, x)
            return result
        else:
            # Max along last axis
            return jnp.max(a, axis=-1)
        
    def mul_batch(self, a: TagBatch, b: TagBatch = None) -> TagBatch:
        """
        Batched min operation.
        
        If b is provided: element-wise min of a and b.
        If b is None: min along last axis.
        """
        if b is not None:
            return jnp.minimum(a, b)
        elif isinstance(a, (list, tuple)):
            # Min across a sequence of TagBatches
            result = a[0]
            for x in a[1:]:
                result = jnp.minimum(result, x)
            return result
        else:
            # Min along last axis
            return jnp.min(a, axis=-1)
            
    def neg_batch(self, a: TagBatch) -> TagBatch:
        """Batched negation: 1 - a"""
        return 1 - a
        
    def reduce_symbols(self, prod: TagBatch, results: np.ndarray):
        """
        Aggregate probabilities for duplicate symbols using max.
        
        In DMMP, when multiple paths lead to the same symbol,
        we take the maximum probability (optimistic aggregation).
        """
        # Handle non-object arrays with numpy's unique
        if results.dtype != np.object_:
            symbols, inverse_idx = np.unique(results, return_inverse=True)
        else:
            # For object arrays, manually build the mapping
            sym = {}
            symbols = []
            inverse_idx = []
            i = 0
            for r in results:
                if r not in sym:
                    sym[r] = i
                    i += 1
                    symbols.append(r)
                inverse_idx.append(sym[r])
            inverse_idx = np.array(inverse_idx)

        batch_size = prod.shape[0]
        num_symbols = len(symbols)
        num_results = prod.shape[1]
        
        # For max aggregation, we need a different approach than DAMP's sum
        # Initialize with -inf (will be replaced by actual values)
        final_probs = jnp.full((batch_size, num_symbols), -jnp.inf)
        
        # For each symbol, find the max probability across all contributing columns
        # Using scatter-max pattern: for each result column, update the corresponding
        # symbol column if this value is larger
        
        # We can use a loop over unique symbols for clarity
        # (JAX will compile this efficiently)
        for sym_idx in range(num_symbols):
            # Find all result columns that map to this symbol
            mask = (inverse_idx == sym_idx)
            if mask.any():
                # Get the max across those columns for each batch element
                contributing_probs = prod[:, mask]
                max_prob = jnp.max(contributing_probs, axis=1)
                final_probs = final_probs.at[:, sym_idx].set(max_prob)
        
        # Replace any remaining -inf with 0 (symbols with no contributions)
        final_probs = jnp.where(final_probs == -jnp.inf, 0.0, final_probs)
        
        return jnp.clip(final_probs, 0.0, 1.0), symbols
    
    def cartesian_prod(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """
        Compute Cartesian product using min (conjunction) per pair.
        
        For batch element i: result[i, j*num_b + k] = min(a[i, j], b[i, k])
        """
        batch_size_a, num_a = a.shape
        batch_size_b, num_b = b.shape
        batch_size = max(batch_size_a, batch_size_b)
        
        # Broadcast if batch sizes differ
        if batch_size_a < batch_size:
            a = jnp.broadcast_to(a, (batch_size, num_a))
        elif batch_size_b < batch_size:
            b = jnp.broadcast_to(b, (batch_size, num_b))
        
        # Expand for pairwise min: a[:, :, None] and b[:, None, :]
        a_expanded = a[:, :, None]  # (batch, num_a, 1)
        b_expanded = b[:, None, :]  # (batch, 1, num_b)
        
        # Pairwise minimum
        result = jnp.minimum(a_expanded, b_expanded)  # (batch, num_a, num_b)
        
        # Reshape to (batch, num_a * num_b)
        return result.reshape(batch_size, -1)
    
    def probs_from_tags(self, tags: TagBatch) -> jnp.ndarray:
        """Tags are probabilities in DMMP."""
        return tags
    
    def tags_from_probs(self, probs: jnp.ndarray, disjunctions: List) -> TagBatch:
        """Probabilities become tags directly in DMMP."""
        return probs
    
    def combine_tag_sources(self, dist_a: 'Distribution', dist_b: 'Distribution'):
        """
        Combine tag sources from two distributions.
        """
        tags_list = [dist_a.tags, dist_b.tags]
        src_list = list(set(dist_a.src + dist_b.src))
        return tags_list, src_list
