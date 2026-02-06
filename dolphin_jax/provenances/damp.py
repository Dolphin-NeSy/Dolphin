"""
DAMP (Differentiable Additive-Multiplicative Probabilities) provenance for JAX.

This is the simplest provenance where tags are just probabilities in [0, 1].
- Addition: clamped sum (disjunction)
- Multiplication: product (conjunction)
- Negation: 1 - p
"""
from __future__ import annotations
import jax.numpy as jnp
import numpy as np
from typing import List, TYPE_CHECKING

from .provenance import Provenance, Tag, TagBatch

if TYPE_CHECKING:
    from ..distribution import Distribution


class DAMP(Provenance):
    """
    DAMP provenance: tags are scalar probabilities.
    
    All operations preserve gradients through standard JAX autodiff.
    """
    
    def zero(self, batch_shape, device=None) -> Tag:
        return 0.0

    def one(self, batch_shape, device=None) -> Tag:
        return 1.0
    
    def zeros(self, shape, device=None) -> TagBatch:
        return jnp.zeros(shape)
    
    def add(self, a: Tag, b: Tag) -> Tag:
        return a + b
    
    def mul(self, a: Tag, b: Tag) -> Tag:
        return a * b
    
    def neg(self, a: Tag) -> Tag:
        return 1 - a

    def add_batch(self, a: TagBatch, b: TagBatch = None) -> TagBatch:
        """
        Batched addition with clamping to [0, 1].
        
        If b is provided: element-wise addition of a and b.
        If b is None and a is a sequence: sum all elements.
        """
        if b is not None:
            return jnp.clip(a + b, 0.0, 1.0)
        elif isinstance(a, (list, tuple)):
            # Sum a sequence of TagBatches
            result = a[0]
            for x in a[1:]:
                result = result + x
            return jnp.clip(result, 0.0, 1.0)
        else:
            # Sum along last axis
            return jnp.clip(jnp.sum(a, axis=-1), 0.0, 1.0)
        
    def mul_batch(self, a: TagBatch, b: TagBatch = None) -> TagBatch:
        """
        Batched multiplication.
        
        If b is provided: element-wise multiplication of a and b.
        If b is None: product along last axis.
        """
        if b is not None:
            return a * b
        elif isinstance(a, (list, tuple)):
            # Product of a sequence of TagBatches
            result = a[0]
            for x in a[1:]:
                result = result * x
            return result
        else:
            # Product along last axis
            return jnp.prod(a, axis=-1)
            
    def neg_batch(self, a: TagBatch) -> TagBatch:
        """Batched negation: 1 - a"""
        return 1 - a
        
    def reduce_symbols(self, prod: TagBatch, results: np.ndarray):
        """
        Aggregate probabilities for duplicate symbols.
        
        Uses a functional approach compatible with JAX's immutability.
        Groups columns by their result symbol and sums the probabilities.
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

        # Convert to JAX array for indexing
        idx_tensor = jnp.array(inverse_idx, dtype=jnp.int32)
        
        batch_size = prod.shape[0]
        num_symbols = len(symbols)
        
        # Use segment_sum for efficient aggregation
        # Reshape prod to (batch_size * num_results,) and tile indices
        # Then reshape back
        
        # Alternative: use scatter-add pattern with jax.ops.segment_sum
        # For each batch element, we need to aggregate columns by idx_tensor
        
        # Create output array and use at[].add() for functional scatter-add
        final_probs = jnp.zeros((batch_size, num_symbols))
        
        # Broadcast idx_tensor across batch dimension
        # For each column j, add prod[:, j] to final_probs[:, idx_tensor[j]]
        # This is equivalent to scatter_add along axis 1
        
        # Using segment_sum approach: transpose, segment_sum, transpose back
        # prod is (batch_size, num_results)
        # We want to sum columns that map to the same symbol
        
        # Efficient vectorized approach using advanced indexing
        # Create a one-hot-like matrix for aggregation
        num_results = prod.shape[1]
        
        # one_hot[i, j] = 1 if results[i] maps to symbol j
        # Then final_probs = prod @ one_hot
        aggregation_matrix = jnp.zeros((num_results, num_symbols))
        aggregation_matrix = aggregation_matrix.at[jnp.arange(num_results), idx_tensor].set(1.0)
        
        final_probs = jnp.matmul(prod, aggregation_matrix)
        
        return jnp.clip(final_probs, 0.0, 1.0), symbols
    
    def cartesian_prod(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """
        Compute Cartesian product using outer product per batch element.
        
        For batch element i: result[i, j*num_b + k] = a[i, j] * b[i, k]
        
        This is equivalent to: a[:, :, None] * b[:, None, :] reshaped.
        """
        batch_size_a, num_a = a.shape
        batch_size_b, num_b = b.shape
        batch_size = max(batch_size_a, batch_size_b)
        
        # Broadcast if batch sizes differ
        if batch_size_a < batch_size:
            a = jnp.broadcast_to(a, (batch_size, num_a))
        elif batch_size_b < batch_size:
            b = jnp.broadcast_to(b, (batch_size, num_b))
        
        # Outer product per batch element using einsum
        # a: (batch, num_a), b: (batch, num_b) -> (batch, num_a, num_b)
        result = jnp.einsum('bi,bj->bij', a, b)
        
        # Reshape to (batch, num_a * num_b)
        return result.reshape(batch_size, -1)
    
    def probs_from_tags(self, tags: TagBatch) -> jnp.ndarray:
        """Tags are probabilities in DAMP, so just return them."""
        return tags
    
    def tags_from_probs(self, probs: jnp.ndarray, disjunctions: List) -> TagBatch:
        """Probabilities become tags directly in DAMP."""
        return probs
    
    def combine_tag_sources(self, dist_a: 'Distribution', dist_b: 'Distribution'):
        """
        Combine tag sources from two distributions.
        
        Returns the tags and combined source list.
        """
        tags_list = [dist_a.tags, dist_b.tags]
        
        # Merge source lists, removing duplicates
        src_list = list(set(dist_a.src + dist_b.src))
        
        return tags_list, src_list
