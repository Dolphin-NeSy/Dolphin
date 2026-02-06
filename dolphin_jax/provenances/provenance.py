from __future__ import annotations
import jax.numpy as jnp
from typing import List, NewType, TYPE_CHECKING

if TYPE_CHECKING:
    from ..distribution import Distribution

# Type aliases for clarity
Tag = NewType('Tag', jnp.ndarray)
TagBatch = NewType('TagBatch', jnp.ndarray)  # b x n array of tags


class Provenance:
    """
    Base provenance class for JAX implementation.
    
    Provenances define how probability tags are combined during symbolic operations.
    All operations must preserve gradient flow through JAX's autodiff system.
    """
    k = 1

    def zero(self, batch_shape, device=None) -> Tag:
        """Return the additive identity tag."""
        raise NotImplementedError

    def one(self, batch_shape, device=None) -> Tag:
        """Return the multiplicative identity tag."""
        raise NotImplementedError
    
    def zeros(self, shape, device=None) -> TagBatch:
        """Return a batch of zero tags with the given shape."""
        raise NotImplementedError

    def add(self, a: Tag, b: Tag) -> Tag:
        """Semiring addition of two tags."""
        raise NotImplementedError

    def mul(self, a: Tag, b: Tag) -> Tag:
        """Semiring multiplication of two tags."""
        raise NotImplementedError

    def neg(self, a: Tag) -> Tag:
        """Negation of a tag."""
        raise NotImplementedError

    def add_batch(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """Batched semiring addition."""
        raise NotImplementedError

    def mul_batch(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """Batched semiring multiplication."""
        raise NotImplementedError

    def neg_batch(self, a: TagBatch) -> TagBatch:
        """Batched negation."""
        raise NotImplementedError
    
    def reduce_symbols(self, prod: TagBatch, results):
        """
        Aggregate tags for duplicate symbols.
        
        Args:
            prod: TagBatch of shape (batch_size, num_results)
            results: Array of symbols corresponding to each column
            
        Returns:
            Tuple of (aggregated_tags, unique_symbols)
        """
        raise NotImplementedError
    
    def cartesian_prod(self, a: TagBatch, b: TagBatch) -> TagBatch:
        """
        Compute Cartesian product of two tag batches.
        
        For each batch element, computes the pairwise product of all tags.
        Result shape: (batch_size, num_a * num_b)
        """
        raise NotImplementedError

    def probs_from_tags(self, tags: TagBatch) -> jnp.ndarray:
        """Convert tags to probabilities."""
        raise NotImplementedError

    def tags_from_probs(self, probs: jnp.ndarray, disjunctions: List) -> TagBatch:
        """Convert probabilities to tags."""
        raise NotImplementedError
    
    def combine_tag_sources(self, dist_a: 'Distribution', dist_b: 'Distribution'):
        """
        Combine the tag sources for two distributions.
        
        Returns:
            tags_list: List of [dist_a.tags, dist_b.tags]
            combined_src: Combined list of source distributions (deduplicated)
        """
        tags_list = [dist_a.tags, dist_b.tags]
        src_list = list(set(dist_a.src + dist_b.src))
        return tags_list, src_list
