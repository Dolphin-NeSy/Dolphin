"""
Utility functions for dolphin_jax.

Provides helper functions for batching and collating distributions,
as well as general utility functions.
"""
from collections import defaultdict
from itertools import chain, combinations
from typing import Dict, Optional, Union, Type, Tuple, Callable, List, Any

import jax.numpy as jnp
import numpy as np


def powerset(iterable):
    """
    Generate all subsets of an iterable.
    
    powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)
    """
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))


def distribution_collate_fn(batch: List, null_value: float = 0.0):
    """
    Collate a batch of Distribution objects into a single batched Distribution.
    
    This function handles:
    - Distributions with identical symbol sets (simple stacking)
    - Distributions with different symbol sets (align to union, then stack)
    - Padding for provenances with different tag shapes
    
    Args:
        batch: List of Distribution objects to collate
        null_value: Value to use for padding when extending tag dimensions.
                   Default is 0.0 (appropriate for DAMP). For other provenances
                   like DTKP_AM, use provenance._NULL.
    
    Returns:
        A single Distribution with batch dimension equal to len(batch)
    
    Example:
        >>> dists = [dist1, dist2, dist3]  # Each with shape (1, n_symbols)
        >>> batched = distribution_collate_fn(dists)
        >>> batched.tags.shape  # (3, max_n_symbols)
    """
    from .distribution import Distribution
    
    if len(batch) == 0:
        raise ValueError("Cannot collate empty batch")
    
    elem = batch[0]
    assert isinstance(elem, Distribution), f"Expected Distribution, got {type(elem)}"
    
    # Find the maximum tag shape across all distributions
    tag_shape = elem.tags.shape
    for e in batch[1:]:
        if e.tags.shape[-1] > tag_shape[-1]:
            tag_shape = e.tags.shape
    
    def reshape_tags(distr, final_shape):
        """Reshape and pad tags to match final_shape."""
        tags = distr.tags
        
        # Pad if needed (for provenances with variable-width tags)
        if tags.shape[-1] < final_shape[-1]:
            pad_width = final_shape[-1] - tags.shape[-1]
            padding = jnp.full(tags.shape[:-1] + (pad_width,), null_value)
            tags = jnp.concatenate([tags, padding], axis=-1)
        
        # Reshape to match final shape (excluding batch dimension)
        return tags.reshape(final_shape[1:])
    
    # Check if all distributions have the same symbols
    if all(np.array_equal(item.symbols, elem.symbols) for item in batch):
        # Simple case: same symbols, just stack tags
        final_shape = [len(batch), len(elem.symbols)] + list(tag_shape)[2:]
        stacked_tags = jnp.stack([reshape_tags(item, final_shape) for item in batch])
        stacked_tags = stacked_tags.reshape(final_shape)
        return Distribution(stacked_tags, elem.symbols, dist_as_probs=False)
    else:
        # Different symbols: align to union of all symbols
        all_symbols = np.concatenate([item.symbols for item in batch], axis=None)
        symbols = np.unique(all_symbols)
        final_shape = [len(batch), len(symbols)] + list(tag_shape)[2:]
        
        # Map each distribution to the unified symbol set, then reshape
        aligned_tags = [
            reshape_tags(d.map_symbols(symbols), final_shape) 
            for d in batch
        ]
        stacked_tags = jnp.stack(aligned_tags).reshape(final_shape)
        return Distribution(stacked_tags, symbols, dist_as_probs=False)


def symbolic_collate_fn(batch: List[Any]) -> Any:
    """
    Collate a batch that may contain Distribution objects and other data types.
    
    This is a recursive collation function that:
    - Collates Distribution objects using distribution_collate_fn
    - Stacks JAX arrays
    - Stacks numpy arrays  
    - Recursively handles dicts, lists, tuples, and namedtuples
    - Passes through other types unchanged
    
    Args:
        batch: List of items to collate. Items can be:
               - Distribution objects
               - JAX arrays
               - NumPy arrays
               - Dicts (collated by key)
               - Lists/tuples (collated by position)
               - Other types (passed through)
    
    Returns:
        Collated batch with same structure as input items
    
    Example:
        >>> # Collate a batch of (distribution, label) tuples
        >>> batch = [(dist1, 0), (dist2, 1), (dist3, 0)]
        >>> collated_dist, collated_labels = symbolic_collate_fn(batch)
    """
    from .distribution import Distribution
    
    if len(batch) == 0:
        return batch
    
    elem = batch[0]
    
    # Handle Distribution objects
    if isinstance(elem, Distribution):
        return distribution_collate_fn(batch)
    
    # Handle JAX arrays
    if isinstance(elem, jnp.ndarray):
        return jnp.stack(batch)
    
    # Handle NumPy arrays
    if isinstance(elem, np.ndarray):
        return np.stack(batch)
    
    # Handle Python scalars that can be converted to arrays
    if isinstance(elem, (int, float)):
        return jnp.array(batch)
    
    # Handle dictionaries
    if isinstance(elem, dict):
        return {key: symbolic_collate_fn([d[key] for d in batch]) for key in elem}
    
    # Handle namedtuples
    if isinstance(elem, tuple) and hasattr(elem, '_fields'):
        # namedtuple
        return type(elem)(*(symbolic_collate_fn(samples) for samples in zip(*batch)))
    
    # Handle regular tuples
    if isinstance(elem, tuple):
        return tuple(symbolic_collate_fn(samples) for samples in zip(*batch))
    
    # Handle lists
    if isinstance(elem, list):
        return [symbolic_collate_fn(samples) for samples in zip(*batch)]
    
    # Handle strings (don't try to collate character by character)
    if isinstance(elem, str):
        return batch
    
    # Default: return as-is (for types we don't know how to collate)
    return batch


def batch_distributions(distributions: List, pad_value: float = 0.0):
    """
    Convenience function to batch a list of distributions.
    
    This is an alias for distribution_collate_fn with a more intuitive name.
    
    Args:
        distributions: List of Distribution objects
        pad_value: Value for padding (default 0.0)
    
    Returns:
        Batched Distribution
    """
    return distribution_collate_fn(distributions, null_value=pad_value)


def unbatch_distribution(batched_dist) -> List:
    """
    Split a batched distribution into a list of individual distributions.
    
    Args:
        batched_dist: A Distribution with batch dimension > 1
    
    Returns:
        List of Distribution objects, one per batch element
    """
    return list(batched_dist)


def tree_map_distributions(fn: Callable, tree: Any) -> Any:
    """
    Apply a function to all Distribution objects in a nested structure.
    
    Args:
        fn: Function to apply to each Distribution
        tree: Nested structure (dict, list, tuple) potentially containing Distributions
    
    Returns:
        Same structure with fn applied to all Distributions
    
    Example:
        >>> data = {'dist': my_dist, 'labels': [1, 2, 3]}
        >>> normalized = tree_map_distributions(lambda d: d.softmax(), data)
    """
    from .distribution import Distribution
    
    if isinstance(tree, Distribution):
        return fn(tree)
    elif isinstance(tree, dict):
        return {k: tree_map_distributions(fn, v) for k, v in tree.items()}
    elif isinstance(tree, (list, tuple)):
        mapped = [tree_map_distributions(fn, item) for item in tree]
        return type(tree)(mapped) if isinstance(tree, tuple) else mapped
    else:
        return tree


def get_device_distributions(tree: Any) -> List:
    """
    Extract all Distribution objects from a nested structure.
    
    Args:
        tree: Nested structure potentially containing Distributions
    
    Returns:
        Flat list of all Distribution objects found
    """
    from .distribution import Distribution
    
    result = []
    
    if isinstance(tree, Distribution):
        result.append(tree)
    elif isinstance(tree, dict):
        for v in tree.values():
            result.extend(get_device_distributions(v))
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            result.extend(get_device_distributions(item))
    
    return result
