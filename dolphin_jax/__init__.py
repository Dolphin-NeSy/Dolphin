from .distribution import Distribution
from .provenances import get_provenance
from . import utils
from .utils import (
    distribution_collate_fn,
    symbolic_collate_fn,
    batch_distributions,
    unbatch_distribution,
    tree_map_distributions,
    powerset,
)


def func(f):
    """
    Decorator to convert d1.apply(f, d2, d3, ...) to f(d1, d2, ...).
    
    This allows writing symbolic functions in a more natural style:
    
    Example:
        @func
        def add(a, b):
            return a + b
        
        result = add(dist1, dist2)  # Equivalent to dist1.apply(dist2, add)
    """
    def wrapper(*args, **kwargs):
        d = args[0]
        args = args[1:]
        if not isinstance(d, Distribution):
            # Just call the function as is for non-Distribution inputs
            return f(d, *args, **kwargs)
        elif len(args) == 0:
            return d.map(f)
        else:
            if len(args) == 1 and isinstance(args[0], Distribution):
                args = args[0]
            if 'if' in kwargs:
                return d.apply_if(args, f, kwargs['if'])
            else:
                return d.apply(args, f)
    return wrapper


__all__ = [
    'Distribution',
    'get_provenance',
    'utils',
    'func',
    'distribution_collate_fn',
    'symbolic_collate_fn',
    'batch_distributions',
    'unbatch_distribution',
    'tree_map_distributions',
    'powerset',
]
