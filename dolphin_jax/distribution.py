"""
JAX implementation of the Distribution class for Dolphin.

This class represents a probability distribution over symbolic values,
where each symbol has an associated probability tag. All operations
preserve gradient flow through JAX's autodiff system.
"""
from __future__ import annotations
from typing import Any, List, Tuple, Callable, Union

import jax.numpy as jnp
import numpy as np


class Distribution:
    """
    A distribution over symbolic values with associated probability tags.
    
    Attributes:
        tags: JAX array of shape (batch_size, num_symbols) containing probability tags
        symbols: NumPy array of symbolic values
        provenance: Class-level provenance that defines how tags are combined
        k: Class-level parameter for top-k sampling
    """
    _p = None  # Class-level provenance
    _k = None  # Class-level k parameter
    __input_instances = []  # Track input distributions for source tracking

    @property
    def provenance(self):
        return type(self)._p
    
    @provenance.setter
    def provenance(self, value: Any) -> None:
        type(self)._p = value

    @property
    def k(self) -> Any:
        return type(self)._k
    
    @k.setter
    def k(self, value: Any) -> None:
        type(self)._k = value

    @staticmethod
    def copy(d: Distribution) -> Distribution:
        """Create a shallow copy of a distribution."""
        assert isinstance(d, Distribution), "Input must be of type Distribution"
        return Distribution(d.tags, d.symbols, dist_as_probs=False, src=d.src)

    @staticmethod
    def stack(distributions: List) -> Distribution:
        """Stack multiple distributions into a batched distribution."""
        # Simple implementation - can be enhanced in utils
        if len(distributions) == 0:
            raise ValueError("Cannot stack empty list of distributions")
        
        # Check if all distributions have the same symbols
        first = distributions[0]
        if all(np.array_equal(d.symbols, first.symbols) for d in distributions):
            # Simple case: just stack the tags
            stacked_tags = jnp.stack([d.tags for d in distributions])
            if stacked_tags.ndim > 2:
                # Reshape to (batch, symbols)
                stacked_tags = stacked_tags.reshape(-1, stacked_tags.shape[-1])
            return Distribution(stacked_tags, first.symbols, dist_as_probs=False)
        else:
            # Need to align symbols first
            all_symbols = np.concatenate([d.symbols for d in distributions])
            symbols = np.unique(all_symbols)
            
            aligned = [d.map_symbols(symbols) for d in distributions]
            stacked_tags = jnp.stack([d.tags for d in aligned])
            if stacked_tags.ndim > 2:
                stacked_tags = stacked_tags.reshape(-1, stacked_tags.shape[-1])
            return Distribution(stacked_tags, symbols, dist_as_probs=False)

    def __get_symbols_from_array(self, symbol_list):
        """Convert various symbol representations to a 1D numpy array."""
        if isinstance(symbol_list, np.ndarray) and len(symbol_list.shape) == 1:
            return symbol_list
        try:
            symbols = np.array(symbol_list)
        except:
            symbols = np.array(symbol_list, dtype=np.object_)
        if symbols.shape == ():
            symbols = np.array([symbols])
        elif len(symbols.shape) > 1:
            symbols = np.empty(len(symbol_list), dtype=object)
            symbols[:] = symbol_list
        return symbols

    def __init__(
        self, 
        distribution: jnp.ndarray, 
        symbols, 
        dist_as_probs: bool = True, 
        disjunctions: List = None, 
        src: List = None
    ) -> None:
        """
        Initialize a Distribution.
        
        Args:
            distribution: JAX array of shape (N,) or (N, M) where M is len(symbols)
            symbols: Array-like of symbolic values
            dist_as_probs: If True, treat distribution as probabilities and convert to tags.
                          If False, treat distribution as raw tags.
            disjunctions: List of lists defining disjunctive groups of symbols
            src: Source distributions for tracking provenance chains
        """
        assert self.provenance is not None, "Provenance not set. Use Distribution.provenance = get_provenance('damp')"
        
        self.symbols = self.__get_symbols_from_array(symbols)

        if dist_as_probs:
            assert distribution.ndim <= 2, "Distribution must be 1D or 2D"
            assert (distribution.ndim == 0 and len(self.symbols.shape) == 0) or \
                   distribution.shape[-1] == len(self.symbols), \
                   f"Length of symbols must match columns of distribution: {distribution.shape[-1]} vs {len(self.symbols)}"
           
            if distribution.ndim > 2:
                probs = distribution.reshape(distribution.shape[0], -1)
            elif distribution.ndim == 1:
                probs = distribution.reshape(1, -1)
            else:
                probs = distribution

            if disjunctions is None:
                disjunctions = [list(range(len(self.symbols)))]

            self.tags = self.provenance.tags_from_probs(probs, disjunctions=disjunctions)
        else:
            # Treat distribution as raw tags
            if distribution.ndim == 1:
                self.tags = distribution.reshape(1, -1)
            else:
                self.tags = distribution

        self.id = f'D_{len(Distribution.__input_instances)}'
        self.inverted = False

        if src:
            self.src = src
        else:
            self.src = [self]
            Distribution.__input_instances.append(self)

    def get_probabilities(self) -> jnp.ndarray:
        """Convert tags to probabilities."""
        return self.provenance.probs_from_tags(self.tags)
    
    def map(self, function: Callable) -> Distribution:
        """
        Apply a function to each symbol, aggregating probabilities for duplicate results.
        
        Args:
            function: A function that takes a symbol and returns a new symbol
            
        Returns:
            A new Distribution with transformed symbols
        """
        results = self.__get_symbols_from_array(list(map(function, self.symbols)))
        final_tags, symbols = self.provenance.reduce_symbols(self.tags, results)
        
        return Distribution(final_tags, symbols, dist_as_probs=False, src=self.src)

    def filter(self, filter_function: Callable) -> Distribution:
        """
        Filter symbols based on a predicate function.
        
        Args:
            filter_function: A function that takes a symbol and returns True/False
            
        Returns:
            A new Distribution with only symbols that pass the filter
        """
        filtered_indices = [filter_function(s) for s in self.symbols]
        filtered_indices = np.array(filtered_indices)
        true_symbols = self.symbols[filtered_indices]
        
        if self.tags.ndim == 1:
            new_tags = self.tags[filtered_indices]
        else:
            new_tags = self.tags[:, filtered_indices]

        return Distribution(new_tags, true_symbols, dist_as_probs=False, src=self.src)
    
    def map_symbols(self, new_symbols: np.ndarray) -> Distribution:
        """
        Remap the distribution to a new set of symbols.
        
        Symbols present in both old and new get their probabilities transferred.
        Symbols only in new get zero probability (or inverted zero if distribution is inverted).
        
        Args:
            new_symbols: The target symbol set
            
        Returns:
            A new Distribution over new_symbols
        """
        new_symbols = self.__get_symbols_from_array(new_symbols)

        if self.tags.ndim == 1:
            org_tags = self.tags.reshape(1, -1)
        else:
            org_tags = self.tags

        new_shape = list(org_tags.shape)
        new_shape[1] = len(new_symbols)

        new_tags = self.provenance.zeros(tuple(new_shape))
        if self.inverted:
            new_tags = self.provenance.neg_batch(new_tags)

        if len(self.symbols) != 0:
            _, idx1, idx2 = np.intersect1d(self.symbols, new_symbols, return_indices=True)
            # JAX immutable update pattern
            new_tags = new_tags.at[:, idx2].set(org_tags[:, idx1])

        d = Distribution(new_tags, new_symbols, dist_as_probs=False, src=self.src)
        return d
    
    def drop_symbol(self, symbol) -> Distribution:
        """Remove a specific symbol from the distribution."""
        return self.filter(lambda s: s != symbol)
    
    def softmax(self) -> Distribution:
        """Apply softmax normalization to the probabilities."""
        import jax.nn
        probs = self.get_probabilities()
        normalized = jax.nn.softmax(probs, axis=-1)
        return Distribution(normalized, self.symbols, src=self.src)

    # ============ Sampling and Top-K ============
    
    def sample_top_k(self, k, categorical: bool = False, key=None) -> Distribution:
        """
        Sample or select top-k symbols based on probability.
        
        Args:
            k: Number of symbols to keep. If None or > len(symbols), returns self.
            categorical: If True, sample k indices from categorical distribution.
                        If False, select the k highest probability indices.
            key: JAX PRNG key, required if categorical=True.
            
        Returns:
            A new Distribution with at most k symbols.
            
        Note:
            When categorical=True, the sampling operation itself is not differentiable
            (as with any discrete sampling), but the resulting distribution maintains
            gradients through the selected probabilities.
        """
        import jax
        import jax.random
        
        if k is None or k > len(self.symbols):
            return self
        
        p = self.get_probabilities()
        
        # Avoid all-zero distributions by adding small epsilon where sum is zero
        row_sums = p.sum(axis=1, keepdims=True)
        p = p + (row_sums == 0).astype(p.dtype)
        
        if categorical:
            if key is None:
                raise ValueError("PRNG key required for categorical sampling. Pass key=jax.random.PRNGKey(...)")
            
            # Sample k indices per batch element
            # jax.random.categorical returns shape (batch_size,) for one sample
            # We need k samples per batch element
            batch_size = p.shape[0]
            
            # Split key for multiple samples
            keys = jax.random.split(key, k)
            
            # Sample k times, each giving (batch_size,) indices
            samples = jnp.stack([
                jax.random.categorical(keys[i], jnp.log(p + 1e-10))
                for i in range(k)
            ], axis=1)  # Shape: (batch_size, k)
            
            indices = samples
        else:
            # Deterministic top-k selection
            # jax.lax.top_k returns (values, indices)
            _, indices = jax.lax.top_k(p, k)  # Shape: (batch_size, k)
        
        # Get unique indices across all batch elements
        flattened_indices = jnp.unique(indices.flatten())
        
        # Convert to numpy for symbol indexing
        flattened_indices_np = np.array(flattened_indices)
        new_symbols = self.symbols[flattened_indices_np]
        
        # Handle edge cases for symbol types
        if isinstance(new_symbols, tuple) and not isinstance(new_symbols, np.ndarray):
            symbols = np.empty(1, dtype=object)
            symbols[0] = new_symbols
            new_symbols = symbols
        if not isinstance(new_symbols, np.ndarray):
            new_symbols = np.array([new_symbols])
        if len(flattened_indices) != len(new_symbols):
            assert len(flattened_indices) == 1, f"Indices: {flattened_indices}, Symbols: {new_symbols}"
            new_symbols = np.array([new_symbols])
        
        if self.tags.ndim == 1:
            new_distribution = self.tags[flattened_indices]
        else:
            # Create a mask that selects the top-k indices per batch element
            # and then extract only the unique columns
            num_symbols = self.tags.shape[1]
            batch_size = self.tags.shape[0]
            
            # Create mask: shape (batch_size, num_symbols)
            # mask[i, j] = 1 if j is in indices[i], else 0
            mask = self.provenance.zeros((batch_size, num_symbols))
            
            # For each batch element, set mask to 1 at the selected indices
            # Using functional update pattern
            batch_indices = jnp.arange(batch_size)[:, None]  # (batch_size, 1)
            
            # Create a one-hot-like mask for the selected indices
            # indices shape: (batch_size, k)
            one_value = self.provenance.one((batch_size, num_symbols))
            
            # Scatter ones at the selected positions
            # We need to set mask[i, indices[i, j]] = 1 for all i, j
            for j in range(k):
                mask = mask.at[batch_indices.flatten(), indices[:, j]].set(one_value)
            
            # Multiply tags by mask to zero out non-selected symbols
            masked_tags = self.provenance.mul_batch(self.tags, mask)
            
            # Extract only the columns corresponding to unique selected indices
            new_distribution = masked_tags[:, flattened_indices]
        
        return Distribution(new_distribution, new_symbols, dist_as_probs=False, src=self.src)
    
    def diff(self, dist_b: Distribution) -> Distribution:
        """
        Compute the set difference of symbols between two distributions.
        
        Returns a distribution over symbols that are in self but not in dist_b.
        Both distributions are first reduced to top-k if k is set.
        
        Args:
            dist_b: The distribution to subtract
            
        Returns:
            A new Distribution over the difference of symbol sets
        """
        a = self.sample_top_k(self.k)
        b = dist_b.sample_top_k(self.k)
        
        new_symbols = np.setdiff1d(a.symbols, b.symbols, assume_unique=True)
        return a.map_symbols(new_symbols)

    # ============ Arithmetic Operators ============
    
    def __calculate_possibilities(
        self, 
        dists: List[Distribution], 
        function: Callable, 
        conditional: bool = False
    ) -> Distribution:
        """
        Compute all possible results of applying function to symbol combinations.
        
        This performs a Cartesian product of symbols and computes the joint probability
        of each combination. If k is set on distributions, top-k pruning is applied first.
        """
        if not isinstance(dists, list):
            dists = [dists]
        
        all_dists = [self] + dists
        
        # Check for empty distributions
        for dist in all_dists:
            if len(dist.symbols) == 0:
                return Distribution.copy(dist)
        
        # Apply top-k pruning if k is set (deterministic, no key needed)
        all_dists = [dist.sample_top_k(dist.k) for dist in all_dists]
        
        # Get tags and combine sources
        tags_list, combined_src = self.provenance.combine_tag_sources(all_dists[0], all_dists[1])
        
        # Compute symbol combinations
        num_lists = [len(dist.symbols) for dist in all_dists]
        symbol_lists = [dist.symbols for dist in all_dists]
        index_combinations = np.indices(num_lists).reshape(len(num_lists), -1).T
    
        args = [symbol_lists[i][index_combinations[:, i]] for i in range(len(all_dists))]
        res_list = [function(*combination) for combination in zip(*args)]
        results = self.__get_symbols_from_array(res_list)

        # Compute joint probabilities via Cartesian product
        final_tags = self.provenance.cartesian_prod(tags_list[0], tags_list[1])
        prod_distribution = Distribution(final_tags, results, dist_as_probs=False, src=combined_src)

        if conditional:
            prod_distribution = prod_distribution.drop_symbol(None)

        # Reduce duplicate symbols by summing their probabilities
        final_tags, symbols = self.provenance.reduce_symbols(
            prod_distribution.tags, prod_distribution.symbols
        )
        
        return Distribution(final_tags, symbols, dist_as_probs=False, src=combined_src)

    def __compute_possibilities(
        self, 
        dist_b: Union[Distribution, np.ndarray, Any], 
        function: Callable, 
        conditional: bool = False
    ) -> Distribution:
        """
        Compute possibilities with automatic wrapping of non-Distribution inputs.
        """
        assert self.provenance is not None, "Provenance not set"
        
        if not isinstance(dist_b, Distribution):
            if isinstance(dist_b, np.ndarray):
                assert len(dist_b) == len(self.symbols), "Length of symbols must match"
                dist_b = Distribution(jnp.ones(self.tags.shape[:2]), dist_b)
            else:
                # Wrap scalar/single value as a trivial distribution
                if self.tags.ndim > 1:
                    dist_b = Distribution(jnp.ones((self.tags.shape[0], 1)), [dist_b])
                else:
                    dist_b = Distribution(jnp.ones(1), [dist_b])

        return self.__calculate_possibilities(dist_b, function, conditional)
    
    def apply(self, distributions: List[Distribution], function: Callable) -> Distribution:
        """
        Apply a function across this distribution and others.
        
        Args:
            distributions: Other distributions to combine with
            function: Function taking symbols from each distribution
            
        Returns:
            New distribution over function results
        """
        return self.__compute_possibilities(distributions, function)
    
    def apply_if(
        self, 
        distributions: List[Distribution], 
        function: Callable, 
        condition: Callable
    ) -> Distribution:
        """
        Apply a function only where a condition holds, filtering out None results.
        """
        return self.__compute_possibilities(
            distributions,
            lambda *args: function(*args) if condition(*args) else None,
            conditional=True
        )

    # Arithmetic operators
    def __add__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 + s2)
    
    def __mul__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 * s2)
    
    def __sub__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 - s2)
    
    def __truediv__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 / s2)
    
    def __floordiv__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 // s2)
    
    def __mod__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 % s2)
    
    def __pow__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 ** s2)
    
    # Comparison operators
    def __eq__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 == s2)
    
    def __ne__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 != s2)
    
    def __gt__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 > s2)
    
    def __ge__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 >= s2)
    
    def __lt__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 < s2)
    
    def __le__(self, dist_b: Union[Distribution, np.ndarray, Any]) -> Distribution:
        return self.__compute_possibilities(dist_b, lambda s1, s2: s1 <= s2)

    # ============ Probabilistic Logic Operators ============
    
    def __and__(self, dist_b: Distribution) -> Distribution:
        """Probabilistic conjunction: P(A and B) = P(A) * P(B) for matching symbols."""
        assert self.provenance is not None, "Provenance not set"
        symbols = np.union1d(self.symbols, dist_b.symbols)

        if not np.array_equal(self.symbols, symbols):
            a = self.map_symbols(symbols)
        else:
            a = self

        if not np.array_equal(dist_b.symbols, symbols):
            b = dist_b.map_symbols(symbols)
        else:
            b = dist_b

        tags_list, ab_src = self.provenance.combine_tag_sources(a, b)
        new_tags = self.provenance.mul_batch(tags_list[0], tags_list[1])
        
        return Distribution(new_tags, symbols, dist_as_probs=False, src=ab_src)
    
    def __or__(self, dist_b: Distribution) -> Distribution:
        """Probabilistic disjunction: P(A or B) using provenance addition."""
        assert self.provenance is not None, "Provenance not set"
        symbols = np.union1d(self.symbols, dist_b.symbols)
        
        if not np.array_equal(self.symbols, symbols):
            a = self.map_symbols(symbols)
        else:
            a = self

        if not np.array_equal(dist_b.symbols, symbols):
            b = dist_b.map_symbols(symbols)
        else:
            b = dist_b

        tags_list, ab_src = self.provenance.combine_tag_sources(a, b)
        new_tags = self.provenance.add_batch(tags_list[0], tags_list[1])

        return Distribution(new_tags, symbols, dist_as_probs=False, src=ab_src)
    
    def __invert__(self) -> Distribution:
        """Probabilistic negation."""
        assert self.provenance is not None, "Provenance not set"
        new_tags = self.provenance.neg_batch(self.tags)
        d = Distribution(new_tags, self.symbols, dist_as_probs=False, src=self.src)
        d.inverted = not self.inverted
        return d

    # ============ Container Protocol ============
    
    def __repr__(self) -> str:
        return f"{{Symbols: {self.symbols}, Distribution: {self.tags}}}"
    
    def __getitem__(self, indices: Union[int, slice, jnp.ndarray, List, Tuple, None]) -> Distribution:
        """Index into the distribution (batch dimension and/or symbol dimension)."""
        d = self.tags[indices]
        
        if d.size > 0:
            d = d.reshape([-1] + list(self.tags.shape[1:]))
        else:
            d = d.reshape([1] + list(self.tags.shape[1:]))

        if isinstance(indices, tuple):
            s = self.symbols[indices[1]]
        else:
            if self.tags.ndim <= 1:
                s = self.symbols[indices]
            else:
                s = self.symbols

        return Distribution(d, s, dist_as_probs=False, src=self.src)
    
    def __iter__(self):
        """Iterate over batch elements."""
        return (self[i] for i in range(len(self)))
    
    def __len__(self) -> int:
        """Return number of batch elements."""
        return len(self.tags)
    
    def __hash__(self):
        """Hash based on distribution ID."""
        return hash(self.id)

    # ============ Static Logic Operations ============
    
    @staticmethod
    def l_and(a: Distribution, b: Distribution) -> Distribution:
        """Logical AND over boolean distributions."""
        assert isinstance(a, Distribution) and isinstance(b, Distribution)
        return a.__compute_possibilities(b, lambda s1, s2: s1 and s2)

    @staticmethod
    def l_or(a: Distribution, b: Distribution) -> Distribution:
        """Logical OR over boolean distributions."""
        assert isinstance(a, Distribution) and isinstance(b, Distribution)
        return a.__compute_possibilities(b, lambda s1, s2: s1 or s2)

    @staticmethod
    def l_not(a: Distribution) -> Distribution:
        """Logical NOT over boolean distribution."""
        assert isinstance(a, Distribution)
        return a.__compute_possibilities(a, lambda s1, s2: not s1)
