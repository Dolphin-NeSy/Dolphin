"""
Test suite for core Dolphin Distribution functionality.
Tests basic operations, arithmetic, comparisons, and utility methods.
"""

import pytest
import torch
import numpy as np

from dolphin import Distribution
from dolphin.provenances import get_provenance


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(autouse=True)
def setup_provenance():
    """Set up provenance before each test."""
    Distribution.provenance = get_provenance("damp")
    yield


@pytest.fixture
def simple_dist():
    """Simple distribution for testing."""
    probs = torch.tensor([[0.2, 0.3, 0.5]])
    return Distribution(probs, [1, 2, 3])


@pytest.fixture
def batch_dist():
    """Batched distribution for testing."""
    probs = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
    return Distribution(probs, [10, 20, 30])


# =============================================================================
# Tests for Distribution Creation
# =============================================================================

class TestDistributionCreation:
    """Tests for creating Distribution objects."""

    def test_create_with_list_symbols(self):
        """Test creating distribution with list symbols."""
        probs = torch.tensor([[0.3, 0.7]])
        dist = Distribution(probs, ['a', 'b'])

        assert len(dist.symbols) == 2
        assert list(dist.symbols) == ['a', 'b']

    def test_create_with_range_symbols(self):
        """Test creating distribution with range symbols."""
        probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        dist = Distribution(probs, range(4))

        assert len(dist.symbols) == 4
        assert list(dist.symbols) == [0, 1, 2, 3]

    def test_create_with_tuple_symbols(self):
        """Test creating distribution with tuple symbols."""
        probs = torch.tensor([[0.5, 0.5]])
        dist = Distribution(probs, [(0, 0), (1, 1)])

        assert len(dist.symbols) == 2

    def test_create_batched_distribution(self):
        """Test creating batched distribution."""
        probs = torch.tensor([[0.3, 0.7], [0.6, 0.4], [0.5, 0.5]])
        dist = Distribution(probs, ['x', 'y'])

        assert len(dist) == 3  # Batch size
        assert len(dist.symbols) == 2

    def test_create_requires_matching_dimensions(self):
        """Test that probs and symbols must match."""
        probs = torch.tensor([[0.3, 0.7]])
        with pytest.raises(AssertionError):
            Distribution(probs, [1, 2, 3])  # 3 symbols but 2 probs

    def test_get_probabilities(self, simple_dist):
        """Test getting probabilities from distribution."""
        probs = simple_dist.get_probabilities()

        assert isinstance(probs, torch.Tensor)
        assert probs.shape[-1] == 3


# =============================================================================
# Tests for Arithmetic Operations
# =============================================================================

class TestArithmeticOperations:
    """Tests for arithmetic operations on distributions."""

    def test_addition_two_distributions(self):
        """Test adding two distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [10, 20])

        result = d1 + d2

        assert isinstance(result, Distribution)
        assert set(result.symbols) == {11, 12, 21, 22}

    def test_addition_with_scalar(self):
        """Test adding distribution and scalar."""
        probs = torch.tensor([[0.5, 0.5]])
        d = Distribution(probs, [1, 2])

        result = d + 10

        assert set(result.symbols) == {11, 12}

    def test_subtraction(self):
        """Test subtracting distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [3, 5])

        result = d1 - d2

        assert set(result.symbols) == {10-3, 10-5, 20-3, 20-5}

    def test_multiplication(self):
        """Test multiplying distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [2, 3])
        d2 = Distribution(probs, [4, 5])

        result = d1 * d2

        assert set(result.symbols) == {8, 10, 12, 15}

    def test_division(self):
        """Test dividing distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [2, 5])

        result = d1 / d2

        assert set(result.symbols) == {10/2, 10/5, 20/2, 20/5}

    def test_floor_division(self):
        """Test floor dividing distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [3, 7])

        result = d1 // d2

        assert set(result.symbols) == {10//3, 10//7, 20//3, 20//7}

    def test_modulo(self):
        """Test modulo operation on distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 17])
        d2 = Distribution(probs, [3, 5])

        result = d1 % d2

        assert set(result.symbols) == {10%3, 10%5, 17%3, 17%5}

    def test_power(self):
        """Test power operation on distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [2, 3])
        d2 = Distribution(probs, [2, 3])

        result = d1 ** d2

        assert set(result.symbols) == {4, 8, 9, 27}


# =============================================================================
# Tests for Comparison Operations
# =============================================================================

class TestComparisonOperations:
    """Tests for comparison operations on distributions."""

    def test_equality(self):
        """Test equality comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [1, 3])

        result = d1 == d2

        assert isinstance(result, Distribution)
        assert True in result.symbols  # 1 == 1
        assert False in result.symbols  # 1 != 3, 2 != 1, 2 != 3

    def test_inequality(self):
        """Test inequality comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [1, 3])

        result = d1 != d2

        assert True in result.symbols
        assert False in result.symbols

    def test_greater_than(self):
        """Test greater than comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [5, 10])
        d2 = Distribution(probs, [3, 8])

        result = d1 > d2

        # 5>3=T, 5>8=F, 10>3=T, 10>8=T
        assert True in result.symbols
        assert False in result.symbols

    def test_greater_equal(self):
        """Test greater than or equal comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [5, 10])
        d2 = Distribution(probs, [5, 8])

        result = d1 >= d2

        assert True in result.symbols  # 5>=5, 10>=5, 10>=8

    def test_less_than(self):
        """Test less than comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [3, 8])
        d2 = Distribution(probs, [5, 10])

        result = d1 < d2

        assert True in result.symbols
        assert False in result.symbols

    def test_less_equal(self):
        """Test less than or equal comparison."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [5, 8])
        d2 = Distribution(probs, [5, 10])

        result = d1 <= d2

        assert True in result.symbols


# =============================================================================
# Tests for Logical Operations
# =============================================================================

class TestLogicalOperations:
    """Tests for logical operations on distributions."""

    def test_logical_and(self):
        """Test logical AND operation."""
        probs1 = torch.tensor([[0.7, 0.3]])
        probs2 = torch.tensor([[0.6, 0.4]])
        d1 = Distribution(probs1, ['a', 'b'])
        d2 = Distribution(probs2, ['a', 'c'])

        result = d1 & d2

        assert isinstance(result, Distribution)
        # Union of symbols
        assert set(result.symbols) == {'a', 'b', 'c'}

    def test_logical_or(self):
        """Test logical OR operation."""
        probs1 = torch.tensor([[0.7, 0.3]])
        probs2 = torch.tensor([[0.6, 0.4]])
        d1 = Distribution(probs1, ['a', 'b'])
        d2 = Distribution(probs2, ['a', 'c'])

        result = d1 | d2

        assert isinstance(result, Distribution)
        assert set(result.symbols) == {'a', 'b', 'c'}

    def test_logical_not(self):
        """Test logical NOT (invert) operation."""
        probs = torch.tensor([[0.7, 0.3]])
        d = Distribution(probs, ['a', 'b'])

        result = ~d

        assert isinstance(result, Distribution)
        assert result.inverted != d.inverted

    def test_static_l_and(self):
        """Test static l_and method."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [True, False])
        d2 = Distribution(probs, [True, False])

        result = Distribution.l_and(d1, d2)

        assert isinstance(result, Distribution)
        # T and T = T, T and F = F, F and T = F, F and F = F
        assert True in result.symbols
        assert False in result.symbols

    def test_static_l_or(self):
        """Test static l_or method."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [True, False])
        d2 = Distribution(probs, [True, False])

        result = Distribution.l_or(d1, d2)

        assert isinstance(result, Distribution)
        assert True in result.symbols
        assert False in result.symbols

    def test_static_l_not(self):
        """Test static l_not method."""
        probs = torch.tensor([[0.5, 0.5]])
        d = Distribution(probs, [True, False])

        result = Distribution.l_not(d)

        assert isinstance(result, Distribution)
        assert True in result.symbols
        assert False in result.symbols


# =============================================================================
# Tests for Map, Filter, Apply
# =============================================================================

class TestMapFilterApply:
    """Tests for map, filter, and apply operations."""

    def test_map_function(self, simple_dist):
        """Test mapping a function over symbols."""
        result = simple_dist.map(lambda x: x * 2)

        assert isinstance(result, Distribution)
        assert set(result.symbols) == {2, 4, 6}

    def test_map_to_string(self, simple_dist):
        """Test mapping symbols to strings."""
        result = simple_dist.map(lambda x: f"val_{x}")

        assert set(result.symbols) == {"val_1", "val_2", "val_3"}

    def test_filter_function(self, simple_dist):
        """Test filtering symbols."""
        result = simple_dist.filter(lambda x: x > 1)

        assert isinstance(result, Distribution)
        assert set(result.symbols) == {2, 3}

    def test_filter_all(self, simple_dist):
        """Test filtering that keeps all symbols."""
        result = simple_dist.filter(lambda x: x > 0)

        assert set(result.symbols) == {1, 2, 3}

    def test_apply_two_distributions(self):
        """Test apply with two distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [10, 20])

        result = d1.apply(d2, lambda a, b: a + b)

        assert set(result.symbols) == {11, 12, 21, 22}

    def test_apply_with_condition(self):
        """Test apply_if with condition."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [0, 5])

        result = d1.apply_if(d2, lambda a, b: a / b, lambda a, b: b != 0)

        assert isinstance(result, Distribution)
        # Only divisions where b != 0
        assert 10/5 in result.symbols
        assert 20/5 in result.symbols

    def test_apply_multiple_distributions(self):
        """Test apply with multiple distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [10, 20])
        d3 = Distribution(probs, [100, 200])

        result = d1.apply([d2, d3], lambda a, b, c: a + b + c)

        expected = {a + b + c for a in [1,2] for b in [10,20] for c in [100,200]}
        assert set(result.symbols) == expected


# =============================================================================
# Tests for Indexing and Iteration
# =============================================================================

class TestIndexingIteration:
    """Tests for indexing and iteration over distributions."""

    def test_len(self, batch_dist):
        """Test getting length (batch size) of distribution."""
        assert len(batch_dist) == 2

    def test_getitem_single_index(self, batch_dist):
        """Test indexing with single integer."""
        item = batch_dist[0]

        assert isinstance(item, Distribution)
        assert len(item) == 1

    def test_getitem_slice(self, batch_dist):
        """Test slicing distribution."""
        items = batch_dist[0:2]

        assert isinstance(items, Distribution)

    def test_iteration(self, batch_dist):
        """Test iterating over distribution."""
        items = list(batch_dist)

        assert len(items) == 2
        for item in items:
            assert isinstance(item, Distribution)


# =============================================================================
# Tests for Utility Methods
# =============================================================================

class TestUtilityMethods:
    """Tests for utility methods."""

    def test_copy(self, simple_dist):
        """Test copying a distribution."""
        copy = Distribution.copy(simple_dist)

        assert isinstance(copy, Distribution)
        assert set(copy.symbols) == set(simple_dist.symbols)

    def test_softmax(self):
        """Test softmax operation."""
        probs = torch.tensor([[1.0, 2.0, 3.0]])
        dist = Distribution(probs, ['a', 'b', 'c'])

        result = dist.softmax()

        assert isinstance(result, Distribution)
        result_probs = result.get_probabilities()
        assert torch.allclose(result_probs.sum(dim=-1), torch.tensor([1.0]), atol=1e-5)

    def test_drop_symbol(self, simple_dist):
        """Test dropping a symbol."""
        result = simple_dist.drop_symbol(2)

        assert 2 not in result.symbols
        assert set(result.symbols) == {1, 3}

    def test_map_symbols(self):
        """Test mapping to new symbol set."""
        probs = torch.tensor([[0.3, 0.4, 0.3]])
        dist = Distribution(probs, [1, 2, 3])

        result = dist.map_symbols([1, 2, 3, 4, 5])

        assert len(result.symbols) == 5
        # Original symbols should have their probabilities preserved

    def test_diff(self):
        """Test diff operation."""
        probs3 = torch.tensor([[0.33, 0.33, 0.34]])
        d1 = Distribution(probs3, [1, 2, 3])
        d2 = Distribution(probs3, [2, 3, 4])

        result = d1.diff(d2)

        # Should contain symbols in d1 but not in d2
        assert 1 in result.symbols
        assert 2 not in result.symbols
        assert 3 not in result.symbols

    def test_repr(self, simple_dist):
        """Test string representation."""
        repr_str = repr(simple_dist)

        assert "Symbols" in repr_str
        assert "Distribution" in repr_str

    def test_hash(self, simple_dist):
        """Test that distributions are hashable."""
        h = hash(simple_dist)

        assert isinstance(h, int)

    def test_sample_top_k(self):
        """Test sampling top k symbols."""
        probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        dist = Distribution(probs, [1, 2, 3, 4])

        result = dist.sample_top_k(2)

        assert isinstance(result, Distribution)
        assert len(result.symbols) <= 2


# =============================================================================
# Tests for Static Methods
# =============================================================================

class TestStaticMethods:
    """Tests for static methods."""

    def test_from_value_integer(self, simple_dist):
        """Test from_value with integer."""
        lifted = Distribution.from_value(42, simple_dist)

        assert isinstance(lifted, Distribution)
        assert len(lifted.symbols) == 1
        assert lifted.symbols[0] == 42

    def test_from_value_string(self, simple_dist):
        """Test from_value with string."""
        lifted = Distribution.from_value("hello", simple_dist)

        assert lifted.symbols[0] == "hello"

    def test_from_value_tuple(self, simple_dist):
        """Test from_value with tuple."""
        lifted = Distribution.from_value((1, 2, 3), simple_dist)

        assert lifted.symbols[0] == (1, 2, 3)

    def test_stack_distributions(self):
        """Test stacking distributions."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [1, 2])

        result = Distribution.stack([d1, d2])

        assert isinstance(result, Distribution)
        assert len(result) == 2


# =============================================================================
# Tests for PyTorch Integration (__torch_function__)
# =============================================================================

class TestPyTorchIntegration:
    """Tests for Distribution working with PyTorch functions."""

    def test_cross_entropy_direct(self):
        """Test Distribution works directly with F.cross_entropy."""
        import torch.nn.functional as F
        
        probs = torch.tensor([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]])
        dist = Distribution(probs, [0, 1, 2])
        target = torch.tensor([2, 0])
        
        # Should work directly without calling get_probabilities()
        loss = F.cross_entropy(dist, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # scalar loss

    def test_nll_loss_direct(self):
        """Test Distribution works directly with F.nll_loss."""
        import torch.nn.functional as F
        
        # Use log_softmax style probs
        logits = torch.tensor([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]])
        log_probs = F.log_softmax(logits, dim=-1)
        dist = Distribution(log_probs, [0, 1, 2])
        target = torch.tensor([2, 0])
        
        loss = F.nll_loss(dist, target)
        
        assert isinstance(loss, torch.Tensor)

    def test_softmax_function(self):
        """Test torch.softmax works on Distribution."""
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        dist = Distribution(logits, ['a', 'b', 'c'])
        
        result = torch.softmax(dist, dim=-1)
        
        assert isinstance(result, torch.Tensor)
        assert torch.allclose(result.sum(dim=-1), torch.tensor([1.0]))

    def test_log_softmax_function(self):
        """Test torch.log_softmax works on Distribution."""
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        dist = Distribution(logits, ['a', 'b', 'c'])
        
        result = torch.log_softmax(dist, dim=-1)
        
        assert isinstance(result, torch.Tensor)
        assert (result <= 0).all()  # log probs are negative or zero

    def test_torch_sum(self):
        """Test torch.sum works on Distribution."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        result = torch.sum(dist)
        
        assert isinstance(result, torch.Tensor)
        assert torch.isclose(result, torch.tensor(1.0))

    def test_torch_mean(self):
        """Test torch.mean works on Distribution."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        result = torch.mean(dist)
        
        assert isinstance(result, torch.Tensor)

    def test_shape_property(self):
        """Test shape property returns probability tensor shape."""
        probs = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
        dist = Distribution(probs, [1, 2, 3])
        
        assert dist.shape == torch.Size([2, 3])

    def test_device_property(self):
        """Test device property."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        assert dist.device == torch.device('cpu')

    def test_dim_method(self):
        """Test dim method returns number of dimensions."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        assert dist.dim() == 2

    def test_size_method(self):
        """Test size method."""
        probs = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
        dist = Distribution(probs, [1, 2, 3])
        
        assert dist.size() == torch.Size([2, 3])
        assert dist.size(0) == 2
        assert dist.size(1) == 3

    def test_to_device(self):
        """Test moving Distribution to different device."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        # Move to CPU (should work on any system)
        cpu_dist = dist.to('cpu')
        
        assert isinstance(cpu_dist, Distribution)
        assert cpu_dist.device == torch.device('cpu')
        assert list(cpu_dist.symbols) == list(dist.symbols)

    def test_cpu_method(self):
        """Test cpu() method."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        
        cpu_dist = dist.cpu()
        
        assert cpu_dist.device == torch.device('cpu')

    def test_multiple_distributions_in_function(self):
        """Test multiple Distributions passed to torch function."""
        probs1 = torch.tensor([[0.2, 0.3, 0.5]])
        probs2 = torch.tensor([[0.1, 0.4, 0.5]])
        dist1 = Distribution(probs1, ['a', 'b', 'c'])
        dist2 = Distribution(probs2, ['x', 'y', 'z'])
        
        # torch.stack should convert both to tensors
        result = torch.stack([dist1, dist2])
        
        assert isinstance(result, torch.Tensor)
        assert result.shape == torch.Size([2, 1, 3])

    def test_torch_matmul(self):
        """Test torch.matmul works with Distribution."""
        probs = torch.tensor([[0.2, 0.3, 0.5]])
        dist = Distribution(probs, [1, 2, 3])
        weight = torch.tensor([[1.0], [2.0], [3.0]])
        
        result = torch.matmul(dist, weight)
        
        assert isinstance(result, torch.Tensor)


# =============================================================================
# Tests for Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_symbol_distribution(self):
        """Test distribution with single symbol."""
        probs = torch.tensor([[1.0]])
        dist = Distribution(probs, [42])

        assert len(dist.symbols) == 1
        result = dist + dist
        assert set(result.symbols) == {84}

    def test_operations_preserve_batch_size(self):
        """Test that operations preserve batch dimension."""
        probs = torch.tensor([[0.5, 0.5], [0.3, 0.7], [0.6, 0.4]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [10, 20])

        result = d1 + d2

        assert result.tags.shape[0] == 3

    def test_float_symbols(self):
        """Test distribution with float symbols."""
        probs = torch.tensor([[0.5, 0.5]])
        dist = Distribution(probs, [0.5, 1.5])

        result = dist * 2

        assert set(result.symbols) == {1.0, 3.0}

    def test_negative_symbols(self):
        """Test distribution with negative symbols."""
        probs = torch.tensor([[0.5, 0.5]])
        dist = Distribution(probs, [-5, 5])

        result = dist + dist

        assert -10 in result.symbols
        assert 0 in result.symbols
        assert 10 in result.symbols

    def test_none_symbol_handling(self):
        """Test handling of None in conditional operations."""
        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [0, 5])

        # apply_if returns None for failed conditions, then drop_symbol removes them
        result = d1.apply_if(d2, lambda a, b: a / b if b != 0 else None, lambda a, b: b != 0)

        assert isinstance(result, Distribution)


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
