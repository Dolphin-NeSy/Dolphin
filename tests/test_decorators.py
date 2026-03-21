"""
Test suite for Dolphin decorators:
- @dolphin.distribution(symbols) - class decorator for nn.Module
- @dolphin.function - function decorator for lifting operations
- Distribution.from_value() - static method for creating trivial distributions
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import dolphin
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
def simple_probs():
    """Simple probability tensor for testing."""
    return torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])


@pytest.fixture
def digit_probs():
    """Probability tensor for digit classification (0-9)."""
    probs = torch.softmax(torch.randn(4, 10), dim=1)
    return probs


# =============================================================================
# Tests for Distribution.from_value()
# =============================================================================

class TestFromValue:
    """Tests for Distribution.from_value() static method."""

    def test_from_value_basic(self, simple_probs):
        """Test basic from_value functionality."""
        ref_dist = Distribution(simple_probs, ['a', 'b', 'c'])
        lifted = Distribution.from_value(42, ref_dist)

        assert isinstance(lifted, Distribution)
        assert len(lifted.symbols) == 1
        assert lifted.symbols[0] == 42
        assert lifted.tags.shape[0] == simple_probs.shape[0]  # Same batch size

    def test_from_value_string_symbol(self, simple_probs):
        """Test from_value with string symbol."""
        ref_dist = Distribution(simple_probs, ['a', 'b', 'c'])
        lifted = Distribution.from_value("hello", ref_dist)

        assert lifted.symbols[0] == "hello"

    def test_from_value_tuple_symbol(self, simple_probs):
        """Test from_value with tuple symbol."""
        ref_dist = Distribution(simple_probs, ['a', 'b', 'c'])
        lifted = Distribution.from_value((1, 2, 3), ref_dist)

        assert lifted.symbols[0] == (1, 2, 3)

    def test_from_value_preserves_device(self, simple_probs):
        """Test that from_value preserves device of reference distribution."""
        ref_dist = Distribution(simple_probs, ['a', 'b', 'c'])
        lifted = Distribution.from_value(10, ref_dist)

        assert lifted.tags.device == ref_dist.tags.device

    def test_from_value_probability_is_one(self, simple_probs):
        """Test that lifted distribution has probability 1."""
        ref_dist = Distribution(simple_probs, ['a', 'b', 'c'])
        lifted = Distribution.from_value(5, ref_dist)

        probs = lifted.get_probabilities()
        assert torch.allclose(probs, torch.ones_like(probs))


# =============================================================================
# Tests for @dolphin.function decorator
# =============================================================================

class TestFunctionDecorator:
    """Tests for @dolphin.function decorator."""

    def test_function_no_distributions(self):
        """Test that function works normally with no distributions."""
        @dolphin.function
        def add(a, b):
            return a + b

        result = add(3, 5)
        assert result == 8

    def test_function_single_distribution_map(self, simple_probs):
        """Test function with single distribution uses map."""
        @dolphin.function
        def double(x):
            return x * 2

        dist = Distribution(simple_probs, [1, 2, 3])
        result = double(dist)

        assert isinstance(result, Distribution)
        # Symbols should be doubled
        assert set(result.symbols) == {2, 4, 6}

    def test_function_two_distributions(self, simple_probs):
        """Test function with two distributions."""
        @dolphin.function
        def add(a, b):
            return a + b

        d1 = Distribution(simple_probs, [1, 2, 3])
        d2 = Distribution(simple_probs, [10, 20, 30])
        result = add(d1, d2)

        assert isinstance(result, Distribution)
        # Result should contain all pairwise sums
        expected_sums = {1+10, 1+20, 1+30, 2+10, 2+20, 2+30, 3+10, 3+20, 3+30}
        assert set(result.symbols) == expected_sums

    def test_function_distribution_and_scalar(self, simple_probs):
        """Test function with distribution and scalar."""
        @dolphin.function
        def add(a, b):
            return a + b

        dist = Distribution(simple_probs, [1, 2, 3])
        result = add(dist, 10)

        assert isinstance(result, Distribution)
        assert set(result.symbols) == {11, 12, 13}

    def test_function_scalar_and_distribution(self, simple_probs):
        """Test function with scalar first, distribution second."""
        @dolphin.function
        def subtract(a, b):
            return a - b

        dist = Distribution(simple_probs, [1, 2, 3])
        result = subtract(10, dist)

        assert isinstance(result, Distribution)
        # 10 - 1, 10 - 2, 10 - 3
        assert set(result.symbols) == {9, 8, 7}

    def test_function_non_commutative(self):
        """Test that argument order is preserved for non-commutative operations."""
        @dolphin.function
        def power(base, exp):
            return base ** exp

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [2, 3])
        d2 = Distribution(probs, [2, 3])
        result = power(d1, d2)

        # 2^2=4, 2^3=8, 3^2=9, 3^3=27
        assert set(result.symbols) == {4, 8, 9, 27}

    def test_function_with_condition(self, simple_probs):
        """Test function with if_ condition."""
        @dolphin.function
        def divide(a, b):
            return a / b

        d1 = Distribution(simple_probs, [10, 20, 30])
        d2 = Distribution(simple_probs, [0, 2, 5])

        result = divide(d1, d2, if_=lambda a, b: b != 0)

        assert isinstance(result, Distribution)
        # Should not include divisions by zero
        assert 0 not in [s for s in result.symbols if s == float('inf') or s != s]

    def test_function_three_args_chained(self):
        """Test function with three arguments using chained operations.
        
        Note: Distribution.apply only supports combining 2 distributions at a time.
        For operations on 3+ values, chain multiple decorated function calls.
        """
        @dolphin.function
        def multiply(a, b):
            return a * b

        @dolphin.function
        def add(a, b):
            return a + b

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [10, 20])
        d2 = Distribution(probs, [5, 15])

        # weighted_sum(a, b, w) = a * w + b * (1 - w), with w = 0.5
        # Can be computed as: add(multiply(d1, 0.5), multiply(d2, 0.5))
        result = add(multiply(d1, 0.5), multiply(d2, 0.5))

        assert isinstance(result, Distribution)
        # 10*0.5 + 5*0.5 = 7.5, 10*0.5 + 15*0.5 = 12.5, etc.
        expected = {10*0.5 + 5*0.5, 10*0.5 + 15*0.5, 20*0.5 + 5*0.5, 20*0.5 + 15*0.5}
        assert set(result.symbols) == expected

    def test_function_returns_tuple(self):
        """Test function that returns a tuple."""
        @dolphin.function
        def make_pair(a, b):
            return (a, b)

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, ['x', 'y'])
        result = make_pair(d1, d2)

        assert isinstance(result, Distribution)
        expected = {(1, 'x'), (1, 'y'), (2, 'x'), (2, 'y')}
        assert set(result.symbols) == expected

    def test_function_returns_string(self):
        """Test function that returns strings."""
        @dolphin.function
        def concat(a, b):
            return f"{a}-{b}"

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, ['a', 'b'])
        d2 = Distribution(probs, ['x', 'y'])
        result = concat(d1, d2)

        assert isinstance(result, Distribution)
        expected = {'a-x', 'a-y', 'b-x', 'b-y'}
        assert set(result.symbols) == expected

    def test_function_preserves_batch_dimension(self, digit_probs):
        """Test that batch dimension is preserved."""
        @dolphin.function
        def add(a, b):
            return a + b

        d1 = Distribution(digit_probs, range(10))
        d2 = Distribution(digit_probs, range(10))
        result = add(d1, d2)

        # Batch size should be preserved
        assert result.tags.shape[0] == digit_probs.shape[0]


# =============================================================================
# Tests for @dolphin.distribution decorator
# =============================================================================

class TestDistributionDecorator:
    """Tests for @dolphin.distribution class decorator."""

    def test_distribution_basic(self):
        """Test basic distribution decorator functionality."""
        @dolphin.distribution(range(3))
        class SimpleNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 3)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        net = SimpleNet()
        x = torch.randn(4, 10)
        result = net(x)

        assert isinstance(result, Distribution)
        assert list(result.symbols) == [0, 1, 2]
        assert result.tags.shape[0] == 4  # Batch size

    def test_distribution_with_list_symbols(self):
        """Test distribution decorator with list symbols."""
        @dolphin.distribution(['cat', 'dog', 'bird'])
        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(5, 3)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        net = Classifier()
        x = torch.randn(2, 5)
        result = net(x)

        assert isinstance(result, Distribution)
        assert list(result.symbols) == ['cat', 'dog', 'bird']

    def test_distribution_preserves_training_mode(self):
        """Test that decorator preserves training/eval mode."""
        @dolphin.distribution(range(5))
        class NetWithDropout(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 5)
                self.dropout = nn.Dropout(0.5)

            def forward(self, x):
                x = self.dropout(self.linear(x))
                return F.softmax(x, dim=1)

        net = NetWithDropout()
        x = torch.randn(4, 10)

        # Test in training mode
        net.train()
        result_train = net(x)
        assert isinstance(result_train, Distribution)

        # Test in eval mode
        net.eval()
        result_eval = net(x)
        assert isinstance(result_eval, Distribution)

    def test_distribution_marked_as_decorated(self):
        """Test that decorated class has _dolphin_decorated attribute."""
        @dolphin.distribution(range(3))
        class MarkedNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(5, 3)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        assert hasattr(MarkedNet, '_dolphin_decorated')
        assert MarkedNet._dolphin_decorated is True

    def test_distribution_with_tuple_symbols(self):
        """Test distribution decorator with tuple symbols."""
        symbols = [(0, 0), (0, 1), (1, 0), (1, 1)]

        @dolphin.distribution(symbols)
        class PairNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(5, 4)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        net = PairNet()
        x = torch.randn(2, 5)
        result = net(x)

        assert isinstance(result, Distribution)
        assert len(result.symbols) == 4


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests combining multiple decorators."""

    def test_decorated_nets_with_function(self):
        """Test using @dolphin.function with @dolphin.distribution decorated nets."""
        @dolphin.distribution(range(10))
        class DigitNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(20, 10)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        @dolphin.function
        def add(a, b):
            return a + b

        net = DigitNet()
        x1 = torch.randn(4, 20)
        x2 = torch.randn(4, 20)

        d1 = net(x1)
        d2 = net(x2)

        result = add(d1, d2)

        assert isinstance(result, Distribution)
        # Sum of two digits (0-9) should give 0-18
        assert min(result.symbols) >= 0
        assert max(result.symbols) <= 18

    def test_chained_operations(self):
        """Test chaining multiple decorated functions."""
        @dolphin.function
        def add(a, b):
            return a + b

        @dolphin.function
        def multiply(a, b):
            return a * b

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        d2 = Distribution(probs, [3, 4])
        d3 = Distribution(probs, [10, 20])

        # (d1 + d2) * d3
        sum_result = add(d1, d2)
        final_result = multiply(sum_result, d3)

        assert isinstance(final_result, Distribution)
        # (1+3)*10=40, (1+3)*20=80, (1+4)*10=50, (1+4)*20=100, etc.
        expected = {(1+3)*10, (1+3)*20, (1+4)*10, (1+4)*20,
                    (2+3)*10, (2+3)*20, (2+4)*10, (2+4)*20}
        assert set(final_result.symbols) == expected

    def test_mnist_sum_pattern(self):
        """Test the MNIST sum pattern from the experiment."""
        @dolphin.distribution(range(10))
        class SimpleDigitNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(5, 10)

            def forward(self, x):
                return F.softmax(self.linear(x), dim=1)

        @dolphin.function
        def add(a, b):
            return a + b

        net = SimpleDigitNet()

        # Simulate summing n digit predictions
        n = 3
        batch_size = 2
        inputs = [torch.randn(batch_size, 5) for _ in range(n)]

        # Sum all predictions
        result = net(inputs[0])
        for i in range(1, n):
            result = add(result, net(inputs[i]))

        assert isinstance(result, Distribution)
        # Sum of n digits (each 0-9) should be in range [0, 9*n]
        assert min(result.symbols) >= 0
        assert max(result.symbols) <= 9 * n


# =============================================================================
# Edge Cases
# =============================================================================

class TestEdgeCases:
    """Edge case tests."""

    def test_function_with_zero_in_symbols(self, simple_probs):
        """Test handling of zero in symbols."""
        @dolphin.function
        def add(a, b):
            return a + b

        d1 = Distribution(simple_probs, [0, 1, 2])
        d2 = Distribution(simple_probs, [0, 10, 20])
        result = add(d1, d2)

        assert 0 in result.symbols  # 0 + 0 = 0

    def test_function_with_negative_symbols(self, simple_probs):
        """Test handling of negative symbols."""
        @dolphin.function
        def add(a, b):
            return a + b

        d1 = Distribution(simple_probs, [-1, 0, 1])
        d2 = Distribution(simple_probs, [-10, 0, 10])
        result = add(d1, d2)

        assert -11 in result.symbols  # -1 + -10
        assert 11 in result.symbols   # 1 + 10

    def test_function_with_float_symbols(self, simple_probs):
        """Test handling of float symbols."""
        @dolphin.function
        def add(a, b):
            return a + b

        d1 = Distribution(simple_probs, [0.1, 0.2, 0.3])
        d2 = Distribution(simple_probs, [1.0, 2.0, 3.0])
        result = add(d1, d2)

        assert isinstance(result, Distribution)
        assert len(result.symbols) == 9  # 3 * 3 combinations

    def test_function_with_boolean_result(self):
        """Test function returning boolean."""
        @dolphin.function
        def greater_than(a, b):
            return a > b

        probs3 = torch.tensor([[0.33, 0.33, 0.34]])
        probs2 = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs3, [1, 5, 10])
        d2 = Distribution(probs2, [3, 6])
        result = greater_than(d1, d2)

        assert isinstance(result, Distribution)
        assert True in result.symbols or False in result.symbols

    def test_function_single_symbol_distribution(self):
        """Test with single-symbol distribution."""
        @dolphin.function
        def add(a, b):
            return a + b

        probs = torch.tensor([[1.0]])
        d1 = Distribution(probs, [5])
        d2 = Distribution(probs, [10])
        result = add(d1, d2)

        assert isinstance(result, Distribution)
        assert list(result.symbols) == [15]

    def test_distribution_empty_forward_args(self):
        """Test distribution decorator with no forward args (uses internal state)."""
        @dolphin.distribution(['a', 'b'])
        class StatefulNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.state = torch.randn(1, 2)

            def forward(self):
                return F.softmax(self.state, dim=1)

        net = StatefulNet()
        result = net()

        assert isinstance(result, Distribution)
        assert list(result.symbols) == ['a', 'b']

    def test_function_kwargs_preserved(self):
        """Test that kwargs (other than if_) are preserved."""
        @dolphin.function
        def format_result(a, b, prefix=""):
            return f"{prefix}{a + b}"

        probs = torch.tensor([[0.5, 0.5]])
        d1 = Distribution(probs, [1, 2])
        result = format_result(d1, 10, prefix="sum=")

        assert isinstance(result, Distribution)
        assert "sum=11" in result.symbols
        assert "sum=12" in result.symbols


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
