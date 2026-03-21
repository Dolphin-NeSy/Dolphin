from .distribution import Distribution
from .provenances import get_provenance
from .modules import *
from . import utils

# a decorator to convert d1.apply(f, d2, d3, ...) to f(d1, d2, ...)
def func(f):
    def wrapper(*args, **kwargs):
        d = args[0]
        args = args[1:]
        if not isinstance(d, Distribution):
            # just call the function as is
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


def function(f):
    """
    A decorator that lifts a function operating on symbols to work with Distributions.

    Usage:
        @dolphin.function
        def add_and_square(a, b):
            return (a + b) ** 2

        # Works with regular values
        result = add_and_square(2, 3)  # Returns 25

        # Works with Distributions - applies function to all symbol combinations
        d1 = Distribution(probs1, [1, 2, 3])
        d2 = Distribution(probs2, [4, 5])
        result = add_and_square(d1, d2)  # Returns Distribution over [25, 36, 36, 49, 49, 64]

        # Mix of Distributions and regular values
        result = add_and_square(d1, 10)  # Adds 10 to each symbol in d1, then squares

        # Conditional application with 'if_' keyword
        @dolphin.function
        def divide(a, b):
            return a / b

        result = divide(d1, d2, if_=lambda a, b: b != 0)  # Only where b != 0
    """
    def wrapper(*args, **kwargs):
        condition = kwargs.pop('if_', None)

        # If no args are Distributions, call f normally
        if not any(isinstance(arg, Distribution) for arg in args):
            return f(*args, **kwargs)

        # Get a reference Distribution for lifting
        ref_dist = next(arg for arg in args if isinstance(arg, Distribution))

        # Ensure first arg is a Distribution (lift if needed)
        first = args[0]
        if not isinstance(first, Distribution):
            first = Distribution.from_value(first, ref_dist)

        # Wrap f to include any remaining kwargs
        if kwargs:
            func = lambda *a: f(*a, **kwargs)
        else:
            func = f

        # Apply based on number of arguments
        if len(args) == 1:
            return first.map(func)
        elif len(args) == 2:
            # Single remaining arg - __compute_possibilities handles lifting
            if condition is not None:
                return first.apply_if(args[1], func, condition)
            else:
                return first.apply(args[1], func)
        else:
            # Multiple remaining args - lift non-Distributions to Distributions
            remaining = [
                arg if isinstance(arg, Distribution) else Distribution.from_value(arg, ref_dist)
                for arg in args[1:]
            ]
            if condition is not None:
                return first.apply_if(remaining, func, condition)
            else:
                return first.apply(remaining, func)

    return wrapper


def distribution(symbols):
    """
    A class decorator that wraps a neural network module's forward output
    into a Dolphin Distribution.

    Usage:
        @dolphin.distribution(range(10))
        class MNISTNet(nn.Module):
            def forward(self, x):
                # ... network logic ...
                return logits  # Will be automatically wrapped into Distribution

    Args:
        symbols: The symbols to associate with the distribution output.
                 An iterable (list, range, tuple, etc.) of symbols.

    The decorated class's forward method will return a Distribution instead
    of raw logits, enabling direct arithmetic operations like:
        d1 = model1(x1)  # Returns Distribution
        d2 = model2(x2)  # Returns Distribution
        result = d1 + d2  # Direct addition of distributions
    """
    def decorator(cls):
        original_forward = cls.forward

        def new_forward(self, *args, **kwargs):
            logits = original_forward(self, *args, **kwargs)
            return Distribution(logits, symbols)

        cls.forward = new_forward
        cls._dolphin_decorated = True

        return cls

    return decorator
