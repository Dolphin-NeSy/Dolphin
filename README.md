# Dolphin

Code for Dolphin, a GPU-accelerated neurosymbolic learning framework (https://arxiv.org/abs/2410.03348).
Dolphin is a Python package that enables scalable neurosymbolic learning by performing probabilistic computations over the GPU. It is integrated with PyTorch and provides a set of primitives for writing Pythonic probabilistic programs.

## Installation
To install Dolphin, first clone the repository. Then use pip:
```bash
pip install -e .
```

## Tutorial: Writing Dolphin Programs

This tutorial shows how to write neurosymbolic programs using Dolphin's decorator-based API. We'll build up from basic concepts to a complete working example.

### Core Concepts

Dolphin operates on **Distributions** — objects that map symbolic values to probabilities. A neural network outputs logits over possible symbols, and Dolphin lets you perform symbolic computations while tracking probabilities through the computation.

### Setup

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import dolphin
from dolphin import Distribution
from dolphin.provenances import get_provenance

# Set the provenance (probability computation method)
Distribution.provenance = get_provenance("damp")
```

### Step 1: Annotate Neural Networks with `@dolphin.distribution`

Use `@dolphin.distribution(symbols)` to make a neural network's forward pass automatically return a Distribution instead of raw logits.

```python
@dolphin.distribution(range(10))  # Symbols are digits 0-9
class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc1 = nn.Linear(1600, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, 1600)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)  # Automatically wrapped into Distribution
```

Now when you call `model(image)`, it returns a `Distribution` with symbols `[0, 1, 2, ..., 9]` instead of a tensor.

### Step 2: Define Symbolic Operations with `@dolphin.function`

Use `@dolphin.function` to lift regular Python functions to work with Distributions. Write the function as if operating on individual symbols — Dolphin handles the probabilistic computation.

```python
@dolphin.function
def add(a, b):
    return a + b

@dolphin.function
def multiply(a, b):
    return a * b

@dolphin.function
def is_even(x):
    return x % 2 == 0
```

These functions now work seamlessly with both regular values and Distributions:

```python
# With regular values (works normally)
result = add(3, 5)  # Returns 8

# With Distributions (computes all possible outcomes)
d1 = model(image1)  # Distribution over [0-9]
d2 = model(image2)  # Distribution over [0-9]
sum_dist = add(d1, d2)  # Distribution over [0-18]
```

### Step 3: Compose Operations

Chain decorated functions to build complex symbolic programs:

```python
@dolphin.function
def digit_formula(a, b, c):
    """Compute a * b + c for digit distributions."""
    return a * b + c

# Or compose simpler functions
result = add(multiply(d1, d2), d3)
```

### Step 4: Build a Trainable Model

Wrap your symbolic computation in an `nn.Module`. The forward pass returns a Distribution, which you convert to probabilities at the end:

```python
class MNISTSumN(nn.Module):
    def __init__(self, n_digits=2):
        super().__init__()
        self.n_digits = n_digits
        self.digit_net = DigitClassifier()  # From Step 1

    def forward(self, images):
        # images: (batch_size, n_digits, 1, 28, 28)
        result = self.digit_net(images[:, 0])
        for i in range(1, self.n_digits):
            result = add(result, self.digit_net(images[:, i]))
        return result.get_probabilities()  # Convert to tensor for loss
```

The model takes a batch of image tuples and returns a probability tensor over possible sums. For 2 digits, the output shape is `(batch_size, 19)` — probabilities for sums 0 through 18.

### Step 5: Compute Loss

Use `.get_probabilities()` to get a standard PyTorch tensor, then apply any loss function:

```python
model = MNISTSumN(n_digits=2)
images = batch_of_image_pairs  # (batch, 2, 1, 28, 28)
target_sums = labels           # (batch,) with values in [0, 18]

output = model(images)         # (batch, 19) probability tensor
loss = F.cross_entropy(output, target_sums)
```

The output of `.get_probabilities()` is a regular `torch.Tensor` with `requires_grad=True`, so it works with any PyTorch loss function.

### Step 6: Backpropagation

Call `loss.backward()` as usual. Gradients flow through the symbolic operations back to the neural network:

```python
optimizer.zero_grad()
output = model(images)
loss = F.cross_entropy(output, target_sums)
loss.backward()  # Gradients propagate through add() back to DigitClassifier
optimizer.step()
```

All Dolphin operations (addition, multiplication, composition) are implemented with differentiable tensor operations, so the standard PyTorch autograd machinery works without modification.

### Step 7: Training Loop

Put it together into a standard training loop:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MNISTSumN(n_digits=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    model.train()
    total_loss = 0
    
    for images, target_sums in train_loader:
        images = images.to(device)
        target_sums = target_sums.to(device)
        
        optimizer.zero_grad()
        output = model(images)
        loss = F.cross_entropy(output, target_sums)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")
```

### Step 8: Evaluation

Evaluate using `argmax` to get the most likely sum:

```python
model.eval()
correct = 0

with torch.no_grad():
    for images, target_sums in test_loader:
        images = images.to(device)
        target_sums = target_sums.to(device)
        
        output = model(images)
        predictions = output.argmax(dim=1)
        correct += (predictions == target_sums).sum().item()

accuracy = correct / len(test_loader.dataset)
print(f"Test Accuracy: {accuracy:.2%}")
```

### Working Directly with Distributions

You can also work with Distributions directly without decorators:

```python
# Create distributions manually
probs = torch.tensor([[0.1, 0.3, 0.6]])
dist = Distribution(probs, ['cat', 'dog', 'bird'])

# Arithmetic operations
d1 = Distribution(torch.tensor([[0.5, 0.5]]), [1, 2])
d2 = Distribution(torch.tensor([[0.5, 0.5]]), [10, 20])

sum_dist = d1 + d2      # Symbols: [11, 12, 21, 22]
prod_dist = d1 * d2     # Symbols: [10, 20, 20, 40]

# Map and filter
doubled = d1.map(lambda x: x * 2)      # Symbols: [2, 4]
filtered = d1.filter(lambda x: x > 1)  # Symbols: [2]

# Apply custom functions
result = d1.apply(d2, lambda a, b: a ** b)
```

### Conditional Operations

Use the `if_=` parameter for conditional computations:

```python
@dolphin.function
def safe_divide(a, b):
    return a / b

# Only compute where b != 0
result = safe_divide(d1, d2, if_=lambda a, b: b != 0)
```

### Key Points

1. **`@dolphin.distribution(symbols)`** — Wrap neural network outputs as Distributions
2. **`@dolphin.function`** — Lift functions to work with Distributions
3. **Distributions track probabilities** — All operations maintain proper probability semantics
4. **`.get_probabilities()`** — Convert back to tensors for training
5. **GPU-accelerated** — All computations run efficiently on GPU

## Running Experiments

To run the experiments, you must first download the data. You can get it from the following drive link:


### MNIST Sum-N
```bash
cd experiments/mnist
python sum_n.py --sum-n=N --provenance=damp --device cuda 
```

### HWF
```bash
cd experiments/hwf
python hwf.py --device=cuda --l=7 --provenance=dtkp-am --sample-k=7 --top-k=3 --batch-size=64
```

### PathFinder
```bash
cd experiments/path
python run_XYZ.py --n-epochs=10 --difficulty=all --gpu=0 --provenance=dtkp-am --top-k=1 --seed=1234
```

### CLUTRR
```bash
cd experiments/clutrr
python run.py --cuda  --n-epochs=10 --seed 1831 --learning-rate 1e-5
```

### Mugen
```bash
cd experiments/mugen
python run.py --phase=train --train_size=1000 --provenance=damp --seed=1234 --epochs=100 --use_cuda
```