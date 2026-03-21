# Dolphin

Code for Dolphin, a GPU-accelerated neurosymbolic learning framework (https://arxiv.org/abs/2410.03348).
Dolphin is a Python package that enables scalable neurosymbolic learning by performing probabilistic computations over the GPU. It is integrated with PyTorch and provides a set of primitives for writing Pythonic probabilistic programs.

## Installation
To install Dolphin, first clone the repository. Then use pip:
```bash
pip install -e .
```

## Tutorial

For a complete walkthrough, see **[tutorial.ipynb](tutorial.ipynb)** or **[tutorial.py](tutorial.py)**, which train a model to compute `(a + b)² // c` from MNIST digit images.

### Quick Start

```python
import dolphin
from dolphin import Distribution
from dolphin.provenances import get_provenance

# Configure provenance
Distribution.provenance = get_provenance("damp")
```

**1. Wrap neural networks with `@dolphin.distribution`** — outputs become Distributions over symbols:

```python
@dolphin.distribution(range(10))  # Symbols are digits 0-9
class DigitNet(nn.Module):
    def forward(self, x):
        # ... your network ...
        return F.softmax(logits, dim=1)  # Automatically wrapped
```

**2. Define symbolic operations with `@dolphin.function`** — write plain Python, Dolphin handles the probabilities:

```python
@dolphin.function
def formula(a, b, c):
    return (a + b) ** 2 // c
```

**3. Combine them in a model:**

```python
class FormulaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.digit_net = DigitNet()

    def forward(self, images):
        a = self.digit_net(images[0])
        b = self.digit_net(images[1])
        c = self.digit_net(images[2])
        
        result = formula(a, b, c, if_=lambda a, b, c: c != 0)  # skip division by zero
        return result.get_probabilities()
```

**4. Train with standard PyTorch** — gradients flow through symbolic ops:

```python
output = model(images)
loss = F.cross_entropy(output, targets)
loss.backward()  # end-to-end differentiable!
optimizer.step()
```

### Other Features

```python
# Conditional computation
result = formula(a, b, c, if_=lambda a, b, c: c != 0)

# Map output to fixed size
result.map_symbols(list(range(num_classes))).get_probabilities()

# Direct Distribution operations
d1 + d2                           # add
d1 * d2                           # multiply
d1.map(lambda x: x * 2)           # transform symbols
d1.filter(lambda x: x > 0)        # filter symbols
```

## Running Experiments

To run the experiments, you must first download the data. You can get it from the following drive link: https://drive.google.com/file/d/1cP1W9OluX_lOUWn6jZ9QpEb5qtlopXCP/view?usp=sharing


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
