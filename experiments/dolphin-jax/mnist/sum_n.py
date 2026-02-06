"""
JAX implementation of MNIST Sum-N experiment using dolphin_jax.

This experiment trains a neural network to predict the sum of N MNIST digits.
The neural network outputs a probability distribution over digits 0-9, and
dolphin_jax is used to compute the distribution over possible sums (0 to N*9).

Usage:
    python sum_n.py --sum-n 4 --n-epochs 3 --batch-size 64 --provenance damp
    python sum_n.py --device gpu  # Use GPU (CUDA or Metal)
"""
import os
import sys
import random
import time
from typing import Tuple, List
from functools import partial, reduce
from argparse import ArgumentParser


def setup_jax_device(device: str):
    """Configure JAX to use the specified device."""
    if device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    elif device == "gpu":
        # Let JAX auto-detect GPU (CUDA or Metal)
        # Remove any existing platform restrictions
        os.environ.pop("JAX_PLATFORMS", None)
    elif device == "tpu":
        os.environ["JAX_PLATFORMS"] = "tpu"
    # For 'auto', don't set anything - let JAX decide


# Parse device argument early before importing JAX
_parser = ArgumentParser(add_help=False)
_parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu", "tpu", "auto"])
_args, _ = _parser.parse_known_args()
setup_jax_device(_args.device)

import numpy as np
import jax
import jax.numpy as jnp
from jax import random as jrandom
import flax.linen as nn
from flax.training import train_state
import optax
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from dolphin_jax import Distribution, get_provenance


# ============ Data Loading ============

def load_mnist(data_dir: str):
    """Load MNIST dataset using torchvision (for convenience) and convert to numpy."""
    try:
        import torchvision
        import torch
        
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = torchvision.datasets.MNIST(
            data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            data_dir, train=False, download=True, transform=transform
        )
        
        # Convert to numpy arrays
        train_images = np.array([train_dataset[i][0].numpy() for i in range(len(train_dataset))])
        train_labels = np.array([train_dataset[i][1] for i in range(len(train_dataset))])
        
        test_images = np.array([test_dataset[i][0].numpy() for i in range(len(test_dataset))])
        test_labels = np.array([test_dataset[i][1] for i in range(len(test_dataset))])
        
        return (train_images, train_labels), (test_images, test_labels)
    
    except ImportError:
        raise ImportError("Please install torchvision for MNIST data loading: pip install torchvision")


class MNISTSumNDataset:
    """Dataset that groups N MNIST images and returns their digit sum as target."""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, sum_n: int, seed: int = 42):
        self.images = images
        self.labels = labels
        self.sum_n = sum_n
        self.n_samples = len(images) // sum_n
        
        # Create shuffled index mapping
        self.index_map = list(range(len(images)))
        rng = random.Random(seed)
        rng.shuffle(self.index_map)
    
    def __len__(self):
        return self.n_samples
    
    def get_batch(self, indices: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        """Get a batch of N-tuples of images and their sum labels."""
        batch_size = len(indices)
        
        # Create list of image arrays, one for each position in the sum
        imgs_list = [np.zeros((batch_size, 1, 28, 28), dtype=np.float32) for _ in range(self.sum_n)]
        targets = np.zeros(batch_size, dtype=np.int32)
        
        for i, idx in enumerate(indices):
            digit_sum = 0
            for j in range(self.sum_n):
                img_idx = self.index_map[idx * self.sum_n + j]
                imgs_list[j][i] = self.images[img_idx]
                digit_sum += self.labels[img_idx]
            targets[i] = digit_sum
        
        return imgs_list, targets


def create_data_iterator(dataset: MNISTSumNDataset, batch_size: int, shuffle: bool = True, seed: int = 0):
    """Create a data iterator that yields batches."""
    n_samples = len(dataset)
    indices = np.arange(n_samples)
    
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)
    
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        yield dataset.get_batch(batch_indices)


# ============ Neural Network ============

class MNISTNet(nn.Module):
    """
    CNN for MNIST digit classification.
    Architecture matches PyTorch: Conv1 -> MaxPool -> Conv2 -> MaxPool -> FC1 -> ReLU -> Dropout -> FC2 -> Softmax
    Uses VALID padding to match PyTorch's default (no padding).
    """
    
    @nn.compact
    def __call__(self, x, training: bool = True):
        # x shape: (batch, 1, 28, 28) - need to transpose to (batch, 28, 28, 1) for Flax
        x = jnp.transpose(x, (0, 2, 3, 1))
        
        # Conv layers with VALID padding (matching PyTorch default)
        # Input: 28x28 -> conv(5x5,VALID) -> 24x24 -> pool -> 12x12
        x = nn.Conv(features=32, kernel_size=(5, 5), padding='VALID')(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        
        # 12x12 -> conv(5x5,VALID) -> 8x8 -> pool -> 4x4
        x = nn.Conv(features=64, kernel_size=(5, 5), padding='VALID')(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        
        # Flatten: 4x4x64 = 1024 features (matches PyTorch)
        x = x.reshape((x.shape[0], -1))
        
        # FC layers
        x = nn.Dense(features=1024)(x)
        x = nn.relu(x)
        
        if training:
            x = nn.Dropout(rate=0.5, deterministic=False)(x)
        
        x = nn.Dense(features=10)(x)
        x = nn.softmax(x, axis=-1)
        
        return x


# ============ Training Functions ============

def create_train_state(rng, learning_rate: float):
    """Create initial training state."""
    model = MNISTNet()
    
    # Initialize with dummy input
    dummy_input = jnp.ones((1, 1, 28, 28))
    variables = model.init(rng, dummy_input, training=False)
    
    # Create optimizer
    tx = optax.adam(learning_rate)
    
    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=tx,
    )


@partial(jax.jit, static_argnums=(1, 3))
def nn_forward_single(params, apply_fn, img, training, dropout_rng=None):
    """
    JIT-compiled neural network forward pass for a single image batch.
    
    Returns digit probabilities.
    """
    if training and dropout_rng is not None:
        probs = apply_fn({'params': params}, img, training=True, rngs={'dropout': dropout_rng})
    else:
        probs = apply_fn({'params': params}, img, training=False)
    
    return probs


def nn_forward_n(params, apply_fn, imgs_list, training, dropout_rng=None):
    """
    Forward pass through the network for N images.
    
    Returns list of digit probabilities for each image.
    """
    probs_list = []
    for i, img in enumerate(imgs_list):
        if training and dropout_rng is not None:
            # Create unique dropout key for each image
            img_rng = jrandom.fold_in(dropout_rng, i)
            probs = nn_forward_single(params, apply_fn, img, training, img_rng)
        else:
            probs = nn_forward_single(params, apply_fn, img, training)
        probs_list.append(probs)
    
    return probs_list


def dolphin_forward_n(probs_list):
    """
    Dolphin distribution computation for N digits.
    
    Takes list of digit probabilities and returns sum probabilities.
    """
    # Create distributions and sum them
    distributions = [Distribution(probs, np.arange(10)) for probs in probs_list]
    
    # Sum all distributions
    sum_dist = reduce(lambda a, b: a + b, distributions)
    
    # Get probabilities over sums 0 to N*9
    sum_probs = sum_dist.get_probabilities()
    
    return sum_probs


def bce_loss(output, targets, num_classes):
    """Binary cross-entropy loss."""
    # One-hot encode targets
    targets_onehot = jax.nn.one_hot(targets, num_classes)
    
    # Clip for numerical stability (same as PyTorch's default behavior)
    eps = 1e-7
    output = jnp.clip(output, eps, 1 - eps)
    
    # BCE loss
    loss = -jnp.mean(
        targets_onehot * jnp.log(output) + 
        (1 - targets_onehot) * jnp.log(1 - output)
    )
    return loss


def nll_loss(output, targets):
    """Negative log-likelihood loss."""
    # Clip for numerical stability
    eps = 1e-7
    output = jnp.clip(output, eps, 1 - eps)
    log_probs = jnp.log(output)
    
    # Gather the log probabilities for the correct class
    batch_size = targets.shape[0]
    loss = -jnp.mean(log_probs[jnp.arange(batch_size), targets])
    return loss


def train_step(state, imgs_list, targets, apply_fn, dropout_rng, loss_fn_name, num_classes):
    """
    Single training step.
    
    The gradient computation flows through:
    1. Neural network forward (JIT-compiled per image)
    2. Dolphin distribution operations (uses JAX arrays, gradients flow)
    3. Loss computation
    """
    def loss_fn(params):
        # Neural network forward pass for all N images
        probs_list = nn_forward_n(params, apply_fn, imgs_list, True, dropout_rng)
        
        # Dolphin distribution computation
        output = dolphin_forward_n(probs_list)
        
        if loss_fn_name == "bce":
            return bce_loss(output, targets, num_classes)
        else:
            return nll_loss(output, targets)
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


def eval_step(state, imgs_list, targets, apply_fn, num_classes):
    """Single evaluation step."""
    # Neural network forward pass for all N images
    probs_list = nn_forward_n(state.params, apply_fn, imgs_list, False)
    
    # Dolphin distribution computation
    output = dolphin_forward_n(probs_list)
    
    # Compute loss
    loss = bce_loss(output, targets, num_classes)
    
    # Compute accuracy
    predictions = jnp.argmax(output, axis=-1)
    correct = jnp.sum(predictions == targets)
    
    return loss, correct


# ============ Training Loop ============

def train_epoch(state, dataset, batch_size, apply_fn, rng, loss_fn_name, num_classes, epoch):
    """Train for one epoch."""
    num_batches = (len(dataset) + batch_size - 1) // batch_size
    
    iterator = create_data_iterator(dataset, batch_size, shuffle=True, seed=epoch)
    pbar = tqdm(iterator, total=num_batches, desc=f"[Train Epoch {epoch}]")
    
    for batch in pbar:
        imgs_list, targets = batch
        
        # Convert to JAX arrays
        imgs_list = [jnp.array(img) for img in imgs_list]
        targets = jnp.array(targets)
        
        # Get dropout RNG
        rng, dropout_rng = jrandom.split(rng)
        
        state, loss = train_step(
            state, 
            imgs_list,
            targets,
            apply_fn, 
            dropout_rng, 
            loss_fn_name,
            num_classes
        )
        
        pbar.set_description(f"[Train Epoch {epoch}] Loss: {float(loss):.4f}")
    
    return state, rng


def evaluate(state, dataset, batch_size, apply_fn, num_classes, epoch=0):
    """Evaluate on test set."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = (len(dataset) + batch_size - 1) // batch_size
    
    iterator = create_data_iterator(dataset, batch_size, shuffle=False)
    pbar = tqdm(iterator, total=num_batches, desc=f"[Test Epoch {epoch}]")
    
    for batch in pbar:
        imgs_list, targets = batch
        
        # Convert to JAX arrays
        imgs_list = [jnp.array(img) for img in imgs_list]
        targets = jnp.array(targets)
        
        loss, correct = eval_step(state, imgs_list, targets, apply_fn, num_classes)
        
        total_loss += float(loss) * len(targets)
        total_correct += int(correct)
        total_samples += len(targets)
        
        accuracy = total_correct / total_samples * 100
        pbar.set_description(f"[Test Epoch {epoch}] Loss: {total_loss/total_samples:.4f}, Acc: {accuracy:.2f}%")
    
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples * 100
    
    return avg_loss, accuracy


def main():
    parser = ArgumentParser()
    parser.add_argument("--sum-n", type=int, default=4, help="Number of digits to sum")
    parser.add_argument("--n-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--loss-fn", type=str, default="bce", choices=["bce", "nll"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--provenance", type=str, default="damp", choices=["damp", "dmmp", "dtkp-am"])
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu", "tpu", "auto"],
                        help="Device to use: cpu, gpu (CUDA/Metal), tpu, or auto")
    args = parser.parse_args()
    
    sum_n = args.sum_n
    num_classes = sum_n * 9 + 1  # Possible sums: 0 to sum_n * 9
    
    # Get actual JAX device info
    devices = jax.devices()
    device_info = f"{devices[0].platform} ({len(devices)} device(s))"
    
    print(f"JAX MNIST Sum-{sum_n} Experiment")
    print(f"================================")
    print(f"Device: {args.device} -> {device_info}")
    print(f"Sum N: {sum_n}")
    print(f"Output classes: {num_classes} (sums 0 to {sum_n * 9})")
    print(f"Provenance: {args.provenance}")
    print(f"Top-K: {args.topk}")
    print(f"Epochs: {args.n_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Loss function: {args.loss_fn}")
    print(f"Seed: {args.seed}")
    print()
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = jrandom.PRNGKey(args.seed)
    
    # Setup provenance
    provenance = get_provenance(args.provenance)
    provenance.k = args.topk
    Distribution.provenance = provenance
    
    # Load data
    print("Loading MNIST data...")
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    os.makedirs(data_dir, exist_ok=True)
    
    (train_images, train_labels), (test_images, test_labels) = load_mnist(data_dir)
    
    train_dataset = MNISTSumNDataset(train_images, train_labels, sum_n, seed=args.seed)
    test_dataset = MNISTSumNDataset(test_images, test_labels, sum_n, seed=args.seed + 1)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print()
    
    # Create model
    print("Initializing model...")
    rng, init_rng = jrandom.split(rng)
    state = create_train_state(init_rng, args.learning_rate)
    
    model = MNISTNet()
    
    # Track timing
    epoch_times = []
    best_acc = 0.0
    
    # Initial evaluation
    test_loss, test_acc = evaluate(state, test_dataset, args.batch_size, model.apply, num_classes, epoch=0)
    print()
    
    # Training loop
    for epoch in range(1, args.n_epochs + 1):
        t_start = time.time()
        state, rng = train_epoch(
            state, train_dataset, args.batch_size, 
            model.apply, rng, args.loss_fn, num_classes, epoch
        )
        t_train = time.time() - t_start
        epoch_times.append(t_train)
        
        test_loss, test_acc = evaluate(state, test_dataset, args.batch_size, model.apply, num_classes, epoch=epoch)
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        print(f"  Epoch time: {t_train:.1f}s, Best Acc: {best_acc:.2f}%")
        print()
    
    # Print summary
    print("=" * 50)
    print("Training complete!")
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    if epoch_times:
        print(f"Average Epoch Time: {sum(epoch_times) / len(epoch_times):.1f}s")


if __name__ == "__main__":
    main()
