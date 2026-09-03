"""DeepSTARR oracle re-implemented in Flax NNX (sequence -> (dev, hk) activity).

Role in the project (plan section 9.1): an independent sequence->function
predictor used ONLY at evaluation time to score generated enhancers:
  - on-target: does a conditional generation hit the requested (dev, hk)?
  - specificity: dev-vs-hk separation when one is requested high, the other low.
  - FBD: the penultimate-layer embedding is the fixed feature space for Frechet
    Biological Distance (fit once, never changed).
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jaxtyping import Array, Float
from ..data import VOCAB_SIZE

# Published DeepSTARR conv stack (filters, kernel). Each block: Conv -> BN ->
# ReLU -> MaxPool(2). Two dense layers of 256 follow, then two linear heads.
_DEEPSTARR_CONVS = ((256, 7), (60, 3), (60, 5), (120, 3))

class ConvBlock(nnx.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, *, rngs: nnx.Rngs):
        self.conv = nnx.Conv(
            c_in, c_out, kernel_size=(kernel,), padding="SAME", rngs=rngs
        )
        self.bn = nnx.BatchNorm(c_out, rngs=rngs)

    def __call__(self, x: Array, *, train: bool) -> Array:
        x = self.conv(x)
        x = self.bn(x, use_running_average=not train)
        x = nnx.relu(x)
        # max-pool by 2 along the length axis (B, L, C)
        b, length, c = x.shape
        if length % 2 == 1:  # pad odd lengths so pooling is clean
            x = jnp.pad(x, ((0, 0), (0, 1), (0, 0)), constant_values=-jnp.inf)
            length += 1
        x = x.reshape(b, length // 2, 2, c).max(axis=2)
        return x


class DeepSTARROracle(nnx.Module):
    """Multi-task CNN: 249bp one-hot -> (dev, hk) scalar activities.

    ``embed=True`` in the forward returns the penultimate dense activations too,
    which is the FBD feature space.
    """

    def __init__(
        self,
        *,
        seq_len: int = 249,
        convs: tuple[tuple[int, int], ...] = _DEEPSTARR_CONVS,
        dense: int = 256,
        dropout: float = 0.4,
        rngs: nnx.Rngs,
    ):
        self.seq_len = seq_len
        blocks = []
        c_in = VOCAB_SIZE
        length = seq_len
        for c_out, kernel in convs:
            blocks.append(ConvBlock(c_in, c_out, kernel, rngs=rngs))
            c_in = c_out
            length = (length + 1) // 2  # account for pooling (with odd-pad)
        self.blocks = nnx.List(blocks)
        flat = c_in * length
        self.dense1 = nnx.Linear(flat, dense, rngs=rngs)
        self.bn1 = nnx.BatchNorm(dense, rngs=rngs)
        self.dense2 = nnx.Linear(dense, dense, rngs=rngs)
        self.bn2 = nnx.BatchNorm(dense, rngs=rngs)
        self.drop = nnx.Dropout(dropout, rngs=rngs)
        # two linear heads: dev, hk
        self.head = nnx.Linear(dense, 2, rngs=rngs)

    def __call__(
        self, onehot: Float[Array, "B L K"], *, train: bool = False,
        return_embedding: bool = False,
    ):
        x = onehot
        for blk in self.blocks:
            x = blk(x, train=train)
        x = x.reshape(x.shape[0], -1)
        x = nnx.relu(self.bn1(self.dense1(x), use_running_average=not train))
        x = self.drop(x, deterministic=not train)
        emb = nnx.relu(self.bn2(self.dense2(x), use_running_average=not train))
        emb = self.drop(emb, deterministic=not train)
        out = self.head(emb)  # (B, 2) -> dev, hk
        if return_embedding:
            return out, emb
        return out


def build_oracle(seq_len: int = 249, *, variant: int = 0, seed: int = 0) -> DeepSTARROracle:
    """Construct an oracle. ``variant`` perturbs the conv config + seed so the
    held-out oracle differs architecturally, not just by initialization."""
    rngs = nnx.Rngs(params=seed + 1000 * variant, dropout=seed + 7)
    if variant == 0:
        convs = _DEEPSTARR_CONVS
    else:
        # held-out: wider first layer, different kernels -> genuinely different model
        convs = ((128, 11), (128, 5), (64, 7), (64, 3))
    return DeepSTARROracle(seq_len=seq_len, convs=convs, rngs=rngs)

# ----------------------------------------------------------------------------
# Training the oracle (regression on dev/hk; report Pearson per task).
# ----------------------------------------------------------------------------
def oracle_loss(pred: Array, target: Array) -> Float:
    return jnp.mean((pred - target) ** 2)  # MSE loss

def pearson_per_task(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Pearson r for (dev, hk) — the metric DeepSTARR reports on the test set."""
    out = []
    for i in range(2):
        p, t = pred[:, i], target[:, i]
        pc = np.corrcoef(p, t)[0, 1] if p.std() > 0 and t.std() > 0 else 0.0
        out.append(float(pc))
    return tuple(out)

@nnx.jit
def oracle_train_step(model: DeepSTARROracle, optimizer: nnx.Optimizer, onehot: Float[Array, "B L K"], target: Float[Array, "B 2"]) -> float:
    def loss_fn(model):
        pred = model(onehot, train=True)
        return oracle_loss(pred, target)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss


def embed_sequences(model: DeepSTARROracle, onehot: Float[Array, "B L K"]) -> Float[Array, "B D"]:
    """Penultimate-layer embeddings for FBD (eval mode, no dropout/BN update)."""
    _, emb = model(onehot, train=False, return_embedding=True)
    return emb