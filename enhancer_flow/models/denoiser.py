"""
x_t (B,L,4) --embed--> conv stem --+pos--> [DiT block]xN --> head --> x_hat_1 logits
                                              ^
  t --Fourier--> MLP ->                       |
  cond ----------embed--> cond vec --AdaLN-Zero(scale/shift/gate per block)
"""

from enhancer_flow.config import Config
import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float
from ..data.dataset import VOCAB_SIZE, ConditionSpec
from typing import Literal
from ..flows.paths import DEFAULT_T_MAX, concentration_schedule


def dirichlet_time_embedding(
    t: Float[Array, "B"],
    dim: int,
    *,
    max_period: float = 10_000.0,
    time_scale: float = 100.0,
    t_max: float = DEFAULT_T_MAX,
) -> Float[Array, "B D"]:
    """Sinusoidal time features (like diffusion timestep embeddings).

    ``t`` in [0,1] -> ``(B, dim)``. ``dim`` should be even.
    """
    # Normalized log-concentration, still in [0, 1]. tau(t) = log(a(t)) / log(t_max)
    a_t, _ = concentration_schedule(t, t_max=t_max)
    tau = jnp.log(a_t) / jnp.log(jnp.float32(t_max))

    # sinosoidal embedding of tau, with geometric frequencies from 1 to 1/max_period.
    half = dim // 2
    freqs = jnp.exp(-jnp.log(max_period) * jnp.arange(half, dtype=jnp.float32) / half)  # (half,)
    angles = tau.astype(jnp.float32)[:, None] * time_scale * freqs[None, :]
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


def sinusoidal_time_embedding(
    t: Float[Array, "B"],
    dim: int,
    *,
    max_period: float = 10_000.0,
    time_scale: float = 1000.0,
) -> Float[Array, "B D"]:
    """Standard DiT/DDPM sinusoidal embedding of linear ``t`` in [0,1].

    Used by the masked-interpolant baselines (``dfm``, ``diffusion``), whose time
    is linear in P(unmasked) — unlike the Dirichlet flow, which is log-spaced in
    concentration. ``t`` is scaled by ``time_scale`` so adjacent steps are
    resolved at every frequency, matching the usual 0..1000 timestep range.
    """
    half = dim // 2
    freqs = jnp.exp(-jnp.log(max_period) * jnp.arange(half, dtype=jnp.float32) / half)  # (half,)
    angles = t.astype(jnp.float32)[:, None] * time_scale * freqs[None, :]
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


TimeEmbed = Literal["dirichlet", "sinusoidal"]


class ConditionEmbedder(nnx.Module):
    """Embed the condition (vector OR class id) + a learned null for CFG.

    For vector conditions (DeepSTARR ``(dev,hk)``) we MLP the 2-vector. For class
    conditions (fly-brain) swap in an ``nnx.Embed``; the interface is identical so
    the rest of the model is unchanged.
    """

    def __init__(
        self,
        cond_dim: int,
        d_model: int,
        *,
        is_vector: bool = True,
        num_classes: int = 0,
        rngs: nnx.Rngs,
    ):
        self.is_vector = is_vector
        if is_vector:
            self.in_proj = nnx.Linear(cond_dim, d_model, rngs=rngs)
        else:
            self.in_proj = nnx.Embed(num_classes, d_model, rngs=rngs)
        self.out_proj = nnx.Linear(d_model, d_model, rngs=rngs)
        # Learned null embedding used when the condition is dropped for CFG.
        self.null = nnx.Param(rngs.params.normal((d_model,)) * 0.02, name="null_cond")

    def __call__(self, cond: Float[Array, "B C"], drop_mask: Float[Array, "B"] | None = None) -> Float[Array, "B D"]:
        if self.is_vector:
            x = nnx.gelu(self.in_proj(cond))
        else:
            x = self.in_proj(cond[:, 0].astype(jnp.int32))  # class id
        x = self.out_proj(x)

        if drop_mask is not None:
            # drop_mask: (B,) of 1 -> use null, 0 -> keep condition.
            null = jnp.broadcast_to(self.null[...], x.shape)
            x = jnp.where(drop_mask[:, None].astype(bool), null, x)
        return x


class ConvStem(nnx.Module):
    """A few 1D convolutions to capture local TF-binding motifs."""

    def __init__(self, d_model: int, *, n_layers: int = 3, kernel_size: int = 9, rngs: nnx.Rngs):
        self.layers = nnx.List(
            [nnx.Conv(d_model, d_model, kernel_size=(kernel_size,), rngs=rngs) for _ in range(n_layers)]
        )
        self.norms = nnx.List([nnx.LayerNorm(d_model, rngs=rngs) for _ in range(n_layers)])

    def __call__(self, x: Float[Array, "B L D"]) -> Float[Array, "B L D"]:
        for conv, norm in zip(self.layers, self.norms):
            x = x + nnx.gelu(norm(conv(x)))  # residual conv block
        return x


def modulate(x: Float[Array, "B L D"], shift: Float[Array, "B D"], scale: Float[Array, "B D"]) -> Float[Array, "B L D"]:
    """AdaLN modulation: ``x * (1 + scale) + shift`` with broadcast over L."""
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


######### Attention with RoPE and QK-norm (like LLaMA/DiT) ############


def rope_tables(
    seq_len: int, head_dim: int, rope_base: float = 10000.0
) -> tuple[Float[Array, "L Dh"], Float[Array, "L Dh"]]:
    """Precompute ``(cos, sin)`` rotary tables of shape ``(seq_len, head_dim)``.

    NeoX/HF convention: the first and second halves of ``head_dim`` form the
    rotated pairs, so ``head_dim`` must be even.
    """
    half = head_dim // 2
    inv_freq = 1.0 / (rope_base ** (jnp.arange(0, half, dtype=jnp.float32) / half))  # (half,)
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("i, j -> ij", pos, inv_freq)  # (seq_len, half) same as jnp.outer(pos, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)  # (seq_len, head_dim)
    return jnp.cos(emb), jnp.sin(emb)


def _rotate_half(x: Float[Array, "B L H Dh"]) -> Float[Array, "B L H Dh"]:
    """Rotate the last dimension by 90 degrees, i.e. swap the first and second halves and negate the second half."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rope(
    x: Float[Array, "B L H Dh"], cos: Float[Array, "L Dh"], sin: Float[Array, "L Dh"]
) -> Float[Array, "B L H Dh"]:
    """Rotate q/k by position. ``x``: (B,L,H,Dh); ``cos``/``sin``: (L,Dh)."""
    cos = cos[None, :, None, :]  # (1,L,1,Dh)
    sin = sin[None, :, None, :]  # (1,L,1,Dh)
    return x * cos + _rotate_half(x) * sin


AttentionImpl = Literal["xla", "cudnn"] | None


class RoPESelfAttention(nnx.Module):
    """Bidirectional multi-head self-attention with RoPE and QK-norm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        rope_base: float = 10000.0,
        attn_impl: AttentionImpl,
        compute_dtype=jnp.float32,
        rngs: nnx.Rngs,
    ):
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        self.rope_base = rope_base
        self.attn_impl = attn_impl
        self.compute_dtype = compute_dtype

        self.qkv_proj = nnx.Linear(d_model, 3 * d_model, dtype=compute_dtype, rngs=rngs)

        self.out_proj = nnx.Linear(d_model, d_model, dtype=compute_dtype, rngs=rngs)

        self.q_norm = nnx.RMSNorm(self.head_dim, dtype=compute_dtype, rngs=rngs)
        self.k_norm = nnx.RMSNorm(self.head_dim, dtype=compute_dtype, rngs=rngs)

    def __call__(
        self, x: Float[Array, "B L D"], *, seq_lengths: Float[Array, "B"] | None = None
    ) -> Float[Array, "B L D"]:
        B, L, _ = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(B, L, self.n_heads, self.head_dim)
        k = k.reshape(B, L, self.n_heads, self.head_dim)
        v = v.reshape(B, L, self.n_heads, self.head_dim)

        q, k = self.q_norm(q), self.k_norm(k)

        cos, sin = rope_tables(L, self.head_dim, self.rope_base)
        cos, sin = cos.astype(self.compute_dtype), sin.astype(self.compute_dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # scale = 1.0 / jnp.sqrt(jnp.float32(self.head_dim))
        # attn = jax.nn.softmax(jnp.einsum("bqhd, bkhd -> bhqk", q, k) * scale, axis=-1)  # (B, L, H, Dh) -> (B, H, L, L)
        # out = jnp.einsum("bhqk, bkhd -> bqhd", attn, v).reshape(B, L, self.n_heads * self.head_dim)
        out = jax.nn.dot_product_attention(
            q,
            k,
            v,
            query_seq_lengths=seq_lengths,
            key_value_seq_lengths=seq_lengths,
            implementation=self.attn_impl,  # type: ignore
        )
        return self.out_proj(out.reshape(B, L, self.n_heads * self.head_dim))


########################
class DiTBlock(nnx.Module):
    """DiT block with AdaLN-Zero conditioning."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp_ratio: int = 4,
        compute_dtype=jnp.float32,
        attn_impl: AttentionImpl = None,
        rngs: nnx.Rngs,
    ):
        self.norm1 = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        self.attn = RoPESelfAttention(d_model, n_heads, attn_impl=attn_impl, compute_dtype=compute_dtype, rngs=rngs)
        self.norm2 = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        # SwiGLU MLP: gate * up -> down. Scale hidden by 2/3 (LLaMA convention) so
        # the 3-matrix SwiGLU keeps roughly the param budget of a 2-matrix GELU MLP.
        hidden = int(d_model * mlp_ratio * 2 / 3)
        self.mlp_in = nnx.Linear(d_model, 2 * hidden, dtype=compute_dtype, rngs=rngs)  # gate + up
        self.mlp_down = nnx.Linear(hidden, d_model, dtype=compute_dtype, rngs=rngs)
        # AdaLN-Zero: produce 6 modulation vectors; init the final layer to zero
        # so blocks start as identity (residual branches gated off).
        self.ada = nnx.Linear(
            d_model,
            6 * d_model,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, x: Float[Array, "B L D"], cond: Float[Array, "B D"]) -> Float[Array, "B L D"]:
        mods = self.ada(nnx.silu(cond))  # (B, 6*D)
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = jnp.split(mods, 6, axis=-1)
        h = modulate(self.norm1(x), shift_attn, scale_attn)
        x = x + gate_attn[:, None, :] * self.attn(h)
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_gate, mlp_up = jnp.split(self.mlp_in(h), 2, axis=-1)
        h = self.mlp_down(nnx.silu(mlp_gate) * mlp_up)  # SwiGLU
        x = x + gate_mlp[:, None, :] * h
        return x


class FinalLayer(nnx.Module):
    """Final layer with AdaLN-Zero and zero-init head."""
    def __init__(self, d_model: int, out_dim: int, *, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        self.ada = nnx.Linear(
            d_model,
            2 * d_model,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        self.proj = nnx.Linear(
            d_model, out_dim, kernel_init=nnx.initializers.zeros, bias_init=nnx.initializers.zeros, rngs=rngs
        )

    def __call__(self, x: Float[Array, "B L D"], cond: Float[Array, "B D"]) -> Float[Array, "B L K"]:
        shift, scale = jnp.split(self.ada(nnx.silu(cond)), 2, axis=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.proj(x)


class DenoiserDiT(nnx.Module):
    """DiT denoiser for enhancer-flow."""

    def __init__(
        self,
        *,
        seq_len: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_blocks: int = 8,
        cond_dim: int = 2,
        is_vector_cond: bool = True,
        num_classes: int = 0,
        conv_layers: int = 3,
        time_embed: TimeEmbed = "dirichlet",
        compute_dtype=jnp.float32,
        attn_impl: AttentionImpl = None,
        rngs: nnx.Rngs,
    ):
        self.seq_len = seq_len
        self.time_embed = time_embed
        self.d_model = d_model
        self.embed = nnx.Linear(VOCAB_SIZE, d_model, rngs=rngs)
        self.conv_stem = ConvStem(d_model, n_layers=conv_layers, rngs=rngs)
        self.time_mlp_in = nnx.Linear(d_model, d_model, rngs=rngs)
        self.time_mlp_out = nnx.Linear(d_model, d_model, rngs=rngs)
        self.cond_embed = ConditionEmbedder(
            cond_dim, d_model, is_vector=is_vector_cond, num_classes=num_classes, rngs=rngs
        )

        self.blocks = nnx.List(
            [
                DiTBlock(d_model, n_heads, compute_dtype=compute_dtype, attn_impl=attn_impl, rngs=rngs)
                for _ in range(n_blocks)
            ]
        )
        self.final_layer = FinalLayer(d_model, VOCAB_SIZE, rngs=rngs)

    def __call__(
        self,
        xt: Float[Array, "B L K"],
        t: Float[Array, "B"],
        cond: Float[Array, "B C"],
        *,
        cond_drop: Float[Array, "B"] | None = None,
    ) -> Float[Array, "B L K"]:
        h = self.embed(xt)  # (B,L,D)
        h = self.conv_stem(h)  # (B,L,D)
        # conditioning vector = time features (MLP) + condition embedding
        embed_t = dirichlet_time_embedding if self.time_embed == "dirichlet" else sinusoidal_time_embedding
        t_feat = embed_t(t, self.d_model)  # (B,D)
        t_emb = self.time_mlp_out(nnx.silu(self.time_mlp_in(t_feat)))  # (B,D)
        c_emb = self.cond_embed(cond, drop_mask=cond_drop)  # (B,D)
        c = t_emb + c_emb  # (B,D)
        for block in self.blocks:
            h = block(h, c)
        return self.final_layer(h, c)  # (B,L,K) logits


def build_model(cfg: Config, cond_spec: ConditionSpec, rngs: nnx.Rngs) -> DenoiserDiT:
    return DenoiserDiT(
        seq_len=cfg.seq_len,
        d_model=cfg.d_model,
        n_blocks=cfg.n_blocks,
        n_heads=cfg.n_heads,
        conv_layers=cfg.conv_layers,
        cond_dim=cond_spec.dim,
        is_vector_cond=cond_spec.is_vector,
        num_classes=cond_spec.num_classes,
        rngs=rngs,
        attn_impl=None # can change to cudann flash attention if available, but xla is more portable and works on CPU
    )