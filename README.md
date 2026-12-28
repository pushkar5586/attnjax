<div align="center">

# attnjax

**Attention and its ilk, implemented from scratch in JAX.**

*A line-by-line, column-major reading of* [Formal Algorithms for Transformers](https://arxiv.org/pdf/2207.09238) *(Phuong & Hutter, 2022) — written to keep full control over both the math and the code.*

[![Python](https://img.shields.io/badge/python-%E2%89%A5%203.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/built%20with-JAX%20%2B%20flax.nnx-f05032)](https://github.com/jax-ml/jax)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-live-blue)](https://pushkar5586.github.io/attnjax/)
[![Handwritten](https://img.shields.io/badge/code-100%25%20human--written-brightgreen)](#a-note-on-provenance)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="sphinx_docs/_static/attention-head-dark.svg">
  <img alt="A single attention head: Q/K/V projections, scaled scores, masking, softmax, value mixing." src="sphinx_docs/_static/attention-head-light.svg" width="100%">
</picture>

</div>

## Contents

- [Why this exists](#why-this-exists)
- [Install](#install)
- [Quickstart](#quickstart)
  - [A single attention head](#a-single-attention-head)
  - [Multi-headed cross-attention](#multi-headed-cross-attention)
  - [A GPT-shaped decoder-only transformer](#a-gpt-shaped-decoder-only-transformer)
  - [Training (Algorithm 13)](#training-algorithm-13)
- [What's in the box](#whats-in-the-box)
- [Design notes](#design-notes)
  - [Masks carry logic, not matrices](#masks-carry-logic-not-matrices)
  - [KV caching, as a pytree](#kv-caching-as-a-pytree)
  - [Pre-norm blocks, scanned](#pre-norm-blocks-scanned)
  - [Verifying the cached path](#verifying-the-cached-path)
- [Tests](#tests)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [A note on provenance](#a-note-on-provenance)
- [Reference](#reference)
- [License](#license)

---

## Why this exists

Most transformer code is written for throughput. This one is written for **legibility of the math**:
every module maps to a numbered algorithm in Phuong & Hutter, every array name carries its shape,
and nothing is hidden behind a fused kernel.

| Principle | What it means here |
| --- | --- |
| **Algorithms, named** | `AttentionBase` ← Algorithm 4, `MultiHeadedAttentionBase` ← Algorithm 5, `LayerNorm` ← Algorithm 6, `ETransformer` ← Algorithm 9, `DTransformer` ← Algorithm 10, `EDTransformer` ← Algorithm 8, and the training/inference drivers ← Algorithms 11–15. |
| **Shapes in the names** | `Wq_dattnXdx`, `S_hXlzXlx`, `Vtilda_doutXlx`. The suffix *is* the shape. No guessing, no `einsum` archaeology. |
| **Column-major sequences** | A sequence is a matrix `(d, l)` — tokens are **columns**, reading left to right — exactly as the paper writes it. |
| **Masking is a value, not a tensor** | Masks are frozen pytree dataclasses carrying *logic*, not precomputed `l × l` matrices. |
| **Caches are pytrees** | KV caches are `register_dataclass` pytrees, so they flow through `jit`, `scan` and `while_loop` without special-casing. |
| **Layers are stacked, not looped** | Blocks are created under `nnx.vmap` and run under `nnx.scan` — one compiled block, `L` applications. |

---

## Install

```bash
pip install git+https://github.com/pushkar5586/attnjax.git
```

<details>
<summary>…or from a local clone (editable, with dev + docs extras)</summary>

```bash
git clone git@github.com:pushkar5586/attnjax.git
cd attnjax
pip install -e ".[dev,docs]"
```

</details>

Requires Python ≥ 3.10.

> [!IMPORTANT]
> The dependencies are pinned exactly — `jax==0.10.2`, `jaxlib==0.10.2`, `flax==0.12.7`. `flax.nnx`
> imports a private JAX symbol (`jax._src.tree_util._registry`) that later JAX releases removed, so
> the pair is held at a combination known to work. Installing into an existing environment will
> change its JAX version; use a fresh virtualenv.

The training example below additionally needs `optax` (`pip install optax`), which is not a
dependency of the package itself.

---

## Quickstart

### A single attention head

```python
import jax
from attnjax.core.sa import SelfAttention
from attnjax.core.mask import CausalSequenceAttentionMask

attn   = SelfAttention(d_x=16, d_attn=8, d_out=16, jax_prng_key=jax.random.key(0))
causal = CausalSequenceAttentionMask.init()

X = jax.random.normal(jax.random.key(1), (16, 12))   # (d_x, l_x) — tokens are columns
Y = attn(X=X, Mask=causal)                           # (d_out, l_x)
```

### Multi-headed cross-attention

```python
from attnjax.core.mha import MultiHeadedCrossAttention
from attnjax.core.mask import FullAttentionMask

mhca = MultiHeadedCrossAttention(
    h=4, d_x=16, d_z=32, d_attn=8, d_mid=8, d_out=16,
    jax_prng_key=jax.random.key(2),
)

Z = jax.random.normal(jax.random.key(3), (32, 7))    # (d_z, l_z) context sequence
Y = mhca(X=X, Z=Z, Mask=FullAttentionMask.init())   # (d_out, l_x)
```

### A GPT-shaped decoder-only transformer

```python
import jax.numpy as jnp
from attnjax.transformers.dtransformer import DTransformer

model = DTransformer(
    jax_prng_key=jax.random.key(0),
    l_max=64, N_v=128, L_dec=2, d_e=32,
    h_sa_dec=4, d_attn_sa_dec=16, d_mid_sa_dec=16, d_mlp_dec=64,
)

x_tokids = jnp.array([7, 12, 5, 99, 3])

# Teacher-forced forward pass: P[:, t] = P_theta(x[t+1] | x[1:t])
P_NvXlx = model.forward(x_tokids=x_tokids, Mask=causal)     # (N_v, l_x)

# Autoregressive generation, KV-cached end to end (Algorithm 14)
seq = DTransformer.infer(
    transformer=model,
    jax_prng_key=jax.random.key(1),
    prompt_x_tokids=x_tokids,
    l_gen_max=16,
    eos_token_id=1,
    Mask=causal.set_infer_mode(True),   # same mask, inference semantics
    tau=1.0,                            # temperature: 1 = faithful, inf = uniform
)
```

### Training (Algorithm 13)

```python
import optax
from flax import nnx

optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
data      = jax.random.randint(jax.random.key(7), (8, 10), minval=0, maxval=128)

model, losses_ExN = DTransformer.train(
    model=model, optimizer=optimizer,
    x_tokids_Nxlx=data, Mask=causal, n_epochs=200,
)
```

The whole epoch × dataset loop is a nested `nnx.scan`, so `train` compiles once and returns a
`(n_epochs, N)` loss matrix.

---

## What's in the box

<table>
<tr><th align="left">Module</th><th align="left">Contents</th></tr>
<tr>
<td><code>attnjax/core/</code></td>
<td>

| File | What it gives you |
| --- | --- |
| [`sa.py`](attnjax/core/sa.py) | `AttentionBase`, `SelfAttention`, `CrossAttention`, `KVCacheSA` — a single attention head (Alg. 4) |
| [`mha.py`](attnjax/core/mha.py) | `MultiHeadedAttentionBase`, `MultiHeadedSelfAttention`, `MultiHeadedCrossAttention`, `KVCacheMHA` (Alg. 5) |
| [`mask.py`](attnjax/core/mask.py) | `AttentionMaskBase`, `FullAttentionMask`, `CausalSequenceAttentionMask` |
| [`layer_norm.py`](attnjax/core/layer_norm.py) | `LayerNorm` (Alg. 6) and `RMSNorm` |
| [`tensorbuf.py`](attnjax/core/tensorbuf.py) | `TensorBuf` — the rolling, optionally pre-allocated array buffer behind every cache |
| [`kv_cache.py`](attnjax/core/kv_cache.py) | `KVCache` — the abstract cache interface |
| [`types.py`](attnjax/core/types.py) | Shape-documenting aliases (`Sequence_t`, `Matrix`, …) and the `Zero` / `Constant` variables |

</td>
</tr>
<tr>
<td><code>attnjax/transformers/</code></td>
<td>

| File | Architecture |
| --- | --- |
| [`etransformer.py`](attnjax/transformers/etransformer.py) | `ETransformer` — encoder-only, BERT-shaped (Alg. 9), with masked-token training (Alg. 12) |
| [`dtransformer.py`](attnjax/transformers/dtransformer.py) | `DTransformer` — decoder-only, GPT-shaped (Alg. 10), with `train` (Alg. 13) and cached `infer` (Alg. 14) |
| [`edtransformer.py`](attnjax/transformers/edtransformer.py) | `EDTransformer` — the original seq2seq encoder-decoder (Alg. 8), with `train` (Alg. 11) and cached `infer` (Alg. 15) |

</td>
</tr>
<tr>
<td><code>attnjax/utils/</code></td>
<td>

`samplers.py` — inverse-CDF token sampling · `checks.py` — `jaxassert`, a trace-time assert that
survives `jit` via `jax.debug.callback`

</td>
</tr>
</table>

---

## Design notes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="sphinx_docs/_static/multi-head-attention-dark.svg">
  <img alt="Multi-headed attention: h parallel heads, concatenation, output projection." src="sphinx_docs/_static/multi-head-attention-light.svg" width="100%">
</picture>

### Masks carry logic, not matrices

An `AttentionMaskBase` is a frozen, registered pytree dataclass with a single `infer` flag and an
`apply()` method. During training it builds the `l_z × l_x` boolean pattern on the fly and sends the
masked entries to `-inf`; in inference mode the incoming score matrix is a single column, so there is
nothing left to mask and `apply()` becomes a no-op. One object, both regimes:

```python
train_mask = CausalSequenceAttentionMask.init()
infer_mask = train_mask.set_infer_mode(True)
```

A mask also declares what it *refuses*: `fail_if_static_Z_not_allowed()` lets a causal mask reject a
cache that assumes a frozen context sequence — a correctness trap that otherwise only shows up as
quietly wrong probabilities.

### KV caching, as a pytree

Every attention block can mint its own cache:

```python
cache = mhsa.init_kv_cache(
    init_buffer_size=128, max_buffer_size=128,
    prealloc_cache=True,       # fixed-shape buffer => jit-friendly
    is_Z_static=False,         # True when the context sequence never changes (seq2seq encoders)
)
Y, cache = mhsa(X=x_col, Mask=infer_mask, kv_cache=cache)
```

Under the hood a `TensorBuf` keeps `(buff, curr_ptr)` with `buff` of shape `shape + (max_len,)`;
writes past the end roll the window. Because the cache is a registered dataclass, it threads straight
through `jax.lax.cond`, `nnx.scan` and `nnx.while_loop` — which is what lets `DTransformer.infer`
run its entire generation loop inside one `nnx.while_loop` with a pre-allocated output buffer.

`DecoderKVCache` / `DTransformerKVCache` nest the per-block caches, built and reset under `nnx.vmap`
so the `L` stacked blocks share one batched cache object.

### Pre-norm blocks, scanned

Each decoder block is pre-norm: `LayerNorm → MHSA → residual → LayerNorm → MLP → residual`. The `L`
blocks are instantiated once under `nnx.vmap` and applied with `nnx.scan`, carrying the activation —
and, in inference mode, the KV cache — through the stack.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="sphinx_docs/_static/edtransformer-architecture-dark.svg">
  <img alt="Encoder-decoder transformer architecture." src="sphinx_docs/_static/edtransformer-architecture-light.svg" width="100%">
</picture>

### Verifying the cached path

`infer()` takes two private hooks, `_test_infer_impl=True` and `_test_x_tokids=...`, that force a
fixed token sequence through the KV-cached path and then compare the resulting probabilities against
a plain teacher-forced `forward()` over the same tokens. Cached and uncached must agree to
`jnp.allclose` — the single most useful invariant when touching cache code.

---

## Tests

The suite in [`tests/`](tests/) is a set of runnable scripts (not `pytest` fixtures): each one pins
the backend, builds a module, and prints shapes, timings and the cached-vs-uncached comparisons.

```bash
python tests/test_sa.py
python tests/test_mha.py
python tests/test_dtransformer.py
```

Each script selects its backend at the top via `device_type = 'cpu' | 'gpu'`.

---

## Documentation

**[pushkar5586.github.io/attnjax](https://pushkar5586.github.io/attnjax/)** — the
[design notes](https://pushkar5586.github.io/attnjax/design.html) go deeper than the section above,
and the [API reference](https://pushkar5586.github.io/attnjax/api.html) carries the full argument and
shape contracts pulled from the docstrings.

The site is Sphinx + `furo`, published by [`.github/workflows/docs.yml`](.github/workflows/docs.yml)
on every push to `main`.

```bash
./gendocs.sh              # one-shot build into sphinx_docs/_build/html
./iterating_gendocs.sh    # live-reloading server while you write
```

The diagrams above are generated, not drawn — see [`sphinx_docs/diagrams/`](sphinx_docs/diagrams/),
which emits matched light/dark SVG pairs from a small `svgkit` layout helper.

---

## Roadmap

See [TODO.md](TODO.md) for the working list. The current headline items:

- [ ] **Ragged sequence buffers** — store uneven-length sequences with padding *plus* `(start, end)`
      offsets, and teach the transformer logic to work over `(buffer, start, end)`.
- [ ] **Range-aware KV cache** — a pre-allocated buffer with an explicit valid range `[start, end]`
      handed to `Mask.apply()`, replacing the current pointer-and-roll scheme.
- [ ] **Dropout** in both attention blocks and in all three transformer models.
- [ ] Train a `DTransformer` on simple arithmetic expressions.
- [x] KV-cache support in `Attention`, `DTransformer` and `EDTransformer`.

---

## A note on provenance

> [!NOTE]
> `attnjax` contains **no AI-generated code**. All modules and code are manually designed and
> implemented by me (i.e., human). AI tooling (Claude Opus 5+) is used **exclusively for
> documentation**, which may (or may not) have injected minor inaccuracies. No "vibe coding" or
> autosuggested code has been used anywhere in the codebase.

---

## Reference

```bibtex
@article{phuong2022formal,
  title   = {Formal Algorithms for Transformers},
  author  = {Phuong, Mary and Hutter, Marcus},
  journal = {arXiv preprint arXiv:2207.09238},
  year    = {2022}
}
```

## License

[MIT](LICENSE) © Pushkar Agrawal
