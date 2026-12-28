.. title:: attnjax — Attention and its ilk, from scratch in JAX

.. raw:: html

   <div class="attn-hero">
     <span class="attn-hero__eyebrow">v0.1.0 &middot; JAX + flax.nnx &middot; MIT</span>
     <h1>attnjax</h1>
     <p class="attn-hero__tagline">Attention and its ilk, implemented from scratch in JAX.</p>
     <p class="attn-hero__sub">
       A line-by-line, column-major reading of
       <a href="https://arxiv.org/pdf/2207.09238">Formal Algorithms for Transformers</a>
       (Phuong &amp; Hutter, 2022) — written to keep full control over both the math and the code.
     </p>
     <div class="attn-hero__actions">
       <a class="attn-btn attn-btn--primary" href="#quickstart">Quickstart</a>
       <a class="attn-btn attn-btn--ghost" href="api.html">API reference</a>
       <a class="attn-btn attn-btn--ghost" href="design.html">Design notes</a>
       <a class="attn-btn attn-btn--ghost" href="https://github.com/pushkar5586/attnjax">GitHub</a>
     </div>
     <p class="attn-hero__meta">
       Encoder-only, decoder-only and encoder-decoder transformers &middot;
       KV-cached generation &middot; no fused kernels, no hidden shapes
     </p>
   </div>

   <div class="attn-figure">
     <img class="only-light" src="_static/attention-head-light.svg"
          alt="A single attention head: Q, K and V projections, scaled scores, masking, column softmax, value mixing.">
     <img class="only-dark" src="_static/attention-head-dark.svg"
          alt="A single attention head: Q, K and V projections, scaled scores, masking, column softmax, value mixing.">
   </div>
   <p class="attn-figure__caption">
     One attention head, end to end — the object <code>AttentionBase</code> implements.
   </p>


Why this exists
---------------

Most transformer code is written for throughput. This one is written for **legibility of
the math**: every module maps to a numbered algorithm in Phuong & Hutter, every array name
carries its shape, and nothing is hidden behind a fused kernel.

.. raw:: html

   <div class="attn-grid">
     <div class="attn-card">
       <span class="attn-card__icon">§</span>
       <h3>Algorithms, named</h3>
       <p>Every class points at a numbered algorithm in the paper, and says so in its
       docstring. Read the paper in one window, the source in the other.</p>
     </div>
     <div class="attn-card">
       <span class="attn-card__icon">⬚</span>
       <h3>Shapes in the names</h3>
       <p><code>Wq_dattnXdx</code>, <code>S_hXlzXlx</code>, <code>Vtilda_doutXlx</code>.
       The suffix <em>is</em> the shape — no guessing, no <code>einsum</code> archaeology.</p>
     </div>
     <div class="attn-card">
       <span class="attn-card__icon">↓</span>
       <h3>Column-major sequences</h3>
       <p>A sequence is a matrix <code>(d, l)</code>: tokens are <strong>columns</strong>,
       reading left to right, exactly as the paper writes it.</p>
     </div>
     <div class="attn-card">
       <span class="attn-card__icon">◩</span>
       <h3>Masks carry logic</h3>
       <p>A mask is a frozen pytree dataclass with an <code>apply()</code> method and an
       inference mode — not a precomputed <code>l × l</code> tensor you have to thread around.</p>
     </div>
     <div class="attn-card">
       <span class="attn-card__icon">⧉</span>
       <h3>Caches are pytrees</h3>
       <p>KV caches are registered dataclasses, so they flow through <code>jit</code>,
       <code>scan</code> and <code>while_loop</code> without any special-casing.</p>
     </div>
     <div class="attn-card">
       <span class="attn-card__icon">⟳</span>
       <h3>Blocks are scanned</h3>
       <p>The <code>L</code> blocks of a stack are built under <code>nnx.vmap</code> and
       applied with <code>nnx.scan</code> — one compiled block, <code>L</code> applications.</p>
     </div>
   </div>


Install
-------

.. code-block:: bash

   pip install git+https://github.com/pushkar5586/attnjax.git

Or, from a local clone, editable and with the dev + docs extras:

.. code-block:: bash

   git clone git@github.com:pushkar5586/attnjax.git
   cd attnjax
   pip install -e ".[dev,docs]"

Requires Python ≥ 3.10, ``jax`` and ``flax``.


.. _quickstart:

Quickstart
----------

A single attention head
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import jax
   from attnjax.core.sa import SelfAttention
   from attnjax.core.mask import CausalSequenceAttentionMask

   attn   = SelfAttention(d_x=16, d_attn=8, d_out=16, jax_prng_key=jax.random.key(0))
   causal = CausalSequenceAttentionMask.init()

   X = jax.random.normal(jax.random.key(1), (16, 12))   # (d_x, l_x) — tokens are columns
   Y = attn(X=X, Mask=causal)                           # (d_out, l_x)

Multi-headed cross-attention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from attnjax.core.mha import MultiHeadedCrossAttention
   from attnjax.core.mask import FullAttentionMask

   mhca = MultiHeadedCrossAttention(
       h=4, d_x=16, d_z=32, d_attn=8, d_mid=8, d_out=16,
       jax_prng_key=jax.random.key(2),
   )

   Z = jax.random.normal(jax.random.key(3), (32, 7))    # (d_z, l_z) context sequence
   Y = mhca(X=X, Z=Z, Mask=FullAttentionMask.init())    # (d_out, l_x)

A GPT-shaped decoder-only transformer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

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

Training
~~~~~~~~

.. code-block:: python

   import optax
   from flax import nnx

   optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
   data      = jax.random.randint(jax.random.key(7), (8, 10), minval=0, maxval=128)

   model, losses_ExN = DTransformer.train(
       model=model, optimizer=optimizer,
       x_tokids_Nxlx=data, Mask=causal, n_epochs=200,
   )

The whole epoch × dataset loop is a nested ``nnx.scan``, so ``train`` compiles once and
returns a ``(n_epochs, N)`` loss matrix.


The algorithm map
-----------------

Each row is one algorithm from the paper and the object that implements it.

.. list-table::
   :header-rows: 1
   :widths: 14 36 50
   :class: attn-map

   * - Algorithm
     - Object
     - Module
   * - 4
     - ``AttentionBase``, ``SelfAttention``, ``CrossAttention``
     - :doc:`attnjax.core.sa <api/attnjax.core.sa>`
   * - 5
     - ``MultiHeadedAttentionBase``, ``MultiHeadedSelfAttention``, ``MultiHeadedCrossAttention``
     - :doc:`attnjax.core.mha <api/attnjax.core.mha>`
   * - 6
     - ``LayerNorm`` (and ``RMSNorm``)
     - :doc:`attnjax.core.layer_norm <api/attnjax.core.layer_norm>`
   * - 8
     - ``EDTransformer`` — the original seq2seq encoder-decoder
     - :doc:`attnjax.transformers.edtransformer <api/attnjax.transformers.edtransformer>`
   * - 9
     - ``ETransformer`` — encoder-only, BERT-shaped
     - :doc:`attnjax.transformers.etransformer <api/attnjax.transformers.etransformer>`
   * - 10
     - ``DTransformer`` — decoder-only, GPT-shaped
     - :doc:`attnjax.transformers.dtransformer <api/attnjax.transformers.dtransformer>`
   * - 11, 13
     - ``EDTransformer.train``, ``DTransformer.train``
     - :doc:`transformers <api/attnjax.transformers>`
   * - 12
     - ``ETransformer.train`` — masked-token training
     - :doc:`attnjax.transformers.etransformer <api/attnjax.transformers.etransformer>`
   * - 14, 15
     - ``DTransformer.infer``, ``EDTransformer.infer`` — KV-cached generation
     - :doc:`transformers <api/attnjax.transformers>`

Supporting cast: :doc:`mask <api/attnjax.core.mask>` (attention masks),
:doc:`tensorbuf <api/attnjax.core.tensorbuf>` and :doc:`kv_cache <api/attnjax.core.kv_cache>`
(the cache machinery), :doc:`types <api/attnjax.core.types>` (shape-documenting aliases), and
:doc:`utils <api/attnjax.utils>` (token sampling, ``jaxassert``).


Where to go next
----------------

.. raw:: html

   <div class="attn-grid attn-grid--two">
     <a class="attn-card" href="design.html">
       <span class="attn-card__icon">◎</span>
       <h3>Design notes</h3>
       <p>The conventions that make the code readable: column-major sequences, the shape
       suffix grammar, masks as values, and how KV caching actually works here.</p>
     </a>
     <a class="attn-card" href="api.html">
       <span class="attn-card__icon">⌘</span>
       <h3>API reference</h3>
       <p>Every module, class and method, with the full argument and shape contracts
       pulled straight from the docstrings.</p>
     </a>
     <a class="attn-card" href="https://github.com/pushkar5586/attnjax">
       <span class="attn-card__icon">⎇</span>
       <h3>Source on GitHub</h3>
       <p>The package, the test scripts, and the roadmap in <code>TODO.md</code>.</p>
     </a>
     <a class="attn-card" href="https://arxiv.org/pdf/2207.09238">
       <span class="attn-card__icon">¶</span>
       <h3>The paper</h3>
       <p><em>Formal Algorithms for Transformers</em> — Phuong &amp; Hutter, 2022. The
       spine this package is built along.</p>
     </a>
   </div>


.. raw:: html

   <hr class="attn-rule">

.. note::

   ``attnjax`` contains **no AI-generated code**. All modules and code are manually designed
   and implemented by the author (i.e., human). AI tooling is used **exclusively for
   documentation**, which may (or may not) have introduced minor inaccuracies. No "vibe
   coding" or autosuggested code has been used anywhere in the codebase.


.. toctree::
   :hidden:
   :caption: Documentation

   design
   api

.. toctree::
   :hidden:
   :caption: Elsewhere

   GitHub repository <https://github.com/pushkar5586/attnjax>
   Formal Algorithms for Transformers <https://arxiv.org/pdf/2207.09238>
