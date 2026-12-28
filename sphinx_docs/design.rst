.. _design-notes:

Design notes
============

.. raw:: html

   <p class="attn-kicker">Conventions &amp; mechanics</p>

The conventions below are what make the rest of the source readable. They are deliberate,
and they are the same everywhere in the package.


Column-major sequences
----------------------

A sequence is a matrix :math:`(d, l)`: **tokens are columns**, reading left to right. The
embedding dimension is the row index. This is the paper's own convention, and keeping it
means every expression in the source can be checked against the page it came from:

.. math::

   S_{l_z \times l_x} \;=\; \frac{K^{\top} Q}{\sqrt{d_\mathrm{attn}}}
   \qquad
   \tilde{V}_{d_\mathrm{out} \times l_x} \;=\; V \, \mathrm{softmax}(S)

The cost is that you transpose on the way in and out if the rest of your pipeline is
batch-major; the benefit is that nothing in between needs a second reading.


The shape-suffix grammar
------------------------

Every array name ends in its shape, with ``X`` between the axes. The suffix *is* the
shape — there is no separate docstring to trust, and no ``einsum`` string to decode.

.. glossary::

   ``Wq_dattnXdx``
      The query projection: :math:`d_\mathrm{attn} \times d_x`.

   ``S_hXlzXlx``
      Attention scores for all heads: :math:`h \times l_z \times l_x`.

   ``Vtilda_doutXlx``
      The output of an attention map: :math:`d_\mathrm{out} \times l_x`.

   ``buff_K_dattnXlz``
      The cached keys inside a KV cache: :math:`d_\mathrm{attn} \times l_z`.

The dimension names themselves are fixed across the package: ``d_x`` and ``d_z`` for the
primary and context token dimensions, ``d_attn`` for the query/key space, ``d_mid`` for a
single head's output, ``d_out`` for a block's output, ``d_e`` for the residual-stream
width, ``l_x`` and ``l_z`` for sequence lengths, ``h`` for head count, and ``N_v`` for
vocabulary size.


One head, then many
-------------------

.. raw:: html

   <div class="attn-figure">
     <img class="only-light" src="_static/multi-head-attention-light.svg"
          alt="Multi-headed attention: h parallel heads, concatenation along d_mid, output projection W_o.">
     <img class="only-dark" src="_static/multi-head-attention-dark.svg"
          alt="Multi-headed attention: h parallel heads, concatenation along d_mid, output projection W_o.">
   </div>
   <p class="attn-figure__caption">
     Algorithm 5 — <code>h</code> heads in parallel, concatenated to
     <code>d_k = h · d_mid</code>, then projected by <code>W_o</code>.
   </p>

:class:`~attnjax.core.sa.AttentionBase` is the single head of Algorithm 4, and
:class:`~attnjax.core.mha.MultiHeadedAttentionBase` is Algorithm 5 built on the same
arithmetic with a leading head axis and ``jax.vmap`` across it. ``SelfAttention`` /
``MultiHeadedSelfAttention`` and ``CrossAttention`` / ``MultiHeadedCrossAttention`` are
thin subclasses: self-attention passes ``Z = X`` for you, cross-attention keeps the two
sequences distinct.

All four accept an optional ``V`` — a value sequence supplied directly rather than
projected from ``Z`` — which is what you want for retrieval-augmented setups where the
values do not come from the context sequence at all.


Masks carry logic, not matrices
-------------------------------

An :class:`~attnjax.core.mask.AttentionMaskBase` is a frozen, registered pytree dataclass
holding a single ``infer`` flag plus an ``apply()`` method. During training it builds the
:math:`l_z \times l_x` pattern on the fly and sends masked entries to :math:`-\infty`; in
inference mode the incoming score matrix is a single column, so there is nothing left to
mask and ``apply()`` becomes a no-op. One object serves both regimes:

.. code-block:: python

   from attnjax.core.mask import CausalSequenceAttentionMask

   train_mask = CausalSequenceAttentionMask.init()
   infer_mask = train_mask.set_infer_mode(True)

Masks also declare what they *refuse*. ``fail_if_static_Z_not_allowed()`` lets a causal
mask reject a cache built with ``is_Z_static=True``: a frozen context sequence is correct
for a seq2seq encoder, and quietly wrong for autoregressive self-attention. Catching it at
trace time turns a silent numerical bug into an assertion.

Two masks ship today — :class:`~attnjax.core.mask.FullAttentionMask` and
:class:`~attnjax.core.mask.CausalSequenceAttentionMask`. A new one is a subclass with
``init()``, ``apply()`` and ``fail_if_static_Z_not_allowed()``, and nothing else in the
package has to change.


KV caching, as a pytree
-----------------------

Every attention block can mint its own cache:

.. code-block:: python

   cache = mhsa.init_kv_cache(
       init_buffer_size=128,
       max_buffer_size=128,
       prealloc_cache=True,       # fixed-shape buffer => jit-friendly
       is_Z_static=False,         # True when the context never changes (seq2seq encoders)
   )

   Y, cache = mhsa(X=x_col, Mask=infer_mask, kv_cache=cache)

Underneath sits :class:`~attnjax.core.tensorbuf.TensorBuf`, which keeps a ``buff`` of shape
``shape + (max_len,)`` alongside a ``curr_ptr``. Appends write at the pointer; an append
past the end rolls the window by one and writes at the last slot, so a full buffer degrades
to a sliding window instead of failing. ``prealloc=True`` fixes the shape up front, which
is what keeps the whole thing traceable.

Because every cache is a ``jax.tree_util.register_dataclass`` pytree, it threads straight
through ``jax.lax.cond``, ``nnx.scan`` and ``nnx.while_loop``. That is what lets
:meth:`~attnjax.transformers.dtransformer.DTransformer.infer` run an entire generation loop
inside one ``nnx.while_loop``, writing into a pre-allocated token buffer.

The per-block caches nest: ``DecoderKVCache`` wraps one block's attention cache,
``DTransformerKVCache`` wraps the whole stack's, and both are built and reset under
``nnx.vmap`` so the ``L`` stacked blocks share a single batched cache object.


Pre-norm blocks, scanned
------------------------

.. raw:: html

   <div class="attn-figure">
     <img class="only-light" src="_static/layer-norm-light.svg"
          alt="Layer normalisation: centre, scale by the standard deviation, then apply gamma and beta.">
     <img class="only-dark" src="_static/layer-norm-dark.svg"
          alt="Layer normalisation: centre, scale by the standard deviation, then apply gamma and beta.">
   </div>
   <p class="attn-figure__caption">
     Algorithm 6 — <code>LayerNorm</code>, applied down each token column.
   </p>

Each block is pre-norm:

.. code-block:: text

   X → LayerNorm → MHSA → + residual → LayerNorm → MLP → + residual

The ``L`` blocks of a stack are instantiated once under ``nnx.vmap`` over a split PRNG key,
then applied with ``nnx.scan`` carrying the activation — and, in inference mode, the KV
cache — through the stack. One block is compiled; it runs ``L`` times.

.. raw:: html

   <div class="attn-figure">
     <img class="only-light" src="_static/edtransformer-architecture-light.svg"
          alt="Encoder-decoder transformer: encoder stack, decoder stack with cross-attention, unembedding to token probabilities.">
     <img class="only-dark" src="_static/edtransformer-architecture-dark.svg"
          alt="Encoder-decoder transformer: encoder stack, decoder stack with cross-attention, unembedding to token probabilities.">
   </div>
   <p class="attn-figure__caption">
     Algorithm 8 — the encoder-decoder transformer, as
     <code>EDTransformer</code> builds it.
   </p>


Verifying the cached path
-------------------------

The cached and uncached paths must agree. Both ``infer()`` implementations take two private
hooks for exactly that check — ``_test_infer_impl=True`` and ``_test_x_tokids=...`` — which
force a fixed token sequence through the KV-cached path and then compare the resulting
probabilities against a plain teacher-forced ``forward()`` over the same tokens:

.. code-block:: python

   DTransformer.infer(
       transformer=model,
       jax_prng_key=jax.random.key(0),
       prompt_x_tokids=jnp.array([7, 12, 5]),
       l_gen_max=16,
       eos_token_id=1,
       Mask=infer_mask,
       tau=1.0,
       _test_infer_impl=True,
       _test_x_tokids=jnp.arange(8),   # the tokens to force
   )
   # prints:  --->> ALLCLOSE:  True

``jnp.allclose`` between the two is the single most useful invariant when touching cache
code, and it is the first thing to run after any change to
:class:`~attnjax.core.tensorbuf.TensorBuf` or to a mask's inference branch.


Assertions that survive ``jit``
-------------------------------

``attnjax.utils.checks.jaxassert`` is a drop-in assert for traced code: it routes the
failure through ``jax.debug.callback`` inside a ``jax.lax.cond``, so the check runs on
device and still raises a real ``AssertionError`` on the host, with the failing expression
recovered from the caller's source line. It is used for the contracts that would otherwise
only show up as a wrong number — single-column inputs in inference mode, mask/cache
compatibility, buffer sizes.
