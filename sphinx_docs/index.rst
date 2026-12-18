attnjax
=======

Attention and the ilk, implemented from scratch in JAX / flax.nnx — written to keep
full control over both the math and the code.

Install
-------

.. code-block:: bash

   pip install git+https://github.com/pushkar5586/attnjax.git

Quick example
-------------

.. code-block:: python

   import jax.numpy as jnp
   from flax import nnx

   from attnjax.core.attention import AttentionBase

   rngs = nnx.Rngs(params=0)
   attn = AttentionBase(d_x=16, d_z=16, d_attn=8, d_out=16, rngs=rngs)

   X = jnp.ones((16, 4))   # primary sequence: d_x x n tokens
   Y = attn(X, X)          # self-attention

.. toctree::
   :maxdepth: 1
   :caption: Documentation

   api
