import os
device_type = 'cpu'

if device_type == "cpu":
    logical_cores = os.cpu_count()
    n_devices = logical_cores

    os.environ["XLA_FLAGS"] = ("--xla_force_host_platform_device_count=%d" % n_devices)
    import jax
    import jax.extend.backend as jax_backend
    jax.config.update("jax_platforms", "cpu")
else:
    import jax
    import jax.extend.backend as jax_backend
    # In 0.10.0, 'cuda' is the preferred string over 'gpu'
    jax.config.update("jax_platforms", "cuda,cpu")
    

import sys
sys.path.append("/home/pushkar/modeling/attnjax/")

import jax.numpy as jnp
from flax import nnx

from functools import partial

from time import time

from pprint import pprint


from dataclasses import dataclass, replace



def alloc_tensor_buf(
    shape : tuple[int, ...],\
):
    buff = jnp.empty(\
        shape=shape+(10,),\
        dtype=jnp.float32\
    )
    return TensorBuf(buff=buff, curr_ptr=0)


@partial(jax.tree_util.register_dataclass,
            data_fields=['buff', 'curr_ptr'],
            meta_fields=[],
        )
@dataclass(frozen=True)
class TensorBuf:

    buff : jax.Array
    curr_ptr : int

    def add(self, value) -> "TensorBuf":
        #jaxassert(value.shape == self.shape)
        return TensorBuf._update_buff(tensorbuf=self, value=value)

    @staticmethod
    def _update_buff(tensorbuf : "TensorBuf", value) -> "TensorBuf":
        buff = jax.lax.cond(\
            tensorbuf.curr_ptr == tensorbuf.buff.shape[-1],\
            lambda b: jnp.roll(a=b, shift=-1, axis=-1).at[..., -1].set(value),
            lambda b: b.at[..., tensorbuf.curr_ptr].set(value),
            tensorbuf.buff,\
        )
        curr_ptr = jnp.minimum(tensorbuf.curr_ptr+1, tensorbuf.buff.shape[-1])
        return replace(tensorbuf, buff=buff, curr_ptr=curr_ptr)

    def __matmul__(self, other):
        """Left multiplication: self @ other

        ..note::

            When both the left and right operands are TensorBuf objects (e.g., A @ B),
            Python exclusively calls the left operand's __matmul__ method (A.__matmul__(B)).
        
        """
        if isinstance(other, TensorBuf):
            return replace(other, buff=self.buff @ jnp.concatenate([other.buff, jnp.zeros(shape=(self.buff.shape[-1] - other.buff.shape[0],)+other.buff.shape[1:], dtype=other.buff.dtype)], axis=0))
        elif isinstance(other, jnp.ndarray):
            return replace(self, buff=self.buff @ jnp.concatenate([other, jnp.zeros(shape=(self.buff.shape[-1] - other.shape[0],)+other.shape[1:], dtype=other.dtype)], axis=0))
            
        return NotImplemented

    def __rmatmul__(self, other):
        """Right multiplication: other @ self
        
        Python calls __rmatmul__ automatically when the object on the left of the @ operator does not 
        know how to multiply with your custom class (or returns NotImplemented), such as when multiplying
        a NumPy array or list by your custom object on the right.
        """
        if isinstance(other, jnp.ndarray):
            return replace(self, buff=other@self.buff) # but we end up having unnecessary mults.
        
        return NotImplemented

    def __repr__(self):
        return f"CustomMatrix(\n{self.buff}\n)"





shape = (5,4)
tbuf = alloc_tensor_buf(shape=shape)
print("tbuf.buff.shape -> ", tbuf.buff.shape)
tbuf = tbuf.add(value=jax.random.uniform(jax.random.key(0), shape=shape))
tbuf = tbuf.add(value=jax.random.uniform(jax.random.key(1), shape=shape))
tbuf = tbuf.add(value=jax.random.uniform(jax.random.key(2), shape=shape))

C = jnp.arange(3*8).reshape((3,8))

if False:
    for _ in range(10):
        R = tbuf @ C
        print(R.shape)

else:
    def body_fn(carry, inp):
        tbuf, Cold = carry
        tbuf = tbuf.add(value=jax.random.uniform(jax.random.key(2), shape=shape))
        C = jnp.arange(tbuf.buff.shape[0]*8).reshape((tbuf.buff.shape[0],8))
        R = tbuf @ C
        return (tbuf, Cold), (R.buff.shape, R.curr_ptr)
    _, acc = jax.lax.scan(body_fn, init=(tbuf, C), xs=jnp.arange(2))

    jax.block_until_ready(acc)
    print("acc[0] -> ", acc[0])
    print("acc[1] -> ", acc[1])

