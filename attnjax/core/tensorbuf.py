import jax
import jax.numpy as jnp

import dataclasses
from dataclasses import replace as dc_replace
from functools import partial

from ..utils.checks import jaxassert

from typing import Type, Optional
from .types import (\
    Tensor,\
)



def alloc_tensor_buf(
    shape : tuple[int, ...],\
    init_len : int,\
    max_len : int,\
    prealloc : Optional[bool] = True,\
    dtype : Optional[Type] = jnp.float32,\
):
    buff = jnp.empty(\
        shape=shape+(max_len if prealloc else init_len,),\
        dtype=dtype\
    )
    return TensorBuf(shape=shape, max_len=max_len, dtype=dtype, buff=buff, curr_ptr=0, prealloc=prealloc)




@partial(jax.tree_util.register_dataclass,
            data_fields=['buff', 'curr_ptr'],
            meta_fields=['shape', 'max_len', 'dtype', 'prealloc'],
        )
@dataclasses.dataclass(frozen=True)
class TensorBuf:
    r"""Array buffers for KV caches.

    The buffer holds tensors of shape `self.shape`.

    The shape of the member field `self.buff` is `self.shape + (L,)` where `L` is the
    number of tensors currently stored in the buffer.
    """

    shape    : tuple[int, ...]
    max_len  : int
    dtype    : Type
    buff     : Tensor
    curr_ptr : int
    prealloc : bool

    def get(self,) -> Tensor:
        jaxassert(self.curr_ptr > 0)
        return self.buff.at[..., :self.curr_ptr].get()

    def add(self, value : Tensor) -> "TensorBuf":
        jaxassert(value.shape == self.shape)
        if not self.prealloc:
            if self.curr_ptr == self.buff.shape[-1] and self.buff.shape[-1] < self.max_len:
                self = TensorBuf._extend_buff(tensorbuf=self, extend_by=1)

        return TensorBuf._update_buff(tensorbuf=self, value=value)

    def add_batch(self, values : Tensor) -> "TensorBuf":
        jaxassert(values.shape[:-1] == self.shape)
        n_values = values.shape[-1]
        if not self.prealloc:
            for i in range(n_values):
                self = self.add(value=values[..., i])
            return self
        else:
            def body_fn(slf, value):
                return slf.add(value=value), None
            slf, _ = jax.lax.scan(body_fn, init=self, xs=jnp.moveaxis(a=values, source=-1, destination=0))
        return slf

    def is_empty(self, ) -> bool:
        return self.curr_ptr == 0

    def reset(self,) -> "TensorBuf":
        return dc_replace(self, curr_ptr=0)

    @staticmethod
    def _update_buff(tensorbuf : "TensorBuf", value) -> "TensorBuf":
        buff = jax.lax.cond(\
            tensorbuf.curr_ptr == tensorbuf.max_len,\
            lambda b: jnp.roll(a=b, shift=-1, axis=-1).at[..., -1].set(value),
            lambda b: b.at[..., tensorbuf.curr_ptr].set(value),
            tensorbuf.buff,\
        )
        curr_ptr = jnp.minimum(tensorbuf.curr_ptr+1, tensorbuf.max_len)
        return dc_replace(tensorbuf, buff=buff, curr_ptr=curr_ptr)

    @staticmethod
    def _extend_buff(tensorbuf : "TensorBuf", extend_by : int = 1) -> "TensorBuf":
        buff = jnp.concatenate([\
            tensorbuf.buff,\
            jnp.zeros(shape=tensorbuf.shape+(extend_by,), dtype=tensorbuf.dtype)\
        ], axis=-1)
        return dc_replace(tensorbuf, buff=buff)




