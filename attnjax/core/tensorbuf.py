import jax
import jax.numpy as jnp

import dataclasses
from dataclasses import replace as dc_replace
from functools import partial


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
    return TensorBuf(shape=shape, max_len=max_len, prealloc=prealloc, dtype=dtype, buff=buff, curr_ptr=0)




@partial(jax.tree_util.register_dataclass,
            data_fields=['shape', 'max_len', 'prealloc', 'dtype', 'buff', 'curr_ptr'],
            meta_fields=[],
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
    prealloc : bool
    dtype    : Type
    buff     : Tensor
    curr_ptr : int

    def get(self,) -> Tensor:
        assert(self.curr_ptr > 0)
        return self.buff[..., :self.curr_ptr]

    def add(self, value : Tensor) -> "TensorBuf":
        assert(value.shape == self.shape)

        buff = self.buff
        if not self.prealloc\
            and self.curr_ptr == buff.shape[-1]\
            and buff.shape[-1] < self.max_len:
            buff = jnp.concatenate([\
                buff,\
                jnp.zeros(shape=self.shape+(1,), dtype=self.dtype)\
            ], axis=-1)

        buff = TensorBuf._update_buff(\
            buff=buff, curr_ptr=self.curr_ptr,\
            value=value, max_len=self.max_len\
        )
        curr_ptr = jnp.minimum(self.curr_ptr+1, self.max_len)
        return dc_replace(self, buff=buff, curr_ptr=curr_ptr)

    def add_batch(self, values : Tensor) -> "TensorBuf":
        assert(values.shape[:-1] == self.shape)
        n_values = values.shape[-1]
        for i in range(n_values):
            self = self.add(value=values[..., i])
        return self

    def is_empty(self, ) -> bool:
        return self.curr_ptr == 0

    def reset(self,) -> "TensorBuf":
        return dc_replace(self, curr_ptr=0)

    @staticmethod
    def _update_buff(buff, curr_ptr, value, max_len):
        return jax.lax.cond(\
            curr_ptr == max_len,\
            lambda b: jnp.roll(a=b, shift=-1, axis=-1).at[..., -1].set(value),
            lambda b: b.at[..., curr_ptr].set(value),
            buff,\
        )




