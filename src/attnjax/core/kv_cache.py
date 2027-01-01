import jax
import dataclasses
from functools import partial

from abc import ABC, abstractmethod

from typing import Optional
from .types import (\
    Array,\
    Matrix,\
    Tensor,\
)

@partial(jax.tree_util.register_dataclass,
            data_fields=[],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class KVCache(ABC):
    r"""Abstract interface for the KV Caches.
    """

    @staticmethod
    @abstractmethod
    def init(\
            init_buffer_size : int,\
            max_buffer_size : Optional[int] = None,\
            prealloc_cache : Optional[bool] = False,\
            **kwargs,\
        ) -> "KVCache":
        r"""Static method to be used to initialize and return new KV Cache dataclasses.
        """
        raise NotImplementedError

    @abstractmethod
    def is_empty(self, ) -> bool:
        r"""Returns True if the buffer is empty, else False
        """
        raise NotImplementedError

    @abstractmethod
    def add(self, key : Array, value : Array, **kwargs) -> "KVCache":
        r"""Adds a key and a value arrays (of shape of the form: `(n,)`) to the KV cache and returns the 
        updated KV cache dataclass.
        """
        raise NotImplementedError

    @abstractmethod
    def add_batch(self, keys : Matrix, values : Matrix, **kwargs) -> "KVCache":
        r"""Add a batch of keys and a values (of shape of the form: `(n,B)`) (`B` being the batch size) to the KV cache and returns the 
        updated KV cache dataclass.
        """
        raise NotImplementedError

    @abstractmethod
    def get(self, **kwargs) -> tuple[tuple[Tensor, int], tuple[Tensor, int]]:
        r"""Get all the keys and values stored in the KV cache.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self, **kwargs) -> "KVCache":
        r"""Reset the KV cache and return the updated dataclass.
        """
        raise NotImplementedError
##END_CLASS