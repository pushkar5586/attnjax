import jax
import dataclasses
from functools import partial

from abc import ABC, abstractmethod

from typing import Optional
from .types import (\
    Vector,\
    Tensor,\
)

@partial(jax.tree_util.register_dataclass,
            data_fields=['max_buffer_size', 'prealloc_cache'],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class KVCache(ABC):
    r"""
    """

    max_buffer_size : int
    prealloc_cache  : bool

    @abstractmethod
    def __init__(self,\
            init_buffer_size : int,\
            max_buffer_size : Optional[int] = None,\
            prealloc_cache : Optional[bool] = False,\
            **kwargs,\
        ):
        r"""
        """

        self.max_buffer_size = max_buffer_size
        self.prealloc_cache = prealloc_cache

        raise NotImplementedError

    @abstractmethod
    def is_empty(self, ) -> bool:
        r"""
        """
        raise NotImplementedError

    @abstractmethod
    def add(self, key : Vector, value : Vector, **kwargs) -> "KVCache":
        r"""
        """
        raise NotImplementedError

    @abstractmethod
    def get(self, **kwargs) -> tuple[Tensor, Tensor]:
        r"""
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self, **kwargs) -> "KVCache":
        r"""
        """
        raise NotImplementedError
##END_CLASS