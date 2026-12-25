
import os
logical_cores = os.cpu_count()
n_devices = logical_cores
os.environ["XLA_FLAGS"] = ("--xla_force_host_platform_device_count=%d" % n_devices)

import jax
import jax.extend.backend as jax_backend

jax.config.update("jax_platforms", "cpu")

import sys
sys.path.append("/home/pushkar/modeling/attnjax/")

import jax.numpy as jnp

from attnjax.core.tensorbuf import alloc_tensor_buf
from pprint import pprint

tbuf = alloc_tensor_buf(
    shape=(2,5), init_len=5, max_len=10, prealloc=False, dtype=jnp.float32
)

print("tbuf.buff.shape -> ", tbuf.buff.shape)
pprint(tbuf)


#tbuf = tbuf.add( value=jnp.arange(10).reshape((2,5)) )
#pprint(tbuf)

tbuf = tbuf.add_batch(values=jnp.arange(50).reshape((2,5,5)))

pprint(tbuf)

tbuf = tbuf.add_batch(values=jnp.arange(50).reshape((2,5,5)))

pprint(tbuf)

tbuf = tbuf.add(value=jax.random.normal(jax.random.key(0), shape=(2,5)))

pprint(tbuf)
pprint(tbuf.buff[...,-1])

tbuf = tbuf.reset()


#tbuf = tbuf.add(value=jax.random.normal(jax.random.key(0), shape=(2,5)))

pprint(tbuf.get())

