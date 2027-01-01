r"""Loss helpers shared by the transformer training procedures.

These exist so that the log-likelihood term common to Algorithms 9, 10 and 8 
is computed in ONE place, in log-space.
"""

import jax
import jax.numpy as jnp

from typing import Optional
from ..core.types import (\
    Array,\
    Matrix,\
)


def masked_logprob_sum(\
    logP_CXl : Matrix,\
    targets_l : Array,\
    mask_l : Optional[Array] = None,\
) -> Array:
    r"""Sum the log-probabilities of the target classes over the selected positions.

    Computes :math:`\sum_{t} [\![ \mathrm{mask}[t] ]\!] \cdot \log P[\mathrm{targets}[t],\, t]`.

    Args:
        logP_CXl:
            (Matrix) a :math:`C \times l` matrix of LOG-probabilities: column `t` is a
            log-probability distribution over the `C` classes at position `t`.

            .. warning::

                This must come from a log-softmax, NOT from ``jnp.log`` applied to a
                softmax. In single precision a softmax output underflows to exactly 0
                once the logits spread past about 90; ``jnp.log`` of that is ``-inf``,
                its gradient is NaN, and the NaN reaches every parameter. A log-softmax
                evaluates :math:`x - \mathrm{logsumexp}(x)` and stays finite for any
                finite logits.

        targets_l:
            (Array) shape `(l,)`, the target class index at each position.

        mask_l:
            (Array) optional boolean array of shape `(l,)`. Positions where it is False
            contribute 0. When None, every position contributes.

    Returns:
        A scalar: the summed log-probability.
    """
    logp_l = logP_CXl[targets_l, jnp.arange(targets_l.shape[0])]
    if mask_l is None:
        return jnp.sum(logp_l)
    ## a single `where` is enough: logP_CXl is finite everywhere, so the branch that is
    ## NOT taken cannot be -inf and therefore cannot produce a NaN cotangent.
    return jnp.sum(jnp.where(mask_l, logp_l, 0.0))

