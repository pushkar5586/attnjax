# TODO

1. **Data buffers** for loading sequences with uneven lengths: While we store them with padding, we also store their start and end offsets in the buffer (holding the actual sequence -- without the padding). We then write the Transformer logic to do its processing over a given `(buffer, start_index, end_index)`.

2. A **better KV Cache design** would have preallocated buffer (of some max size) and maintain a `[start_index, end_index]` pair denoting the valid range in it that contains the cached keys and values to work with. This range is then also passed to `Mask.apply()` (recall our abstraction for Attention Masks) to apply the masking to the appropriate range (i.e., we set everything outside this range to `-1*jnp.inf` in the input attention scores' matrix so that the softmax computes an attention weight of `0` for the values outside the valid range in our KV cache). *Note*: We can't just init the key and value buffers to empty arrays (as it the case right now), but will have to fill them with non-empty values (perhaps `-jnp.inf`?).

3. ~~KV Cache support in `Attention` (in `attnjax/core/sa.py`).~~

4. `infer()` and KV Cache support in `EDTransformer` (in `attnjax/transformers/edtransformer.py`).

5. Read the full code for `DTransformer` and `EDTransformer` to catch logical mistakes.

6. Test the `DTransformer` code (what to compare its output with?).

7. Begin training a `DTransformer` model on simple arithmetic expressions. (No need to have `NanoGPT`.)

8. **Dropout**: Support for dropout in your two Attention blocks and any of the transformer models.


