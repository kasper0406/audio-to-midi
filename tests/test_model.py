import sys
import types

# Allow importing model/train without the compiled Rust extension installed
if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from model import LocalSelfAttention
from rope import precompute_frequencies


@pytest.mark.parametrize("seq_len,impulse_pos", [
    (250, 100),  # symmetric padding (3, 3)
    (250, 0),    # boundary start
    (250, 249),  # boundary end (previously dropped!)
    (251, 100),  # asymmetric padding (2, 3)
    (256, 100),  # no padding
    (4, 2),      # shorter than window_size=16
])
def test_local_self_attention_preserves_token_alignment(seq_len, impulse_pos):
    """Impulse at position t must peak at position t, not shifted by +pad_left."""
    key = jax.random.PRNGKey(0)
    lsa = LocalSelfAttention(
        context_length=16,
        input_size=8,
        output_size=8,
        num_heads=2,
        head_dim=4,
        compressed_q_size=8,
        compressed_kv_size=8,
        key=key,
    )
    rope = precompute_frequencies(4, 300)

    zeros = jnp.zeros((seq_len, 8))
    impulse = zeros.at[impulse_pos].set(10.0)

    out_zero = lsa(zeros, rope)
    out_impulse = lsa(impulse, rope)

    assert out_impulse.shape == (seq_len, 8)
    assert jnp.all(jnp.isfinite(out_impulse))

    diff = jnp.linalg.norm(out_impulse - out_zero, axis=-1)
    assert int(jnp.argmax(diff)) == impulse_pos
