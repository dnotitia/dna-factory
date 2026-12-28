"""transformers' Qwen4Exp QSA indexer must stay usable under ZeRO-3 without a patch."""

from types import SimpleNamespace

import pytest
import torch

m = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")


def test_k_layernorm_called_once_per_forward_whatever_the_length():
    # Under ZeRO-3 each module call gathers parameters, so a data-dependent number of calls deadlocks the ranks.
    # transformers < 5.27 called it once per query token.
    config = SimpleNamespace(
        hidden_size=64,
        rms_norm_eps=1e-6,
        indexer_n_heads=16,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
    )
    indexer = m.Qwen4ExpTextQSAIndexer(config, layer_idx=0)
    calls = []
    indexer.k_layernorm.register_forward_hook(lambda *_: calls.append(1))
    for seq_length in (3, 40, 129):
        calls.clear()
        hidden = torch.randn(2, seq_length, 64)
        rope = (torch.ones(1, seq_length, 8), torch.zeros(1, seq_length, 8))
        # Cumulative valid-token counts, as create_compression_mask builds them.
        counts = torch.arange(seq_length + 1).expand(2, -1).contiguous()
        with torch.no_grad():
            indexer(hidden, rope, counts)
        assert len(calls) == 1
