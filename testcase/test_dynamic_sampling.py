"""Regrouping dead rows must work on the per-micro-batch completion widths TRL (>= 1.20) trims to."""

from types import SimpleNamespace

import torch

from dna_factory.dynamic_sampling import (
    DEAD_KEY,
    DynamicSamplingMixin,
    truncate_if_all_dead,
)

PAD = 9


def _chunk(lengths, dead, first_row, prompt_width=3):
    """One micro-batch, its completions padded to its own longest one. Row r's tokens are all 100 + r."""
    width, n = max(lengths), len(lengths)
    mask = (torch.arange(width)[None] < torch.tensor(lengths)[:, None]).long()
    rows = torch.arange(first_row, first_row + n)[:, None]
    return {
        "prompt_ids": rows.expand(n, prompt_width).clone(),
        "prompt_mask": torch.ones(n, prompt_width, dtype=torch.long),
        "completion_ids": torch.where(mask.bool(), 100 + rows, PAD),
        "completion_mask": mask,
        "sampling_per_token_logps": mask * -1.0 * (rows + 1),
        "sampling_mask": mask[..., None].expand(-1, -1, 4).bool(),
        "old_per_token_logps": None,
        "advantages": rows[:, 0].float(),
        "num_items_in_batch": torch.tensor(42),
        DEAD_KEY: torch.tensor(dead),
    }


def _regroup(chunks, pad_to_multiple_of=None):
    trainer = SimpleNamespace(
        _buffered_inputs=chunks,
        current_gradient_accumulation_steps=len(chunks),
        processing_class=SimpleNamespace(pad_token_id=PAD),
        pad_to_multiple_of=pad_to_multiple_of,
    )
    moved = DynamicSamplingMixin._regroup_dead_rows(trainer)
    return moved, trainer._buffered_inputs


def _rows(chunks):
    """{row: its unpadded tokens and logps}, to compare the content whatever the padding."""
    out = {}
    for c in chunks:
        for i, row in enumerate(c["prompt_ids"][:, 0].tolist()):
            real = c["completion_mask"][i].bool()
            out[row] = (
                c["completion_ids"][i][real].tolist(),
                c["sampling_per_token_logps"][i][real].tolist(),
                c["advantages"][i].item(),
                bool(c[DEAD_KEY][i]),
            )
    return out


def test_regroup_handles_chunks_of_different_widths():
    chunks = [_chunk([2, 3], [True, False], 0), _chunk([5, 8], [True, False], 2)]
    before = _rows(chunks)
    moved, after = _regroup(chunks)
    assert moved
    assert _rows(after) == before
    assert [c[DEAD_KEY].tolist() for c in after] == [[True, True], [False, False]]
    # Each chunk is trimmed to its own longest completion again, padded with the pad token.
    assert [c["completion_ids"].shape[1] for c in after] == [5, 8]
    for c in after:
        assert (c["completion_ids"][c["completion_mask"] == 0] == PAD).all()
        assert c["sampling_mask"].shape[:2] == c["completion_mask"].shape
        assert c["num_items_in_batch"].item() == 42


def test_regroup_keeps_pad_to_multiple_of():
    chunks = [_chunk([2, 3], [True, False], 0), _chunk([5, 8], [True, False], 2)]
    chunks = [
        {
            k: torch.nn.functional.pad(v, (0, 8 - v.shape[1]))
            if k in ("completion_ids", "completion_mask", "sampling_per_token_logps")
            else v
            for k, v in c.items()
            if k != "sampling_mask"
        }
        for c in chunks
    ]
    _, after = _regroup(chunks, pad_to_multiple_of=4)
    assert [c["completion_ids"].shape[1] for c in after] == [8, 8]


def test_truncation_shortens_every_completion_tensor():
    out, did = truncate_if_all_dead(_chunk([6, 7], [True, True], 0))
    assert did
    for key in (
        "completion_ids",
        "completion_mask",
        "sampling_per_token_logps",
        "sampling_mask",
    ):
        assert out[key].shape[1] == 2, key
