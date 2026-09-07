"""Mechanics tests for the BiLSTM-CRF baseline."""

from __future__ import annotations

import pytest

from afrinorm.baselines.bilstm_crf import (
    BiLSTMCRF,
    build_char_vocab,
    build_label_vocab,
    extract_labeled_sequence,
)
from afrinorm.data.afriadr import AfriADRExample


def test_extract_labeled_sequence_uses_base_positions_and_marks():
    assert extract_labeled_sequence("Sugbon", "Ṣùgbọ́n") == [
        ("S", "̣"),
        ("u", "̀"),
        ("g", ""),
        ("b", ""),
        ("o", "̣́"),
        ("n", ""),
    ]


def test_extract_labeled_sequence_falls_back_on_skeleton_mismatch():
    assert extract_labeled_sequence("Sugbon", "Súkbón") == [
        ("S", ""),
        ("u", "́"),
        ("g", ""),
        ("b", ""),
        ("o", "́"),
        ("n", ""),
    ]


def test_label_vocab_is_deterministic_and_includes_no_mark_label():
    examples = [
        AfriADRExample("ab", "áḅ"),
        AfriADRExample("ac", "ać"),
    ]

    assert build_label_vocab(examples) == {"": 0, "́": 1, "̣": 2}


def test_char_vocab_reserves_padding_and_unknown_ids():
    examples = [AfriADRExample("ba", "ba"), AfriADRExample("c", "c")]

    assert build_char_vocab(examples) == {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}


def test_bilstm_crf_tiny_model_decodes_expected_shape():
    pytest.importorskip("torchcrf")
    model = BiLSTMCRF(vocab_size=8, num_labels=3, embedding_dim=4, hidden_dim=6)
    import torch

    token_ids = torch.tensor([[2, 3, 4]])
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    decoded = model.decode(token_ids, mask)

    assert len(decoded) == 1
    assert len(decoded[0]) == 3
