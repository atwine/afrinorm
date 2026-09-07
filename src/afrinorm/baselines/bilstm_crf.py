"""CPU-friendly BiLSTM-CRF diacritic-restoration baseline.

The baseline tags each NFD base-character unit with the combining-mark string
that should follow it. It deliberately shares ``afrinorm.models.byt5._letter_units``
with the ByT5 pipeline so metrics compare the same units and alignments.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from afrinorm.data.afriadr import LANGUAGES, AfriADRExample, load_split
from afrinorm.eval.metrics import evaluate_all
from afrinorm.models.byt5 import _letter_units

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def extract_labeled_sequence(text: str, target: str) -> list[tuple[str, str]]:
    """Return ``(base_character, combining_marks)`` labels aligned to ``text``.

    Target marks are copied only for equal base-character positions. If a
    training pair has an insertion, deletion, or substitution, the affected
    input position receives the empty label rather than silently assigning a
    target mark to the wrong character. This mirrors the eval harness's
    ``SequenceMatcher(..., autojunk=False)`` alignment.
    """
    from difflib import SequenceMatcher

    input_units = _letter_units(text)
    target_units = _letter_units(target)
    input_bases = [base for base, _ in input_units]
    target_bases = [base for base, _ in target_units]
    target_for_input: dict[int, int] = {}
    for tag, input_start, input_end, target_start, target_end in SequenceMatcher(
        a=input_bases, b=target_bases, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            target_for_input.update(
                zip(range(input_start, input_end), range(target_start, target_end), strict=True)
            )
    return [
        (base, target_units[target_for_input[index]][1] if index in target_for_input else "")
        for index, (base, _) in enumerate(input_units)
    ]


def _iter_examples(examples: Iterable[AfriADRExample]) -> Iterable[AfriADRExample]:
    return examples


def build_label_vocab(examples: Iterable[AfriADRExample]) -> dict[str, int]:
    """Build a deterministic label-to-index map from observed training marks."""
    labels = {
        label
        for example in _iter_examples(examples)
        for _, label in extract_labeled_sequence(example.text, example.target)
    }
    labels.add("")
    return {label: index for index, label in enumerate(["", *sorted(labels - {""})])}


def build_char_vocab(examples: Iterable[AfriADRExample]) -> dict[str, int]:
    """Build a deterministic base-character vocabulary with pad and unknown IDs."""
    chars = {
        base
        for example in _iter_examples(examples)
        for base, _ in _letter_units(example.text)
    }
    return {token: index for index, token in enumerate([PAD_TOKEN, UNK_TOKEN, *sorted(chars)])}


class BiLSTMCRF(nn.Module):
    """Character embedding, bidirectional LSTM, and a linear-chain CRF."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        *,
        pad_idx: int = 0,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        try:
            from torchcrf import CRF
        except ImportError as exc:
            raise ImportError(
                "BiLSTMCRF requires the optional 'baselines' dependency; "
                "install with `pip install -e '.[baselines]'`."
            ) from exc
        if hidden_dim % 2:
            raise ValueError("hidden_dim must be even for a bidirectional LSTM")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_dim, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def emissions(self, token_ids: Tensor) -> Tensor:
        return self.classifier(self.encoder(self.embedding(token_ids))[0])

    def loss(self, token_ids: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
        return -self.crf(self.emissions(token_ids), labels, mask=mask, reduction="mean")

    def decode(self, token_ids: Tensor, mask: Tensor) -> list[list[int]]:
        return self.crf.decode(self.emissions(token_ids), mask=mask)


def _encode_text(text: str, char_vocab: dict[str, int]) -> list[str]:
    return [base for base, _ in _letter_units(text)]


def _tensorize(
    text: str,
    labels: Sequence[str] | None,
    char_vocab: dict[str, int],
    label_vocab: dict[str, int],
) -> tuple[Tensor, Tensor | None, Tensor]:
    bases = _encode_text(text, char_vocab)
    if not bases:
        raise ValueError("BiLSTM-CRF cannot train or predict an empty input line")
    token_ids = torch.tensor(
        [[char_vocab.get(base, char_vocab[UNK_TOKEN]) for base in bases]], dtype=torch.long
    )
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    label_ids = None
    if labels is not None:
        if len(labels) != len(bases):
            raise ValueError("label sequence length must match input base-character length")
        label_ids = torch.tensor([[label_vocab[label] for label in labels]], dtype=torch.long)
    return token_ids, label_ids, mask


def predict_bilstm_crf(
    model: BiLSTMCRF,
    char_vocab: dict[str, int],
    label_vocab: dict[str, int],
    texts: Sequence[str],
) -> list[str]:
    """Decode text lines into NFC-normalized diacritized predictions."""
    inverse_labels = {index: label for label, index in label_vocab.items()}
    predictions: list[str] = []
    model.eval()
    with torch.no_grad():
        for text in texts:
            units = _letter_units(text)
            if not units:
                predictions.append("")
                continue
            token_ids, _, mask = _tensorize(text, None, char_vocab, label_vocab)
            predicted_labels = model.decode(token_ids, mask)[0]
            predictions.append(
                unicodedata.normalize(
                    "NFC",
                    "".join(
                        base + inverse_labels[label_id]
                        for (base, _), label_id in zip(units, predicted_labels, strict=True)
                    ),
                )
            )
    return predictions


@dataclass(frozen=True)
class BiLSTMCRFTrainingResult:
    model: BiLSTMCRF
    char_vocab: dict[str, int]
    label_vocab: dict[str, int]


def train_bilstm_crf(
    lang: str,
    *,
    train_examples: Sequence[AfriADRExample] | None = None,
    validation_examples: Sequence[AfriADRExample] | None = None,
    epochs: int = 8,
    learning_rate: float = 1e-3,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
    seed: int = 42,
) -> BiLSTMCRFTrainingResult:
    """Train the baseline on one AfriADR language using CPU-safe PyTorch ops."""
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown AfriADR language {lang!r}; must be one of {LANGUAGES}")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    random.seed(seed)
    torch.manual_seed(seed)
    train_examples = list(train_examples if train_examples is not None else load_split(lang, "train"))
    if validation_examples is None:
        validation_examples = load_split(lang, "validation")
    char_vocab = build_char_vocab(train_examples)
    label_vocab = build_label_vocab(train_examples)
    model = BiLSTMCRF(
        len(char_vocab), len(label_vocab), embedding_dim=embedding_dim, hidden_dim=hidden_dim
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(epochs):
        random.shuffle(train_examples)
        for example in train_examples:
            labeled = extract_labeled_sequence(example.text, example.target)
            token_ids, label_ids, mask = _tensorize(
                example.text,
                [label for _, label in labeled],
                char_vocab,
                label_vocab,
            )
            optimizer.zero_grad()
            model.loss(token_ids, label_ids, mask).backward()
            optimizer.step()
    return BiLSTMCRFTrainingResult(model, char_vocab, label_vocab)


def evaluate_bilstm_crf(
    result: BiLSTMCRFTrainingResult, test_examples: Sequence[AfriADRExample]
) -> dict[str, float]:
    """Score predictions with the same full metric suite used by ByT5."""
    predictions = predict_bilstm_crf(
        result.model,
        result.char_vocab,
        result.label_vocab,
        [example.text for example in test_examples],
    )
    return evaluate_all([example.target for example in test_examples], predictions)
