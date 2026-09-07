"""ByT5 fine-tuning for diacritic restoration.

Architecture choice and rationale: see docs/design.html Section 4.1. Byte-level
seq2seq (ByT5) rather than a subword-tokenizer model, because it needs no
language-specific vocabulary (every script, including combining diacritic
marks, is representable as UTF-8 bytes) and it's shown to outperform
massively-multilingual subword models under exactly our data conditions
(a few thousand sentence pairs per language, not billions of tokens).

Default model: google/byt5-small (300M params). ByT5-base is available as an
ablation via `model_name` for languages with more data.
"""

from __future__ import annotations

import shutil
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from afrinorm.data.afriadr import AfriADRExample

DEFAULT_MODEL_NAME = "google/byt5-small"
# bytes (ByT5 is byte-level, so this is also the token budget). 256 was the original
# assumption ("AfriADR sentences are short", see VALIDATION.md) but measuring the real
# tokenized length of every target sentence across all 5 languages found it was too tight:
# yor has 24.2% of targets over 256 tokens (p95=393, p99=533) and fon 18.1% (p99=557) --
# confirmed as the dominant cause of yor's truncated Phase 1 outputs (see
# PHASE1_TRAINING_RESULTS.md). 512 covers the bulk of both distributions without chasing
# the extreme long tail (yor's max is 1649, a rare outlier not worth 3x'ing every sequence
# for). wol/ibo/bbj are already well within 256 at these percentiles and unaffected either way.
DEFAULT_MAX_LENGTH = 512


def load_model_and_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    use_fast: bool = True,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a seq2seq model and its tokenizer. `use_fast` defaults to True (fine for
    ByT5's byte-level, vocabulary-free tokenizer, this project's own default model).

    Set `use_fast=False` for a checkpoint whose fast-tokenizer conversion is broken --
    confirmed on `Davlan/mT5_base_yoruba_adr` (T8c): `transformers`' fast-tokenizer
    loader misidentifies its SentencePiece `spiece.model` as a tiktoken BPE file and
    raises `ValueError: Error parsing line ... in .../spiece.model`. This is an
    external checkpoint's tokenizer-file quirk, not an AfriNorm bug -- `use_fast=False`
    forces the slow, SentencePiece-native path, which mT5 supports directly (needs the
    `sentencepiece` package).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer


def build_dataset(
    examples: list[AfriADRExample],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Dataset:
    """Tokenize (text -> target) pairs into a HuggingFace Dataset ready for
    Seq2SeqTrainer: input_ids/attention_mask from the undiacritized source,
    labels from the diacritized target.
    """
    texts = [ex.text for ex in examples]
    targets = [ex.target for ex in examples]

    model_inputs = tokenizer(
        texts, max_length=max_length, truncation=True, padding=False
    )
    labels = tokenizer(
        text_target=targets, max_length=max_length, truncation=True, padding=False
    )
    model_inputs["labels"] = labels["input_ids"]
    return Dataset.from_dict(model_inputs)


@dataclass
class TrainConfig:
    lang: str
    output_dir: str
    model_name: str = DEFAULT_MODEL_NAME
    max_length: int = DEFAULT_MAX_LENGTH
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    learning_rate: float = 5e-4
    max_train_samples: int | None = None  # cap, for fast smoke runs
    max_eval_samples: int | None = None
    seed: int = 42
    use_fp16: bool = True  # mixed precision -- real speed/memory win on T4's Tensor Cores;
    # auto-disabled below when no CUDA GPU is present (unsupported/no benefit on CPU).


def train_byt5(
    config: TrainConfig,
    train_examples: list[AfriADRExample],
    eval_examples: list[AfriADRExample],
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, Path]:
    """Fine-tune ByT5 on one language's AfriADR train split, evaluating
    (loss only -- the real DER/WDER/etc. eval happens separately via
    afrinorm.eval.metrics on generated text, not during Trainer's loop)
    against the validation split. Returns the trained model, tokenizer, and
    the checkpoint directory Trainer wrote the best model to.
    """
    if config.max_train_samples is not None:
        train_examples = train_examples[: config.max_train_samples]
    if config.max_eval_samples is not None:
        eval_examples = eval_examples[: config.max_eval_samples]

    model, tokenizer = load_model_and_tokenizer(config.model_name)
    train_dataset = build_dataset(train_examples, tokenizer, config.max_length)
    eval_dataset = build_dataset(eval_examples, tokenizer, config.max_length)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    output_dir = Path(config.output_dir) / config.lang
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        learning_rate=config.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        predict_with_generate=True,
        logging_steps=10,
        seed=config.seed,
        fp16=config.use_fp16 and torch.cuda.is_available(),
        report_to=[],  # no wandb/etc -- keep this dependency-free
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return trainer.model, tokenizer, final_dir


def cleanup_intermediate_checkpoints(final_dir: Path) -> list[Path]:
    """Remove Trainer's intermediate `checkpoint-N` saves next to `final_dir`,
    keeping only the final export. `Seq2SeqTrainer`'s own intermediate
    checkpoints (needed during training for `load_best_model_at_end`) are
    redundant with `final_dir` once training finishes and roughly double the
    on-disk footprint per language -- this caused a real Kaggle disk-quota
    exhaustion mid-run once (see CHANGELOG.md): one language's checkpoint
    write got corrupted, another failed outright with "No space left on
    device". Centralized here (code review finding, development..
    feature/phase1-full-training) after this exact cleanup was found
    copy-pasted across 5 separate Kaggle training scripts. Returns the list
    of directories removed, for callers that want to log/print them.
    """
    removed = []
    for sibling in final_dir.parent.glob("checkpoint-*"):
        if sibling.is_dir():
            shutil.rmtree(sibling)
            removed.append(sibling)
    return removed


def _letter_units(text: str) -> list[tuple[str, str]]:
    """Split text into NFD base characters and their following marks.

    Whitespace is normalized to a plain space, matching the eval harness's
    alignment treatment. Leading combining marks have no base character to
    restore and are therefore omitted from a projected result.
    """
    units: list[tuple[str, str]] = []
    base: str | None = None
    marks: list[str] = []
    for char in unicodedata.normalize("NFD", text):
        if unicodedata.combining(char):
            if base is not None:
                marks.append(char)
        else:
            if base is not None:
                units.append((base, "".join(marks)))
            base = " " if char.isspace() else char
            marks = []
    if base is not None:
        units.append((base, "".join(marks)))
    return units


def project_to_skeleton(input_text: str, model_output: str) -> str:
    """Keep predicted diacritics only where their base letters align to input.

    The result is guaranteed to have the input's base-character skeleton: any
    inserted, deleted, or substituted model base character falls back to the
    corresponding undiacritized input character. This implements the audit's
    skeleton-preservation finding in ``docs/design.html`` Section 9: AfriNorm
    restores diacritics, so inference must not silently rewrite base letters.
    It uses the same base-letter ``SequenceMatcher`` alignment as the eval
    harness, but aligns input to prediction because a reference is unavailable
    during real inference.
    """
    input_units = _letter_units(input_text)
    output_units = _letter_units(model_output)
    input_bases = [base for base, _ in input_units]
    output_bases = [base for base, _ in output_units]
    matched_output_indices: dict[int, int] = {}

    for tag, input_start, input_end, output_start, output_end in SequenceMatcher(
        a=input_bases, b=output_bases, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            matched_output_indices.update(
                zip(range(input_start, input_end), range(output_start, output_end), strict=True)
            )

    projected = "".join(
        base + (output_units[matched_output_indices[index]][1] if index in matched_output_indices else "")
        for index, (base, _) in enumerate(input_units)
    )
    return unicodedata.normalize("NFC", projected)


def generate_predictions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 16,
    no_repeat_ngram_size: int = 0,
    enforce_skeleton: bool = True,
) -> list[str]:
    """Run inference: undiacritized text in, restored text out. Used to build
    the (reference, hypothesis) pairs afrinorm.eval.metrics scores.

    `no_repeat_ngram_size` defaults to 0 (disabled). It was set to 3 during Phase
    1 to guard against a real failure mode seen on an undertrained checkpoint
    (Phase 1 smoke test): greedy decoding degenerating into runaway repeated byte
    sequences. But ByT5 operates on UTF-8 *bytes*, not characters -- real text
    legitimately repeats 3-byte sequences constantly (a repeated accented vowel,
    a repeated short word), so this constraint was silently forbidding the
    decoder from producing correct output for the large majority of real
    sentences. Confirmed directly on a real, well-trained checkpoint: removing
    it improved DER 55-82% and CER 58-84% across three languages, and resolved
    truncation that a doubled `max_length` alone could not (`fon`: 50.1% -> 0.4%
    truncated). See `docs/proposed-updates.html` (finding C1) and
    `PHASE1_TRAINING_RESULTS.md` for the full measurement. If a future
    undertrained checkpoint reproduces the original looping failure, prefer
    fixing the training run over re-enabling this at the byte level.

    `enforce_skeleton` defaults to True. Phase 1's decoding audit found that
    model output could change, add, or drop base characters even though every
    language configuration promises skeleton preservation. The n-gram fix
    reduced this failure mode substantially, but did not make it impossible;
    projection is therefore the corrected library default. It may change
    historical predictions with residual skeleton violations. Callers that
    must reproduce a previously published output can explicitly pass False,
    as they do for other historically pinned decoding settings.
    """
    # model.generate() doesn't toggle module training mode itself -- explicit here
    # so dropout stays off regardless of what state the caller's model was left in
    # (code review finding, staging..development).
    model.eval()
    device = next(model.parameters()).device
    predictions: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch, max_length=max_length, truncation=True, padding=True, return_tensors="pt"
        ).to(device)
        output_ids = model.generate(
            **inputs, max_length=max_length, no_repeat_ngram_size=no_repeat_ngram_size
        )
        decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        # NFC-normalize: the decoder's byte-level output has no normalization
        # guarantee, but references are always NFC (afrinorm.data.afriadr.
        # normalize_unicode) -- without this, jiwer's CER/WER (plain string
        # comparison, no normalization of its own) can score a spurious
        # character-level diff between visually-identical text (code review
        # finding, development..feature/phase1-full-training).
        normalized = [unicodedata.normalize("NFC", text) for text in decoded]
        if enforce_skeleton:
            normalized = [
                project_to_skeleton(input_text, model_output)
                for input_text, model_output in zip(batch, normalized, strict=True)
            ]
        predictions.extend(normalized)
    return predictions
