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

import itertools
import shutil
import statistics
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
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
from afrinorm.eval.metrics import compute_cer, compute_der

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
    _cache_all_special_ids(tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer


def _cache_all_special_ids(tokenizer: PreTrainedTokenizerBase) -> None:
    """Work around a real upstream perf bug (confirmed against
    `transformers==5.0.0`'s slow/non-Rust tokenizer path, which is what ByT5
    always uses -- `AutoTokenizer.is_fast` is False for it even with
    `use_fast=True`, no fast implementation exists).

    `convert_ids_to_tokens` checks `self.all_special_ids` INSIDE its per-token
    loop (once per byte position, so up to `max_length` times per example),
    and `all_special_ids` / `added_tokens_encoder` rebuild and sort the
    *entire* added-tokens dict from scratch on every access -- never cached.
    Every `batch_decode(..., skip_special_tokens=True)` call in this file
    goes through this path. Over a real eval set (thousands of examples,
    sequences up to `DEFAULT_MAX_LENGTH`=512 long) this is a genuine
    multiplicative blowup: confirmed via `py-spy dump` showing the process
    stuck for 20+ minutes with two identical stack traces, both inside
    `added_tokens_encoder`, on a real GPU-server training run -- not merely
    slow, effectively non-terminating within any practical budget. The set of
    special ids is fixed once a tokenizer is loaded and never changes
    afterward, so caching it is a pure optimization, not a behavior change.

    Patches this *instance* only (via a private per-instance subclass), not
    `type(tokenizer)` -- code review finding, development..feature/t9-server-
    training: patching the shared class would leak one tokenizer's special
    ids onto every other instance of the same class in the process (e.g. a
    second `load_model_and_tokenizer` call for a different `model_name`,
    such as the ByT5-base ablation this module's docstring says is
    supported), silently corrupting `skip_special_tokens` decoding for
    whichever instance loaded first.
    """
    special_ids = list(tokenizer.all_special_ids)
    instance_cls = type(
        f"_Cached{type(tokenizer).__name__}",
        (type(tokenizer),),
        {"all_special_ids": property(lambda self: special_ids)},
    )
    tokenizer.__class__ = instance_cls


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
    metric_for_best_model: str = "loss"
    # Backward-compatible default: every existing caller (train_all.py,
    # train_yor_fix.py, etc.) that doesn't pass this keeps today's exact
    # behavior (Trainer's own default best-checkpoint selection by eval
    # loss). Set to "cer" or "der" (see _SELECTION_METRIC_FUNCS) to select
    # the best checkpoint by real diacritic-restoration quality instead --
    # T9 / docs/design.html Phase 1.5's "switch metric_for_best_model to a
    # real diacritic metric", motivated by loss and DER sometimes diverging
    # on an imbalanced byte-level vocabulary where most bytes (base letters)
    # are always right and only the diacritic marks are actually hard.
    eval_group_sizes: tuple[int, ...] | None = None
    # For a model trained on several languages at once (scripts/
    # train_joint_server.py): the eval examples are consecutive blocks, one per
    # language, of these sizes, and the selection metric becomes the unweighted
    # mean of the metric over the blocks, so each language counts equally.
    # None (every per-language caller) keeps the single pooled score.


# Selection metrics supported for TrainConfig.metric_for_best_model besides
# the default "loss". Both are lower-is-better, which is why train_byt5 below
# hardcodes greater_is_better=False whenever a non-"loss" metric is used --
# revisit that hardcoding if a higher-is-better metric (e.g. diacritic F1) is
# ever added here.
_SELECTION_METRIC_FUNCS: dict[str, Callable[[list[str], list[str]], float]] = {
    "cer": compute_cer,
    "der": compute_der,
}


def build_compute_metrics(
    tokenizer: PreTrainedTokenizerBase, metric_name: str = "cer",
    group_sizes: tuple[int, ...] | None = None,
) -> Callable[[tuple], dict[str, float]]:
    """Build a `Seq2SeqTrainer`-compatible `compute_metrics` callable that
    scores real generated text -- not just loss -- with
    `afrinorm.eval.metrics`, for model selection by a real diacritic-quality
    metric (T9). `train_byt5` already always sets `predict_with_generate=True`,
    which makes `Seq2SeqTrainer`'s eval loop generate real token sequences
    (not just compute loss); this function decodes those sequences (and the
    eval labels) with `tokenizer` and scores the resulting text.

    Default is CER (task brief's own choice): cheaper than DER's
    `SequenceMatcher`-based alignment to run on every eval pass across many
    epochs x languages x seeds, and the standard proxy this project's own
    cited literature already uses for this purpose. DER is also supported
    (`metric_name="der"`) for a caller that wants the pricier, more direct
    metric instead.

    With `group_sizes`, the eval set is consecutive blocks of those sizes (one
    per language, in order; Trainer evaluates without shuffling), and the
    returned score is the unweighted mean of the metric over the blocks.
    """
    if metric_name not in _SELECTION_METRIC_FUNCS:
        raise ValueError(
            f"Unknown selection metric {metric_name!r}; must be one of "
            f"{sorted(_SELECTION_METRIC_FUNCS)}"
        )
    metric_func = _SELECTION_METRIC_FUNCS[metric_name]

    def compute_metrics(eval_preds: tuple) -> dict[str, float]:
        predictions, labels = eval_preds
        if isinstance(predictions, tuple):
            # Some HF versions return (generated_tokens, ...) from
            # Seq2SeqTrainer's prediction_step when predict_with_generate=True
            # -- the standard pattern HF's own example scripts (e.g.
            # run_translation.py) use to handle this.
            predictions = predictions[0]
        # -100 marks positions padded across batches of differing generated
        # length (Trainer's own cross-batch concat pads predictions with
        # -100, the same sentinel used for labels) -- not a valid token id,
        # so both must be swapped back to pad_token_id before decoding.
        # Confirmed as a real, 100%-reproducible crash on fon's full 1227-
        # example eval set (real generation lengths vary enough across the
        # 154 batches to trigger cross-batch -100 padding every time; tiny
        # smoke-test eval sets never accumulated enough length variance to
        # hit it): ByT5Tokenizer._convert_id_to_token does
        # `chr(index - self.offset)`, and chr() rejects negative arguments
        # with the exact same ValueError as an out-of-range positive one --
        # this was previously misdiagnosed as generation producing a huge
        # garbage id, when it was actually a small negative sentinel value
        # never sanitized for predictions (only ever done for labels, below).
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        # -100 marks label positions the loss ignores (padding beyond each
        # example's real length) -- not a valid token id, so it must be
        # swapped back to pad_token_id before decoding.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        if group_sizes is None:
            return {metric_name: metric_func(decoded_labels, decoded_preds)}
        if sum(group_sizes) != len(decoded_labels):
            raise ValueError(f"eval_group_sizes sum to {sum(group_sizes)}, but the eval set "
                             f"has {len(decoded_labels)} examples")
        bounds = np.cumsum((0, *group_sizes))
        per_group = [metric_func(decoded_labels[a:b], decoded_preds[a:b])
                     for a, b in itertools.pairwise(bounds)]
        return {metric_name: float(np.mean(per_group))}

    return compute_metrics


def train_byt5(
    config: TrainConfig,
    train_examples: list[AfriADRExample],
    eval_examples: list[AfriADRExample],
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, Path]:
    """Fine-tune ByT5 on one language's AfriADR train split, evaluating
    against the validation split. By default (`config.metric_for_best_model
    == "loss"`) evaluation is loss only -- the real DER/WDER/etc. eval
    happens separately via `afrinorm.eval.metrics` on generated text, not
    during Trainer's loop -- matching every existing caller's behavior
    unchanged. Set `config.metric_for_best_model` to `"cer"` or `"der"` to
    select the best checkpoint by real diacritic-restoration quality instead
    (see `build_compute_metrics`). Returns the trained model, tokenizer, and
    the checkpoint directory Trainer wrote the best model to.
    """
    if config.max_train_samples is not None:
        train_examples = train_examples[: config.max_train_samples]
    if config.max_eval_samples is not None:
        if config.eval_group_sizes is not None:
            raise ValueError("max_eval_samples would cut across eval_group_sizes; cap each "
                             "language's eval examples before pooling them instead")
        eval_examples = eval_examples[: config.max_eval_samples]
    if config.eval_group_sizes is not None and config.metric_for_best_model == "loss":
        raise ValueError("eval_group_sizes needs a generated-text selection metric, not loss")

    model, tokenizer = load_model_and_tokenizer(config.model_name)
    train_dataset = build_dataset(train_examples, tokenizer, config.max_length)
    eval_dataset = build_dataset(eval_examples, tokenizer, config.max_length)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    output_dir = Path(config.output_dir) / config.lang
    training_args_kwargs: dict = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "learning_rate": config.learning_rate,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "predict_with_generate": True,
        "logging_steps": 10,
        "seed": config.seed,
        "report_to": [],  # no wandb/etc -- keep this dependency-free
    }
    # bf16 over fp16 when the GPU supports it (Ampere+, e.g. A100 -- not T4,
    # which is why this wasn't an issue on Kaggle before): fp16's narrow
    # exponent range is a well-known source of NaN losses in mixed-precision
    # training, which is exactly what every eval pass on this project's new
    # GPU-server hardware has shown (`'eval_loss': 'nan'` in every run so
    # far) -- and NaN logits can make argmax return a nonsensical huge index
    # during generation, which is what crashed real fon seeds with
    # `ValueError: chr() arg not in range(0x110000)` (a generated id in the
    # millions; the real vocab is only 384). bf16 has fp32's exponent range
    # at the same speed on Ampere+, so this is a real fix for the likely
    # root cause, not a guess -- and it leaves Kaggle's T4 behavior
    # unchanged (bf16 unsupported there, falls back to fp16 exactly as
    # before).
    use_bf16 = config.use_fp16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args_kwargs["bf16"] = use_bf16
    training_args_kwargs["fp16"] = config.use_fp16 and torch.cuda.is_available() and not use_bf16

    # Only wired in when a non-"loss" metric is requested, so a caller that
    # doesn't opt in gets Seq2SeqTrainingArguments exactly as before (no
    # metric_for_best_model/greater_is_better/compute_metrics at all) --
    # regression-safe by construction, not just by convention.
    compute_metrics_fn = None
    if config.metric_for_best_model != "loss":
        training_args_kwargs["metric_for_best_model"] = config.metric_for_best_model
        training_args_kwargs["greater_is_better"] = False
        compute_metrics_fn = build_compute_metrics(
            tokenizer, config.metric_for_best_model, config.eval_group_sizes)
        # Without this, Seq2SeqTrainer's own eval-time generate() call (the
        # one compute_metrics above scores) falls back to the model's tiny
        # default generation length (observed: 21 bytes) instead of
        # config.max_length. Confirmed to matter for real: fon's first T9
        # run selected a checkpoint via CER computed on 21-byte-truncated
        # generations and scored DER=1.0 (zero diacritics restored) despite
        # train_loss=0.0046 -- a checkpoint-selection failure, not a
        # training or fon-specific one, since generate_predictions' own
        # max_length=512 was already correct. bbj's earlier T9 result
        # happened not to expose this (its targets are short enough to
        # mostly survive a 21-byte cap by luck).
        #
        # Scoped to this branch only (code review finding,
        # development..feature/t9-server-training): a "loss"-selection
        # caller's eval-time generate() output is never consumed by
        # anything (no compute_metrics_fn is built for it), so lengthening
        # it from 21 to config.max_length would only add real cost (time,
        # memory -- risking OOM on languages already batch-size-constrained
        # on Kaggle's T4) for zero benefit, for every existing caller of
        # this function that doesn't opt into CER/DER selection
        # (train_all.py, train_smoke.py, the older *_fix.py scripts, etc.).
        training_args_kwargs["generation_max_length"] = config.max_length

    training_args = Seq2SeqTrainingArguments(**training_args_kwargs)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics_fn,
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


def aggregate_seed_results(per_seed_scores: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute mean and standard deviation per metric across N independent
    training runs (different seeds) of the same language (T9). Pure function
    over already-computed score dicts -- no model/training dependency, so
    it's testable without any real training run.

    Uses the SAMPLE standard deviation (dividing by N-1, `statistics.stdev`'s
    convention) rather than the population standard deviation (N): the few
    seeds run for any one language are themselves a sample of the space of
    possible random initializations, not the full population, which is the
    standard, more conservative choice for small N. `std` is reported as
    0.0 for a single-run input (stdev is undefined for N=1) rather than
    raising, since a caller might reasonably aggregate a partial (e.g.
    GPU-quota-interrupted) set of runs.
    """
    if not per_seed_scores:
        raise ValueError("per_seed_scores must contain at least one run's scores")
    metric_names = per_seed_scores[0].keys()
    mismatched = [scores for scores in per_seed_scores if scores.keys() != metric_names]
    if mismatched:
        raise ValueError(
            "All per-seed score dicts must share the same metric keys; "
            f"expected {sorted(metric_names)}, found a mismatch: {sorted(mismatched[0].keys())}"
        )
    aggregated: dict[str, dict[str, float]] = {}
    for metric in metric_names:
        values = [scores[metric] for scores in per_seed_scores]
        aggregated[metric] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return aggregated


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
