# Appendix A and caption drafts, 2026-10-21 (shown in chat for approval; not yet in Word)

Blanks marked [SERVER] and [VLLM] wait for the user's two version readings.

## Appendix A

Before the existing table (new):
**Main setup.** These settings apply to every run on the A100 server: the five AfriADR languages, the joint model, ByT5-base and the final Ewe runs.

Table rows, changed:
- Max sequence length (input and target) | 512 tokens: up to 511 bytes of text plus the end marker
- Checkpoint selection metric | Validation CER on the raw output, before skeleton projection (Section 4.2); for the joint model, the plain average of per-language CER (Section 4.3)

Table rows, new (Decoding after Checkpoint selection; the three software rows around the existing torch row):
- Decoding | Greedy, with `no_repeat_ngram_size=0`, so repeated sequences are allowed; at most 512 tokens
- Python | [SERVER]
- `datasets` / `huggingface_hub` | [SERVER]
- `jiwer` / `sacrebleu` | [SERVER]

After the table (new):
We pinned `torch`, `transformers` and `accelerate` to the versions of our earlier Kaggle runs. The other libraries were installed at their newest releases, and the versions listed were read from the server's environment after the runs.

(Existing wall-clock paragraph unchanged.)

**Earlier setup (Bambara, Twi and the first Ewe run).** Bambara and Twi were trained once, and Ewe was first trained, in our earlier setup on Kaggle (Section 4.2). The table below lists the settings that differed from the main setup. All other settings were the same, including the learning rate, the sequence length and greedy decoding without the repeat setting. Bambara and Twi first ran with batches of 8, ran out of GPU memory and were rerun alone with batches of 4.

| Setting | Earlier setup |
|---|---|
| Hardware | One NVIDIA T4 GPU (16 GB) on Kaggle |
| Batch size | 4 for Bambara and Twi; 8 for the first Ewe run |
| Mixed precision | `fp16`, because the T4 does not support `bf16` |
| Checkpoint selection | Lowest validation loss |
| Seeds | 42 only |
| Libraries | Kaggle's preinstalled versions, recorded on 15 September 2026 as `torch` 2.10.0+cu128, `transformers` 5.0.0 and `accelerate` 1.13.0 |

**BiLSTM-CRF baseline.** The BiLSTM-CRF reads the input one character at a time and assigns each character a label: the diacritic marks to attach to it, or none. The possible labels are the combinations of marks found on a single letter in the training split. Characters not seen in training share one symbol for unknown characters.

| Setting | Value |
|---|---|
| Character embedding size | 64 |
| Encoder | One bidirectional LSTM layer, 64 units in each direction |
| Output layer | A linear layer, then a linear-chain CRF (`pytorch-crf`) |
| Dropout | None |
| Optimizer | Adam, learning rate 1e-3, other options at PyTorch defaults |
| Batch size | One sentence per update; sentence order reshuffled each epoch |
| Epochs | 8 |
| Model kept | The model after the last epoch; the validation split was not used |
| Seeds | 42 to 44 |
| Hardware | A laptop processor (Intel Core i7-12650H), 10 threads, no GPU |
| Software | Python 3.12.6, `torch` 2.7.1+cpu, `pytorch-crf` 0.7.2, `jiwer` 4.0.0, `sacrebleu` 2.6.0 |

Each run took between 18 minutes and 2 hours.

**Large language model baseline.**

| Setting | Value |
|---|---|
| Model | `ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4`, Llama 3.3 70B Instruct compressed to 4-bit numbers |
| Serving | vLLM [VLLM], on our own local server |
| Requests | One sentence per request, with the prompt in Appendix C |
| Sampling options | None set, so the server's defaults applied |
| Output length limit | None set |
| Runs | One |
| Scoring | Output scored as returned, without skeleton projection |

**Published Yorùbá model (calibration).**

| Setting | Value |
|---|---|
| Model | `Davlan/mT5_base_yoruba_adr` |
| Test file | `data/json/test/no_diac/yad_test.json` from the YAD repository: 3,330 sentences with all diacritics removed |
| Decoding | Greedy, without the repeat setting, at most 128 subword tokens |
| Scoring | Output scored as returned, without skeleton projection |
| Hardware | One NVIDIA T4 GPU on Kaggle |

**Data and model versions.** Each repository below last changed before our first download, so every run used the version listed. From MAFAND-MT we used the English–Twi, French–Bambara and French–Ewe files, keeping only the Twi, Bambara and Ewe side of each pair.

| Resource | Repository | Version (commit) | Last changed |
|---|---|---|---|
| AfriADR | Hugging Face, `masakhane/AfriADR` | `d23261cf0a773242679502433d9ec8831d80b65b` | 10 Jan 2025 |
| MAFAND-MT | GitHub, `masakhane-io/lafand-mt` | `9b698bb4223ef005ec1af3323ddcefd3aa4598a4` | 12 Jan 2023 |
| YAD | GitHub, `ajesujoba/YAD` | `8aad326ff6f984a84f4b2a34f526f5ce0c039a0f` | 26 Sep 2025 |
| ByT5-small | Hugging Face, `google/byt5-small` | `68377bdc18a2ffec8a0533fef03b1c513a4dd49d` | 24 Jan 2023 |
| ByT5-base | Hugging Face, `google/byt5-base` | `92d8c008d55cf7c254915bac165171dfe6c20c44` | 24 Jan 2023 |
| Published Yorùbá model | Hugging Face, `Davlan/mT5_base_yoruba_adr` | `9a6c4a7ba523ea0c6f6e5acc67592b454204e384` | 20 Apr 2021 |
| Llama 3.3 70B, 4-bit | Hugging Face, `ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4` | `a3c28ea93c041acfaadb85401ad6493749a5aa04` | 7 Dec 2024 |

## Figure 1 caption (replaces the current one)

Figure 1: How AfriNorm works. Step 1 is the only one written for each language or corpus: a configuration file, a data loader and a run script. Steps 2 to 5 work the same way for every language. The close-ups illustrate each step: part of the Ghomálá’ configuration file, the Unicode form of ọ́, the start of a Yorùbá sentence as bytes, the two ways to train, skeleton projection on one Yorùbá word, and the reported metrics. The projection close-up is a worked example, not model output. Step 6, the public release, has not yet taken place (Section 9.1). Generated by `scripts/make_paper_figures.py` (`paper_figures/figure1_workflow.pdf`).

## Figure 2 caption (replaces the current one; option A)

Figure 2: The configuration file for Ghomálá’ (`configs/languages/bbj.yaml`), with each field explained. Each tile places one of the file’s 10 diacritic marks on the letter o. The file lists six metrics, but the scoring code reports all nine described in Section 4.4, because the training scripts do not yet read these files (Section 3.1). Generated from the file itself by `scripts/make_paper_figures.py` (`paper_figures/figure2_config.pdf`).
