# Add a language to AfriNorm

A new language needs a config file, a data loader and a run script. No new model code, and no
change to the shared training, decoding or scoring code. Ewe was added this way.

## What you need first

An aligned corpus: sentences in your language with their correct diacritics. Clean, correctly
marked text is enough, because your loader can make the undiacritized input by stripping the
marks (`afrinorm.data.mafand_mt` shows how).

## Steps

1. Copy [`configs/languages/TEMPLATE.yaml`](../configs/languages/TEMPLATE.yaml) to
   `configs/languages/<iso_code>.yaml` and fill in `language`, `iso_code`, `script` and
   `source_corpus`.
2. Derive `diacritic_inventory` from your data instead of guessing:
   ```python
   from afrinorm.eval.metrics import diacritic_marks_in_use
   marks = diacritic_marks_in_use([ex.target for ex in your_examples])
   ```
3. Provide a loader with the signature `load_split(lang, split) -> list[AfriADRExample]`
   returning (undiacritized `text`, diacritized `target`) pairs. If your corpus is already clean
   text, [`mafand_mt.py`](../src/afrinorm/data/mafand_mt.py) shows how to strip diacritics to
   make the pairs.
4. **Check that your corpus actually carries diacritics before you spend GPU time.** Bambara and
   Twi looked usable and weren't: their MAFAND-MT text has almost no marks (none in the Bambara
   test set, one in the Twi test set). One line catches this:
   ```python
   marked = sum(bool(diacritic_marks_in_use([ex.target])) for ex in your_examples) / len(your_examples)
   ```
   If most targets carry no mark at all, there is nothing for a model to learn from that corpus.
5. Validate the config: `load_language_config("configs/languages/<iso_code>.yaml")` raises a
   specific `LanguageConfigError` on anything malformed.
6. Write a run script that loads your splits and calls the shared training code.
   [`scripts/train_ext_server.py`](../scripts/train_ext_server.py) does this for Ewe, Bambara and
   Twi. The run scripts do not read the config files yet; that is planned.

## Things to watch

- Sentences longer than 511 bytes are cut at that point in training and decoding. Check how many
  of yours are that long; [`scripts/afriadr_length_audit.py`](../scripts/afriadr_length_audit.py)
  shows how.
- The `afrinorm restore` command and `scripts/train_byt5.py` accept only the five AfriADR codes
  today (`bbj`, `fon`, `ibo`, `wol`, `yor`). For a new language, call the Python functions
  directly, as `scripts/train_ext_server.py` does.
- Why some languages are harder than others, and how to measure it for yours:
  [`COMPLEXITY_PROFILE.md`](../COMPLEXITY_PROFILE.md) and `afrinorm.eval.complexity`.

## Contributing it back

Want the language in the project? See [CONTRIBUTING.md](../CONTRIBUTING.md), or open a
[new-language issue](../.github/ISSUE_TEMPLATE/new_language.md).
