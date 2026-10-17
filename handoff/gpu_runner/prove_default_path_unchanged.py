"""Show that, without the new flags, both server training scripts write the same results
JSON (elapsed_minutes zeroed, since it is wall-clock) and leave the same checkpoints as
the version before the GPU runner work (ade4186).

Usage: put ade4186's train_3seed_server.py, train_ext_server.py and _server_run_harness.py
in <dir>/old and the current ones in <dir>/new, then run from the repo root:
    PYTHONIOENCODING=utf-8 PYTHONPATH=src python handoff/gpu_runner/prove_default_path_unchanged.py <dir>
"""

import importlib.util
import re
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from afrinorm.data.afriadr import AfriADRExample
from afrinorm.models.byt5 import DEFAULT_MODEL_NAME

BASE = Path(sys.argv[1])
torch.manual_seed(0)
TOKENIZER = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
MODEL = T5ForConditionalGeneration(T5Config(
    vocab_size=TOKENIZER.vocab_size, d_model=16, d_ff=32, num_layers=2, num_decoder_layers=2,
    num_heads=2, d_kv=8, decoder_start_token_id=0)).eval()
EXAMPLES = [AfriADRExample(text="Sugbon", target="Ṣùgbọ́n"),
            AfriADRExample(text="Bawo ni", target="Báwo ni")]


def run(version: str, script: str, argv_tail: list[str]) -> tuple[str, list[str]]:
    folder = BASE / version
    sys.path.insert(0, str(folder))
    sys.modules.pop("_server_run_harness", None)
    spec = importlib.util.spec_from_file_location(f"{version}_{script}", folder / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.pop(0)
    work = Path(tempfile.mkdtemp())

    def train(config, train_examples, val_examples):
        final = Path(config.output_dir) / config.lang / "final"
        final.mkdir(parents=True)
        return MODEL, TOKENIZER, final

    module.train_byt5 = train
    module.load_split = lambda lang, split: list(EXAMPLES)
    out = work / "r.json"
    sys.argv = ["x", "--output", str(out), "--work-dir", str(work / "s"), *argv_tail]
    module.main()
    text = re.sub(r'"elapsed_minutes": [0-9.e-]+', '"elapsed_minutes": 0',
                  out.read_text(encoding="utf-8"))
    leftover = sorted(str(p.relative_to(work)) for p in (work / "s").rglob("final"))
    return text, leftover


for name, tail in [("train_3seed_server", ["--languages", "yor,ibo", "--seeds", "45,46"]),
                   ("train_ext_server", ["--languages", "ewe"])]:
    old, new = run("old", name, tail), run("new", name, tail)
    print(f"{name}: JSON identical={old[0] == new[0]} ({len(old[0])} bytes); "
          f"checkpoints left old={old[1]} new={new[1]}")
    assert old == new, "DEFAULT PATH CHANGED"
print("PROVEN: default (no-flag) output and cleanup unchanged for both scripts")
