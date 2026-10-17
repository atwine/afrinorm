# Usage: copy the old (ade4186) and new server scripts into <dir>/old and <dir>/new, then
#   PYTHONIOENCODING=utf-8 PYTHONPATH=src python handoff/gpu_runner/prove_default_path_unchanged.py <dir>
"""Run old (ade4186) and new versions of both server scripts on the same stubbed
training and data with NO new flags; compare the results JSON byte for byte
(elapsed_minutes zeroed, since it is wall-clock) and the checkpoint cleanup."""
import importlib.util, json, sys, tempfile, re
from pathlib import Path
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
from afrinorm.data.afriadr import AfriADRExample
from afrinorm.models.byt5 import DEFAULT_MODEL_NAME

BASE = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
import torch; torch.manual_seed(0)
model = T5ForConditionalGeneration(T5Config(vocab_size=tok.vocab_size, d_model=16, d_ff=32,
    num_layers=2, num_decoder_layers=2, num_heads=2, d_kv=8, decoder_start_token_id=0)).eval()
EX = [AfriADRExample(text="Sugbon", target="Ṣùgbọ́n"), AfriADRExample(text="Bawo ni", target="Báwo ni")]

def run(version, script, argv_tail):
    d = BASE / version
    sys.path.insert(0, str(d)); sys.modules.pop("_server_run_harness", None)
    spec = importlib.util.spec_from_file_location(f"{version}_{script}", d / f"{script}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.path.pop(0)
    work = Path(tempfile.mkdtemp())
    def train(cfg, a, b):
        f = Path(cfg.output_dir) / cfg.lang / "final"; f.mkdir(parents=True); return model, tok, f
    m.train_byt5 = train; m.load_split = lambda lang, split: list(EX)
    out = work / "r.json"
    sys.argv = ["x", "--output", str(out), "--work-dir", str(work / "s"), *argv_tail]
    m.main()
    text = re.sub(r'"elapsed_minutes": [0-9.e-]+', '"elapsed_minutes": 0', out.read_text(encoding="utf-8"))
    leftover = sorted(str(p.relative_to(work)) for p in (work / "s").rglob("final"))
    return text, leftover

for script, tail in [("train_3seed_server", ["--languages", "yor,ibo", "--seeds", "45,46"]),
                     ("train_ext_server", ["--languages", "ewe"])]:
    old = run("old", script, tail); new = run("new", script, tail)
    print(f"{script}: JSON identical={old[0] == new[0]} ({len(old[0])} bytes); "
          f"checkpoints left old={old[1]} new={new[1]}")
    assert old == new, "DEFAULT PATH CHANGED"
print("PROVEN: default (no-flag) output and cleanup unchanged for both scripts")
