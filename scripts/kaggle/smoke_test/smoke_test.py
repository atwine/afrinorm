"""AfriNorm Kaggle smoke test.

Proves the whole pipeline works BEFORE any real training code is written:
private dataset attaches correctly, the package installs from it, a GPU is
actually visible, and the package's own code (eval harness + config loader)
runs correctly in this environment against the real language configs.

This deliberately does not train anything yet -- src/afrinorm/models/ is
still an empty stub (see docs/design.html Phase 1). This just validates the
infrastructure, the same "validate before building on it" approach Phase 0
used for the eval harness itself.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    print("=" * 60)
    print("AfriNorm Kaggle smoke test")
    print("=" * 60)

    print("\n[1/4] Locating the afrinorm-code dataset under /kaggle/input ...")
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        print("FAIL: /kaggle/input doesn't exist at all -- no dataset attached to this kernel?")
        sys.exit(1)
    for p in sorted(input_root.rglob("*")):
        print(f"  {p}")
    candidates = [p for p in input_root.rglob("pyproject.toml") if p.parent.name != "src"]
    if not candidates:
        print("FAIL: no pyproject.toml found anywhere under /kaggle/input -- "
              "the afrinorm-code dataset isn't attached correctly. See the tree above.")
        sys.exit(1)
    dataset_dir = candidates[0].parent
    print(f"Found afrinorm code at: {dataset_dir}")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", str(dataset_dir)],
        check=True,
    )
    print("OK: package installed.")

    print("\n[2/4] Checking GPU visibility AND that it actually works ...")
    import torch

    if not torch.cuda.is_available():
        print("FAIL: no CUDA GPU visible. Check kernel-metadata.json has "
              '"enable_gpu": true and the kernel session actually requested a GPU.')
        sys.exit(1)
    device_name = torch.cuda.get_device_name(0)
    print(f"CUDA reports available, device = {device_name}")
    # is_available() alone is not enough -- confirmed the hard way on a P100:
    # it can return True for a GPU whose compute capability the installed
    # PyTorch build no longer supports, while any real op silently fails or
    # errors. Run one real op to prove the GPU is actually usable, not just visible.
    try:
        result = (torch.randn(256, 256, device="cuda") @ torch.randn(256, 256, device="cuda")).sum().item()
        print(f"OK: real CUDA matmul succeeded on {device_name}, result sum = {result:.4f}")
    except Exception as exc:  # noqa: BLE001 -- deliberately broad: any CUDA failure
        # mode here should get the same diagnostic message, not just RuntimeError.
        print(f"FAIL: CUDA reported available but a real op failed on {device_name}: {exc}\n"
              "This exact failure mode happens when the assigned GPU's compute capability "
              "isn't supported by the pre-installed PyTorch build (seen with Tesla P100 / "
              "sm_60 on Kaggle's default image) -- pin machine_shape in kernel-metadata.json "
              'to a supported GPU (e.g. "NvidiaTeslaT4") instead of leaving it to chance.')
        sys.exit(1)

    print("\n[3/4] Running the eval harness against a real example ...")
    from afrinorm.eval.metrics import evaluate_all

    ref = ["Ṣùgbọ́n síbẹ̀síbẹ̀ Màmá ò gbàgbọ́"]
    result = evaluate_all(ref, ref)
    assert result["der"] == 0.0 and result["cer"] == 0.0, f"unexpected result: {result}"
    print(f"OK: evaluate_all on identical text -> {result}")

    print("\n[4/4] Loading a real language config ...")
    from afrinorm.data.config import load_all_language_configs

    configs_dir = dataset_dir / "configs" / "languages"
    configs = load_all_language_configs(configs_dir)
    expected = {"bbj", "fon", "ibo", "wol", "yor"}
    assert set(configs.keys()) == expected, f"expected {expected}, got {set(configs.keys())}"
    print(f"OK: loaded {len(configs)} language configs: {sorted(configs.keys())}")

    print("\n" + "=" * 60)
    print("ALL CHECKS PASSED -- ready for real Phase 1 training code.")
    print("=" * 60)


if __name__ == "__main__":
    main()
