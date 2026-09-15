"""One-off: print the exact torch/transformers/accelerate versions Kaggle's
default GPU environment pre-installs, WITHOUT installing afrinorm's own
pyproject.toml -- so this reflects Kaggle's baseline image, matching what
scripts/kaggle/train_3seed/train_3seed.py actually trained bbj against
(that script only pip-installs afrinorm itself, which has no upper-bound
pins, so it inherited whatever Kaggle's image already had).
"""
import torch
import transformers
import accelerate

print(f"torch=={torch.__version__}")
print(f"transformers=={transformers.__version__}")
print(f"accelerate=={accelerate.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
