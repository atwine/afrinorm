# Security scans: setup and first results, 2026-10-15

Set up with the `security-scans` skill by Claude (Claude Code). Nothing was pushed, at the
user's request, so the CI workflow has not run on GitHub yet. Every scanner was run locally
instead; results below.

## What now runs, and when

| Scanner | Catches | Runs |
|---|---|---|
| gitleaks | API keys, tokens, passwords, private keys | Every `git commit` on this machine (pre-commit hook), and every push in CI over the whole history |
| pip-audit | Python libraries with published security holes | Every push and every Monday in CI, over each `*requirements*.txt` file |
| Semgrep | Risky code patterns (injection, unsafe deserialisation, weak crypto) | Every push in CI |

npm audit was left out: the project has no JavaScript.

Files: `.pre-commit-config.yaml` (gitleaks v8.30.1) and `.github/workflows/security-scans.yml`
(jobs `secrets`, `python-deps`, `code`; pinned action SHAs and tool versions kept from the
template). The hook is installed at `.git/hooks/pre-commit`.

A hook can be skipped with `git commit --no-verify`. That is why CI scans again on every push.

## First-run results

### gitleaks: clean

- Current tracked files: no findings.
- Whole history, all branches (`gitleaks git --log-opts=--all`, run locally since CI has not
  run): 169 commits scanned, no findings. That covers every non-merge commit with content.
- The local `.env` file is gitignored and has never been committed.
- Hook proof: staging a file with a fake `ghp_` token was refused with a `github-pat` finding.
  The test file was deleted; no commit was made.

### Semgrep: 1 finding, a false alarm, suppressed

Run locally in Docker with the same image as CI (`semgrep/semgrep:1.179.0`, `p/default`) over
a `git archive` export of the tracked files, so the result matches what CI will see.

- `dynamic-urllib-use-detected` at `src/afrinorm/data/mafand_mt.py`, the `urlretrieve` call in
  `download_split`. **False alarm.** The URL is the fixed `https://raw.githubusercontent.com/...`
  `REPO_URL` plus `lang` and `split`, and `_validate` rejects any value outside the fixed
  `LANGUAGE_PAIRS` and `SPLITS` lists before the call. Outside input cannot change the scheme or
  host. Suppressed with `# nosemgrep:` on that line and a one-line reason above it.
- After the suppression, `semgrep scan --config p/default --error` exits 0.
- Three "partial parsing" warnings on `docs/*.html` files (the parser trips on `>` and `&` in
  prose). Harmless, and they do not fail the scan.

### pip-audit: findings in both pins files, plus one CI problem

**`requirements-kaggle.txt`: 49 known holes.** torch 2.2.0 (20), transformers 4.40.0 (26),
accelerate 0.26.0 (1), datasets 2.19.0 (1), sentencepiece 0.2.0 (1). This file pins the
*minimum* versions from `pyproject.toml` and its own header says it is not what Kaggle actually
ran, so it is a stale floor rather than a real environment.

**`scripts/server_requirements_pin.txt`: 9 known holes** in the versions the GPU server uses
(audited without the `+cu128` tag; same code):

| Package | Hole | Fixed in | Needs |
|---|---|---|---|
| transformers 5.0.0 | CVE-2026-4372: remote code execution from a crafted `config.json` | 5.3.0 | Loading an attacker's model repo |
| transformers 5.0.0 | CVE-2026-5241: code execution via the LightGlue model path | none yet | Loading an attacker's LightGlue model |
| transformers 5.0.0 | CVE-2026-9856: file write via `chat_template` in `save_pretrained` | 5.10.0 | Loading an attacker's tokenizer |
| transformers 5.0.0 | CVE-2026-80047: remote file written before the `trust_remote_code` check in `load_custom_generate` | none yet | Calling `load_custom_generate` |
| torch 2.10.0 | CVE-2025-3000: memory corruption in `torch.jit.script` | 2.13.0 | Local access |
| torch 2.10.0 | CVE-2026-4538: deserialisation in the pt2 loader | none yet | Local access, crafted file |
| accelerate 1.13.0 | CVE-2026-69112: path traversal in `load_checkpoint_in_model` | none yet | Loading an attacker's sharded checkpoint |

(9 counting duplicate IDs; 7 distinct holes.)

**The local `.venv`: 1 remaining hole after fixes.** The venv is newer than both pins files
(transformers 5.16.1, datasets 5.0.1, sentencepiece 0.2.2 already contain those fixes). The
first audit found 9 holes in 4 packages. Fixed in the local venv only (not tracked by git):
urllib3 2.7.0 to 2.8.0, multidict 6.7.1 to 6.9.1, setuptools 78.1.0 to 84.0.0. `pip check`
clean, all 168 tests pass afterwards. Remaining: accelerate 1.14.0 (CVE-2026-69112, no fix
released yet). Local torch 2.7.1+cpu could not be audited directly because of its `+cpu` tag;
the same version without the tag has 9 holes, mostly crashes in specific operations (`ctc_loss`,
`lstm_cell`, `nan_to_num`) plus one `weights_only` unpickler bypass fixed in 2.10.0.

**How exposed is this project?** Every serious hole above needs an attacker-supplied model,
tokenizer, checkpoint or config. The code loads only `google/byt5-small`, its own trained
checkpoints, and one third-party model, `Davlan/mT5_base_yoruba_adr` (the YAD calibration, from
a known Masakhane researcher). It never sets `trust_remote_code`, and never calls
`load_custom_generate`, `torch.jit.script`, `torch.load`, or accelerate's checkpoint loaders
directly. The real exposure is the CLI: `afrinorm restore --checkpoint` accepts any Hugging Face
model name, so a user who points it at an untrusted repo while on transformers below 5.3 is open
to CVE-2026-4372.

## Waiting on the user

1. **Upgrade the pinned torch/transformers?** The fixes need torch 2.13 and transformers 5.10 or
   later. But `scripts/server_requirements_pin.txt` exists because newer releases (torch 2.14,
   transformers 5.17) broke generation and silently dropped weights on checkpoint reload in
   September. Upgrading means re-testing on the GPU server and possibly re-checking paper
   results. Not done.

2. **The CI `python-deps` job will fail on every push as configured.** Two separate reasons:
   - `scripts/server_requirements_pin.txt` pins CUDA builds (`torch==2.10.0+cu128`) that exist
     only on PyTorch's own package index. pip-audit looks only at PyPI, cannot find them, and
     errors out. `--no-deps` does not avoid this.
   - `requirements-kaggle.txt` has 49 real (if low-exposure) holes, so it fails on content.

   Options, each with a cost:
   - **Leave it failing** until the pins are upgraded. Honest, but a permanently red check
     trains everyone to ignore it.
   - **Point pip-audit at PyTorch's index for the server pins** (`--index-url
     https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple`). Audits
     the real file, but CI must download multi-GB CUDA wheels to resolve it and may hit the
     15-minute timeout.
   - **Audit the server pins without the `+cu128` tag** (strip it in CI, then
     `--disable-pip --no-deps`). Fast and checks the right versions, but skips transitive
     dependencies.
   - **Retire or relabel `requirements-kaggle.txt`** (rename so the `*requirements*.txt` glob
     skips it, or delete it). It documents a floor that never ran; `docs/DEVELOPMENT.md` already
     calls it that.
   - **Also audit what users actually install** (`pip-audit .`, the `pyproject.toml`
     dependencies at their newest allowed versions), which neither pins file covers today.

   **Update 2026-10-20 (branch `fix/pip-audit-no-install`):** the job now takes the third
   option. It runs `pip-audit --strict --disable-pip --no-deps` on each file, so nothing is
   installed, and it removes local version labels (`+cu128`) first, so torch 2.10.0 itself is
   audited. `--strict` fails the job if any package is skipped; the cost is that a skip stops
   that file's audit, so its other advisories are not listed until the skip is fixed. The
   install errors are gone.
   The job still fails, but now only on real advisories: 49 distinct in
   `requirements-kaggle.txt` and the same 7 as above in the server pins. Whether to upgrade
   the pins, retire the Kaggle file, or accept named advisories is still the user's call.

3. **Parked T13 worktree.** Git hooks are shared across worktrees. The branch
   `agent/codex/t11-bam-twi-better-data-source` predates `.pre-commit-config.yaml`, so commits
   in that worktree are now refused ("`.pre-commit-config.yaml` is not a file") until the branch
   picks up the file from `development`, or the commit runs with `PRE_COMMIT_ALLOW_NO_CONFIG=1`.
   New worktrees branched from `development` are not affected.

## Re-running these checks

```bash
python -m pre_commit run gitleaks --all-files
python -m pip_audit --path .venv/Lib/site-packages
# The pins files, as CI audits them (same sed as the workflow; the copy goes outside the repo):
for f in requirements-kaggle.txt scripts/server_requirements_pin.txt; do
  stripped=$(mktemp)
  sed -E 's/(==[^[:space:];#+]+)\+[A-Za-z0-9._-]+/\1/' "$f" > "$stripped"
  python -m pip_audit --strict --disable-pip --no-deps -r "$stripped"
done
git archive HEAD | tar -x -C <empty dir>   # then mount that dir:
docker run --rm -v "<dir>:/src:ro" -w /src semgrep/semgrep:1.179.0 \
  semgrep scan --config p/default --error --metrics off
```

Run Semgrep on a `git archive` export, not the repo folder: in the repo folder it crawls the
ignored `.venv` and takes over ten minutes.
