#!/usr/bin/env bash
# One-time setup of the GPU mailbox runner on kla-ac-gpu-02 (see docs/GPU_RUNNER.md).
#
# Run it yourself, once, logged in to the server as your own account, from the runner's
# copy of the code (docs/GPU_RUNNER.md gives the two lines that create that copy):
#     bash ~/gpu-runner/code/scripts/gpu_runner_setup.sh
# It is safe to run again: every step checks what is already done first.
#
# What it does, in order, stopping at the first problem:
#   1. checks git, the training venv, nvidia-smi and cron
#   2. checks GitHub's host key against its published fingerprint
#   3. makes an SSH key that can only reach the mailbox repo (Claude adds it on GitHub)
#   4. clones the mailbox (symlinks off) and checks out gpu-approved under ~/gpu-runner
#   5. writes ~/gpu-runner/config.json and runs the runner's own tests here on Linux
#   6. adds one cron line (every 5 minutes) and starts a first tick in the background
# It only reads ~/afrinorm (its GitHub address and SSH setting), never uses sudo, and
# never touches GPU 0.
set -euo pipefail

MAILBOX_URL="git@github.com:atwine/afrinorm-gpu-mailbox.git"
# GitHub's published ED25519 host key fingerprint (docs.github.com, "GitHub's SSH key
# fingerprints"). A different answer means we are not talking to GitHub.
GITHUB_ED25519_FP="SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU"
RUNNER="$HOME/gpu-runner"
VENV_PY="$HOME/afrinorm-venv/bin/python"
KEY="$HOME/.ssh/afrinorm_mailbox"
CRON_TAG="# afrinorm-gpu-runner"

ok()   { printf '  \033[32mOK\033[0m   %s\n' "$*"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$*"; exit 1; }
step() { printf '\n\033[1m%s\033[0m\n' "$*"; }

step "1/6  Checking the server"
command -v git >/dev/null || fail "git is not installed"
ok "git $(git --version | awk '{print $3}')"
[ -x "$VENV_PY" ] || fail "training venv not found at $VENV_PY"
ok "venv python $("$VENV_PY" -c 'import sys; print(sys.version.split()[0])')"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found"
ok "nvidia-smi present"
[ -d "$HOME/afrinorm/.git" ] || fail "~/afrinorm clone not found (needed for its GitHub address)"
CODE_URL="$(git -C "$HOME/afrinorm" remote get-url origin)"
CODE_SSH="$(git -C "$HOME/afrinorm" config --get core.sshCommand || true)"
ok "AfriNorm code comes from $CODE_URL"
# `crontab -l` exits 1 with "no crontab for <user>" when the account simply has no jobs
# yet. Capture its answer instead of piping it: under pipefail that exit code used to fail
# the check even though cron was fine (2026-10-17, first run on kla-ac-gpu-02).
if CRON_OUT="$(crontab -l 2>&1)" || printf '%s' "$CRON_OUT" | grep -qi "no crontab"; then
  ok "cron is available to your account"
else
  fail "cron is not available to your account ($CRON_OUT); send this message to Claude"
fi
if systemctl is-active --quiet crond 2>/dev/null || systemctl is-active --quiet cron 2>/dev/null; then
  ok "the cron service is running"
else
  printf '  NOTE could not confirm the cron service is running; Claude checks the first ticks\n'
fi

step "2/6  GitHub's identity"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if ssh-keygen -F github.com >/dev/null 2>&1; then
  ok "github.com is already in ~/.ssh/known_hosts"
else
  SCAN="$(mktemp)"
  ssh-keyscan -t ed25519 github.com 2>/dev/null > "$SCAN"
  FP="$(ssh-keygen -lf "$SCAN" | awk '{print $2}')"
  [ "$FP" = "$GITHUB_ED25519_FP" ] || { rm -f "$SCAN"; fail "github.com answered with key $FP, not GitHub's published $GITHUB_ED25519_FP"; }
  cat "$SCAN" >> "$HOME/.ssh/known_hosts" && rm -f "$SCAN"
  ok "github.com host key matches GitHub's published fingerprint; added to known_hosts"
fi

step "3/6  Mailbox key (can reach the mailbox repo only)"
if [ ! -f "$KEY" ]; then
  ssh-keygen -q -t ed25519 -N "" -C "kla-ac-gpu-02 afrinorm mailbox" -f "$KEY"
fi
chmod 600 "$KEY"
MAILBOX_SSH="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes"
if GIT_SSH_COMMAND="$MAILBOX_SSH" git ls-remote "$MAILBOX_URL" >/dev/null 2>&1; then
  ok "mailbox key already works"
else
  echo
  echo "  Copy the line below and send it to Claude in chat (it is a PUBLIC key, safe to share)."
  echo "  Claude adds it to the mailbox repo as a deploy key with write access."
  echo
  echo "  $(cat "$KEY.pub")"
  echo
  read -r -p "  Press Enter once Claude says the key is added... " _
  GIT_SSH_COMMAND="$MAILBOX_SSH" git ls-remote "$MAILBOX_URL" >/dev/null \
    || fail "GitHub still refuses the mailbox key; check it was added with write access"
  ok "mailbox key works"
fi

step "4/6  Cloning under $RUNNER"
mkdir -p "$RUNNER"
if [ ! -d "$RUNNER/mailbox/.git" ]; then
  # core.symlinks=false: a symlink committed to the mailbox is checked out as a plain text
  # file, so it can never point the runner at a file outside the mailbox.
  GIT_SSH_COMMAND="$MAILBOX_SSH" git clone -q -c core.symlinks=false "$MAILBOX_URL" \
    "$RUNNER/mailbox"
fi
git -C "$RUNNER/mailbox" config core.symlinks false
git -C "$RUNNER/mailbox" config core.sshCommand "$MAILBOX_SSH"
git -C "$RUNNER/mailbox" config user.name "kla-ac-gpu-02 runner"
git -C "$RUNNER/mailbox" config user.email "runner@kla-ac-gpu-02.invalid"
[ -z "$(find "$RUNNER/mailbox" -path "$RUNNER/mailbox/.git" -prune -o -type l -print)" ] \
  || fail "the mailbox contains symlinks; send this message to Claude"
ok "mailbox at $RUNNER/mailbox (no symlinks)"
if [ ! -d "$RUNNER/code/.git" ]; then
  GIT_SSH_COMMAND="${CODE_SSH:-ssh}" git clone -q "$CODE_URL" "$RUNNER/code"
fi
if [ -n "$CODE_SSH" ]; then
  git -C "$RUNNER/code" config core.sshCommand "$CODE_SSH"
fi
# Full ref names: a tag called gpu-approved must never stand in for the approved branch.
git -C "$RUNNER/code" fetch -q --no-tags origin \
  "+refs/heads/gpu-approved:refs/remotes/origin/gpu-approved" \
  || fail "branch gpu-approved not found on GitHub yet"
git -C "$RUNNER/code" checkout -q --force --detach refs/remotes/origin/gpu-approved
if git config --global --get-regexp '^filter\.' >/dev/null 2>&1; then
  printf '  NOTE global git filters are configured; the runner sets GIT_LFS_SKIP_SMUDGE=1 anyway\n'
fi
ok "code at $RUNNER/code, gpu-approved $(git -C "$RUNNER/code" rev-parse --short HEAD)"

step "5/6  Config and self-test"
"$VENV_PY" - "$RUNNER" "$VENV_PY" <<'PY'
import json, sys
runner, python = sys.argv[1], sys.argv[2]
config = {"mailbox": f"{runner}/mailbox", "code": f"{runner}/code", "work": f"{runner}/work",
          "python": python, "gpu_index": 1}
with open(f"{runner}/config.json", "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
PY
ok "config written to $RUNNER/config.json (GPU 1)"
if "$VENV_PY" -c "import pytest" 2>/dev/null; then
  (cd "$RUNNER/code" && "$VENV_PY" -m pytest -q -p no:cacheprovider tests/test_gpu_runner.py) \
    || fail "runner tests failed here; send the output above to Claude"
  ok "runner tests pass on Linux (including the symlink and lock tests)"
else
  printf '  NOTE pytest is not in the venv; skipping (the first real job still checks the runner)\n'
fi

step "6/6  Starting the runner"
TICK="$(printf '%q ' "$VENV_PY" "$RUNNER/code/scripts/gpu_runner.py" tick "$RUNNER/config.json")"
TICK="$TICK>> $(printf '%q' "$RUNNER/cron.log") 2>&1"
{ crontab -l 2>/dev/null | grep -v "$CRON_TAG" || true
  echo "*/5 * * * * $TICK $CRON_TAG"; } | crontab -
ok "cron line installed (every 5 minutes)"
# First tick in the background, so a long queued job never holds this terminal.
nohup bash -c "$TICK" >/dev/null 2>&1 &
ok "first tick started in the background (log: $RUNNER/cron.log)"
echo
echo "Done. You can log out now; the runner keeps going on its own."
echo "To stop the runner at any time: add a file named STOP to the mailbox repo,"
echo "or remove the cron line with:  crontab -l | grep -v '$CRON_TAG' | crontab -"
