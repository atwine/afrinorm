#!/usr/bin/env bash
# One-time setup of the GPU mailbox runner on kla-ac-gpu-02 (see docs/GPU_RUNNER.md).
#
# Run it yourself, once, logged in to the server as your own account:
#     bash gpu_runner_setup.sh
# It is safe to run again: every step checks what is already done first.
#
# What it does, in order, stopping at the first problem:
#   1. checks git, the training venv, nvidia-smi and cron
#   2. makes an SSH key that can only reach the mailbox repo (you add it on GitHub)
#   3. clones the mailbox and a separate copy of AfriNorm (gpu-approved) under ~/gpu-runner
#   4. writes ~/gpu-runner/config.json
#   5. runs the runner's own tests here on Linux
#   6. adds one cron line (every 5 minutes) and runs a first tick
# It never touches ~/afrinorm, never uses sudo, and never changes GPU 0.
set -euo pipefail

MAILBOX_URL="git@github.com:atwine/afrinorm-gpu-mailbox.git"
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
ok "AfriNorm code comes from $CODE_URL"
if crontab -l >/dev/null 2>&1 || crontab -l 2>&1 | grep -qi "no crontab"; then
  HAVE_CRON=1; ok "cron is available to your account"
else
  HAVE_CRON=0; printf '  NOTE cron is not available; step 6 will start a background loop instead\n'
fi

step "2/6  Mailbox key (can reach the mailbox repo only)"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ ! -f "$KEY" ]; then
  ssh-keygen -q -t ed25519 -N "" -C "kla-ac-gpu-02 afrinorm mailbox" -f "$KEY"
fi
MAILBOX_SSH="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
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

step "3/6  Cloning under $RUNNER"
mkdir -p "$RUNNER"
if [ ! -d "$RUNNER/mailbox/.git" ]; then
  GIT_SSH_COMMAND="$MAILBOX_SSH" git clone -q "$MAILBOX_URL" "$RUNNER/mailbox"
fi
git -C "$RUNNER/mailbox" config core.sshCommand "$MAILBOX_SSH"
git -C "$RUNNER/mailbox" config user.name "kla-ac-gpu-02 runner"
git -C "$RUNNER/mailbox" config user.email "runner@kla-ac-gpu-02.invalid"
ok "mailbox at $RUNNER/mailbox"
if [ ! -d "$RUNNER/code/.git" ]; then
  git clone -q "$CODE_URL" "$RUNNER/code"
  SSH_CMD="$(git -C "$HOME/afrinorm" config --get core.sshCommand || true)"
  if [ -n "$SSH_CMD" ]; then
    git -C "$RUNNER/code" config core.sshCommand "$SSH_CMD"
  fi
fi
git -C "$RUNNER/code" fetch -q origin gpu-approved || fail "branch gpu-approved not found on GitHub yet"
git -C "$RUNNER/code" checkout -q --force --detach FETCH_HEAD
ok "code at $RUNNER/code, gpu-approved $(git -C "$RUNNER/code" rev-parse --short HEAD)"

step "4/6  Writing $RUNNER/config.json"
cat > "$RUNNER/config.json" <<EOF
{
  "mailbox": "$RUNNER/mailbox",
  "code": "$RUNNER/code",
  "work": "$RUNNER/work",
  "python": "$VENV_PY",
  "gpu_index": 1
}
EOF
"$VENV_PY" -c "import json,sys; json.load(open('$RUNNER/config.json'))" && ok "config written"

step "5/6  Runner self-test on this server (Linux)"
if "$VENV_PY" -c "import pytest" 2>/dev/null; then
  (cd "$RUNNER/code" && "$VENV_PY" -m pytest -q -p no:cacheprovider tests/test_gpu_runner.py) \
    || fail "runner tests failed here; send the output above to Claude"
  ok "runner tests pass on Linux"
else
  printf '  NOTE pytest is not in the venv; skipping (the first real job still checks the runner)\n'
fi

step "6/6  Starting the runner"
TICK="$VENV_PY $RUNNER/code/scripts/gpu_runner.py tick $RUNNER/config.json >> $RUNNER/cron.log 2>&1"
if [ "$HAVE_CRON" = 1 ]; then
  { crontab -l 2>/dev/null | grep -v "$CRON_TAG" || true
    echo "*/5 * * * * $TICK $CRON_TAG"; } | crontab -
  ok "cron line installed (every 5 minutes)"
else
  pkill -f "gpu-runner-loop" 2>/dev/null || true
  nohup bash -c "exec -a gpu-runner-loop bash -c 'while true; do $TICK; sleep 300; done'" \
    >/dev/null 2>&1 &
  ok "background loop started (restart this script after a server reboot)"
fi
# First tick in the background, so a long queued job never holds this terminal.
nohup bash -c "$TICK" >/dev/null 2>&1 &
ok "first tick started in the background (log: $RUNNER/cron.log)"
echo
echo "Done. You can log out now; the runner keeps going on its own."
echo "To stop the runner at any time: add a file named STOP to the mailbox repo,"
echo "or remove the cron line with:  crontab -l | grep -v '$CRON_TAG' | crontab -"
