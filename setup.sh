#!/usr/bin/env bash
# Create a local Python virtual environment and install dependencies.
# Requires Python 3.10 or newer (the code uses PEP 604 union syntax).
# Usage:  bash setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PY=""

# Accept a candidate if it exists and reports Python >= 3.10.
check_py() {
  local cand="$1"
  # Resolve a bare name via PATH; accept absolute paths as-is.
  if [[ "$cand" != /* ]]; then
    cand=$(command -v "$cand" 2>/dev/null || true)
  fi
  [ -n "$cand" ] && [ -x "$cand" ] || return 1
  local v
  v=$("$cand" -c 'import sys; print(sys.version_info.major*100+sys.version_info.minor)' 2>/dev/null || echo 0)
  if [ "$v" -ge 310 ]; then
    PY="$cand"
    return 0
  fi
  return 1
}

# 1) Look for version-specific names on PATH.
for name in python3.13 python3.12 python3.11 python3.10 python3; do
  check_py "$name" && break
done

# 2) Fall back to pyenv installations (newest first).
if [ -z "$PY" ] && [ -d "$HOME/.pyenv/versions" ]; then
  for p in $(ls -d "$HOME"/.pyenv/versions/*/bin/python3 2>/dev/null | sort -r); do
    check_py "$p" && break
  done
fi

# 3) Fall back to homebrew-installed versions.
if [ -z "$PY" ]; then
  for p in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 \
           /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 \
           /usr/local/bin/python3.13 /usr/local/bin/python3.12 \
           /usr/local/bin/python3.11 /usr/local/bin/python3.10; do
    check_py "$p" && break
  done
fi

if [ -z "$PY" ]; then
  echo "Error: need Python 3.10+. None found."
  echo "Tried PATH, pyenv (\$HOME/.pyenv/versions/*), and homebrew."
  echo "Install one (e.g.  brew install python@3.11  or  pyenv install 3.11.9) and re-run."
  exit 1
fi

echo "Using $PY ($("$PY" --version))"

# Rebuild the venv if it was made with an older Python.
if [ -d ".venv" ]; then
  VENV_V=$(.venv/bin/python -c 'import sys; print(sys.version_info.major*100+sys.version_info.minor)' 2>/dev/null || echo 0)
  if [ "$VENV_V" -lt 310 ]; then
    echo "Existing .venv is Python < 3.10 — recreating."
    rm -rf .venv
  fi
fi

if [ ! -d ".venv" ]; then
  "$PY" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Run the web app:       python serve.py"
echo "Or the terminal chat:  python chat.py"
