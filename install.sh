#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${UNSPOOL_REPO:-}"
PACKAGE_NAME="unspool-cli"
BIN_DIR="${HOME}/.local/bin"
VENV_DIR="${HOME}/.local/share/unspool/venv"
ORIG_PATH="${PATH}"

# Ensure Homebrew and ~/.local/bin are on PATH for this session
for dir in /opt/homebrew/bin /usr/local/bin "${BIN_DIR}"; do
  if [ -d "${dir}" ] && [[ ":${PATH}:" != *":${dir}:"* ]]; then
    export PATH="${dir}:${PATH}"
  fi
done

echo "==> Installing unspool CLI..."

# 1. Install yt-dlp and ffmpeg on macOS via Homebrew if missing
MISSING_BREW=()
command -v yt-dlp >/dev/null 2>&1 || MISSING_BREW+=("yt-dlp")
command -v ffmpeg >/dev/null 2>&1 || MISSING_BREW+=("ffmpeg")

if [ "${#MISSING_BREW[@]}" -gt 0 ]; then
  if [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    echo "==> Installing missing dependencies via Homebrew: ${MISSING_BREW[*]}"
    brew install "${MISSING_BREW[@]}"
  else
    echo "Note: Missing dependencies: ${MISSING_BREW[*]}"
    echo "Install them before running unspool:"
    echo "  macOS:  brew install ${MISSING_BREW[*]}"
    echo "  Linux:  sudo apt-get install -y ${MISSING_BREW[*]}"
  fi
fi

# 2. Decide whether installing from a local clone/folder or remote GitHub repo
INSTALL_TARGET=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [ -f "${SCRIPT_DIR}/pyproject.toml" ]; then
    INSTALL_TARGET="${SCRIPT_DIR}"
  fi
fi
if [ -z "${INSTALL_TARGET}" ]; then
  if [ -n "${REPO_URL}" ]; then
    INSTALL_TARGET="git+${REPO_URL}"
  else
    INSTALL_TARGET="${PACKAGE_NAME}"
  fi
fi

# 3. Install CLI cleanly without tripping macOS PEP 668 externally-managed Python
if command -v uv >/dev/null 2>&1; then
  echo "==> Installing with uv (${INSTALL_TARGET})..."
  uv tool install --force "${INSTALL_TARGET}"
elif command -v pipx >/dev/null 2>&1; then
  echo "==> Installing with pipx (${INSTALL_TARGET})..."
  pipx install --force "${INSTALL_TARGET}"
elif command -v python3 >/dev/null 2>&1; then
  echo "==> Installing into isolated venv (${VENV_DIR})..."
  mkdir -p "$(dirname "${VENV_DIR}")" "${BIN_DIR}"
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --quiet --upgrade pip
  "${VENV_DIR}/bin/pip" install --quiet --upgrade "${INSTALL_TARGET}"
  ln -sf "${VENV_DIR}/bin/unspool" "${BIN_DIR}/unspool"
else
  echo "Error: Python 3.11+ is required (install via: brew install python)." >&2
  exit 1
fi

# 4. Register AI agent skill and verify dependencies
CLI_BIN="$(command -v unspool || echo "${BIN_DIR}/unspool")"
echo ""
echo "==> Registering AI agent skill..."
"${CLI_BIN}" init-agent

echo ""
echo "==> Running doctor check..."
"${CLI_BIN}" doctor || true

# 5. Remind user if ~/.local/bin was not already on PATH
if [[ ":${ORIG_PATH}:" != *":${BIN_DIR}:"* ]]; then
  SHELL_RC="${HOME}/.zshrc"
  [ "$(basename "${SHELL:-zsh}")" = "bash" ] && SHELL_RC="${HOME}/.bashrc"
  echo ""
  echo "Add ~/.local/bin to your PATH so 'unspool' works in new terminals:"
  echo "  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ${SHELL_RC} && source ${SHELL_RC}"
fi

echo ""
echo "Done! Try: unspool \"https://www.youtube.com/watch?v=...\" --mode fps --fps 1"
