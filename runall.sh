#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements.txt"
REQUIREMENTS_STAMP="${VENV_DIR}/.requirements.sha256"

info() {
  printf '[runall] %s\n' "$*"
}

fail() {
  printf '[runall] ERROR: %s\n' "$*" >&2
  exit 1
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

wait_for_redis() {
  local attempts=20
  while (( attempts > 0 )); do
    if redis-cli -h localhost -p 6379 ping 2>/dev/null | grep -q PONG; then
      return 0
    fi
    attempts=$((attempts - 1))
    sleep 1
  done
  return 1
}

start_redis() {
  if command_exists redis-cli && redis-cli -h localhost -p 6379 ping 2>/dev/null | grep -q PONG; then
    info 'Redis is already running.'
    return
  fi

  command_exists brew || fail 'Redis is not running and Homebrew is unavailable. Install Homebrew and Redis first.'
  brew list --formula redis >/dev/null 2>&1 || fail 'Redis is not installed. Run: brew install redis'
  info 'Starting Redis with Homebrew...'
  brew services start redis >/dev/null
  command_exists redis-cli || fail 'redis-cli is unavailable after starting Redis.'
  wait_for_redis || fail 'Redis did not become ready at localhost:6379.'
  info 'Redis is ready.'
}

start_mongodb() {
  if command_exists mongosh && mongosh --quiet --eval 'quit(db.adminCommand({ping:1}).ok ? 0 : 1)' >/dev/null 2>&1; then
    info 'MongoDB is already running.'
    return
  fi

  command_exists brew || fail 'MongoDB is not running and Homebrew is unavailable. Install MongoDB Community Edition first.'

  local formula=''
  while IFS= read -r candidate; do
    case "$candidate" in
      mongodb-community|mongodb-community@*) formula="$candidate" ;;
    esac
  done < <(brew list --formula 2>/dev/null)

  [[ -n "$formula" ]] || fail 'MongoDB Community Edition is not installed. See: https://www.mongodb.com/docs/manual/tutorial/install-mongodb-on-os-x/'
  info "Starting ${formula} with Homebrew..."
  brew services start "$formula" >/dev/null

  command_exists mongosh || fail 'mongosh is unavailable after starting MongoDB.'
  local attempts=30
  while (( attempts > 0 )); do
    if mongosh --quiet --eval 'quit(db.adminCommand({ping:1}).ok ? 0 : 1)' >/dev/null 2>&1; then
      info 'MongoDB is ready.'
      return
    fi
    attempts=$((attempts - 1))
    sleep 1
  done
  fail 'MongoDB did not become ready.'
}

prepare_python() {
  command_exists "$PYTHON_BIN" || fail "${PYTHON_BIN} was not found. Install Python 3.10 or newer."

  local python_version
  python_version="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' \
    || fail "Python 3.10 or newer is required; found ${python_version}."

  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    info "Creating virtual environment with ${PYTHON_BIN}..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  if [[ "$(uname -s)" == 'Darwin' && "$(uname -m)" == 'arm64' ]]; then
    local venv_arch
    venv_arch="$(${VENV_DIR}/bin/python -c 'import platform; print(platform.machine())')"
    [[ "$venv_arch" == 'arm64' ]] || fail "The existing virtual environment uses ${venv_arch}, not arm64. Remove '${VENV_DIR}' and rerun this script with native Apple Silicon Python."
  fi

  local requirements_hash
  requirements_hash="$(shasum -a 256 "$REQUIREMENTS_FILE" | awk '{print $1}')"
  if [[ ! -f "$REQUIREMENTS_STAMP" ]] || [[ "$(<"$REQUIREMENTS_STAMP")" != "$requirements_hash" ]]; then
    info 'Installing Python dependencies (this can take a few minutes on the first run)...'
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip
    "${VENV_DIR}/bin/python" -m pip install -r "$REQUIREMENTS_FILE"
    printf '%s\n' "$requirements_hash" > "$REQUIREMENTS_STAMP"
  else
    info 'Python dependencies are up to date.'
  fi
}

main() {
  cd "$SCRIPT_DIR"
  [[ -f .env ]] || fail "Missing ${SCRIPT_DIR}/.env. Create it using the example in README.md."

  if [[ "$(uname -s)" == 'Darwin' && "$(uname -m)" == 'arm64' ]]; then
    info 'Detected Apple Silicon macOS.'
  else
    info "Running on $(uname -s) $(uname -m); this script is optimized for Apple Silicon macOS."
  fi

  prepare_python
  start_redis
  start_mongodb

  info 'Starting InFynd API. Press Ctrl+C to stop the API.'
  exec "${VENV_DIR}/bin/python" api.py
}

main "$@"
