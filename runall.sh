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

docker_container_for_port() {
  docker ps --filter "publish=$1" --format '{{.Names}}' | head -n 1
}

wait_for_redis() {
  local container="$1"
  local attempts=30
  while (( attempts > 0 )); do
    if docker exec "$container" redis-cli ping 2>/dev/null | grep -q PONG; then
      return 0
    fi
    attempts=$((attempts - 1))
    sleep 1
  done
  return 1
}

start_redis() {
  local container
  container="$(docker_container_for_port 6379)"
  if [[ -z "$container" ]]; then
    if docker container inspect infynd-global-redis >/dev/null 2>&1; then
      info 'Starting the existing InFynd Redis container...'
      docker start infynd-global-redis >/dev/null
    else
      info 'Starting Redis in Docker...'
      docker run --detach --name infynd-global-redis --restart unless-stopped \
        --publish 6379:6379 redis:7-alpine >/dev/null \
        || fail 'Could not start Redis in Docker. Check that Docker is running and port 6379 is available.'
    fi
    container="$(docker_container_for_port 6379)"
  else
    info "Using the running Redis Docker container: ${container}."
  fi

  [[ -n "$container" ]] || fail 'No Docker container is publishing Redis on port 6379.'
  wait_for_redis "$container" || fail 'Redis container did not become ready on localhost:6379.'
  info 'Redis is ready.'
}


start_mongodb() {
  local container
  container="$(docker_container_for_port 27017)"
  if [[ -z "$container" ]]; then
    if docker container inspect infynd-global-mongo >/dev/null 2>&1; then
      info 'Starting the existing InFynd MongoDB container...'
      docker start infynd-global-mongo >/dev/null
    else
      info 'Creating persistent MongoDB storage...'
      docker volume create infynd-global-mongo-data >/dev/null
      info 'Starting MongoDB in Docker...'
      docker run --detach --name infynd-global-mongo --restart unless-stopped \
        --publish 27017:27017 \
        --volume infynd-global-mongo-data:/data/db \
        mongo:7 >/dev/null \
        || fail 'Could not start MongoDB in Docker. Check that Docker is running and port 27017 is available.'
    fi
    container="$(docker_container_for_port 27017)"
  else
    info "Using the running MongoDB Docker container: ${container}."
  fi

  [[ -n "$container" ]] || fail 'No Docker container is publishing MongoDB on port 27017.'
  local attempts=30
  while (( attempts > 0 )); do
    if docker exec "$container" mongosh --quiet --eval 'quit(db.adminCommand({ping:1}).ok ? 0 : 1)' >/dev/null 2>&1; then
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
  if command_exists sha256sum; then
    requirements_hash="$(sha256sum "$REQUIREMENTS_FILE" | awk '{print $1}')"
  else
    requirements_hash="$(shasum -a 256 "$REQUIREMENTS_FILE" | awk '{print $1}')"
  fi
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

  command_exists docker || fail 'Docker is required to run Redis and MongoDB for this project.'
  docker info >/dev/null 2>&1 || fail 'Docker is installed but the Docker daemon is not running.'
  info "Running on $(uname -s) $(uname -m) with Docker-managed Redis and MongoDB."

  prepare_python
  start_redis
  start_mongodb

  info 'Starting InFynd API. Press Ctrl+C to stop the API.'
  exec "${VENV_DIR}/bin/python" api.py
}

main "$@"
