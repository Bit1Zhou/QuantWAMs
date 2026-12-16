#!/usr/bin/env bash
set -euo pipefail

if ! command -v git >/dev/null 2>&1; then
  echo "git is required to fetch the benchmark sources." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_ROOT="${FASTWAM_THIRD_PARTY_ROOT:-$ROOT/third_party}"
LIBERO_REF="931c08afb6c0eec39f8596e94429e6789538cb50"
ROBOTWIN_REF="bf44be51cf5717a5595ce59447f2cf5263d2aa95"
LIBERO_DIR="$THIRD_PARTY_ROOT/LIBERO"
ROBOTWIN_DIR="$THIRD_PARTY_ROOT/RoboTwin"

mkdir -p "$THIRD_PARTY_ROOT"

clone_at_ref() {
  local url="$1"
  local ref="$2"
  local target="$3"
  if [ ! -e "$target" ]; then
    git clone "$url" "$target"
    git -C "$target" checkout --detach "$ref"
    return
  fi
  if [ ! -d "$target/.git" ]; then
    echo "Existing target is not a Git checkout: $target" >&2
    exit 2
  fi
  local current
  current="$(git -C "$target" rev-parse HEAD)"
  local expected
  expected="$(git -C "$target" rev-parse "$ref^{commit}" 2>/dev/null || true)"
  if [ -z "$expected" ]; then
    git -C "$target" fetch origin "$ref"
    expected="$(git -C "$target" rev-parse "$ref^{commit}")"
  fi
  if [ "$current" != "$expected" ]; then
    echo "Refusing to overwrite existing checkout at $target" >&2
    echo "Expected $expected, found $current. Move the existing checkout aside." >&2
    exit 2
  fi
}

clone_at_ref "https://github.com/Lifelong-Robot-Learning/LIBERO.git" "$LIBERO_REF" "$LIBERO_DIR"
clone_at_ref "https://github.com/RoboTwin-Platform/RoboTwin.git" "$ROBOTWIN_REF" "$ROBOTWIN_DIR"

if [ -n "$(git -C "$LIBERO_DIR" status --porcelain)" ]; then
  echo "LIBERO checkout has local changes; use a clean pinned checkout: $LIBERO_DIR" >&2
  exit 2
fi

PATCH_FILE="$ROOT/patches/robotwin_safe_mat2quat.patch"
if git -C "$ROBOTWIN_DIR" apply --check "$PATCH_FILE"; then
  if [ -n "$(git -C "$ROBOTWIN_DIR" status --porcelain)" ]; then
    echo "RoboTwin checkout has unexpected local changes: $ROBOTWIN_DIR" >&2
    exit 2
  fi
  git -C "$ROBOTWIN_DIR" apply "$PATCH_FILE"
elif git -C "$ROBOTWIN_DIR" apply --reverse --check "$PATCH_FILE"; then
  if [ "$(git -C "$ROBOTWIN_DIR" status --porcelain)" != " M envs/robot/robot.py" ]; then
    echo "RoboTwin contains changes beyond the release patch: $ROBOTWIN_DIR" >&2
    exit 2
  fi
  echo "RoboTwin numerical-stability patch is already applied."
else
  echo "RoboTwin patch does not apply cleanly to $ROBOTWIN_REF." >&2
  exit 2
fi

echo "Benchmark sources are ready under $THIRD_PARTY_ROOT"
echo "Install each simulator by following README.md; this script does not alter Conda environments."
