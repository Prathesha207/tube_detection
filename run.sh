#!/usr/bin/env bash
set -e

echo "Starting Vision Monitor Development Servers..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ ! -d "$SCRIPT_DIR/backend" ]]; then
  echo "[ERROR] backend directory not found at $SCRIPT_DIR/backend"
  exit 1
fi
cd "$SCRIPT_DIR/backend"
chmod +x run_dev_linux.sh setup_linux.sh 2>/dev/null || true
./run_dev_linux.sh "$@"
