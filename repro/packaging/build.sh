#!/usr/bin/env bash
set -euo pipefail
exec python3 packaging/archive.py "$@"
