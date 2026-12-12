#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
DSCI552_ENV="${DSCI552_ENV:-$HOME/.venvs/dsci552}"
# Local storage avoids AppleDouble copy errors on the supplied external drive.
if [ ! -x "$DSCI552_ENV/bin/python" ]; then
  uv --cache-dir "${TMPDIR:-/tmp}/dsci552-uv-cache" venv --python 3.12 "$DSCI552_ENV"
fi
uv --cache-dir "${TMPDIR:-/tmp}/dsci552-uv-cache" pip install --python "$DSCI552_ENV/bin/python" -r requirements-lock.txt
printf 'Environment ready: %s\n' "$DSCI552_ENV"
