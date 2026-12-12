#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
DSCI552_ENV="${DSCI552_ENV:-$HOME/.venvs/dsci552}"
exec "$DSCI552_ENV/bin/python" "$@"
