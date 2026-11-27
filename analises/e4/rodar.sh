#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
script="$1"
shift
exec bash "$here/../e3/rodar.sh" "$here/$script" "$@"
