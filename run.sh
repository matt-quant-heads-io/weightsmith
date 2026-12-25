#!/usr/bin/env bash
# Launch pi with the weightsmith tools and nothing that could train a model.
#   ./run.sh                              # interactive, default model
#   ./run.sh --model sonnet:high          # any pi model pattern
#   ./run.sh --print "Get below 2.5 bits/byte"
set -euo pipefail
cd "$(dirname "$0")"
unset WSP_GRADIENTS_DIR
export WSP_PYTHON="${WSP_PYTHON:-$PWD/.venv/bin/python}"
[ -f lab/config.json ] || "$WSP_PYTHON" -m wsp.lab init
TOOLS=read,wsp_info,wsp_apply,wsp_eval,wsp_probe,wsp_lens,wsp_plot,wsp_peek,wsp_history,wsp_revert
exec npx -y @earendil-works/pi-coding-agent@1.11.0 \
  -e .pi/extensions/weightsmith.ts \
  --tools "$TOOLS" \
  --append-system-prompt AGENTS.md \
  "$@"
