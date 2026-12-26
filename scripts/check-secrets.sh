#!/usr/bin/env bash
# Offline release check. Requires Gitleaks 8.30.1, Git and Python 3.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
command -v gitleaks >/dev/null || { echo "Install Gitleaks 8.30.1 or later first." >&2; exit 2; }
args=(--config .gitleaks.toml --redact=100 --no-banner --max-archive-depth 4 --max-decode-depth 5)
gitleaks git "${args[@]}" --log-opts="--all --full-history -m" .
gitleaks git "${args[@]}" --staged .

# Include unstaged edits, non-ignored new files and the contents of tracked archives.
# Keep the copy outside the repository. Do not follow symlinks or scan local datasets.
umask 077
checkout="$(mktemp -d)"
trap 'rm -rf -- "$checkout"' EXIT
python3 - "$checkout" <<'PY'
import os
import shutil
import subprocess
import sys
from pathlib import Path

output = Path(sys.argv[1])
files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"])
for item in files.split(b"\0"):
    path = Path(os.fsdecode(item))
    if not item or path.is_symlink() or not path.is_file():
        continue
    target = output / path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
PY
gitleaks dir "${args[@]}" "$checkout"
