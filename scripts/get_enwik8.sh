#!/usr/bin/env bash
# Download enwik8 (first 100 MB of English Wikipedia, the Hutter Prize file) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
verify_enwik8() {
  local checker=(sha256sum)
  command -v sha256sum >/dev/null || checker=(shasum -a 256)
  echo "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8  $1" | "${checker[@]}" -c -
}
if [ ! -f data/enwik8 ]; then
  tmp=$(mktemp -d data/download.XXXXXX)
  trap 'rm -rf -- "$tmp"' EXIT
  if curl -fL -o "$tmp/enwik8.zip" https://mattmahoney.net/dc/enwik8.zip; then
    unzip -p "$tmp/enwik8.zip" enwik8 > "$tmp/enwik8"
  else
    curl -fL https://raw.githubusercontent.com/lucidrains/x-transformers/main/data/enwik8.gz | gunzip > "$tmp/enwik8"
  fi
  verify_enwik8 "$tmp/enwik8"
  mv "$tmp/enwik8" data/enwik8
else
  verify_enwik8 data/enwik8
fi
