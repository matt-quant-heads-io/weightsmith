#!/usr/bin/env bash
# Download enwik8 (first 100 MB of English Wikipedia, the Hutter Prize file) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -f data/enwik8 ]; then
  curl -fL -o data/enwik8.zip http://mattmahoney.net/dc/enwik8.zip && (cd data && unzip -o enwik8.zip && rm enwik8.zip) \
  || (curl -fL -o data/enwik8.gz https://raw.githubusercontent.com/lucidrains/x-transformers/main/data/enwik8.gz && gunzip -f data/enwik8.gz)
fi
echo "a1fa5ffddb56f4953e226637dabbb36a  data/enwik8" | (md5sum -c - 2>/dev/null || md5 -r data/enwik8)
