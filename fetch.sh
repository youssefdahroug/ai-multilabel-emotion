#!/bin/sh
# GoEmotions raw data (Google Research). ~54k comments, 28 labels.
BASE=https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data
for f in train dev test; do curl -sSL -o $f.tsv "$BASE/$f.tsv"; done
curl -sSL -o emotions.txt "$BASE/emotions.txt"
