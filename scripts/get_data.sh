#!/usr/bin/env bash
# Download the UCI readmission data. KKBox must be downloaded by hand from Kaggle (see README).
set -euo pipefail
mkdir -p data/raw
curl -L --fail -o data/diabetes130.zip \
  "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
unzip -o -q data/diabetes130.zip -d data/raw
echo "UCI data in data/raw. Now place the four KKBox v2 CSVs in data/raw (see README)."
