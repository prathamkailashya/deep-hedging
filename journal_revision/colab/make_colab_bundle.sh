#!/usr/bin/env bash
# Builds journal_revision_colab.zip (code + cached data; no results/manuscript) for Colab option B.
set -euo pipefail
cd "$(dirname "$0")/../.."
zip -qr journal_revision/colab/journal_revision_colab.zip \
  journal_revision/experiments journal_revision/data \
  -x "*/__pycache__/*" "*.DS_Store"
echo "wrote journal_revision/colab/journal_revision_colab.zip"
