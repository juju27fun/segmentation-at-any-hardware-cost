#!/usr/bin/env bash
set -euo pipefail

cat >&2 <<'EOF'
This 2026-07-12 Gate-A workflow is superseded. Its 305-row stress manifest
overlaps cache train/validation/test content and cannot be treated as external.
Use scripts/summarization/build_p2_corrected_publication_freeze.py.
EOF
exit 2
