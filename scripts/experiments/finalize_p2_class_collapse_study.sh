#!/usr/bin/env bash
set -euo pipefail

cat >&2 <<'EOF'
This 2026-07-12 writing-freeze workflow is superseded because it consumes the
overlapping 305-row stress population. Use the corrected publication-freeze
and manuscript-assets commands documented in docs/README.md.
EOF
exit 2
