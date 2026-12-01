#!/usr/bin/env bash
# Regenerate src/snowflake/cortex/agents/_generated/*.py from the vendored OpenAPI specs.
#
# Layout mirrors the TypeScript SDK: one Pydantic module per top-level spec.
#
#   _generated/lite_agent.py  — POST /api/v2/cortex/agent:run
#   _generated/data_agent.py  — data agent run + feedback + CRUD
#   _generated/agent_runs.py  — resume + cancel
#   _generated/threads.py     — thread CRUD + search
#   _generated/events.py      — ServerSentEvent discriminated union + variants
set -euo pipefail

SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPEC_DIR="$SDK_ROOT/spec"
OUT_DIR="$SDK_ROOT/src/snowflake/cortex/agents/_generated"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/__init__.py"

gen() {
  local spec="$1"; local out="$2"
  echo "  $(basename "$spec") → $(basename "$out")"
  uv run --frozen datamodel-codegen \
    --input "$SPEC_DIR/$spec" \
    --input-file-type openapi \
    --openapi-scopes schemas paths parameters \
    --output "$OUT_DIR/$out" \
    --output-model-type pydantic_v2.BaseModel \
    --target-python-version 3.10 \
    --use-schema-description \
    --use-field-description \
    --use-annotated \
    --field-constraints \
    --collapse-root-models \
    --formatters black isort
}

echo "Generating request/response models from snowapi specs:"
gen cortex-lite-agent.yaml lite_agent.py
gen cortex-data-agent.yaml data_agent.py
gen cortex-agent-runs.yaml agent_runs.py
gen cortex-threads.yaml    threads.py

echo "Generating SSE ServerSentEvent union from cortexagent bundled spec:"
gen cortexagent-events.bundled.yaml events.py

echo "Done."
