#!/usr/bin/env bash
set -euo pipefail

SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORTEX_SPEC_ROOT="${1:?Usage: vendor_specs.sh /path/to/cortex}"
SOURCE_DIR="$CORTEX_SPEC_ROOT/cortexagent/public-cortex-agent-sdk-typescript/spec"
for SPEC in common.yaml common-cortex-agent.yaml common-cortex-tool.yaml cortex-lite-agent.yaml cortex-data-agent.yaml cortex-agent-runs.yaml cortex-threads.yaml cortexagent-events.bundled.yaml; do
  test -f "$SOURCE_DIR/$SPEC"
done
mkdir -p "$SDK_ROOT/spec"
for SPEC in "$SOURCE_DIR"/*.yaml; do
  cp -L "$SPEC" "$SDK_ROOT/spec/"
done

# Keep the shared pentest corpus local to the standalone test suite.
FIXTURE_SOURCE="$CORTEX_SPEC_ROOT/cortexagent/sdk-audit/fixtures"
for FIXTURE in base-url-cases.json replay-byte-cases.json user-input-cases.json; do
  test -f "$FIXTURE_SOURCE/$FIXTURE"
done
mkdir -p "$SDK_ROOT/tests/fixtures"
for FIXTURE in base-url-cases.json replay-byte-cases.json user-input-cases.json; do
  cp "$FIXTURE_SOURCE/$FIXTURE" "$SDK_ROOT/tests/fixtures/$FIXTURE"
done
