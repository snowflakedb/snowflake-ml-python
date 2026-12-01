#!/usr/bin/env bash
# Run every example against a live Snowflake account and report pass/fail.
#
# Usage:
#   bash scripts/run_all_examples.sh                # uses [connections.snowpilot_test]
#   CORTEX_CONN=myacct bash scripts/run_all_examples.sh
#
# Reads host + PAT from ~/.snowflake/config.toml. Set SKIP="a.py b.py" to skip
# examples that need agent config the target account does not have.
set -uo pipefail

CONN="${CORTEX_CONN:-snowpilot_test}"
SKIP="${SKIP:-}"

SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib_conn.sh
source "$SDK_ROOT/scripts/lib_conn.sh"

load_connection "$CONN"

echo "connection: $CONN"
echo "host:       $SNOWFLAKE_HOST"
echo ""

pass=0
fail=0
skipped=0
failed_names=()

for example in "$SDK_ROOT"/examples/*.py "$SDK_ROOT"/examples/*/*.py; do
  [[ -f "$example" ]] || continue
  name="${example#"$SDK_ROOT/examples/"}"
  case "$(basename "$name")" in _*) continue ;; esac
  if [[ " $SKIP " == *" $name "* ]]; then
    printf "  SKIP  %s\n" "$name"
    skipped=$((skipped + 1))
    continue
  fi
  log="$(mktemp)"
  if run_example "$example" > "$log" 2>&1; then
    printf "  PASS  %s\n" "$name"
    pass=$((pass + 1))
  else
    printf "  FAIL  %s\n" "$name"
    sed 's/^/        /' "$log" | tail -5
    fail=$((fail + 1))
    failed_names+=("$name")
  fi
  rm -f "$log"
done

echo ""
echo "=== $pass passed, $fail failed, $skipped skipped ==="
if (( fail > 0 )); then
  printf '  failed: %s\n' "${failed_names[@]}"
  exit 1
fi
