#!/usr/bin/env bash
# Regenerate the checked-in recordings in examples_output/ by running the
# examples against a live Snowflake account and capturing stdout.
#
# Usage:
#   bash scripts/record_examples.sh                        # all examples
#   bash scripts/record_examples.sh coding_agent_run       # one or more, by name
#   CORTEX_CONN=myacct bash scripts/record_examples.sh     # pick a connection
#
# Reads host + PAT from [connections.$CORTEX_CONN] in ~/.snowflake/config.toml
# (default: snowpilot_test), same as scripts/run_all_examples.sh.
#
# Only stdout is captured, which is what the recordings hold: every stderr write
# in examples/ is an error path, not normal output. stderr goes to a temp log and
# is shown on failure.
#
# A recording is only overwritten when the example exits 0 AND wrote no error
# lines to stderr. A failed run leaves the previous recording untouched, so a
# partial or error-filled transcript never lands in git.
#
# Verify afterwards with: python scripts/check_recordings.py
set -uo pipefail

CONN="${CORTEX_CONN:-snowpilot_test}"
SDK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$SDK_ROOT/examples_output"

# shellcheck source=scripts/lib_conn.sh
source "$SDK_ROOT/scripts/lib_conn.sh"
load_connection "$CONN" || exit 1

mkdir -p "$OUT_DIR"

# Build the target list: explicit names, else every example.
targets=()
if (( $# > 0 )); then
  for name in "$@"; do
    f="$SDK_ROOT/examples/${name%.py}.py"
    if [[ ! -f "$f" ]]; then
      echo "error: no such example: ${name%.py}.py" >&2
      exit 1
    fi
    targets+=("$f")
  done
else
  for f in "$SDK_ROOT"/examples/*.py "$SDK_ROOT"/examples/*/*.py; do
    [[ -f "$f" ]] || continue
    case "$(basename "$f")" in _*) continue ;; esac
    targets+=("$f")
  done
fi

echo "connection: $CONN"
echo "host:       $SNOWFLAKE_HOST"
echo "recording:  ${#targets[@]} example(s) -> examples_output/"
echo ""

updated=0
failed=0
failed_names=()

for example in "${targets[@]}"; do
  name="${example#"$SDK_ROOT/examples/"}"
  name="${name%.py}"
  dest="$OUT_DIR/$name.txt"
  mkdir -p "$(dirname "$dest")"
  tmp_out="$(mktemp)"
  tmp_err="$(mktemp)"

  printf "  %-24s " "$name"
  if run_example "$example" > "$tmp_out" 2> "$tmp_err"; then
    # An example can exit 0 while the *run* failed: a server error arrives as an
    # SSE error event, which the examples print to stderr as "[error] ...". That
    # leaves stdout holding only section banners, which looks like a valid
    # recording but shows the SDK producing nothing. Treat it as a failure.
    if grep -q "\[error" "$tmp_err"; then
      printf "FAIL (exited 0 but the run errored; keeping old recording)\n"
      grep "\[error" "$tmp_err" | sed 's/^/        /' | head -3
      failed=$((failed + 1)); failed_names+=("$name")
      rm -f "$tmp_out"
    elif [[ -s "$tmp_out" ]]; then
      mv "$tmp_out" "$dest"
      printf "recorded (%s lines)\n" "$(wc -l < "$dest" | tr -d ' ')"
      updated=$((updated + 1))
    else
      printf "FAIL (exited 0 but produced no stdout; keeping old recording)\n"
      failed=$((failed + 1)); failed_names+=("$name")
      rm -f "$tmp_out"
    fi
  else
    printf "FAIL (keeping old recording)\n"
    sed 's/^/        /' "$tmp_err" | tail -6
    failed=$((failed + 1)); failed_names+=("$name")
    rm -f "$tmp_out"
  fi
  rm -f "$tmp_err"
done

echo ""
echo "=== $updated recorded, $failed failed ==="
if (( failed > 0 )); then
  printf '  failed: %s\n' "${failed_names[@]}"
  echo "  (recordings for the above are unchanged and may still be stale)"
  exit 1
fi
