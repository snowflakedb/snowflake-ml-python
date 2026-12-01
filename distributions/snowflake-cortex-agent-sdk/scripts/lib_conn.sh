#!/usr/bin/env bash
# Shared helpers for the example scripts: read a connection out of
# ~/.snowflake/config.toml and export the env vars the examples read.
#
# Sourced by run_all_examples.sh and record_examples.sh.

# Populate SNOWFLAKE_HOST / SNOWFLAKE_PAT (and SNOWFLAKE_WAREHOUSE when the
# connection names one) from [connections.$1] in ~/.snowflake/config.toml.
load_connection() {
  local conn="$1"
  local config="${SNOWFLAKE_CONFIG:-$HOME/.snowflake/config.toml}"

  if [[ ! -f "$config" ]]; then
    echo "error: $config not found" >&2
    return 1
  fi

  local section
  section="$(awk -v conn="[connections.$conn]" '
    $0 == conn { in_section=1; next }
    /^\[/ { in_section=0 }
    in_section { print }
  ' "$config")"

  _extract() {
    echo "$section" | awk -v k="$1" '
      $1 == k { sub(/^[^=]+=[[:space:]]*/, ""); gsub(/"/, ""); print; exit }
    '
  }

  local host pat warehouse
  host="$(_extract host)"
  pat="$(_extract password)"
  warehouse="$(_extract warehouse)"

  if [[ -z "$host" || -z "$pat" ]]; then
    echo "error: missing host or password in [connections.$conn]" >&2
    return 1
  fi

  # Snowflake account names may contain underscores, but the DNS label cannot:
  # `snowpilot_test.preprod6...` fails TLS verification against the wildcard cert
  # because Python's `ssl` rejects `_` when matching a wildcard, where Node's TLS
  # accepts it. The canonical hostname uses hyphens, so normalize the first label.
  local label="${host%%.*}"
  if [[ "$label" == *_* ]]; then
    host="${label//_/-}.${host#*.}"
  fi

  export SNOWFLAKE_HOST="$host"
  export SNOWFLAKE_PAT="$pat"

  # Examples default to COMPUTE_WH, which does not exist on every account. Prefer
  # the connection's own warehouse so analyst tools get a valid execution
  # environment; without one the server returns 391920 as an error *event*, which
  # leaves the example exiting 0 with a near-empty transcript.
  if [[ -n "$warehouse" ]]; then
    export SNOWFLAKE_WAREHOUSE="${SNOWFLAKE_WAREHOUSE:-$warehouse}"
  fi
}

# Run one example with the SDK importable. Prefers `uv run` when available so the
# project's locked environment is used; falls back to plain python3.
run_example() {
  local example="$1"
  local sdk_root
  sdk_root="$(cd "$(dirname "$example")/.." && pwd)"
  if command -v uv >/dev/null 2>&1; then
    (cd "$sdk_root" && uv run --quiet python "$example")
  else
    (cd "$sdk_root" && PYTHONPATH="$sdk_root${PYTHONPATH:+:$PYTHONPATH}" python3 "$example")
  fi
}
