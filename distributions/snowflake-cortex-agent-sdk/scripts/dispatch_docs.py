"""Dispatch API-doc publication after a successful production package upload."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("revision")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("A full SnowML commit SHA is required")
    if not re.fullmatch(r"\d+\.\d+\.\d+[a-zA-Z0-9.+-]*", args.version):
        raise ValueError("A valid SDK version is required")
    request = urllib.request.Request(
        "https://api.github.com/repos/snowflake-eng/snowml/actions/workflows/" "cortex-agent-sdk-docs.yml/dispatches",
        data=json.dumps({"ref": "main", "inputs": {"version": args.version, "revision": args.revision}}).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 204:
            raise RuntimeError("API-doc workflow dispatch was not accepted")
    print("API-doc workflow dispatched. Monitor its GitHub Actions run separately.")


if __name__ == "__main__":
    main()
