"""Write prompts/prompts.lock.json with the version and hash of every prompt.

Refuses when a prompt's text changed but its version did not: bump `version` in the front matter first.
A test (tests/test_spec_tracing_synth.py::test_prompt_lock_is_current) fails while the lock is out of date.
"""

from __future__ import annotations

import json
import sys

from radar_agent import prompts


def main() -> int:
    old = json.loads(prompts.LOCK.read_text(encoding="utf-8")) if prompts.LOCK.exists() else {}
    new, refused = {}, []
    for name in prompts.all_names():
        p = prompts.load(name)
        if name in old and old[name]["sha"] != p.sha and old[name]["version"] == p.version:
            refused.append(f"{name}: text changed, version still {p.version}")
        new[name] = {"version": p.version, "sha": p.sha}
    if refused:
        print("\n".join(refused), file=sys.stderr)
        return 1
    prompts.LOCK.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"locked {len(new)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
