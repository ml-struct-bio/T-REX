#!/usr/bin/env python3
"""Render the source-backed LLM prompt catalog to stdout.

Without TREX_CAMPAIGN_GOAL_PROFILE it renders the default structural_campaign catalog
(trex/data/docs/all_prompts_snapshot.txt). With --role campaign and TREX_CAMPAIGN_GOAL_PROFILE
set to target_frame_campaign it renders the regression snapshot in
trex/tests/fixtures/snapshots/. Its backend plugins are ``bindcraft2`` and ``trex-proteinmpnn``; rendering pins
plugin discovery to that set, loaded from this checkout's ``plugins/`` tree, so the
output does not depend on which plugins happen to be installed. Pass
``--use-installed-plugins`` to render with the environment's own plugin discovery.
Pass ``--use-configured-memory`` to inspect the exact runtime extension selected
by ``TREX_CROSS_CAMPAIGN_MEMORY``; run provenance records that file's SHA256.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1]

#: Backend plugins of the release configuration, whose family lines the snapshots record.
SNAPSHOT_BACKEND_PLUGINS = ("trex_bindcraft2.adapter:create_adapter", "trex_proteinmpnn.adapter:create_adapter",
                            "trex_proteinmpnn.adapter:create_soluble_adapter")
#: Plugin discovery used to render and to check the checked-in snapshots.
SNAPSHOT_DISCOVERY = {
    "TREX_DISABLE_ENTRYPOINT_BACKENDS": "1",
    "TREX_BACKEND_PLUGINS": ",".join(SNAPSHOT_BACKEND_PLUGINS),
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--use-configured-memory" in argv:
        argv.remove("--use-configured-memory")
    else:
        os.environ.pop("TREX_CROSS_CAMPAIGN_MEMORY", None)
    if "--use-installed-plugins" in argv:
        argv.remove("--use-installed-plugins")
    else:
        os.environ.update(SNAPSHOT_DISCOVERY)
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    from trex.prompt_catalog import main as render

    return render(argv)


if __name__ == "__main__":
    raise SystemExit(main())
