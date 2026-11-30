"""Fixtures and helpers that ``test_campaign_entry_lifecycle.py`` shares with other test modules."""
from __future__ import annotations

import os
import subprocess


def _launch():
    from trex import campaign_entry as ce
    from trex.tests.fixtures.campaign_entry_prepare_and_approve import LAUNCH
    return ce.parse_launch(**LAUNCH)


FAKE_CONTROLLER = '#!/bin/bash\necho "$* | DEADLINE=${TREX_ALLOCATION_DEADLINE_EPOCH:-unset}" >> "$FAKE_RUN/calls.log"\ncase "$*" in\n  *"trex.cli design"*)\n    n=$(cat "$FAKE_RUN/n" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$FAKE_RUN/n"\n    script=(${FAKE_EXITS})\n    code=${script[$((n - 1))]:-${script[-1]}}\n    if [[ "$code" == auth ]]; then touch "$FAKE_RUN/archive/llm_auth_stop_$n.json"; code=1; fi\n    if [[ "$code" == sleep ]]; then\n      trap \'echo "got TERM" >> "$FAKE_RUN/calls.log"; exit 0\' TERM\n      echo started > "$FAKE_RUN/started"; sleep 30 & wait $!; exit 0\n    fi\n    exit "$code";;\nesac\nexit 0\n'


def _restart_script(tmp_path, exits):
    from trex import campaign_entry as ce
    run = tmp_path / f"run_{exits.replace(' ', '_')}"
    (run / 'logs').mkdir(parents=True)
    (run / 'archive').mkdir()
    fake = run / 'fake_python'
    fake.write_text(FAKE_CONTROLLER)
    fake.chmod(493)
    body = ['#!/bin/bash', 'set -euo pipefail', f'RUN={run}', f'PY={fake}', *ce.controller_restart_lines(48.0)]
    script = run / 'loop.sh'
    script.write_text('\n'.join(body) + '\n')
    env = {k: v for (k, v) in os.environ.items() if not k.startswith(('TREX_', 'SLURM_', 'CONTROLLER_'))}
    env.update(FAKE_EXITS=exits, FAKE_RUN=str(run), CONTROLLER_RESTART_BACKOFF_S='0', SLURM_JOB_ID='42')
    done = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True, timeout=60)
    calls = (run / 'calls.log').read_text().splitlines()
    log = (run / 'logs' / 'controller_restarts.log').read_text()
    return (done, calls, log)
