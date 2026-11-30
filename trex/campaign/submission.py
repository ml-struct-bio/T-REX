"""Durable Slurm submission intents; reuse of an intent never submits twice."""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from .artifacts import _atomic_write
from .config import ConfigError


def reserve_submission(root: Path, source_sha256: str, submission_id: str | None = None):
    identity = submission_id or uuid.uuid4().hex
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', identity):
        raise ConfigError('submission ID must contain 1–64 letters, digits, hyphens or underscores')
    directory = root / '.submissions'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (identity + '.json')
    intent = {'schema_version': 1, 'submission_id': identity, 'source_sha256': source_sha256,
              'created_at': time.time(), 'state': 'submission_pending'}
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ConfigError(f'Submission receipt already exists: {path}. Check Slurm before creating a new submission ID.') from exc
    with os.fdopen(fd, 'w') as handle:
        json.dump(intent, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def finish_submission(path: Path, result):
    intent = json.loads(path.read_text())
    output = (getattr(result, 'stdout', '') or '') + (getattr(result, 'stderr', '') or '')
    match = re.search(r'Submitted batch job (\d+)', output)
    intent.update(state='submitted' if result.returncode == 0 else 'command_failed',
                  return_code=result.returncode, job_id=match.group(1) if match else None,
                  completed_at=time.time(), output=output[-10000:])
    _atomic_write(path, (json.dumps(intent, indent=2, sort_keys=True) + '\n').encode())
