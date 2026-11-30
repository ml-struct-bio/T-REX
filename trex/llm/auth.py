"""Private batch credentials and explicit authentication failure classification."""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat


class ClaudeAuthenticationError(RuntimeError):
    """Credential configuration failed; never include credential contents."""


def is_authentication_error(message: str) -> bool:
    text = message.lower()
    return bool(
        re.search(r"\b401\b", text)
        or "oauth access token has expired" in text
        or "authentication_error" in text
        or "claude authentication:" in text
    )


def load_token_file(env: dict[str, str]) -> bool:
    """Reload an explicitly configured file for every new CLI invocation.

    A configured but invalid file fails closed. Interactive callers that do not
    configure a file retain the CLI's normal subscription login behavior.
    """
    name = env.get("TREX_CLAUDE_TOKEN_FILE", "")
    if not name:
        return False
    try:
        fd = os.open(str(Path(name).expanduser()), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("file must be regular, owned by this user, and private (0600)")
            if not 0 < info.st_size <= 16384:
                raise ValueError("file size must be between 1 and 16384 bytes")
            token = stream.read(16385).decode("ascii").rstrip("\r\n")
            if not token or len(token) > 16384 or any(c.isspace() for c in token):
                raise ValueError("file must contain one nonempty token")
    except (OSError, UnicodeError, ValueError) as exc:
        # Neither the exception nor its chained context may disclose file bytes.
        raise ClaudeAuthenticationError(
            "Claude authentication: cannot load the configured private token file; "
            "check ownership, permissions, and store_claude_token_file.sh"
        ) from None
    env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    return True


def redact_credentials(message: str, env: dict[str, str]) -> str:
    token = env.get("CLAUDE_CODE_OAUTH_TOKEN", "")
    if token:
        message = message.replace(token, "[REDACTED]")
    return re.sub(r"sk-ant-[A-Za-z0-9_-]+", "[REDACTED]", message)
