"""Network and git calls shared by the PyTorch downloads: one retry, then the caller logs and skips."""

from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

USER_AGENT = {"User-Agent": "Mozilla/5.0 (academic research; compression-debt)"}
RETRY_WAIT_SECONDS = 10
GIT_ENVIRONMENT = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "/bin/true",
    "GIT_LFS_SKIP_SMUDGE": "1",
}


def get(url: str, timeout: int = 180) -> bytes:
    """Fetch a URL; on an error wait and try once more, then raise the second error."""
    request = urllib.request.Request(url, headers=USER_AGENT)
    try:
        return urllib.request.urlopen(request, timeout=timeout).read()
    except OSError as first:
        logger.debug("%s failed (%s); retrying once", url, first)
        time.sleep(RETRY_WAIT_SECONDS)
        return urllib.request.urlopen(request, timeout=timeout).read()


def git(args: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run git without ever asking for credentials; the caller reads the return code.

    ``safe.directory=*``: the work directory may be a shared disk whose files belong to another user, which git
    refuses to read otherwise. The downloaded code is only read, never run.
    """
    return subprocess.run(
        ["git", "-c", "safe.directory=*", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=GIT_ENVIRONMENT,
        errors="ignore",
        check=False,
    )
