"""Exclusive lock on an open file, on Unix and Windows."""

import os
import sys
from typing import IO

if sys.platform == "win32":
    import msvcrt

    # Windows locks a range of bytes, which nobody else can read while it is locked. A byte far
    # behind the end of the file leaves the content readable, e.g. for backups.
    _LOCKED_BYTE = 1 << 30

    def _locking(file: IO[bytes], mode: int) -> None:
        fd = file.fileno()
        position = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, _LOCKED_BYTE, os.SEEK_SET)
        try:
            msvcrt.locking(fd, mode, 1)
        finally:
            os.lseek(fd, position, os.SEEK_SET)

    def lock(file: IO[bytes]) -> None:
        """Raise ``OSError`` at once if the file is locked already."""
        _locking(file, msvcrt.LK_NBLCK)

    def unlock(file: IO[bytes]) -> None:
        _locking(file, msvcrt.LK_UNLCK)

else:
    import fcntl

    def lock(file: IO[bytes]) -> None:
        """Raise ``OSError`` at once if the file is locked already."""
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def unlock(file: IO[bytes]) -> None:
        fcntl.flock(file, fcntl.LOCK_UN)
