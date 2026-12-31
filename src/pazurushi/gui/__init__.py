"""Desktop interface for a building session (PySide6, optional dependency ``gui``).

Only presentation and input; everything that decides something is in ``pazurushi.session``.
"""

import gc
import sys

from pazurushi.puzzle import Puzzle


def run(puzzle: Puzzle, use_reference: bool = True) -> int:
    """Open the main window and block until it is closed."""
    from PySide6.QtWidgets import QApplication

    from pazurushi import session
    from pazurushi.gui.main_window import MainWindow

    workspace = session.open_workspace(puzzle, use_reference)
    # Millions of objects stay until the end; searching them for garbage makes the window jerky.
    gc.collect()
    gc.freeze()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = MainWindow(workspace)
    window.showMaximized()
    return app.exec()
