"""Main window: the board, the tray of the wanted piece and the alternatives for a cell."""

import math
from concurrent.futures import Future

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from pazurushi.assemble import upright_angle
from pazurushi.board import STEP, Cell, Placement
from pazurushi.gui.board_view import BoardView
from pazurushi.gui.pixmaps import PiecePixmaps
from pazurushi.gui.tray_view import TrayView
from pazurushi.session import InvalidMove, SessionError, Workspace

MESSAGE_MS = 6000
ICON_PX = 96


def turn_text(degrees: float) -> str:
    """How far to turn a piece that lies as on its scan; positive is clockwise."""
    turn = round((degrees + 180.0) % 360.0 - 180.0)
    if turn == 0:
        return "no turn"
    return f"turn {abs(turn)}° {'clockwise' if turn > 0 else 'counter-clockwise'}"


class MainWindow(QMainWindow):
    # From the resolver's thread into the GUI thread.
    _resolved = Signal(object)

    def __init__(self, workspace: Workspace):
        super().__init__()
        self.workspace = workspace
        self.session = workspace.session
        self.pixmaps = PiecePixmaps(
            workspace.puzzle.pieces_dir, workspace.pieces, self.session.sides
        )
        self.setWindowTitle(f"{workspace.puzzle.name} – pazurushi")

        self.board = BoardView(self.session, workspace.pieces, self.pixmaps)
        self.board.selection_changed.connect(self._selection_changed)
        self.board.piece_dropped.connect(self._piece_dropped)
        self.tray = TrayView(workspace.puzzle, workspace.pieces, self.pixmaps)
        self.tray.piece_clicked.connect(self._tray_piece_clicked)
        self.trays = QComboBox()
        for tray in self.tray.trays:
            self.trays.addItem(tray, tray)
        self.trays.activated.connect(self._tray_chosen)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.candidates = QListWidget()
        self.candidates.setViewMode(QListWidget.ViewMode.IconMode)
        self.candidates.setMovement(QListWidget.Movement.Static)
        self.candidates.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.candidates.setIconSize(QSize(ICON_PX, ICON_PX))
        self.candidates.setSpacing(4)
        self.candidates.currentItemChanged.connect(self._candidate_changed)

        side = QSplitter(Qt.Orientation.Vertical)
        for widgets in ((self.info, self.trays, self.tray), (self.candidates,)):
            box = QWidget()
            column = QVBoxLayout(box)
            column.setContentsMargins(0, 0, 0, 0)
            for w in widgets:
                column.addWidget(w)
            side.addWidget(box)
        side.setSizes([600, 300])
        split = QSplitter()
        split.addWidget(self.board)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([1300, 460])
        self.setCentralWidget(split)

        self.progress = QLabel()
        self.solver_state = QLabel()
        self.statusBar().addPermanentWidget(self.solver_state)
        self.statusBar().addPermanentWidget(self.progress)
        self._make_actions()

        self._failed = False
        self._running: Future | None = None
        self._resolver = workspace.start_resolver()
        self._resolved.connect(self._take_result)
        # Whether the user picked the previewed piece from the alternatives.
        self._chosen = False
        self._first_result = True
        self._changed()
        self.board.setFocus()

    def _make_actions(self) -> None:
        bar = self.addToolBar("Actions")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        def action(text: str, tip: str, keys: list, call, checkable: bool = False) -> QAction:
            a = QAction(text, self)
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.setToolTip(f"{tip} ({', '.join(k.toString() for k in a.shortcuts())})")
            a.setCheckable(checkable)
            a.triggered.connect(call)
            bar.addAction(a)
            return a

        self.confirm_action = action(
            "Confirm", "The selected pieces fit", ["Return", "Enter"], self.confirm
        )
        self.reject_action = action(
            "Reject", "The shown piece does not belong here", ["X"], self.reject
        )
        self.remove_action = action(
            "Take back", "The selected pieces are not confirmed any more", ["Del"], self.remove
        )
        self.rotate_action = action(
            "Rotate", "Next rotation of a confirmed piece that fits", ["R"], self.rotate
        )
        self.undo_action = action("Undo", "Take back the last action", ["Ctrl+Z"], self.undo)
        bar.addSeparator()
        action("Next", "Next proposal at the confirmed region", ["N"], self.go_to_next)
        action("Show all", "Fit the puzzle into the window", ["F"], self.board.show_all)
        self.proposals_action = action(
            "Proposals", "Show the solver's proposal", ["P"], self._toggle_proposals, True
        )
        self.proposals_action.setChecked(True)
        for key, direction in (("Up", 0), ("Right", 1), ("Down", 2), ("Left", 3)):
            a = QAction(self.board)
            a.setShortcut(QKeySequence(key))
            a.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            a.triggered.connect(lambda _=False, d=direction: self._move_selection(d))
            self.board.addAction(a)

    # --- decisions ---

    def _only_cell(self) -> Cell | None:
        return next(iter(self.board.selection)) if len(self.board.selection) == 1 else None

    def confirm(self) -> None:
        cell = self._only_cell()
        preview = self.board.preview
        if cell is not None and preview is not None and self.session.placement(cell) != preview[1]:
            done = self._attempt(lambda: self.session.place(*preview))
        else:
            count = self._attempt(lambda: self.session.confirm(self.board.selection))
            done = bool(count)
            if count and cell is None:
                self.statusBar().showMessage(f"{count} pieces confirmed", MESSAGE_MS)
        if done and cell is not None:
            self._go_on_from(cell)

    def reject(self) -> None:
        cell = self._only_cell()
        if cell is None:
            self.statusBar().showMessage("Select a single cell to reject its piece", MESSAGE_MS)
            return
        placement = self.board.preview[1] if self.board.preview else None
        self._attempt(lambda: self.session.reject(cell, placement))

    def remove(self) -> None:
        self._attempt(lambda: self.session.remove(self.board.selection))

    def undo(self) -> None:
        self._attempt(self.session.undo)

    def rotate(self) -> None:
        cell = self._only_cell()
        placement = self.session.confirmed.get(cell) if cell is not None else None
        if placement is None:
            self.statusBar().showMessage("Select a single confirmed piece", MESSAGE_MS)
            return
        fits = set(self.session.rotations(cell, placement.piece))
        turns = [(placement.rotation + k) % 4 for k in (1, 2, 3)]
        new = next((r for r in turns if r in fits), None)
        if new is None:
            self.statusBar().showMessage("Fits in no other rotation", MESSAGE_MS)
        else:
            self._attempt(lambda: self.session.place(cell, Placement(placement.piece, new)))

    def _piece_dropped(self, piece: str, cell: Cell) -> None:
        if cell == self.session.cell_of(piece) and cell in self.session.confirmed:
            return
        rotations = self.session.rotations(cell, piece)
        if not rotations and cell not in self.session.confirmed:
            self.statusBar().showMessage(f"{piece} fits this cell in no rotation", MESSAGE_MS)
            return
        placement = Placement(piece, rotations[0] if rotations else 0)
        if self._attempt(lambda: self.session.place(cell, placement)):
            self.board.select({cell})

    def _attempt(self, decide):
        """Run a decision; returns its result, or True if it has none, and False if it was
        refused."""
        try:
            result = decide()
        except InvalidMove as e:
            self.statusBar().showMessage(f"Not possible: {e}", MESSAGE_MS)
            return False
        except (OSError, SessionError) as e:
            self.statusBar().showMessage(f"Session file cannot be written: {e}")
            return False
        self._failed = False
        self._changed()
        return True if result is None else result

    # --- navigation ---

    def go_to_next(self) -> None:
        selection = self.board.selection
        self._go_on_from(min(selection) if selection else (0, 0))

    def _go_on_from(self, cell: Cell) -> None:
        following = self.session.next_cell(cell)
        if following is not None:
            self.board.select({following})
            self.board.show_cell(following)

    def _move_selection(self, direction: int) -> None:
        cell = self._only_cell()
        if cell is None:
            return
        dr, dc = STEP[direction]
        to = (cell[0] + dr, cell[1] + dc)
        if self.session.frame.contains(to):
            self.board.select({to})
            self.board.show_cell(to)

    def _toggle_proposals(self, shown: bool) -> None:
        self.board.show_proposals = shown
        self.board.refresh()

    # --- display ---

    def _changed(self, keep_preview: bool = False) -> None:
        """After every decision and every result of the solver. A result must not replace the
        alternative the user is trying out; after a decision the proposal counts again."""
        self._list_candidates(keep_preview)
        self._show()
        self._start_solver()

    def _selection_changed(self) -> None:
        self._list_candidates()
        self._show()

    def _list_candidates(self, keep_preview: bool = False) -> None:
        """The proposal of the selected cell and its alternatives; the current one is previewed."""
        cell = self._only_cell()
        previous = self.board.preview
        self.board.preview = None
        self.candidates.blockSignals(True)
        self.candidates.clear()
        if cell is not None and cell not in self.session.confirmed:
            hyps = [(h.placement, h.confidence) for h in self.session.alternatives(cell)]
            proposed = self.session.placement(cell)
            if proposed is not None and proposed not in [p for p, _ in hyps]:
                hyps.insert(0, (proposed, 0.0))
            for placement, confidence in hyps:
                self._add_candidate(cell, placement, confidence, placement == proposed)
            choices = [p for p, _ in hyps]
            # Without a proposal the best alternative is shown until the solver has a new one.
            kept = keep_preview and self._chosen and previous is not None and previous[0] == cell
            current = previous[1] if kept else proposed
            if choices:
                row = choices.index(current) if current in choices else 0
                self.candidates.setCurrentRow(row)
                self.board.preview = (cell, choices[row])
            self._chosen = bool(kept and current in choices)
        self.candidates.blockSignals(False)

    def _add_candidate(
        self, cell: Cell, placement: Placement, confidence: float, proposed: bool
    ) -> None:
        lines = [f"{confidence:.1%}" + (" proposed" if proposed else "")]
        at = self.session.cell_of(placement.piece)
        if at is not None and at != cell:
            lines.append(f"now at {at[0] + 1}, {at[1] + 1}")
        item = QListWidgetItem(
            QIcon(self.pixmaps.laid_out(placement.piece, placement.rotation)), "\n".join(lines)
        )
        item.setToolTip(placement.piece)
        item.setData(Qt.ItemDataRole.UserRole, placement)
        self.candidates.addItem(item)

    def _candidate_changed(self, item: QListWidgetItem | None) -> None:
        cell = self._only_cell()
        if item is not None and cell is not None:
            self.board.preview = (cell, item.data(Qt.ItemDataRole.UserRole))
            self._chosen = True
            self._show()

    def _wanted(self) -> dict[Cell, Placement]:
        """The pieces the user is working on."""
        if self.board.preview is not None:
            return dict([self.board.preview])
        found = {c: self.session.placement(c) for c in sorted(self.board.selection)}
        return {c: p for c, p in found.items() if p is not None}

    def _show(self) -> None:
        session = self.session
        self.board.refresh()
        wanted = self._wanted()
        pieces = {p.piece for p in wanted.values()}
        trays = {tray: 0 for tray in self.tray.trays}
        # Where the pieces still have to be fetched.
        for cell, p in wanted.items():
            if len(wanted) == 1 or cell not in session.confirmed:
                trays[self.workspace.pieces[p.piece].tray] += 1
        for i, (tray, count) in enumerate(trays.items()):
            self.trays.setItemText(i, f"{tray}  ({count} selected)" if count else tray)
        if any(trays.values()) and not trays.get(self.tray.tray):
            self.tray.show_tray(next(t for t, n in trays.items() if n))
        elif self.tray.tray is None and trays:
            self.tray.show_tray(next(iter(trays)))
        self.trays.setCurrentIndex(self.trays.findData(self.tray.tray))
        self.tray.mark(pieces, {p.piece for p in session.confirmed.values()})
        self.info.setText(self._describe(wanted))

        single = self._only_cell()
        self.confirm_action.setEnabled(bool(wanted.keys() - session.confirmed.keys()))
        self.reject_action.setEnabled(single is not None and bool(wanted))
        self.remove_action.setEnabled(bool(self.board.selection & session.confirmed.keys()))
        self.rotate_action.setEnabled(single in session.confirmed)
        self.undo_action.setEnabled(session.can_undo)
        self.progress.setText(
            f"{len(session.confirmed)} of {len(self.workspace.pieces)} pieces confirmed"
        )

    def _describe(self, wanted: dict[Cell, Placement]) -> str:
        if len(wanted) != 1:
            return f"{len(self.board.selection)} cells selected" if self.board.selection else ""
        (cell, p), *_ = wanted.items()
        piece = self.workspace.pieces[p.piece]
        angle = math.degrees(upright_angle(self.session.sides[p.piece], p.rotation))
        state = "confirmed" if self.session.confirmed.get(cell) == p else "not confirmed"
        return (
            f"<b>{p.piece}</b> on row {cell[0] + 1}, column {cell[1] + 1} ({state})<br>"
            f"in tray {piece.tray}, {turn_text(angle)}"
        )

    def _tray_chosen(self, index: int) -> None:
        self.tray.show_tray(self.trays.itemData(index))
        self.tray.mark(
            {p.piece for p in self._wanted().values()},
            {p.piece for p in self.session.confirmed.values()},
        )

    def _tray_piece_clicked(self, piece: str) -> None:
        cell = self.session.cell_of(piece)
        if cell is None:
            self.statusBar().showMessage(f"{piece} is not part of the proposal", MESSAGE_MS)
        else:
            self.board.select({cell})
            self.board.show_cell(cell)

    # --- solver ---

    def _start_solver(self) -> None:
        if self._running is not None or self._failed or not self.session.outdated:
            return
        self.solver_state.setText("solving …")
        self._running = self._resolver.submit(self.session.request())
        self._running.add_done_callback(self._resolved.emit)

    def _take_result(self, future: Future) -> None:
        if future is not self._running:
            return
        self._running = None
        self.solver_state.setText("")
        try:
            update = future.result()
        except Exception as e:  # any failure in the other process
            # Not repeated before the next decision: the same request would fail again.
            self._failed = True
            reason = str(e) if isinstance(e, SessionError) else f"{type(e).__name__}: {e}"
            self.solver_state.setText(f"solver failed: {reason}")
            return
        accepted = self.session.accept(update)
        self._changed(keep_preview=True)
        if accepted and self._first_result:
            # Until now the pieces lay on an estimated grid.
            self._first_result = False
            self.board.show_all()

    # --- window ---

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # After the layout of the window is settled.
        QTimer.singleShot(0, self.board.show_all)

    def closeEvent(self, event) -> None:
        self._running = None
        self._resolver.close()
        self.session.close()
        super().closeEvent(event)
