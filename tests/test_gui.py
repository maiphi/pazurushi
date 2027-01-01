"""The windows without a display, on a synthetic puzzle with the real resolver process."""

import os
import shutil
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import synth
from PIL import Image

from pazurushi import puzzle, segment, session
from pazurushi.cli import main

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from pazurushi.gui.board_view import confidence_color  # noqa: E402
from pazurushi.gui.main_window import MainWindow, turn_text  # noqa: E402
from pazurushi.gui.tray_view import load_scan  # noqa: E402

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope="module")
def solved_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("gui")
    synth.puzzle_dir(root)
    for command in (["segment"], ["sides"], ["groundtruth"], ["match"], ["score", "--truth"]):
        assert main([*command, str(root)]) == 0
    assert main(["solve", str(root)]) == 0
    return root


@pytest.fixture
def root(solved_dir: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(solved_dir, tmp_path / "puzzle"))


@pytest.fixture
def open_window(root: Path):
    app = QApplication.instance() or QApplication([])
    windows = []

    def create() -> MainWindow:
        window = MainWindow(session.open_workspace(puzzle.load(root)))
        windows.append(window)
        window.resize(1200, 800)
        window.show()
        app.processEvents()
        settle(window)
        return window

    yield create
    for window in windows:
        window.close()


def wait_for(condition, seconds: float = 30.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QTest.qWait(10)
    return condition()


def settle(window: MainWindow) -> None:
    assert wait_for(lambda: window._running is None)
    assert not window._failed, window.solver_state.text()


def spot(window: MainWindow, cell) -> QPoint:
    board = window.board
    return board.mapFromScene(*board.session.layout.cell_centre(cell))


def click(window: MainWindow, cell, modifier=Qt.KeyboardModifier.NoModifier) -> None:
    QTest.mouseClick(window.board.viewport(), LEFT, modifier, spot(window, cell))


def test_turn_text() -> None:
    assert turn_text(0.3) == "no turn"
    assert turn_text(90.0) == "turn 90° clockwise"
    assert turn_text(270.0) == "turn 90° counter-clockwise"


def test_region_is_confirmed_and_restored(open_window) -> None:
    window = open_window()
    board = window.board
    assert len(window.session.layout.poses) == 6  # fitted by the resolver
    top_left = spot(window, (0, 0)) - QPoint(20, 20)
    bottom = spot(window, (1, 1)) + QPoint(20, 20)
    QTest.mousePress(board.viewport(), LEFT, pos=top_left)
    QTest.mouseMove(board.viewport(), (top_left + bottom) / 2)
    QTest.mouseMove(board.viewport(), bottom)
    QTest.mouseRelease(board.viewport(), LEFT, pos=bottom)
    region = {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert board.selection == region
    window.confirm_action.trigger()
    assert window.session.confirmed.keys() == region
    assert not window.confirm_action.isEnabled() and window.remove_action.isEnabled()
    click(window, (0, 0))
    click(window, (0, 1), Qt.KeyboardModifier.ControlModifier)
    assert board.selection == {(0, 0), (0, 1)}
    window.remove_action.trigger()
    window.close()

    again = open_window()
    assert again.session.confirmed.keys() == {(1, 0), (1, 1)}
    assert again.progress.text() == "2 of 6 pieces confirmed"


def test_reject_and_undo_return_to_the_proposal(open_window) -> None:
    window = open_window()
    window.session.confirm([(0, 0)])
    click(window, (0, 1))
    before = window.session.placements()
    proposed = window.session.placement((0, 1))
    assert window.board.preview == ((0, 1), proposed)
    window.reject_action.trigger()
    assert ((0, 1), proposed) in window.session.decisions.rejected
    assert window.board.preview is None or window.board.preview[1] != proposed
    settle(window)
    window.undo_action.trigger()
    settle(window)
    assert window.session.placements() == before
    # Confirming now must take the proposal, not the alternative shown after the rejection.
    assert window.board.preview == ((0, 1), window.session.placement((0, 1)))
    shown = window.board.preview[1]
    window.confirm_action.trigger()
    assert window.session.confirmed[(0, 1)] == shown
    assert window.board.selection != {(0, 1)}  # went on to the next cell


def test_result_of_the_solver_keeps_the_previewed_alternative(open_window) -> None:
    window = open_window()
    for cell in window.session.frame.cells():
        window.board.select({cell})
        if window.candidates.count() > 1:
            break
    else:
        pytest.fail("no cell with an alternative")
    window.candidates.setCurrentRow(1)
    preview = window.board.preview
    assert preview[1] != window.session.placement(cell)
    window.session._outdated = True
    window._start_solver()
    settle(window)
    assert window.board.preview == preview
    window.confirm_action.trigger()
    assert window.session.confirmed[cell] == preview[1]


def test_colours_are_those_of_the_readme() -> None:
    green, yellow, red = "#00c800", "#dcdc00", "#ff3c3c"
    found = [confidence_color(c).name() for c in (1.0, 0.991, 0.989, 0.901, 0.899, 0.0)]
    assert found == [green, green, yellow, yellow, red, red]
    assert confidence_color(float("nan")).name() == "#c8c8c8"


def test_keys_do_what_the_readme_says(open_window, monkeypatch) -> None:
    window = open_window()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    board, session_ = window.board, window.session

    def press(key, modifier=Qt.KeyboardModifier.NoModifier) -> None:
        board.setFocus()
        QTest.keyClick(board, key, modifier)

    board.select({(0, 0)})
    for key, cell in (
        (Qt.Key.Key_Right, (0, 1)),
        (Qt.Key.Key_Down, (1, 1)),
        (Qt.Key.Key_Left, (1, 0)),
        (Qt.Key.Key_Up, (0, 0)),
        (Qt.Key.Key_Up, (0, 0)),  # the edge of the puzzle
    ):
        press(key)
        assert board.selection == {cell}
    press(Qt.Key.Key_P)
    assert not board.show_proposals
    press(Qt.Key.Key_P)
    assert board.show_proposals

    press(Qt.Key.Key_Return)
    assert session_.confirmed.keys() == {(0, 0)}
    assert board.selection != {(0, 0)}  # went on
    board.select({(0, 0)})
    press(Qt.Key.Key_Delete)
    assert not session_.confirmed and not session_.decisions.rejected
    press(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert session_.confirmed.keys() == {(0, 0)}
    before = session_.confirmed[0, 0]
    turned = (before.rotation + 1) % 4
    monkeypatch.setattr(session_, "rotations", lambda *_: [before.rotation, turned])
    monkeypatch.setattr(session_, "_check", lambda *_: None)
    board.select({(0, 0)})
    press(Qt.Key.Key_R)
    assert session_.confirmed[0, 0].rotation == turned
    board.select({(1, 1)})
    shown = board.preview
    press(Qt.Key.Key_X)
    assert shown in session_.decisions.rejected
    press(Qt.Key.Key_N)
    assert len(board.selection) == 1
    board.scale(3, 3)
    zoomed = board.transform().m11()
    press(Qt.Key.Key_F)
    assert board.transform().m11() < zoomed


def test_large_and_turned_scans_are_shown_as_segment_reads_them(tmp_path) -> None:
    _ = QApplication.instance() or QApplication([])
    # More than the 256 MB that Qt accepts by default.
    big = np.zeros((9000, 8000, 3), np.uint8)
    big[:, 4000:] = (10, 20, 250)
    cv2.imwrite(str(tmp_path / "big.png"), big, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    picture, size = load_scan(puzzle.Scan("big", tmp_path / "big.png"))
    assert size == (8000, 9000) and picture.height() == 4000
    color = picture.toImage().pixelColor(picture.width() * 3 // 4, 100)
    assert (color.red(), color.green(), color.blue()) == (250, 20, 10)

    # As a camera stores it: turned by the orientation tag.
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (80, 40)).save(tmp_path / "turned.png", exif=exif)
    turned = puzzle.Scan("turned", tmp_path / "turned.png")
    height, width = segment.read_scan(turned).shape[:2]
    picture, size = load_scan(turned)
    assert size == (width, height) == (picture.width(), picture.height())
    assert load_scan(puzzle.Scan("gone", tmp_path / "gone.png"))[0].isNull()


def test_pieces_are_dropped_on_cells(open_window) -> None:
    window = open_window()
    piece = window.session.placement((0, 0)).piece
    window.board.piece_dropped.emit(piece, (0, 1))  # a corner does not fit there
    assert not window.session.confirmed
    assert "no rotation" in window.statusBar().currentMessage()
    window.board.piece_dropped.emit(piece, (0, 0))
    assert window.session.confirmed[(0, 0)].piece == piece
    other = window.session.placement((0, 2)).piece
    window.board.piece_dropped.emit(other, (0, 0))
    assert "is confirmed" in window.statusBar().currentMessage()
    settle(window)


def test_tray_shows_the_wanted_piece(open_window) -> None:
    window = open_window()
    click(window, (1, 2))
    placement = window.session.placement((1, 2))
    piece = window.workspace.pieces[placement.piece]
    assert window.tray.tray == piece.tray
    assert placement.piece in window.info.text()
    window.board.select(set())
    x, y = piece.bbox[0] + piece.contour[:, 0].mean(), piece.bbox[1] + piece.contour[:, 1].mean()
    QTest.mouseClick(window.tray.viewport(), LEFT, pos=window.tray.mapFromScene(x, y))
    assert window.board.selection == {(1, 2)}


def test_a_decision_that_cannot_be_written_is_reported(open_window, monkeypatch) -> None:
    window = open_window()

    def full(_):
        raise OSError("No space left on device")

    window.board.select({(0, 0)})
    monkeypatch.setattr(session.os, "fsync", full)
    window.confirm()
    assert "cannot be written: No space" in window.statusBar().currentMessage()
    assert not window.session.confirmed
    monkeypatch.undo()
    window.confirm()
    assert window.session.confirmed.keys() == {(0, 0)}


def test_failing_solver_is_reported_once(open_window) -> None:
    window = open_window()
    window.session.request = lambda: None  # not a request: the other process raises
    window.session._outdated = True
    window._start_solver()
    assert wait_for(lambda: window._failed)
    assert "solver failed" in window.solver_state.text()
    assert window._running is None


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="cannot hold a process")
def test_a_lost_solver_process_is_started_again(open_window) -> None:
    window = open_window()
    resolver = window._resolver

    def solve() -> None:
        window._failed = False
        window.session._outdated = True
        window._start_solver()

    solve()
    settle(window)
    # Between two requests nobody notices it.
    resolver._process.kill()
    resolver._process.join()
    solve()
    settle(window)
    # Lost while it works: reported, and the next decision starts it again.
    os.kill(resolver._process.pid, signal.SIGSTOP)
    solve()
    QTest.qWait(200)
    resolver._process.kill()
    assert wait_for(lambda: window._failed)
    assert "ended unexpectedly" in window.solver_state.text()
    solve()
    settle(window)
