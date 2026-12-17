"""
K2 AeroSim — Rocket Simulation Platform
============================================
Integrated aerospace digital twin for high-power and experimental rockets.

Entry point: python main.py
"""

import sys
import os
import logging

# ── Ensure project root is in path ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Nothing from Qt or ui/ is imported at module level: main() imports them.
# Every multiprocessing worker (optimiser) and every `--run-script` helper
# (CFD meshing) executes this module's top level first. With the whole UI
# imported here, each of them loaded PyQt, pyvista, VTK and matplotlib —
# about 6 s — before doing any work.


def setup_logging():
    import io
    from logging.handlers import RotatingFileHandler
    from core.paths import user_data_dir
    # Write the log to a per-user writable dir. Next to the executable fails in
    # an installed build (Program Files is read-only) — that PermissionError
    # crashed the app at launch.
    log_file = str(user_data_dir() / "k2_crash.log")
    handlers = [
        RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=2, encoding="utf-8"),
    ]
    # In a windowed PyInstaller build there is no console, so sys.stdout (and its
    # .buffer) is None — guard it, otherwise logging setup crashes at launch.
    if getattr(sys, "stdout", None) is not None and getattr(sys.stdout, "buffer", None) is not None:
        utf8_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        handlers.insert(0, logging.StreamHandler(utf8_stdout))
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s  %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    logging.getLogger("pyvista").setLevel(logging.WARNING)
    logging.getLogger("vtk").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)


def main():
    """Launch the K2 AeroSim application."""
    setup_logging()
    logger = logging.getLogger("K2")
    logger.info("Starting K2 AeroSim...")

    # ── Global crash handlers ────────────────────────────────────────────────
    def _excepthook(exc_type, exc_value, exc_tb):
        import traceback
        msg = "UNHANDLED EXCEPTION:\n" + "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical(msg)
        sys.__excepthook__(exc_type, exc_value, exc_tb)
    sys.excepthook = _excepthook

    # Qt thread exceptions (PyQt6 re-raises on the main thread)
    try:
        from PyQt6.QtCore import qInstallMessageHandler, QtMsgType
        def _qt_msg(msg_type, context, message):
            if msg_type in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
                logger.critical(f"Qt [{msg_type.name}] {message}")
            else:
                logger.debug(f"Qt [{msg_type.name}] {message}")
        qInstallMessageHandler(_qt_msg)
    except Exception:
        pass

    # High DPI support
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"

    # QtWebEngine (Cinematic view) must be imported BEFORE the QApplication is
    # created, or Qt aborts with "Qt.AA_ShareOpenGLContexts must be set".
    try:
        import PyQt6.QtWebEngineWidgets  # noqa: F401
    except Exception:
        pass  # WebEngine optional — Cinematic tab shows an install hint instead

    from PyQt6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui import theme as ui_theme
    from ui import settings as ui_settings

    from core.version import __version__ as K2_VERSION
    app = QApplication(sys.argv)
    app.setApplicationName("K2 AeroSim")
    app.setOrganizationName("K2 AeroSim")
    app.setApplicationVersion(K2_VERSION)

    # ── App / window / taskbar icon ──────────────────────────────────────────
    # Resolve the bundled icon (under bin/, kept relative in the frozen bundle).
    from PyQt6.QtGui import QIcon
    _base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    for _name in ("k2_icon.png", "k2.ico"):
        _ip = os.path.join(_base, "bin", _name)
        if os.path.exists(_ip):
            app.setWindowIcon(QIcon(_ip))
            break
    # Windows: distinct taskbar grouping/icon (else groups under the host exe).
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("K2.AeroSim.0.1")
        except Exception:
            pass

    # Apply the saved theme (dark unless the user picked otherwise)
    ui_theme.set_mode(ui_settings.theme_mode())
    app.setStyleSheet(ui_theme.stylesheet())
    ui_theme.apply_matplotlib_theme()
    ui_settings.apply_log_level()

    # Create and show main window
    window = MainWindow()
    window.show()

    logger.info("K2 AeroSim is ready")
    sys.exit(app.exec())


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    # Frozen-safe helper execution. In a PyInstaller build sys.executable is
    # K2.exe, so a subprocess launched as [sys.executable, script.py] would
    # re-open the GUI in a new window (this broke CFD meshing). When invoked as
    # `K2.exe --run-script <file>` we run that script instead of the GUI.
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-script":
        import runpy
        _target = sys.argv[2]
        sys.argv = [_target] + sys.argv[3:]
        runpy.run_path(_target, run_name="__main__")
        sys.exit(0)
    # `K2.exe --mcp`: the MCP server over stdio (k2mcp), so an installed copy
    # serves Claude and other MCP clients without a source checkout. Before
    # main(): setup_logging writes to stdout, which here is the protocol.
    if len(sys.argv) >= 2 and sys.argv[1] == "--mcp":
        from k2mcp.server import main as mcp_main
        sys.exit(mcp_main())
    main()
