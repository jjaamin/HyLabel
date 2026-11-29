"""Drive the real MainWindow (offscreen Qt) with mouse and key events to check:

  A. Removing every label on an image and saving deletes its JSON, so the
     labels do not come back on the next open; delete-all + Ctrl+Z + save
     writes them back.
  B. An image whose JSON holds only shapes this tool does not read (a
     rectangle from another tool) is opened and saved, and the JSON is kept.
  C. With a label selected (edit mode), a polygon closed by double-click
     ends edit mode, so Enter commits it.

File and message dialogs are stubbed (folder = a temporary one, questions
answered Yes), and QSettings go to an ini file in the temporary folder, so
nothing outside it is touched, including the app's saved settings.

    python tools/check_save_and_polygon.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PyQt6.QtCore import QPointF, QSettings, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

W, H = 300, 200


def poly(x1, y1, x2, y2) -> dict:
    return {"label": "cat", "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "group_id": None,
            "description": "cat", "shape_type": "polygon", "flags": {}, "mask": None}


def write_json(folder: Path, stem: str, shapes: list) -> None:
    (folder / f"{stem}.json").write_text(json.dumps({
        "version": "1.0.1", "flags": {}, "shapes": shapes, "imagePath": stem + ".png",
        "imageData": None, "imageHeight": H, "imageWidth": W}), encoding="utf-8")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="hylabel-check-"))
    app = QApplication(sys.argv)
    import labeler.window as window_mod
    from labeler.window import MainWindow

    # The window reads and writes QSettings("HyLabel", "HyLabel") (last
    # folder, model, gamma...), which is the registry on Windows. Hand it an
    # ini file in the temporary folder instead so a run never touches the
    # user's real settings.
    ini = str(tmp / "settings.ini")
    window_mod.QSettings = lambda *a, **k: QSettings(ini, QSettings.Format.IniFormat)

    results = []

    def check(name: str, ok, extra: str = "") -> None:
        results.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + (f"  ({extra})" if extra else ""), flush=True)

    try:
        for n in "abc":
            cv2.imwrite(str(tmp / f"{n}.png"), np.full((H, W, 3), 90, np.uint8))
        write_json(tmp, "a", [poly(10, 10, 60, 60), poly(100, 100, 150, 150)])
        write_json(tmp, "b", [{"label": "box", "points": [[5, 5], [50, 50]], "shape_type": "rectangle"}])

        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(tmp))
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
        QMessageBox.information = staticmethod(lambda *a, **k: None)
        QMessageBox.warning = staticmethod(lambda *a, **k: None)
        QMessageBox.critical = staticmethod(lambda *a, **k: print("CRITICAL", a[1:]))

        w = MainWindow()
        w.resize(1200, 800)
        w.show()
        app.processEvents()
        w._open_folder()
        app.processEvents()

        def select_image(row: int) -> None:
            w._img_list.setCurrentRow(row)
            app.processEvents()

        def mgr():
            return w._mask_managers[w.current_img_ann.image_id]

        vp = w.canvas.viewport()

        def at(x, y):
            return w.canvas.mapFromScene(QPointF(x, y))

        def click(x, y) -> None:
            QTest.mouseClick(vp, Qt.MouseButton.LeftButton, pos=at(x, y))
            app.processEvents()

        def enter() -> None:
            QTest.keyClick(w.canvas, Qt.Key.Key_Return)
            app.processEvents()

        # C: polygon closed by double-click while a label is selected
        select_image(2)  # c.png, no JSON
        w.canvas.fit_view()
        app.processEvents()
        w._act_draw.trigger()
        app.processEvents()
        for pt in ((20, 20), (80, 20), (80, 80), (20, 80)):
            click(*pt)
        enter()
        check("C first polygon committed by Enter", len(mgr().annotations()) == 1)
        first_mask = mgr().annotations()[0].mask.copy()
        w._label_list.setCurrentRow(0)
        app.processEvents()
        check("C label selected -> edit mode", w.canvas.is_editing)
        w._act_draw.trigger()
        app.processEvents()
        for pt in ((150, 100), (250, 100), (250, 180), (150, 180)):
            click(*pt)
        # QTest.mouseDClick delivers the double-click press alone, which drops
        # the vertex the preceding click placed, as a real double-click does.
        QTest.mouseDClick(vp, Qt.MouseButton.LeftButton, pos=at(150, 180))
        app.processEvents()
        check("C double-click close leaves edit mode", not w.canvas.is_editing)
        enter()
        anns = mgr().annotations()
        check("C Enter commits the new polygon", len(anns) == 2, f"{len(anns)} labels")
        if len(anns) == 2:
            pts = (anns[1].original_polygons or [[]])[0]
            want = [(150, 100), (250, 100), (250, 180)]
            ok = len(pts) >= 3 and all(abs(px - x) < 1 and abs(py - y) < 1
                                       for (px, py), (x, y) in zip(pts, want))
            check("C new polygon follows the clicks", ok, str(pts))
            check("C first label untouched", np.array_equal(anns[0].mask, first_mask))

        # A: remove every label on a.png and save
        select_image(0)
        check("A a.png loads 2 labels", len(mgr().annotations()) == 2)
        w._act_labels_clear.trigger()
        app.processEvents()
        check("A Ctrl+Delete clears all labels", len(mgr().annotations()) == 0)
        w._save()
        app.processEvents()
        check("A a.json deleted on save", not (tmp / "a.json").exists())

        # B: rectangle-only JSON, opened but never held a label
        select_image(1)
        w._save()
        app.processEvents()
        check("B b.json kept on save", (tmp / "b.json").exists())
        b = json.loads((tmp / "b.json").read_text(encoding="utf-8")) if (tmp / "b.json").exists() else None
        check("B b.json content unchanged", b is not None and b["shapes"][0]["shape_type"] == "rectangle")
        c = tmp / "c.json"
        check("C c.json written with 2 shapes",
              c.exists() and len(json.loads(c.read_text(encoding="utf-8"))["shapes"]) == 2)

        # A, undo: delete-all + Ctrl+Z + save writes the labels back
        select_image(2)
        w._act_labels_clear.trigger()
        app.processEvents()
        w._act_undo.trigger()
        app.processEvents()
        w._save()
        app.processEvents()
        check("A delete-all + undo + save keeps c.json with 2 shapes",
              c.exists() and len(json.loads(c.read_text(encoding="utf-8"))["shapes"]) == 2)

        # A, reopen: a fresh window reads the folder from disk
        w2 = MainWindow()
        w2._open_folder()
        w2._img_list.setCurrentRow(0)
        app.processEvents()
        n = len(w2._mask_managers[w2.current_img_ann.image_id].annotations())
        check("A reopened a.png has no labels", n == 0, f"{n} labels")
        w.close()
        w2.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
