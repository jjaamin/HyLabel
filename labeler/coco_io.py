from __future__ import annotations
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .models import Project, ImageAnnotation, PALETTE
from .mask_manager import MaskManager

LABELME_VERSION = "1.0.1"

# "description" carries the class name, same as "label". AnyLabeling shows the
# description in its label list, so a fixed tool banner there hid the class from
# anyone opening these files elsewhere. Nothing reads it back — load_labelme()
# builds categories from "label".


# ── Save ──────────────────────────────────────────────────────────────────────

def save_labelme(
    project: Project,
    mask_managers: Dict[int, MaskManager],
    image_dir: str,
    progress: Optional[Callable[[int, int], None]] = None,
) -> None:
    """Write one <stem>.json per image into image_dir (LabelMe format).

    progress(done, total) reports per image so the caller can show a bar;
    writing costs roughly 12ms per image, more where a brush-edited mask has to
    have its contour re-extracted.
    """
    cat_map = {c.id: c for c in project.categories}
    total = max(1, len(project.images))

    for done, img in enumerate(project.images, start=1):
        shapes: list = []
        mgr = mask_managers.get(img.image_id)

        if mgr:
            for ann in mgr.annotations():
                cat = cat_map.get(ann.cat_id)
                if cat is None:
                    continue

                if ann.original_polygons is not None:
                    # Annotation unchanged since load — write original points as-is.
                    for poly_pts in ann.original_polygons:
                        if len(poly_pts) >= 3:
                            shapes.append({
                                "label": cat.name,
                                "points": poly_pts,
                                "group_id": None,
                                "description": cat.name,
                                "shape_type": "polygon",
                                "flags": {},
                                "mask": None,
                            })
                else:
                    # Mask was brush/magic-edited — extract full-density contour.
                    contours, _ = cv2.findContours(
                        ann.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                    )
                    for c in contours:
                        if len(c) < 3:
                            continue
                        pts = c.reshape(-1, 2).tolist()
                        shapes.append({
                            "label": cat.name,
                            "points": [[float(x), float(y)] for x, y in pts],
                            "group_id": None,
                            "description": cat.name,
                            "shape_type": "polygon",
                            "flags": {},
                            "mask": None,
                        })

        img_basename = os.path.basename(img.file_path)
        stem = os.path.splitext(img_basename)[0]
        json_path = os.path.join(image_dir, stem + ".json")

        if not shapes:
            # No annotations — don't create an empty JSON file. If the user
            # removed every label, delete the existing one too: leaving it
            # brought the labels back on the next open. An image that never
            # held a label (opened but untouched, or its JSON failed to load)
            # keeps whatever file is there. The image still counts as
            # processed or the bar would stall short.
            if mgr is not None and mgr.ever_had_annotations and os.path.isfile(json_path):
                os.remove(json_path)
            if progress is not None:
                progress(done, total)
            continue

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": LABELME_VERSION,
                "flags": {},
                "shapes": shapes,
                "imagePath": img_basename,
                "imageData": None,
                "imageHeight": img.height,
                "imageWidth": img.width,
            }, f, ensure_ascii=False, indent=2)

        if progress is not None:
            progress(done, total)


# ── Load ──────────────────────────────────────────────────────────────────────

def load_labelme(
    json_dir: str,
    image_filenames: List[str],
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Project, Dict[int, MaskManager]]:
    """
    Load LabelMe JSON files from json_dir that correspond to image_filenames.
    Returns (project, mask_managers).

    progress(done, total) is called as work completes, so the caller can drive a
    progress bar. Rasterising every polygon costs roughly 17ms per image, which
    is a multi-second wait on a large folder. Both passes report into the same
    scale — reading the JSON is counted as the first half of each file's work
    and rasterising as the second — so the bar advances smoothly rather than
    filling twice.
    """
    project = Project()
    mask_managers: Dict[int, MaskManager] = {}
    label_to_cat: dict = {}
    total = max(1, len(image_filenames) * 2)
    done = 0

    def _tick() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total)

    # First pass — collect unique labels to build a stable category list
    raw: Dict[str, dict] = {}
    for fname in image_filenames:
        stem = os.path.splitext(fname)[0]
        json_path = os.path.join(json_dir, stem + ".json")
        if not os.path.isfile(json_path):
            _tick()
            continue
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        raw[fname] = data
        _tick()
        for shape in data.get("shapes", []):
            label = shape.get("label", "").strip()
            if label and label not in label_to_cat:
                cat = project.add_category(label)
                label_to_cat[label] = cat

    # Second pass — rasterize shapes per image
    skipped = len(image_filenames) - len(raw)
    for fname, data in raw.items():
        w = data.get("imageWidth", 0)
        h = data.get("imageHeight", 0)
        if w <= 0 or h <= 0:
            _tick()
            continue

        img_path = os.path.join(json_dir, fname)
        img_ann = project.get_or_create_image(img_path, w, h)
        mgr = MaskManager(w, h)

        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "polygon":
                continue
            label = shape.get("label", "").strip()
            cat = label_to_cat.get(label)
            if cat is None:
                continue
            points = shape.get("points", [])
            if len(points) < 3:
                continue
            pts_float = [[float(x), float(y)] for x, y in points]
            mask = np.zeros((h, w), dtype=np.uint8)
            MaskManager.fill_polygon_on(mask, [(p[0], p[1]) for p in pts_float])
            if mask.any():
                ann_id = mgr.add_annotation(cat.id, mask)
                ann = mgr.get_annotation(ann_id)
                if ann is not None:
                    ann.original_polygons = [pts_float]

        mask_managers[img_ann.image_id] = mgr
        _tick()

    # Files with no JSON never reach the second pass; close the gap so the bar
    # ends full instead of stalling short.
    for _ in range(skipped):
        _tick()

    return project, mask_managers


def has_labelme_annotations(folder: str, image_filenames: List[str]) -> bool:
    """Return True if at least one matching .json file exists in folder."""
    return any(
        os.path.isfile(os.path.join(folder, os.path.splitext(f)[0] + ".json"))
        for f in image_filenames
    )
