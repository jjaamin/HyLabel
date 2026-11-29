from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Brush footprints keyed by radius — see MaskManager.brush_footprint().
_FOOTPRINT_CACHE: Dict[int, np.ndarray] = {}

# Radius from which a tip is trimmed off rather than widened. Below it the
# shape has too few rows to give one up without turning square.
_TRIM_FROM = 10


@dataclass
class Annotation:
    ann_id: int
    cat_id: int
    mask: np.ndarray  # H×W uint8
    # Original polygon points loaded from LabelMe [[x,y], ...].
    # Preserved on save unless the mask was edited (then set to None).
    original_polygons: Optional[List] = field(default=None, repr=False, compare=False)
    # Tight bounds of the set pixels as (x1, y1, x2, y2), x2/y2 exclusive.
    # None means the mask is empty. Used to cull work in rgba_region().
    #
    # INVARIANT: bbox must never be smaller than the true extent, or those
    # pixels stop rendering. A too-large bbox only costs a little extra work,
    # so growing on paint and recomputing on shrink is always safe.
    bbox: Optional[Tuple[int, int, int, int]] = field(
        default=None, repr=False, compare=False)


class MaskManager:
    """
    Per-image annotation storage.
    Each committed annotation is a separate (ann_id, cat_id, mask) entry.
    Pending mask lives in canvas until Enter commits it here.
    """

    ALPHA = 150

    # Weight a later annotation gets where it overlaps an earlier one. 0.5 is
    # the plain average this used to do; 1.0 would hide the lower class
    # completely. Tune here — nothing else depends on the value.
    OVERLAP_MIX = 0.65

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._annotations: List[Annotation] = []
        self._next_id: int = 1

    @property
    def ever_had_annotations(self) -> bool:
        """True once any annotation has been added or restored here.

        Saving uses this to tell "the user removed every label" (delete the
        JSON) from "nothing was ever loaded" — a JSON that failed to load, or
        held only shapes this tool does not read, must not be deleted just
        because the image was opened.
        """
        return self._next_id > 1

    # ── bbox helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def compute_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Tight (x1, y1, x2, y2) of set pixels, x2/y2 exclusive. None if empty."""
        rows = np.any(mask, axis=1)
        if not rows.any():
            return None
        cols = np.any(mask, axis=0)
        y1 = int(np.argmax(rows))
        y2 = int(len(rows) - np.argmax(rows[::-1]))
        x1 = int(np.argmax(cols))
        x2 = int(len(cols) - np.argmax(cols[::-1]))
        return (x1, y1, x2, y2)

    @staticmethod
    def union_bbox(a: Optional[Tuple[int, int, int, int]],
                   b: Optional[Tuple[int, int, int, int]]
                   ) -> Optional[Tuple[int, int, int, int]]:
        """Smallest rect covering both, ignoring None operands."""
        if a is None:
            return b
        if b is None:
            return a
        return (min(a[0], b[0]), min(a[1], b[1]),
                max(a[2], b[2]), max(a[3], b[3]))

    def recompute_bbox(self, ann_id: int) -> None:
        """Full recompute — call after an edit that may have shrunk the mask."""
        ann = self.get_annotation(ann_id)
        if ann is not None:
            ann.bbox = self.compute_bbox(ann.mask)

    def grow_bbox(self, ann_id: int, rect: Tuple[int, int, int, int]) -> None:
        """Union rect into the annotation bbox — call after painting into it."""
        ann = self.get_annotation(ann_id)
        if ann is None:
            return
        x1, y1, x2, y2 = rect
        if x2 <= x1 or y2 <= y1:
            return
        if ann.bbox is None:
            ann.bbox = (x1, y1, x2, y2)
        else:
            bx1, by1, bx2, by2 = ann.bbox
            ann.bbox = (min(bx1, x1), min(by1, y1), max(bx2, x2), max(by2, y2))

    # ── annotation management ─────────────────────────────────────────────────

    def add_annotation(self, cat_id: int, mask: np.ndarray) -> int:
        """Commit a mask as a new annotation. Returns the new ann_id."""
        ann_id = self._next_id
        self._next_id += 1
        m = mask.copy()
        self._annotations.append(
            Annotation(ann_id, cat_id, m, bbox=self.compute_bbox(m)))
        return ann_id

    def remove_annotation(self, ann_id: int) -> None:
        self._annotations = [a for a in self._annotations if a.ann_id != ann_id]

    def get_annotation(self, ann_id: int) -> Optional[Annotation]:
        for ann in self._annotations:
            if ann.ann_id == ann_id:
                return ann
        return None

    def annotation_index(self, ann_id: int) -> int:
        for i, ann in enumerate(self._annotations):
            if ann.ann_id == ann_id:
                return i
        return -1

    def restore_annotation(self, ann_id: int, cat_id: int,
                           mask: np.ndarray, index: Optional[int] = None,
                           original_polygons: Optional[List] = None) -> None:
        """Re-insert a previously removed annotation at its original position.

        original_polygons must be passed back too — dropping it would silently
        downgrade an authored polygon to a mask-extracted outline on save.
        """
        self._annotations = [a for a in self._annotations if a.ann_id != ann_id]
        m = mask.copy()
        ann = Annotation(ann_id, cat_id, m, original_polygons=original_polygons,
                         bbox=self.compute_bbox(m))
        if index is not None:
            idx = min(index, len(self._annotations))
            self._annotations.insert(idx, ann)
        else:
            self._annotations.append(ann)
        self._next_id = max(self._next_id, ann_id + 1)

    def change_annotation_category(self, ann_id: int, new_cat_id: int) -> bool:
        for ann in self._annotations:
            if ann.ann_id == ann_id:
                ann.cat_id = new_cat_id
                return True
        return False

    def sort_by_category_order(self, cat_order: List[int]) -> None:
        order_map = {cat_id: i for i, cat_id in enumerate(cat_order)}
        self._annotations.sort(key=lambda a: order_map.get(a.cat_id, len(cat_order)))

    def annotations(self) -> List[Annotation]:
        return list(self._annotations)

    def has_any(self, cat_id: int) -> bool:
        return any(a.cat_id == cat_id and a.mask.any() for a in self._annotations)

    def active_categories(self) -> List[int]:
        seen: set = set()
        result = []
        for a in self._annotations:
            if a.mask.any() and a.cat_id not in seen:
                seen.add(a.cat_id)
                result.append(a.cat_id)
        return result

    def clear_category(self, cat_id: int) -> None:
        """Remove all annotations for a given category."""
        self._annotations = [a for a in self._annotations if a.cat_id != cat_id]

    # ── static paint helpers (operate on an external numpy mask) ─────────────

    @staticmethod
    def brush_footprint(radius: int) -> np.ndarray:
        """Pixels the brush covers, as a bool array cropped to its own extent.

        A filled circle ends in a single lone pixel at the top, bottom, left and
        right — every radius, not just some. Those four spikes are what leaves
        1px bumps sticking out of a contour after painting along an edge.

        Each is widened to three pixels rather than shaved off. Deleting the
        four rows and columns that hold one pixel also works, but it costs a
        pixel of reach on all four sides at once, and small radii have so few
        rows that the result collapses into a plain square. Widening keeps the
        circle its full 2r+1 across and still leaves nothing thinner than three
        pixels for a contour to catch on.

        Cached per radius: this runs on every brush-size change and the result
        only depends on the radius.
        """
        r = max(1, int(radius))
        cached = _FOOTPRINT_CACHE.get(r)
        if cached is not None:
            return cached

        n = 2 * r + 1
        disc = np.zeros((n, n), np.uint8)
        cv2.circle(disc, (r, r), r, 1, -1)
        f = disc.astype(bool)

        thin_rows = np.flatnonzero(f.sum(axis=1) == 1)
        thin_cols = np.flatnonzero(f.sum(axis=0) == 1)

        if r >= _TRIM_FROM:
            # Big enough that a widened tip still reads as a 3px nub jutting
            # off the rim, so drop those rows and columns instead. Losing a
            # pixel of reach on each side is nothing at this size, and the
            # silhouette stays round.
            f[thin_rows, :] = False
            f[:, thin_cols] = False
            ys, xs = np.nonzero(f)
            f = f[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        elif r > 1:
            # Too few rows to spare one: trimming here eats the shape and
            # leaves a square. Widen each tip to three pixels instead, which
            # keeps the full 2r+1 span.
            #
            # Both passes read the original counts: widening a row only ever
            # adds pixels beside a tip, never inside the extreme columns, so
            # the two cannot mask each other.
            for y in thin_rows:
                x = int(np.argmax(f[y]))
                f[y, max(0, x - 1):min(n, x + 2)] = True
            for x in thin_cols:
                y = int(np.argmax(f[:, x]))
                f[max(0, y - 1):min(n, y + 2), x] = True
        # Size 1 falls through untouched: the 5px cross cv2.circle draws is all
        # tip by construction, and at that size the tips are the tool.

        f = np.ascontiguousarray(f)
        _FOOTPRINT_CACHE[r] = f
        return f

    @staticmethod
    def _stamp_brush(mask: np.ndarray, cx: int, cy: int, radius: int,
                     value: int) -> Tuple[int, int, int, int]:
        """Write value through the brush footprint centred on (cx, cy).

        Returns the touched rect, clipped to the mask, as (x1, y1, x2, y2) with
        x2/y2 exclusive — empty when the brush misses the image entirely.
        """
        fp = MaskManager.brush_footprint(radius)
        fh, fw = fp.shape
        h, w = mask.shape
        x0, y0 = cx - fw // 2, cy - fh // 2

        sx, sy = max(0, -x0), max(0, -y0)
        dx1, dy1 = max(0, x0), max(0, y0)
        dx2, dy2 = min(w, x0 + fw), min(h, y0 + fh)
        if dx2 <= dx1 or dy2 <= dy1:
            return (0, 0, 0, 0)

        np.copyto(mask[dy1:dy2, dx1:dx2], np.uint8(value),
                  where=fp[sy:sy + (dy2 - dy1), sx:sx + (dx2 - dx1)])
        return (dx1, dy1, dx2, dy2)

    @staticmethod
    def paint_circle_on(mask: np.ndarray, cx: int, cy: int,
                        radius: int) -> Tuple[int, int, int, int]:
        return MaskManager._stamp_brush(mask, cx, cy, radius, 255)

    @staticmethod
    def erase_circle_on(mask: np.ndarray, cx: int, cy: int,
                        radius: int) -> Tuple[int, int, int, int]:
        return MaskManager._stamp_brush(mask, cx, cy, radius, 0)

    @staticmethod
    def fill_polygon_on(mask: np.ndarray,
                        points: List[Tuple[float, float]]) -> Tuple[int, int, int, int]:
        h, w = mask.shape
        pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (max(0, int(min(xs)) - 1), max(0, int(min(ys)) - 1),
                min(w, int(max(xs)) + 2), min(h, int(max(ys)) + 2))

    # ── overlay rendering ─────────────────────────────────────────────────────

    @staticmethod
    def _blend_over(acc: np.ndarray, seen: np.ndarray, hit: np.ndarray,
                    r: int, g: int, b: int) -> None:
        """Composite one colour over acc wherever hit is True, in place.

        The first annotation to reach a pixel sets it outright; each later one
        mixes itself in at OVERLAP_MIX. A class further down the order therefore
        reads more strongly without erasing what is under it, and the result
        depends on the order the caller walks the annotations in.
        """
        first = hit & ~seen
        over = hit & seen
        f = MaskManager.OVERLAP_MIX
        keep = 1.0 - f
        for k, c in enumerate((r, g, b)):
            ch = acc[:, :, k]
            np.copyto(ch, float(c), where=first)
            # acc = acc*(1-f) + c*f, as two in-place steps so that no temporary
            # the size of the region is allocated per annotation.
            np.multiply(ch, keep, out=ch, where=over)
            np.add(ch, c * f, out=ch, where=over)
        np.logical_or(seen, hit, out=seen)

    def rgba_region(self, x1: int, y1: int, x2: int, y2: int,
                    cat_colors: Dict[int, Tuple[int, int, int]],
                    pending_mask: Optional[np.ndarray] = None,
                    pending_cat_id: int = -1,
                    hidden_cats: Optional[Set[int]] = None) -> np.ndarray:
        """RGBA composite of committed annotations + optional pending mask.

        Annotations are composited in list order, so the caller controls which
        class wins an overlap — see sort_by_category_order(). Categories in
        hidden_cats are skipped entirely; the pending mask is always drawn, so
        hiding the class being painted does not make the brush invisible.
        """
        h, w = y2 - y1, x2 - x1
        acc = np.zeros((h, w, 3), dtype=np.float32)
        seen = np.zeros((h, w), dtype=bool)
        skip = hidden_cats or frozenset()

        for ann in self._annotations:
            bb = ann.bbox
            if bb is None or ann.cat_id in skip:
                continue
            bx1, by1, bx2, by2 = bb
            # Reject annotations whose bounds miss the requested region entirely.
            # This is what keeps the cost proportional to what is actually
            # visible rather than to (annotation count × image area).
            if bx2 <= x1 or bx1 >= x2 or by2 <= y1 or by1 >= y2:
                continue
            # Work only on the intersection of the bbox and the region.
            ix1, iy1 = max(x1, bx1), max(y1, by1)
            ix2, iy2 = min(x2, bx2), min(y2, by2)

            hit = ann.mask[iy1:iy2, ix1:ix2] > 0
            if not hit.any():
                continue
            r, g, b = cat_colors.get(ann.cat_id, (255, 0, 0))
            # Views into acc/count — np.add(where=) writes through in place.
            # This is ~3x faster than boolean fancy indexing (`a[hit] += r`),
            # which allocates a gather buffer on every call.
            sub_acc = acc[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
            self._blend_over(sub_acc,
                             seen[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1],
                             hit, r, g, b)

        if pending_mask is not None and pending_cat_id >= 0 and pending_mask.any():
            hit = pending_mask > 0
            r, g, b = cat_colors.get(pending_cat_id, (255, 0, 0))
            self._blend_over(acc, seen, hit, r, g, b)

        out = np.zeros((h, w, 4), dtype=np.uint8)
        if seen.any():
            out[seen, :3] = np.clip(acc[seen], 0, 255).astype(np.uint8)
            out[seen, 3] = self.ALPHA
        return out

    def full_rgba(self, cat_colors: Dict[int, Tuple[int, int, int]],
                  pending_mask: Optional[np.ndarray] = None,
                  pending_cat_id: int = -1,
                  hidden_cats: Optional[Set[int]] = None) -> np.ndarray:
        return self.rgba_region(0, 0, self.width, self.height, cat_colors,
                                pending_mask, pending_cat_id, hidden_cats)

    # ── contour / boundary helpers ────────────────────────────────────────────

    @staticmethod
    def boundary_rgba(mask: np.ndarray) -> np.ndarray:
        """RGBA image with boundary pixels drawn white — pixel-perfect outline."""
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        boundary = mask & ~eroded
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[boundary > 0] = [255, 255, 255, 230]
        return rgba

    @staticmethod
    def _orient_like(poly: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """poly wound the same way round as ref, so arcs walk in one direction."""
        def signed_area(p: np.ndarray) -> float:
            x, y = p[:, 0], p[:, 1]
            return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if signed_area(poly) * signed_area(ref) < 0:
            return poly[::-1].copy()
        return poly

    @staticmethod
    def _runs(flags: np.ndarray) -> List[Tuple[bool, int, int]]:
        """Maximal runs of equal flags as (value, start, end_exclusive)."""
        edges = np.flatnonzero(np.diff(flags.astype(np.int8))) + 1
        bounds = np.concatenate(([0], edges, [len(flags)]))
        return [(bool(flags[bounds[i]]), int(bounds[i]), int(bounds[i + 1]))
                for i in range(len(bounds) - 1)]

    @staticmethod
    def splice_polygons(old_polygons: List, old_mask: np.ndarray,
                        new_mask: np.ndarray, pad: int = 2
                        ) -> Optional[List[List[List[float]]]]:
        """Outline of new_mask that keeps the vertices a brush stroke never reached.

        A brush stroke only alters the boundary where it landed, but re-deriving
        the whole outline from the mask replaces every authored vertex with a
        pixel staircase — an 18-point polygon comes back as ~540 points, none of
        them the originals. This walks the new contour, keeps the mask-derived
        points where the stroke actually changed pixels, and substitutes the
        original vertices everywhere else.

        Returns None when the result cannot be trusted (no polygon to preserve,
        or the spliced outline no longer describes the mask). The caller must
        then fall back to extracting the outline from the mask wholesale.
        """
        olds = [np.asarray(p, dtype=np.float64)
                for p in (old_polygons or []) if len(p) >= 3]
        if not olds:
            return None

        changed = (old_mask > 0) ^ (new_mask > 0)
        if not changed.any():
            return [[[float(x), float(y)] for x, y in p] for p in olds]

        # Grow the changed area so the whole newly drawn edge counts as new:
        # the pixels just outside a stroke keep their value but their boundary
        # is still the stroke's, and pinning those to old vertices would drag
        # the new edge back onto the old one.
        k = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
        touched = cv2.dilate(changed.astype(np.uint8), k) > 0

        contours, _ = cv2.findContours(
            new_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        result: List[List[List[float]]] = []
        for c in contours:
            if len(c) < 3:
                continue
            pts = c.reshape(-1, 2).astype(np.float64)
            flags = touched[pts[:, 1].astype(np.int32), pts[:, 0].astype(np.int32)]

            if flags.all():
                # Entirely new geometry (a detached blob the stroke created).
                result.append(pts.tolist())
                continue

            old = min(olds, key=lambda o: float(
                np.linalg.norm(o.mean(axis=0) - pts.mean(axis=0))))
            old = MaskManager._orient_like(old, pts)

            if not flags.any():
                # Untouched contour — the authored polygon still describes it.
                result.append([[float(x), float(y)] for x, y in old])
                continue

            spliced = MaskManager._splice_one(pts, flags, old)
            if spliced is None:
                return None
            result.append(spliced)

        if not result:
            return None

        # The outline is what gets saved, so verify it still draws the mask.
        check = np.zeros_like(new_mask)
        for poly in result:
            if len(poly) >= 3:
                MaskManager.fill_polygon_on(check, [(p[0], p[1]) for p in poly])
        area = max(1, int(np.count_nonzero(new_mask)))
        if int(np.count_nonzero((check > 0) ^ (new_mask > 0))) > max(64, area // 100):
            return None
        return result

    @staticmethod
    def _nearest_segment(old: np.ndarray, p: np.ndarray) -> int:
        """Index i of the segment old[i]->old[i+1] that p lies closest to.

        Segments, not vertices: on a sparse polygon the nearest vertex can be
        half an edge away, and snapping a seam to it would cut that whole edge
        out of the outline.
        """
        a = old
        b = np.roll(old, -1, axis=0)
        ab = b - a
        denom = (ab * ab).sum(axis=1)
        denom[denom == 0] = 1e-12
        t = np.clip(((p - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab
        return int(np.argmin(np.linalg.norm(proj - p, axis=1)))

    @staticmethod
    def _splice_one(pts: np.ndarray, flags: np.ndarray,
                    old: np.ndarray) -> Optional[List[List[float]]]:
        """One contour: mask points where flags is True, old vertices elsewhere."""
        # Start on a touched point so no run wraps around the array end.
        first = int(np.argmax(flags))
        pts = np.roll(pts, -first, axis=0)
        flags = np.roll(flags, -first)
        n = len(old)

        out: List[List[float]] = []
        for is_new, s, e in MaskManager._runs(flags):
            if is_new:
                out.extend([[float(x), float(y)] for x, y in pts[s:e]])
                continue
            # Untouched run. Keep its two endpoints -- they sit on the mask
            # boundary and hold the seam in place -- and put the authored
            # vertices back in between.
            head, tail = pts[s], pts[e - 1]
            ia = MaskManager._nearest_segment(old, head)
            ib = MaskManager._nearest_segment(old, tail)
            start = (ia + 1) % n
            if start <= ib:
                arc = old[start:ib + 1]
            else:
                arc = np.vstack((old[start:], old[:ib + 1]))
            out.append([float(head[0]), float(head[1])])
            out.extend([[float(x), float(y)] for x, y in arc])
            if e - 1 != s:
                out.append([float(tail[0]), float(tail[1])])

        return out if len(out) >= 3 else None

    @staticmethod
    def extract_cp_contours(mask: np.ndarray) -> List[List[Tuple[float, float]]]:
        """Full-density contour points at pixel centres (+0.5) for control-point
        dragging.

        CHAIN_APPROX_NONE is mandatory here: these points are not display-only —
        _commit_contour_edit() re-rasterizes the mask from them and writes them
        to Annotation.original_polygons. Any approximation (TC89_L1, approxPolyDP)
        would silently discard boundary detail on every edit.
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        result = []
        for c in contours:
            if len(c) < 3:
                continue
            result.append([(float(p[0][0]) + 0.5, float(p[0][1]) + 0.5) for p in c])
        return result
