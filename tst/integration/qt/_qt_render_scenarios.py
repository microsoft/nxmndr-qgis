# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Chunk 6 scenario for chunk 7's headless driver: render tile outlines on an offscreen canvas.

Runs inside the QGIS application process, loaded by chunk 7's driver through its
``scenario_modules`` hook (``run_qgis(..., scenario_modules=[this file])``). A scripted fake
stream (tst/unit/qt/_qt_fake_stream.py) drives InferenceController -> TileStatusPresenter
-> TilingOverlay on a 200x200 offscreen canvas over a black background, showing a 3 x 2
grid of 64-pixel tiles (192 x 128 map units). At each checkpoint the canvas is grabbed,
saved as a PNG in the run directory, and each tile's outline is located on its outer
edges (edges two tiles share are drawn twice, alpha over alpha, so only outer edges have
a single known composite): the best-matching pixel within a small window, its distance
from the expected line, the palette state it is closest to, the fraction of the edge
drawn (dashes) and the pixel on the line. The outer edges lie on the input grid's
outline, the capture bound, which the overlay draws under the tiles during a job
(CONTRACTS.md decision 49), so the expected colours are composited on the bound over the
black canvas. The driver records facts; pytest asserts on them.
"""

import sys
import time

SIZE = 200  # canvas pixels
COLS, ROWS, WINDOW = 3, 2, 64
# One map unit per pixel with every tile edge on a pixel centre: map x = 0, 64, 128, 192
# at columns 4.5, 68.5, 132.5, 196.5 and map y = 128, 64, 0 at rows 4.5, 68.5, 132.5.
EXTENT = (-4.5, -67.5, 195.5, 132.5)
OUTER_EDGES = {  # (row, col) -> outer edges of that tile in the 3 x 2 grid
    (r, c): tuple(e for e, ok in (("top", r == 0), ("bottom", r == ROWS - 1), ("left", c == 0), ("right", c == COLS - 1)) if ok)
    for r in range(ROWS)
    for c in range(COLS)
}
EDGE_CORNERS = {"top": (0, 1), "right": (1, 2), "bottom": (3, 2), "left": (3, 0)}  # UL, UR, LR, LL
BACKGROUND = (0, 0, 0)
ALONG = 8  # search +-8 px along the edge (covers a dash gap)
ACROSS = 2  # and +-2 px across it


def _composite(rgba, background=BACKGROUND):
    r, g, b, a = rgba
    return tuple(round(c * a / 255 + bc * (1 - a / 255)) for c, bc in zip((r, g, b), background))


def scenario_tile_overlay_render(h, params):
    from qgis.core import QgsCoordinateReferenceSystem, QgsPointXY, QgsRectangle
    from qgis.PyQt.QtCore import QCoreApplication
    from qgis.PyQt.QtGui import QColor

    sys.path.insert(0, params["plugin_dir"])
    sys.path.append(params["support_dir"])
    package = params["package"]
    contracts = __import__(f"{package}.contracts", fromlist=["JobEvent"])
    controller_mod = __import__(f"{package}.widgets.inference_controller", fromlist=["InferenceController"])
    tiling_mod = __import__(f"{package}.widgets.tiling", fromlist=["TilingOverlay"])
    palette = __import__(f"{package}.widgets.tile_state", fromlist=["TILE_PALETTE"]).TILE_PALETTE
    from _qt_fake_stream import FakeTileStream

    canvas, facts = h.offscreen_canvas(SIZE, QgsCoordinateReferenceSystem("EPSG:3857"))
    canvas.setCanvasColor(QColor(*BACKGROUND))
    canvas.setExtent(QgsRectangle(*EXTENT))
    QCoreApplication.processEvents()
    facts["canvas_extent"] = canvas.extent().toString()
    facts["map_units_per_pixel"] = canvas.mapUnitsPerPixel()

    tiling = contracts.TilingSpec(WINDOW, WINDOW, WINDOW, WINDOW, WINDOW, WINDOW)
    manifest = contracts.TileManifest.build(
        job_id="render-job", session_id="render-session", crs="EPSG:3857",
        geotransform=(0.0, 1.0, 0.0, float(ROWS * WINDOW), 0.0, -1.0), width=COLS * WINDOW, height=ROWS * WINDOW,
        tiling=tiling,
    )
    controller = controller_mod.InferenceController()
    overlay = tiling_mod.TilingOverlay(canvas)
    legend = tiling_mod.TileStatusLegend()
    presenter = tiling_mod.TileStatusPresenter(lambda: overlay, legend)
    presenter.bind(controller)
    h._keep.extend([controller, overlay, legend, presenter])
    bound = overlay._capture_band.strokeColor()
    edge_background = _composite((bound.red(), bound.green(), bound.blue(), bound.alpha()))
    expected_rgb = {state: _composite(style.rgba, edge_background) for state, style in palette.items()}

    script = [
        ("submit", "r0_c0"),
        ("submit", "r0_c1"),
        ("gate", "submitted"),
        ("respond", "r0_c0", "ok"),
        ("respond", "r0_c1", "error"),
        ("submit", "r0_c2"),
        ("raw", {"kind": "tile_state", "tile_id": "r1_c2", "tile_state": "cancelled", "message": "skipped: no prompt in tile"}),
        ("gate", "all_five"),
        ("submit", "r1_c0"),
        ("gate", "hold"),
    ]
    stream = FakeTileStream(manifest, script, contracts.JobEvent)
    board = controller.start_job(manifest, stream)

    def wait_for(expected, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if all(board.state(t) == s and overlay.painted_state(t) == s for t, s in expected.items()):
                return True
            time.sleep(0.005)
        return False

    def to_pixel(x, y):
        p = canvas.getCoordinateTransform().transform(QgsPointXY(x, y))
        return p.x(), p.y()

    def grab(name):
        canvas.refresh()
        QCoreApplication.processEvents()
        image = canvas.grab().toImage()
        path = h.artifact(f"overlay_{name}.png")  # the job's artifacts directory (kept on failure by CI)
        image.save(path, "PNG")
        return image, path

    def pixel(image, x, y):
        c = QColor(image.pixel(x, y))
        return (c.red(), c.green(), c.blue())

    def nearest_state(rgb):
        return min(expected_rgb, key=lambda s: sum(abs(a - b) for a, b in zip(rgb, expected_rgb[s])))

    def probe_edge(image, tile, which, state):
        """Best pixel near the midpoint of one tile edge, plus the fraction of the edge drawn."""

        first, second = EDGE_CORNERS[which]
        (x0, y0), (x1, y1) = tile.geometry[first], tile.geometry[second]
        mx, my = to_pixel((x0 + x1) / 2, (y0 + y1) / 2)
        horizontal = which in ("top", "bottom")
        want = expected_rgb[state]
        best = None
        for a in range(-ALONG, ALONG + 1):
            for c in range(-ACROSS, ACROSS + 1):
                px = int(round(mx - 0.5 + (a if horizontal else c)))
                py = int(round(my - 0.5 + (c if horizontal else a)))
                if not (0 <= px < image.width() and 0 <= py < image.height()):
                    continue
                rgb = pixel(image, px, py)
                dist = max(abs(p - q) for p, q in zip(rgb, want))
                across = abs((py + 0.5 - my) if horizontal else (px + 0.5 - mx))
                if best is None or (dist, across) < (best["distance"], best["across_px"]):
                    best = {"x": px, "y": py, "rgb": rgb, "distance": dist, "across_px": across}
        # Dash coverage along the edge's inner half (corners excluded): a pixel is drawn when it is
        # nearer the outline colour than what lies under the line (the capture bound; between
        # dashes of a cancelled outline only the bound shows).
        on_line, total = 0, 0
        length = abs(to_pixel(x1, y1)[0 if horizontal else 1] - to_pixel(x0, y0)[0 if horizontal else 1])
        for a in range(-int(length // 4), int(length // 4) + 1):
            px = int(round(mx - 0.5 + (a if horizontal else 0)))
            py = int(round(my - 0.5 + (0 if horizontal else a)))
            total += 1
            rgb = pixel(image, px, py)
            if max(abs(p - q) for p, q in zip(rgb, want)) < max(abs(p - q) for p, q in zip(rgb, edge_background)):
                on_line += 1
        best["nearest_state"] = nearest_state(best["rgb"])
        best["coverage"] = on_line / total if total else 0.0
        best["expected_rgb"] = want
        best["line_rgb"] = pixel(image, int(mx), int(my))
        return best

    def checkpoint(name, expected, visible=True):
        image, path = grab(name)
        tiles = {}
        for tile in manifest.tiles:
            if tile.tile_id not in expected:
                continue
            state = expected[tile.tile_id]
            cx, cy = to_pixel(*[(tile.geometry[0][i] + tile.geometry[2][i]) / 2 for i in (0, 1)])
            tiles[tile.tile_id] = {
                "state": state,
                "edges": {edge: probe_edge(image, tile, edge, state) for edge in OUTER_EDGES[(tile.row, tile.col)]},
                "interior_rgb": pixel(image, int(cx), int(cy)),
            }
        return {"snapshot": path, "visible": visible, "tiles": tiles, "legend": legend.counts()}

    out = {"canvas": facts, "expected_rgb": expected_rgb, "edge_background": edge_background, "checkpoints": {}}
    first = {"r0_c0": "in_flight", "r0_c1": "in_flight", "r0_c2": "pending", "r1_c0": "pending", "r1_c1": "pending",
             "r1_c2": "pending"}
    out["reached_submitted"] = wait_for(first)
    out["checkpoints"]["submitted"] = checkpoint("submitted", first)
    stream.open("submitted")

    five = dict(first, r0_c0="ok", r0_c1="error", r0_c2="in_flight", r1_c2="cancelled")
    out["reached_all_five"] = wait_for(five)
    out["checkpoints"]["all_five"] = checkpoint("all_five", five)

    overlay.set_tiles_visible(False)
    QCoreApplication.processEvents()
    out["checkpoints"]["hidden"] = checkpoint("hidden", five, visible=False)
    overlay.set_tiles_visible(True)
    stream.open("all_five")

    controller.cancel()
    cancelled = {t: ("cancelled" if s in ("pending", "in_flight") else s) for t, s in five.items()}
    out["reached_cancelled"] = wait_for(cancelled)
    out["checkpoints"]["cancelled"] = checkpoint("cancelled", cancelled)
    out["stream_error"] = stream.error
    out["board_states"] = board.states()
    controller.shutdown()
    return out


SCENARIOS = {"tile_overlay_render": scenario_tile_overlay_render}
