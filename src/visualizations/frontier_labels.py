"""Direct labels for the overview and zoom panels of efficiency frontiers."""

import matplotlib.patheffects as effects
import numpy as np
from matplotlib.lines import Line2D


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _hits_box(start, end, center, half):
    """Segment vs rectangle, using the two axes and the segment normal."""
    delta = end - start
    return (np.all(abs((start + end) / 2 - center) <= half + abs(delta) / 2, axis=-1)
            & (abs(_cross(delta, center - start)) <= (abs(delta) * half[..., ::-1]).sum(axis=-1)))


def _conflicts(p, boxes, ends, half, q, box, end, other_half):
    # Test the two directions separately. A new label can cover an existing
    # connector even when its own connector is completely clear.
    return (np.all(abs(boxes - box) <= half + other_half + [3.8, 2.1], axis=1)
            | _hits_box(q, end, boxes, half + 1.6)
            | _hits_box(p, ends, box, other_half + 1.6)
            | ((_cross(ends - p, q - p) * _cross(ends - p, end - p) < 0)
               & (_cross(end - q, p - q) * _cross(end - q, ends - q) < 0)))


def _candidates(p, half, bounds, points, obstacles, stairs):
    # Enumerate short rays from the marker to the nearest edge of the text.
    # Sliding the anchor along a horizontal edge helps with long method names.
    angles = np.arange(24) * np.pi / 12
    directions = np.round(np.c_[np.cos(angles), np.sin(angles)], 6)
    slides = directions[abs(directions[:, 1]) >= .5]
    directions = np.vstack([directions, np.tile(slides, (6, 1))])
    offsets = np.sign(directions) * half
    offsets[24:, 0] = np.repeat([-.88, -.55, -.25, .25, .55, .88], len(slides)) * half[0]
    lengths = np.array([13, 16, 19, 22, 26, 31, 36, 44, 56, 70, 88, 110, 135])
    rays = (directions * lengths[:, None, None]).reshape(-1, 2)
    boxes = p + rays + np.tile(offsets, (len(lengths), 1))
    distances = np.linalg.norm(rays, axis=1)
    unit = rays / distances[:, None]
    ends = p + rays - 1.2 * unit
    valid = np.all((boxes - half >= bounds[0] + 3) & (boxes + half <= bounds[1] - 3), axis=1)
    cost = distances + 2 * abs(unit[:, 1])
    cost += np.tile(np.r_[np.zeros(24), np.full(len(slides) * 6, 2)], len(lengths))

    # Nearby markers can almost coincide. In that case fan their connectors
    # outwards instead of rejecting every direction at the common origin.
    for q in points:
        dist = np.linalg.norm(q - p)
        cost += 3000 * np.all(abs(boxes - q) < half + 5.6, axis=1)
        cost += 7 * np.all(abs(boxes - q) < half + 9, axis=1)
        if dist > 0:
            along = np.clip(unit @ (q - p), 0, distances)
            clearance = np.linalg.norm(p + along[:, None] * unit - q, axis=1)
            cost += 2500 * (clearance < min(4.8, dist - .35))
            if dist < 10:
                cost += 7 * (1 + unit @ (q - p) / dist)

    for center, size in obstacles + stairs:
        cost += 2000 * np.all(abs(boxes - center) < half + size + 1.65, axis=1)
        cost += 6 * np.all(abs(boxes - center) < half + size + 3.8, axis=1)
        hits = _hits_box(p + 5.2 * unit, ends, center, size + 1.6)
        # A transverse crossing is preferable to tracing the staircase.
        cost += hits * np.where(abs(unit[:, size.argmin()]) < .33, 1800, 24)

    if not valid.any():
        # A custom label can be wider than its panel. Keep its midpoint inside.
        valid[:] = True
        cost += np.linalg.norm(boxes - bounds.mean(axis=0), axis=1)
    order = np.argsort(np.where(valid, cost, np.inf), kind="stable")[:valid.sum()]
    return boxes[order], ends[order], cost[order]


def _layout(points, halves, candidates):
    """Place the most constrained labels first, then shorten any long leads."""
    # Search short options first. Prune every remaining list whenever a label
    # is placed so a long name cannot be stranded in a dense cluster.
    chosen = {}
    budget = 1500

    def solve(options):
        nonlocal budget
        if not options:
            return True
        i = min(options, key=lambda k: len(options[k]))
        boxes, ends, _ = candidates[i]
        for j in options[i]:
            budget -= 1
            if budget < 0:
                return False
            remaining = {}
            for k, ids in options.items():
                if k == i:
                    continue
                others, tips, _ = candidates[k]
                bad = _conflicts(points[k], others[ids], tips[ids], halves[k],
                                 points[i], boxes[j], ends[j], halves[i])
                if bad.all():
                    break
                remaining[k] = ids[~bad]
            else:
                if solve(remaining):
                    chosen[i] = j
                    return True
        return False

    options = {i: np.flatnonzero(cost < max(93, cost[0] + 1))
               for i, (_, _, cost) in enumerate(candidates)}
    if not solve(options):
        # If a compact layout is impossible, allow longer leaders.
        chosen = dict.fromkeys(sorted(options, key=lambda k: len(options[k])))

    # Refine the layout. Prefer whitespace between adjacent names, especially
    # when they read as a single line. This also handles oversized custom text.
    for _ in range(2):
        for i in chosen:
            boxes, ends, cost = candidates[i]
            score = cost.copy()
            for k, j in chosen.items():
                if k == i or j is None:
                    continue
                other, tips, _ = candidates[k]
                score += 10000 * _conflicts(points[i], boxes, ends, halves[i],
                                            points[k], other[j], tips[j], halves[k])
                gap = abs(boxes - other[j]) - halves[i] - halves[k]
                score += 8 * np.all(gap < [8, 4], axis=1)
                score += 9 * _hits_box(points[i], ends, other[j], halves[k] + 3.2)
                score += 15 * np.all(gap < [7, 0], axis=1)
                score += 4 * np.all(gap < [12, 6], axis=1)
            chosen[i] = score.argmin()
    return [chosen[i] for i in range(len(points))]


def label_frontier(ax, xy, names, bold, colors, avoid, fontsize):
    """Lay out in physical points, then draw in axes coordinates for PDF and PNG."""
    renderer = ax.figure.canvas.get_renderer()
    scale = renderer.points_to_pixels(1)
    bounds = ax.bbox.get_points() / scale
    points = ax.transData.transform(xy) / scale
    obstacles, stairs = [], []
    for artist in avoid:
        if isinstance(artist, Line2D):
            vertices = artist.get_transform().transform_path(artist.get_path()).vertices / scale
            for u, v in zip(vertices[:-1], vertices[1:], strict=True):
                stairs.append(((u + v) / 2, abs(u - v) / 2))
        else:
            lo, hi = artist.get_window_extent(renderer).get_points() / scale
            obstacles.append(((lo + hi) / 2, (hi - lo) / 2))

    labels = [ax.text(.5, .5, name, transform=ax.transAxes, ha="center", va="center",
                      fontsize=fontsize, fontweight="bold" if strong else "normal",
                      color="#111111" if strong else "#404040", zorder=6)
              for name, strong in zip(names, bold, strict=True)]
    halves = [np.array(label.get_window_extent(renderer).size) / (2 * scale) for label in labels]
    candidates = [_candidates(p, half, bounds, points, obstacles, stairs)
                  for p, half in zip(points, halves, strict=True)]
    chosen = _layout(points, halves, candidates)
    placements = zip(points, labels, candidates, chosen, colors, strict=True)
    for p, label, (boxes, ends, _), j, color in placements:
        label.set_position((boxes[j] - bounds[0]) / (bounds[1] - bounds[0]))
        label.set_bbox(dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none"))
        line = (np.array([p, ends[j]]) - bounds[0]) / (bounds[1] - bounds[0])
        ax.add_line(Line2D(*line.T, transform=ax.transAxes, color=color, lw=.82,
                           solid_capstyle="round", zorder=3.5,
                           path_effects=[effects.withStroke(linewidth=2.2, foreground="white")]))
