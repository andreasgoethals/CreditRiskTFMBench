// Viewport coordinates are fractions of the original plot measured from its top left.
import { frontier, loss } from './analysis.js';

export const markers = {
  TFM: ['#0072b2', '<circle r="6"/>'],
  'Gradient boosting': ['#e69f00', '<rect x="-6" y="-6" width="12" height="12"/>'],
  'Classical ML': ['#999999', '<path d="M0 -7L7 6H-7Z"/>'],
  'Deep tabular': ['#009e73', '<path d="M0 -7L7 0L0 7L-7 0Z"/>'],
};

export function ordinate(key, rank, norm, value) {
  if (rank) return value;
  if (norm) return 1 - value;
  if (key === 'CalibrationBias') return Math.abs(value);
  if (key === 'Optimal_Profit') return -value;
  return loss(key) ? value : 1 - value;
}

export const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));

export function viewport(w = 1, x = 0, y = 0, h = w) {
  w = clamp(w, 1 / 64, 1);
  h = clamp(h, 1 / 64, 1);
  return { w, h, x: clamp(x, 0, 1 - w), y: clamp(y, 0, 1 - h) };
}
export function magnify(view, factor, anchor, target = anchor) {
  const { w, h } = viewport(view.w / factor, 0, 0, view.h / factor);
  return viewport(
    w,
    view.x + anchor.x * view.w - target.x * w,
    view.y + anchor.y * view.h - target.y * h,
    h,
  );
}

// Mirror _frontier_zoom_box in experiment_plots.py. Select the densest
// near-optimal window containing the best method, then pad once more for
// points just inside the edges. Times here are already in log10 seconds.
export function detailBounds(points) {
  if (points.length < 10) return;
  const xs = points.map((p) => p.x),
    ys = points.map((p) => p.y);
  const low = Math.min(...ys),
    span = Math.max(...ys) - low;
  if (span <= 1e-9) return;
  const width = clamp(0.48 * (Math.max(...xs) - Math.min(...xs)), 0.85, 1.75);
  const best = points.find((p) => p.y === low).x;
  const near = points.filter((p) => p.y <= low + 0.36 * span).sort((a, b) => a.x - b.x);
  let count = 0,
    narrowest = Infinity,
    cluster;
  for (let i = 0; i < near.length; i++) {
    for (let j = i + 5; j < near.length; j++) {
      const w = near[j].x - near[i].x;
      if (w > width) break;
      if (near[i].x > best + 1e-9 || near[j].x < best - 1e-9) continue;
      if (j - i + 1 > count || (j - i + 1 === count && w < narrowest)) {
        count = j - i + 1;
        narrowest = w;
        cluster = near.slice(i, j + 1);
      }
    }
  }
  if (!cluster) return;
  function bounds(rows, k, pad, min) {
    const values = rows.map((p) => p[k]),
      lo = Math.min(...values),
      hi = Math.max(...values);
    const d = pad * Math.max(min, hi - lo);
    return [lo - d, hi + d];
  }
  const [l, r] = bounds(cluster, 'x', 0.16, 0.35),
    [b, t] = bounds(cluster, 'y', 0.16, 0.04);
  const inside = points.filter((p) => p.x >= l && p.x <= r && p.y >= b && p.y <= t);
  if (inside.length < 6 || points.length - inside.length < 3) return;
  const [x0, x1] = bounds(inside, 'x', 0.1, 0.35),
    [y0, y1] = bounds(inside, 'y', 0.12, 0.04);
  return [Math.min(l, x0), Math.max(r, x1), Math.min(b, y0), Math.max(t, y1)];
}
function domain(values, floor = -Infinity, ceiling = Infinity) {
  const a = Math.min(...values),
    b = Math.max(...values);
  const pad = (b - a || Math.max(Math.abs(b) * 0.05, 0.02)) * 0.15;
  const start = Math.max(floor, a - pad),
    end = Math.min(ceiling, b + pad);
  return { project: (n) => (n - start) / (end - start || 1), value: (t) => start + t * (end - start || 1) };
}

// Zero is a separate category on log axes. Never substitute a positive runtime
// for a skipped stage. The band pans and zooms with the corresponding points.
export function timeScale(costs, log) {
  const values = log ? costs.filter((t) => t > 0).map(Math.log10) : costs;
  if (!values.length) return null;
  const scale = domain(values, log ? -Infinity : 0);
  const split = log && costs.includes(0) ? 0.14 : 0;
  const project = (n) => split + (1 - split) * scale.project(n);
  return {
    split,
    project,
    position: (seconds) =>
      split && seconds === 0 ? split / 2 : project(log ? Math.log10(seconds) : seconds),
    value: (u) => scale.value((Math.max(u, split) - split) / (1 - split)),
  };
}

function ticks(lo, hi, n) {
  const span = (hi - lo) / n;
  if (!(span > 0)) return [];
  const step = 10 ** Math.floor(Math.log10(span));
  const interval = [1, 2, 2.5, 5, 10].find((d) => d * step >= span) * step;
  const count = Math.floor(hi / interval) - Math.ceil(lo / interval) + 1;
  return Array.from({ length: Math.max(0, count) }, (_, i) => (Math.ceil(lo / interval) + i) * interval);
}
function tick(n, range) {
  const digits = clamp(2 - Math.floor(Math.log10(range)), 0, 9);
  if (Math.abs(n) > 1e5 || (n !== 0 && Math.abs(n) < 1e-5)) return n.toExponential(2);
  return Number(n.toFixed(digits)).toString();
}

// Equal decimals along an axis, as few as its values need.
function tickLabels(values, range) {
  const labels = values.map((n) => tick(n, range));
  if (labels.some((s) => s.includes('e'))) return labels;
  const digits = Math.max(0, ...labels.map((s) => (s.split('.')[1] || '').length));
  return values.map((n) => n.toFixed(digits));
}

// Route short leaders to unoccupied locations. Prefer a nearer label over
// crossing another label, and leave the marker interactive if space runs out.
function annotations(points, bounds, selected, mode, compact) {
  const { left, right, top, bottom } = bounds;
  const boxes = points.map((p) => [p.x - 8, p.y - 8, p.x + 8, p.y + 8]);
  if (bounds.cue) boxes.push([left, bottom - bounds.cue, left + bounds.cue, bottom]);
  const hits = (x, y, r, b) => boxes.some(([l, t, u, v]) => x < u && r > l && y < v && b > t);
  const text = [];
  const priority = (p) => (p.id === selected ? 2 : p.efficient ? 1 : 0);
  const candidates = points.slice().sort((a, b) => priority(b) - priority(a) || a.x - b.x);
  for (const p of candidates) {
    if (p.id !== selected && (mode === 'none' || (mode === 'best' && !p.efficient))) continue;
    const size = compact ? 11 : 12;
    const w = p.name.length * size * 0.61 + 5;
    if (w > right - left - 6) continue;
    let best;
    for (const radius of [15, 25, 40, 58, 78, 101]) {
      for (const angle of [0, -1, 1, -2, 2, 4, 3, -3]) {
        const theta = (angle * Math.PI) / 4;
        const cx = p.x + Math.cos(theta) * radius,
          cy = p.y + Math.sin(theta) * radius;
        const l = clamp(
          cx - (Math.abs(angle) === 2 ? w / 2 : Math.abs(angle) > 2 ? w : 0),
          left + 3,
          right - w - 3,
        );
        const y = clamp(cy, top + 10, bottom - 10);
        if (hits(l - 4, y - 10, l + w + 3, y + 10)) continue;
        const end = clamp(p.x, l, l + w - 3);
        const dist = Math.hypot(p.x - end, p.y - y);
        const obstacle = points.some((q) => {
          if (p === q || dist < 16) return false;
          const part = clamp(((q.x - p.x) * (end - p.x) + (q.y - p.y) * (y - p.y)) / dist ** 2, 0, 1);
          return (
            part > 0.08 && Math.hypot(q.x - p.x - part * (end - p.x), q.y - p.y - part * (y - p.y)) < 7
          );
        });
        const score = dist + (obstacle ? 90 : 0);
        if (!best || score < best.score) best = { score, l, y, end };
      }
      if (best && best.score < radius + 5) break;
    }
    if (!best) continue;
    const { l, y, end } = best;
    boxes.push([l - 2, y - 9, l + w, y + 9]);
    // Stop the leader just before the text instead of running into it.
    const span = Math.hypot(end - p.x, y - p.y) || 1;
    const stop = Math.max(0, 1 - (Math.abs(end - p.x) > Math.abs(y - p.y) ? 4 : 9) / span);
    const ex = p.x + (end - p.x) * stop,
      ey = p.y + (y - p.y) * stop;
    text.push(
      `<g data-point="${p.id}"><path d="M${p.x} ${p.y}L${ex} ${ey}" stroke="#72869a" stroke-width="1"/><text x="${l}" y="${y + 4}" font-size="${size}" font-weight="${priority(p) ? 700 : 500}" fill="${priority(p) ? '#152942' : '#53647a'}" stroke="white" stroke-width="3" paint-order="stroke">${p.name}</text></g>`,
    );
  }
  return text.join('');
}

export function plot(root, rows, opts) {
  const { log, yTitle, xTitle, format, seconds, open, mode, floor, ceiling } = opts;
  const efficient = frontier(rows),
    best = new Set(efficient.map((r) => r.id));
  const dx = timeScale(
    rows.map((r) => r.cost),
    log,
  );
  const dy = domain(
    rows.map((r) => r.y),
    floor,
    ceiling,
  );
  const points = rows.map((r) => ({
    ...r,
    efficient: best.has(r.id),
    u: dx.position(r.cost),
    v: 1 - dy.project(r.y),
  }));
  const bounds = log && !dx.split && detailBounds(rows.map((r) => ({ x: Math.log10(r.cost), y: r.y })));
  function cluster() {
    if (!bounds) return;
    const [l, r, b, t] = bounds;
    return viewport(
      dx.project(r) - dx.project(l),
      dx.project(l),
      1 - dy.project(t),
      dy.project(t) - dy.project(b),
    );
  }
  const inset = cluster();
  let view = viewport(),
    focus = '',
    dragged = false,
    frame = 0,
    animation = 0,
    origin,
    scale;
  const active = new Map();
  const uid = root.id;
  root.innerHTML = `<div class="plot-title"><h3>${opts.title}</h3>
   <div role="group" aria-label="Chart controls" class="chart-tools">
     <button data-command="detail" title="Focus on the leading methods">Frontier detail</button>
     <button aria-label="Zoom out" data-command="out">−</button>
     <button aria-label="Zoom in" data-command="in">+</button>
     <button data-command="reset">Fit all</button>
     <button data-command="save" aria-label="Download chart as SVG" title="Download chart as SVG">↓ SVG</button>
   </div></div>
   <div class="plot-frame"><svg class="frontier-chart" role="group" tabindex="0" aria-label="${yTitle} against ${xTitle}. Use plus and minus to zoom, arrow keys to pan and Home to reset."></svg>
   <div class="plot-tip" hidden></div></div>
   <div class="plot-meta"><span class="view-count"></span><span>Select a point for folds · Wheel or pinch to zoom · Drag to pan</span></div>`;
  const svg = root.querySelector('svg'),
    tip = root.querySelector('.plot-tip');
  const frameBox = root.querySelector('.plot-frame');
  const btn = (cmd) => root.querySelector('[data-command="' + cmd + '"]');
  const hide = () => {
    tip.hidden = true;
  };
  const within = (p, v) => p.u >= v.x && p.u <= v.x + v.w && p.v >= v.y && p.v <= v.y + v.h;

  function paint() {
    const width = Math.max(235, Math.round(svg.clientWidth)),
      height = Math.round(svg.clientHeight);
    if (!height) return;
    const compact = width < 620;
    const left = compact ? 59 : 72,
      right = width - (compact ? 20 : 30),
      top = 34,
      bottom = height - 61;
    const w = right - left,
      h = bottom - top;
    scale = { left, top, w, h };
    const x = (u) => left + ((u - view.x) / view.w) * w,
      y = (v) => top + ((v - view.y) / view.h) * h;
    const px = (row) => x(dx.position(row.cost)),
      py = (row) => y(1 - dy.project(row.y));
    const x0 = dx.value(view.x),
      x1 = dx.value(view.x + view.w);
    const y0 = dy.value(1 - view.y - view.h),
      y1 = dy.value(1 - view.y);
    const decades = log && x1 - x0 > 1.3;
    const xt = decades ? [] : ticks(log ? 10 ** x0 : x0, log ? 10 ** x1 : x1, Math.max(2, w / 79));
    if (decades) {
      const density = w / (x1 - x0);
      const factors = density >= 150 ? [1, 2, 5] : [1];
      for (let exponent = Math.floor(x0); exponent <= Math.ceil(x1); exponent++) {
        for (const multiple of factors) {
          const power = exponent + Math.log10(multiple);
          if (power >= x0 && power <= x1) xt.push(multiple * 10 ** exponent);
        }
      }
    }
    const yt = ticks(y0, y1, h / 42);
    let grid = '',
      previous = -Infinity;
    if (dx.split && view.x < dx.split) {
      const edge = Math.min(right, x(dx.split));
      const at = x(dx.position(0));
      grid += `<rect data-zero-band="" x="${left}" y="${top}" width="${edge - left}" height="${h}" fill="#edf2f8"/>`;
      if (edge < right)
        grid += `<path d="M${edge} ${top}V${bottom}" stroke="#879aad" stroke-dasharray="4 4"/>`;
      if (at >= left && at <= right) {
        grid += `<text x="${at}" y="${bottom + 19}" text-anchor="middle" font-weight="600">0 s</text>`;
        previous = at + 10;
      }
    }
    for (const n of xt) {
      const at = x(dx.project(log ? Math.log10(n) : n));
      const tiny = n > 0 && n < 1;
      const range = log ? 10 ** x1 - 10 ** x0 : x1 - x0;
      const label = tiny ? tick(n * 1000, Math.min(range, n) * 1000) + ' ms' : tick(n, range) + ' s';
      const half = label.length * (compact ? 2.8 : 3.4);
      if (at - half < previous + 8 || at + half > width - 1) continue;
      previous = at + half;
      grid += `<path d="M${at} ${top}V${bottom}" stroke="#e1e9f1"/><text x="${at}" y="${bottom + 19}" text-anchor="middle">${label}</text>`;
    }
    const yLabels = tickLabels(yt, y1 - y0);
    for (const [i, t] of yt.entries()) {
      const at = y(1 - dy.project(t));
      grid += `<path d="M${left} ${at}H${right}" stroke="#e1e9f1"/><text x="${left - 9}" y="${at + 4}" text-anchor="end">${yLabels[i]}</text>`;
    }
    const shown = points.filter((p) => within(p, view)).map((p) => ({ ...p, x: x(p.u), y: y(p.v) }));
    const priority = (p) => (p.id === focus ? 2 : p.efficient ? 1 : 0);
    const dots = shown
      .sort((a, b) => priority(a) - priority(b))
      .map((p) => {
        const [fill, symbol] = markers[p.family];
        const selected = p.id === focus;
        return `<g tabindex="0" role="button" aria-label="${p.name}, ${seconds(p.cost)}, ${format(p.value)}" data-point="${p.id}" transform="translate(${p.x} ${p.y})">
       <circle r="10" fill="transparent"/>${selected ? '<circle r="11" stroke="#1b3552" fill="#ffffffaa" stroke-width="2"/>' : ''}
       <g fill="${fill}" opacity="${priority(p) ? 1 : 0.63}" stroke="${priority(p) ? '#182d44' : 'white'}" stroke-width="1.3" transform="scale(${priority(p) ? 1.14 : 0.96})">${symbol}</g></g>`;
      })
      .join('');
    // Horizontal segments show the best available quality up to each new budget.
    const stair =
      efficient.map((p, i) => (i ? 'H' + px(p) + 'V' : 'M' + px(p) + ' ') + py(p)).join('') +
      'H' +
      Math.max(right, px(efficient.at(-1)));
    // Keep the cue clear of data even when the best method is also the fastest.
    const cueSize = compact ? 0.72 : 1;
    const cue = 68 * cueSize;
    const collision = shown.some(
      (p) => p.x - left < cue && bottom - p.y < cue && Math.abs(p.x - left - (bottom - p.y)) < 22,
    );
    const labels = annotations(
      shown,
      { left, right, top, bottom, cue: collision ? 0 : cue },
      focus,
      mode,
      compact,
    );
    const arrow = `<g transform="translate(${collision ? left - 23 : left + 6},${collision ? height - 6 : bottom - 6}) rotate(-45) scale(${collision ? 0.57 : cueSize})" pointer-events="none">
       <path d="M0 0L16 -14V-9H78V9H16V14Z" fill="#1f801f"/><text x="44" y="4" font-size="12" font-weight="700" fill="white" text-anchor="middle">Optimal</text></g>`;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `<g font-family="Segoe UI, sans-serif" fill="#53647a" font-size="${compact ? 10 : 12}">
   <defs><clipPath id="window-${uid}"><rect x="${left}" y="${top}" width="${w}" height="${h}"/></clipPath></defs>
   <rect x="${left}" y="${top}" width="${w}" height="${h}" fill="#fcfdff" stroke="#d8e1eb"/>
   ${grid}<g font-size="${compact ? 11 : 13}" font-weight="600" fill="#243e59"><text x="${compact ? 10 : left}" y="19">${yTitle}</text><text x="${left + w / 2}" y="${height - 12}" text-anchor="middle">${xTitle} · ${log ? 'log' : 'linear'}</text></g>
   <path data-staircase="" clip-path="url(#window-${uid})" d="${stair}" fill="none" stroke="#334359" stroke-width="1.6" stroke-dasharray="6 3"/>${arrow}${labels}${dots}</g>`;
    root.querySelector('.view-count').textContent =
      `${shown.length} of ${points.length} visible · ${efficient.length} on frontier · ${Number((1 / Math.min(view.w, view.h)).toFixed(1))}×`;
    const full = view.w === 1 && view.h === 1;
    btn('out').disabled = full;
    // The full view has nothing to pan, so a vertical swipe scrolls the page.
    frameBox.classList.toggle('zoomed', !full);
    btn('in').disabled = view.w <= 1 / 64 && view.h <= 1 / 64;
  }
  function redraw() {
    hide();
    if (!frame)
      frame = requestAnimationFrame(() => {
        frame = 0;
        paint();
      });
  }
  function move(next, smooth = false) {
    cancelAnimationFrame(animation);
    if (!smooth || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      view = next;
      redraw();
      return;
    }
    const initial = view,
      start = performance.now();
    const step = (now) => {
      const t = 1 - (1 - clamp((now - start) / 180, 0, 1)) ** 3;
      const lerp = (k) => initial[k] + t * (next[k] - initial[k]);
      view = t === 1 ? next : viewport(lerp('w'), lerp('x'), lerp('y'), lerp('h'));
      redraw();
      if (t < 1) animation = requestAnimationFrame(step);
    };
    animation = requestAnimationFrame(step);
  }
  function zoom(factor, anchor, smooth = false) {
    let next = magnify(view, factor, anchor);
    if (factor > 1 && !points.some((p) => within(p, next))) {
      const cx = next.x + next.w / 2,
        cy = next.y + next.h / 2;
      const distance = (p) => Math.hypot(p.u - cx, p.v - cy);
      const nearest = points.reduce((a, b) => (distance(a) < distance(b) ? a : b));
      next = viewport(next.w, nearest.u - next.w / 2, nearest.v - next.h / 2, next.h);
    }
    move(next, smooth);
  }
  function locate(id) {
    const p = points.find((p) => p.id === id);
    if (!p) return;
    focus = id;
    move(viewport(view.w, p.u - view.w / 2, p.v - view.h / 2, view.h), true);
  }
  function detail(smooth = true) {
    if (inset) {
      move(inset, smooth);
      return;
    }
    const bestPoint = points.reduce((a, b) => (a.y < b.y ? a : b));
    const cluster = points.filter((p) => p.v > bestPoint.v - 0.3 && Math.abs(p.u - bestPoint.u) < 0.35);
    const extent = (k) => [Math.min(...cluster.map((p) => p[k])), Math.max(...cluster.map((p) => p[k]))];
    const [u0, u1] = extent('u'),
      [v0, v1] = extent('v');
    const size = clamp(Math.max(u1 - u0, v1 - v0) * 1.25, 0.13, 0.86);
    move(viewport(size, (u0 + u1 - size) / 2, (v0 + v1 - size) / 2), smooth);
  }
  const middle = { x: 0.5, y: 0.5 };
  btn('in').onclick = () => zoom(1.7, middle, true);
  btn('out').onclick = () => zoom(1 / 1.7, middle, true);
  btn('reset').onclick = () => {
    focus = '';
    move(viewport(), true);
  };
  btn('detail').onclick = () => detail();
  btn('save').onclick = () => {
    const saved = svg.cloneNode(true);
    saved.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    saved.setAttribute('width', svg.clientWidth);
    saved.setAttribute('height', svg.clientHeight);
    const a = document.createElement('a');
    a.download = opts.filename + '.svg';
    a.href = URL.createObjectURL(new Blob([saved.outerHTML], { type: 'image/svg+xml' }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  function coords(e) {
    const b = svg.getBoundingClientRect();
    return { x: (e.clientX - b.left - scale.left) / scale.w, y: (e.clientY - b.top - scale.top) / scale.h };
  }
  function hover(el) {
    const p = points.find((p) => p.id === el?.dataset.point);
    if (!p) {
      hide();
      return;
    }
    const x = scale.left + (scale.w * (p.u - view.x)) / view.w;
    const y = scale.top + (scale.h * (p.v - view.y)) / view.h;
    const nearby = points.filter(
      (q) =>
        q !== p &&
        within(q, view) &&
        Math.hypot(((q.u - p.u) * scale.w) / view.w, ((q.v - p.v) * scale.h) / view.h) < 12,
    );

    tip.textContent = `${p.name}${p.efficient ? ' · Frontier' : ''}\n${opts.metric}: ${format(p.value)}\n${opts.title}: ${seconds(p.cost)}`;
    if (nearby.length)
      tip.textContent +=
        '\nNearby: ' +
        nearby
          .slice(0, 3)
          .map((q) => q.name)
          .join(', ') +
        (nearby.length > 3 ? '…' : '');
    tip.hidden = false;
    tip.style.left = clamp(x + 14, 0, svg.clientWidth - tip.offsetWidth) + 'px';
    tip.style.top =
      clamp(
        y < tip.offsetHeight + 20 ? y + 16 : y - tip.offsetHeight - 14,
        0,
        svg.clientHeight - tip.offsetHeight,
      ) + 'px';
  }
  svg.onfocusin = (e) => hover(e.target.closest('[data-point]'));
  svg.onfocusout = svg.onpointerleave = hide;
  svg.addEventListener(
    'wheel',
    (e) => {
      const a = coords(e);
      if (a.x < 0 || a.x > 1 || a.y < 0 || a.y > 1) return;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? scale.h : 1;
      if (view.w === 1 && view.h === 1 && e.deltaY > 0 && !e.ctrlKey) return;
      e.preventDefault();
      const dx = e.deltaX * unit,
        dy = e.deltaY * unit;
      if (e.shiftKey || (Math.abs(dx) > 0 && !e.ctrlKey)) {
        move(
          viewport(
            view.w,
            view.x + ((e.shiftKey ? dy : dx) * view.w) / scale.w,
            view.y + ((e.shiftKey ? 0 : dy) * view.h) / scale.h,
            view.h,
          ),
        );
      } else zoom(Math.exp(-clamp(dy * (e.ctrlKey ? 0.009 : 0.0025), -0.7, 0.7)), a);
    },
    { passive: false },
  );
  const pointId = (e) => e.target.closest('[data-point]')?.dataset.point;
  svg.onpointerdown = (e) => {
    if (e.button !== 0 || active.size >= 2) return;
    hide();
    cancelAnimationFrame(animation);
    if (!active.size) {
      dragged = false;
      origin = { id: pointId(e), x: e.clientX, y: e.clientY };
    } else dragged = true;
    active.set(e.pointerId, coords(e));
    svg.setPointerCapture(e.pointerId);
  };
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const dist = (a, b) => Math.max(1, Math.hypot((a.x - b.x) * scale.w, (a.y - b.y) * scale.h));
  svg.onpointermove = (e) => {
    const prev = active.get(e.pointerId);
    if (!prev) {
      if (!active.size && e.pointerType !== 'touch') hover(e.target.closest('[data-point]'));
      return;
    }
    if (!dragged && Math.hypot(e.clientX - origin.x, e.clientY - origin.y) < 4) return;
    dragged = true;
    const next = coords(e);
    active.set(e.pointerId, next);
    const other = [...active.values()].find((p) => p !== next);
    move(
      other
        ? magnify(view, dist(next, other) / dist(prev, other), mid(prev, other), mid(next, other))
        : magnify(view, 1, prev, next),
    );
  };
  svg.onpointerup = (e) => {
    if (!active.delete(e.pointerId)) return;
    if (!dragged && origin.id) {
      focus = origin.id;
      redraw();
      open(focus);
    }
  };
  svg.onpointercancel = svg.onlostpointercapture = (e) => {
    active.delete(e.pointerId);
  };
  svg.onkeydown = (e) => {
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (delta)
      move(viewport(view.w, view.x + delta[0] * view.w * 0.13, view.y + delta[1] * view.h * 0.13, view.h));
    else if (e.key === 'Home') btn('reset').click();
    else if (['+', '=', '-'].includes(e.key)) zoom(e.key === '-' ? 1 / 1.5 : 1.5, middle);
    else if (['Enter', ' '].includes(e.key) && pointId(e)) {
      hide();
      open(pointId(e));
    } else return;
    e.preventDefault();
    if (delta || ['Home', '+', '=', '-'].includes(e.key)) svg.focus({ preventScroll: true });
  };
  const observer = new ResizeObserver(redraw);
  observer.observe(svg);
  paint();
  return {
    locate,
    destroy() {
      observer.disconnect();
      cancelAnimationFrame(frame);
      cancelAnimationFrame(animation);
    },
  };
}
