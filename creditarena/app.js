import { analyze, loss, quantile, times, frontier, champions, ranks } from './analysis.js';
import { compare } from './stats.js';

const $ = (id) => document.getElementById(id);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const repo = 'https://github.com/andreasgoethals/CreditRiskTFMBench';
const link = (href, text) => `<a href="${href}" target="_blank" rel="noopener">${text} ↗</a>`;
const labels = {
  AUC: 'ROC AUC',
  R2: 'R²',
  Balanced_Accuracy: 'Balanced accuracy',
  MCC: 'Matthews correlation',
  LogLoss: 'Log loss',
  Brier: 'Brier score',
  ECE: 'Calibration error (ECE)',
  KS: 'KS statistic',
  AP: 'Average precision',
  AP_adjusted: 'Adjusted AP',
  AP_minus_baseline: 'AP above baseline',
  H_Measure: 'H-measure',
  Expected_Loss_Normalized: 'Normalized expected loss',
  MAPE: 'MAPE (%)',
  Optimal_Profit: 'Best test-fold profit',
  CalibrationBias: 'Signed bias',
  MedAE: 'Median absolute error',
  MaxError: 'Maximum error',
  Explained_Variance: 'Explained variance',
  Pearson_Corr: 'Pearson correlation',
  Spearman_Corr: 'Spearman correlation',
  fit_time: 'Fit time',
  predict_time: 'Inference time',
  total_time: 'Total compute time',
  hpo_time: 'Search time',
};
const label = (k) => labels[k] || k;
const families = {
  TFM: '#2378d8',
  'Gradient boosting': '#de731c',
  'Deep tabular': '#8962ce',
  'Classical ML': '#008a7a',
};
const dot = (f) => `<span class="family"><i class="dot" style="--c:${families[f]}"></i>${f}</span>`;
const options = (items, selected) =>
  Object.entries(items)
    .map(([v, name]) => `<option value="${v}" ${v === selected ? 'selected' : ''}>${name}</option>`)
    .join('');
const fmt = (x, n = 3) =>
  !Number.isFinite(x) ? '—' : Math.abs(x) > 0 && Math.abs(x) < 0.001 ? x.toPrecision(3) : x.toFixed(n);
const pct = (x) => (100 * x).toFixed(1) + '%';
const secs = (x) =>
  x == null ? '—' : x === 0 ? '0 s' : x < 0.1 ? fmt(x * 1000, 2) + ' ms' : fmt(x, 2) + ' s';
const head = (title, note, tools = '') =>
  `<div class="head"><div><h2>${title}</h2><p>${note}</p></div><div class="tools">${tools}</div></div>`;
const card = (title, value) => `<div class="card"><small>${title}</small><strong>${value}</strong></div>`;
const method = (row) => `<button class="plain model" data-id="${row.id}">${row.name}</button>`;
const note = (text) => `<p class="note">${text}</p>`;
const table = (header, rows, cls = '') =>
  `<div class="scroll"><table class="${cls}"><thead><tr>${header}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const dialog = (title, html) => {
  $('modalTitle').textContent = title;
  $('body').innerHTML = html;
  if (!$('modal').open) $('modal').showModal();
  $('modal').scrollTop = 0;
};
const panel = $('panel');
let release,
  all,
  data,
  task = 'pd',
  view = 'board',
  sets,
  key,
  agg,
  norm,
  rank,
  rows,
  visible;
let sort = 'score',
  ascending = false,
  query = '',
  pair = [],
  clock = 'total_time',
  familyTest = false,
  zoom = 1,
  center = [0.5, 0.5],
  focus;
const direction = () =>
  rank
    ? '↓ Lower ranks are better'
    : norm
      ? '↑ Best = 1, worst = 0'
      : key === 'CalibrationBias'
        ? 'Closest to zero is best'
        : loss(key)
          ? '↓ Lower is better'
          : '↑ Higher is better';
const showValue = (x) => (rank ? fmt(x, 2) : !norm && key.endsWith('_time') ? secs(x) : fmt(x));
const summary = () =>
  rank
    ? $('agg').selectedOptions[0].text
    : `${agg === 'mean' ? 'Mean' : 'Median'} ${norm ? 'normalized ' : ''}${label(key)}`;
const cols = () => Object.fromEntries(rows.map((r) => [r.id, r.name]));
const byId = (id) => rows.find((r) => r.id === id);
const family = () => $('family').value;
const metricDirection = (k) => (k === 'CalibrationBias' ? '≈ 0' : loss(k) ? '↓' : '↑');

function reset(t) {
  familyTest = false;
  task = t;
  data = all[t];
  document.body.dataset.task = t;
  sets = Object.keys(data.datasets);
  query = '';
  sort = 'score';
  ascending = false;
  pair = [];
  zoom = 1;
  focus = null;
  clock = 'total_time';
  $('metric').innerHTML = options(
    Object.fromEntries(data.keys.map((k) => [k, label(k) + ' ' + metricDirection(k)])),
  );
  $('agg').value = 'mean';
  $('scale').value = 'raw';
  $('family').innerHTML = options({
    '': 'All families',
    ...Object.fromEntries(Object.keys(families).map((f) => [f, f])),
  });
  for (const b of $$('[data-go]')) b.setAttribute('aria-pressed', String(b.dataset.go === t));
  render();
  draw();
}
function render() {
  if (!data) return;
  const fixed = ['tests', 'pair'].includes(view);
  key = $('metric').value;
  agg = fixed ? 'mean' : $('agg').value;
  rank = agg.endsWith('Rank');
  norm = !fixed && !rank && $('scale').value === 'norm';
  $('filters').classList.toggle('fixed', fixed);
  for (const id of ['family', 'agg', 'scale'])
    $(id).parentElement.hidden = fixed || (id === 'scale' && rank);
  $('filters').classList.toggle('ranks', rank);
  $('pick').textContent =
    sets.length === Object.keys(data.datasets).length
      ? 'All datasets'
      : sets.length === 1
        ? data.datasets[sets[0]]
        : sets.length + ' selected';
  for (const b of $$('[data-view]')) {
    if (b.dataset.view === view) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  }
  rows = analyze(data, sets, key, agg, norm);
  const places = ranks(rows.map((r) => r.score));
  rows.forEach((r, i) => (r.place = places[i]));
  visible = rows.filter((r) => fixed || !family() || r.family === family());
  const hint = fixed
    ? 'Using the original five-fold mean for each dataset.'
    : rank
      ? 'Ranks use the full eligible field.'
      : norm
        ? 'Scaled within each dataset across all eligible methods. Datasets without spread are omitted.'
        : 'Five folds averaged first. Each dataset has equal weight.';
  $('status').textContent =
    `${task.toUpperCase()} · ${sets.length} dataset${sets.length === 1 ? '' : 's'} · ${rows.length} eligible methods. ${hint}`;
  if (!visible.length) {
    panel.innerHTML = head(
      'No comparable results',
      'Choose another metric, scale or family. Only complete five-fold scores enter the comparison.',
    );
    return;
  }
  ({ board, frontier: efficiency, matrix: heatmap, pair: duel, tests: statistics })[view]();
  if (rows.length < Object.keys(data.methods).length)
    panel.insertAdjacentHTML(
      'beforeend',
      note(
        'Only methods with all five measurements on each selected dataset are eligible. Missing entries never count as zero.',
      ),
    );
  if (key === 'Optimal_Profit')
    panel.insertAdjacentHTML(
      'beforeend',
      note(
        'Profit is a retrospective total at the best threshold on each test fold, in the benchmark’s relative cost units. It is not a forecast of deployed profit.',
      ),
    );
  if (key === 'MAPE')
    panel.insertAdjacentHTML(
      'beforeend',
      note(
        'MAPE is a percentage. Exact zeros are excluded. Values close to zero can make the percentage very large.',
      ),
    );
  if (key === 'CalibrationBias')
    panel.insertAdjacentHTML(
      'beforeend',
      note(
        'Bias = observed minus predicted. Positive values indicate underprediction. Ranks use distance to zero. Opposite signs can cancel in signed averages.',
      ),
    );
}
function board() {
  const title = `${task === 'pd' ? 'Default' : 'Loss'} prediction`;
  panel.innerHTML =
    head(
      title,
      `${summary()} · ${direction()} · Select a method for fold scores`,
      '<input type="search" aria-label="Find a method" placeholder="Find a method…" id="search"><button id="csv">↓ CSV</button>',
    ) +
    '<div id="ranking"></div>' +
    note(
      'The dot marks the summary, the thick line the middle 50% of dataset values, and the thin line the full range. Fold wins split equally between tied methods. Search and family filters keep the original field and ranks.',
    );
  $('search').value = query;
  $('search').oninput = (e) => {
    query = e.target.value;
    rankTable();
  };
  $('csv').onclick = download;
  rankTable();
}
function sorted() {
  const order = (a, b) =>
    typeof a[sort] === 'string' ? a[sort].localeCompare(b[sort]) : a[sort] - b[sort];
  return visible
    .filter((r) => r.name.toLowerCase().includes(query.toLowerCase().trim()))
    .sort((a, b) => (ascending ? 1 : -1) * order(a, b));
}
function rankTable() {
  const shown = sorted();
  if (!shown.length) {
    $('ranking').textContent = 'No matching methods. Clear the search or change family.';
    return;
  }
  const range = rows.flatMap((r) => r.values).filter(Number.isFinite),
    min = Math.min(...range),
    max = Math.max(...range);
  const pos = (x) => (max === min ? 50 : (100 * (x - min)) / (max - min));
  const th = (k, t, cls = '') =>
    `<th class="${cls}" ${k === sort ? 'aria-sort="' + (ascending ? 'ascending' : 'descending') + '"' : ''}><button class="sort" data-sort="${k}">${t} ${k === sort ? (ascending ? '↑' : '↓') : '↕'}</button></th>`;
  const header =
    th('score', '#', 'place') +
    th('name', 'Method', 'left') +
    th('family', 'Family', 'left optional') +
    `<th class="plot optional"><div class="head" style="margin:0"><span>${showValue(min)}</span> <span>Dataset range</span> <span>${showValue(max)}</span></div></th>` +
    th('value', rank ? 'Rank' : norm ? 'Scaled' : label(key)) +
    (!rank ? th('avgRank', 'Avg. rank', 'optional') : '') +
    th('wins', 'Fold wins');
  $('ranking').innerHTML = table(
    header,
    shown.map((r) => {
      const a = r.values.filter(Number.isFinite),
        [lo, q1, q3, hi] = [0, 0.25, 0.75, 1].map((p) => pos(quantile(a, p)));
      return `<tr data-id="${r.id}"><td class="place"><span class="${r.place <= 3 ? 'medal' : ''}">${r.place}</span></td><td class="left">${method(r)}</td><td class="left optional">${dot(r.family)}</td>
   <td class="plot optional" data-tip="${r.name} · ${summary()} = ${showValue(r.value)}&#10;Range ${showValue(Math.min(...a))} to ${showValue(Math.max(...a))}"><div class="range" style="--c:${families[r.family]}"><i style="left:${lo}%;width:${hi - lo}%"></i><b style="left:${q1}%;width:${q3 - q1}%"></b><em style="left:${pos(r.value)}%"></em></div></td>
   <td class="val">${showValue(r.value)}</td>${rank ? '' : '<td class="optional">' + fmt(r.avgRank, 2) + '</td>'}<td>${pct(r.wins)}</td></tr>`;
    }),
  );
}
function download() {
  const numbers = sorted().map((r) => [
    r.name,
    r.family,
    r.place,
    r.value,
    ...(agg === 'meanRank' ? [] : [r.avgRank]),
    r.wins,
    ...r.values,
  ]);
  const csv = [
    [
      'Method',
      'Family',
      'Position',
      rank ? summary() + ' (' + label(key) + ')' : summary(),
      ...(agg === 'meanRank' ? [] : ['Mean rank']),
      'Fold win share',
      ...sets,
    ],
    ...numbers,
  ]
    .map((row) => row.map((cell) => `"${String(cell ?? '').replaceAll('"', '""')}"`).join(','))
    .join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = `CreditArena-${release.version}-${task}-${key}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function details(id, only) {
  const r = byId(id),
    j = data.keys.indexOf(key);
  if (!r) return;
  const header =
    '<th class="left">Dataset</th>' +
    [1, 2, 3, 4, 5].map((i) => '<th>F' + i + '</th>').join('') +
    '<th>Mean</th><th>Full rank</th>';
  const rows = sets.map((d, i) =>
    only && only !== d
      ? ''
      : `<tr><td class="left">${data.datasets[d]}</td>${data.folds[d][id].map((row) => '<td>' + fmt(row[j], 4) + '</td>').join('')}<td class="val">${fmt(r.raw[i], 4)}</td><td>${r.r[i]}</td></tr>`,
  );
  dialog(
    r.name,
    dot(r.family) +
      `<h3>${label(key)} · original fold scores${key.endsWith('_time') ? ' in seconds' : ''}</h3>` +
      table(header, rows, 'details') +
      note('Ranks compare the five-fold means across eligible methods. Scroll across to see all folds.') +
      `<h3>Compute per fold</h3><div class="cards">${['total_time', 'predict_time', 'fit_time', 'hpo_time'].map((k) => card(label(k), secs(times(data, only ? [only] : sets, id, k, agg)))).join('')}</div>` +
      note(
        `${agg.startsWith('median') ? 'Median' : 'Mean'} across ${only ? 'this dataset' : 'selected datasets'}. Missing times appear as dashes.`,
      ) +
      `<button class="primary" id="versus">Compare with another method →</button>`,
  );
  $('versus').onclick = () => {
    if (only) sets = [only];
    pair = [id];
    $('modal').close();
    view = 'pair';
    render();
  };
}
function heatmap() {
  const names = sets
    .map(
      (d) =>
        `<th><button data-dataset="${d}" class="sort" title="Open leaderboard">${data.datasets[d]}</button></th>`,
    )
    .join('');
  panel.innerHTML =
    head(
      'Performance by dataset',
      `${summary()} determines row order. Darker cells indicate better results within each column.`,
    ) +
    table(
      '<th class="left stick">Method</th>' + names,
      visible.map(
        (r) =>
          `<tr><td class="left stick">${method(r)}</td>${r.values.map((x, i) => `<td class="heat" data-cell="${sets[i]}" style="--pct:${x == null ? 0 : 4 + 36 * (1 - (r.r[i] - 1) / Math.max(1, rows.length - 1))}%" data-id="${r.id}"><button class="plain" data-tip="${r.name} · ${data.datasets[sets[i]]}&#10;Rank ${r.r[i]} · ${label(key)} ${fmt(r.raw[i])}">${showValue(x)}</button></td>`).join('')}</tr>`,
      ),
      'matrix',
    ) +
    note(
      'Scroll sideways for more datasets. Select a column heading for that dataset’s leaderboard, or a cell for its five fold scores.',
    );
}

function duel() {
  if (rows.length < 2) {
    panel.innerHTML = head('Choose a broader comparison', 'At least two eligible methods are required.');
    return;
  }
  const absent = pair.filter((id) => !byId(id));
  if (absent.length) {
    panel.innerHTML = head(
      'Comparison unavailable',
      absent.map((id) => data.methods[id].name).join(', ') +
        ' lack complete measurements for ' +
        label(key) +
        '. Choose a different metric to keep your pair.',
      '<button id="replace">Select an eligible pair</button>',
    );
    $('replace').onclick = () => {
      pair = [];
      render();
    };
    return;
  }
  const a = byId(pair[0]) || rows[0],
    b = rows.find((r) => r.id === pair[1] && r !== a) || rows.find((r) => r !== a);
  pair = [a.id, b.id];
  const diff = sets.map((d, i) => a.qualityValues[i] - b.qualityValues[i]);
  const max = Math.max(...diff.map(Math.abs)) || 1;
  const pick = (n, r) =>
    `<label>Method ${n}<select id="side${n}">${options(cols(), r.id)}</select></label>`;
  panel.innerHTML =
    head(
      'Head to head',
      `Five-fold mean ${label(key)}${key.endsWith('_time') ? ' in seconds' : ''} on each dataset · ${direction()}`,
    ) +
    `<div class="inline">${pick(1, a)}<b>vs</b>${pick(2, b)}</div><h3>${diff.filter((x) => x > 0).length} wins for ${a.name} · ${diff.filter((x) => x < 0).length} for ${b.name} · ${diff.filter((x) => x === 0).length} ties</h3>` +
    table(
      `<th class="left">Dataset</th><th class="duelist">${a.name}</th><th class="plot optional">← Advantage →</th><th class="duelist">${b.name}</th><th>Gap</th>`,
      sets.map(
        (d, i) =>
          `<tr><td class="left"><button class="plain" data-dataset="${d}">${data.datasets[d]}</button></td><td>${fmt(a.raw[i], 4)}</td>
 <td class="plot optional" data-tip="${diff[i] === 0 ? 'Tie' : (diff[i] > 0 ? a : b).name + ' leads by ' + fmt(Math.abs(diff[i]), 5)}"><div class="range" style="--c:${diff[i] > 0 ? '#1666d4' : '#dc681b'}"><b style="left:${50 - (50 * Math.max(0, diff[i])) / max}%;width:${(50 * Math.abs(diff[i])) / max}%"></b><i style="left:50%;height:16px;width:1px;background:#627792"></i></div></td><td>${fmt(b.raw[i], 4)}</td><td class="val">${fmt(Math.abs(diff[i]), 4)}</td></tr>`,
      ),
      'duel',
    ) +
    note(
      'The gap is the absolute difference in scores, or in distances from zero for bias. Select a dataset name to see its leaderboard.',
    );
  for (const n of [1, 2])
    $('side' + n).onchange = (e) => {
      if (pair.includes(e.target.value)) pair.reverse();
      else pair[n - 1] = e.target.value;
      render();
    };
}
function statistics() {
  const group = familyTest ? champions(rows, task) : rows;
  const toggle = `<div class="tools seg"><button data-test="all" aria-pressed="${!familyTest}">All methods</button><button data-test="family" aria-pressed="${familyTest}">Family representatives</button></div>`;
  const title = head(
    'Statistical tests',
    `Within-dataset ranks by ${label(key)} · ${sets.length} datasets · ${group.length} methods`,
    toggle,
  );
  if (sets.length < 2 || group.length < 2 || group.length > 100 || (familyTest && group.length !== 4)) {
    panel.innerHTML =
      title +
      note(
        'Choose at least two datasets and a metric with complete results for the comparison. The family test requires all four representatives.',
      );
    return;
  }
  const result = compare(sets.map((_, i) => group.map((r) => r.qualityValues[i])));
  const { statistic, p, cd, df1, df2 } = result;
  const list = group.map((r, i) => ({ ...r, mr: result.ranks[i] })).sort((a, b) => a.mr - b.mr);
  const total = group.length;
  const explanation = familyTest
    ? 'We select the best mean rank within TFMs, gradient boosting and deep tabular models, breaking ties by median rank. We add the linear baseline and rerank these four methods. Selection and testing use the same datasets, so this comparison is exploratory.'
    : 'Each dataset contributes one ranking. Ties receive their average rank. The omnibus test asks whether the methods perform equally. It does not identify which pairs differ.';
  panel.innerHTML =
    title +
    `<div class="cards">${card('Iman–Davenport F (' + df1 + ', ' + df2 + ')', statistic === Infinity ? '∞' : fmt(statistic))}${card('p-value', p < 0.0001 ? '&lt; 0.0001' : fmt(p, 4))}${card('Friedman χ²', fmt(result.friedman, 2))}${card('Nemenyi critical difference · α = 0.05', fmt(cd, 2))}</div>` +
    note(explanation) +
    `<h3>${p < 0.05 ? 'Evidence against equal performance' : 'No rejection at the 5% level'}</h3>` +
    note(
      'Two methods clear the Nemenyi threshold when their mean ranks differ by more than the critical difference. The shaded band extends one critical difference from the leader.',
    ) +
    table(
      '<th class="left">Method</th><th>Mean rank</th><th class="plot">1 → ' +
        total +
        '</th><th>Gap to best</th><th>Exceeds CD?</th>',
      list.map(
        (r) =>
          `<tr data-id="${r.id}"><td class="left">${method(r)}</td><td class="val">${fmt(r.mr, 2)}</td><td class="plot"><div class="range" style="--c:${families[r.family]}"><b style="left:${(100 * (list[0].mr - 1)) / (total - 1)}%;width:${(100 * Math.min(total - list[0].mr, cd)) / (total - 1)}%;background:#c2d0e0"></b><em style="left:${(100 * (r.mr - 1)) / (total - 1)}%"></em></div></td><td>${fmt(r.mr - list[0].mr, 2)}</td><td>${r === list[0] ? '—' : r.mr - list[0].mr > cd ? 'Yes' : 'No'}</td></tr>`,
      ),
    );
}
function efficiency() {
  const phases = ['total_time', 'predict_time', 'fit_time', 'hpo_time'];
  const timed = visible
    .map((r) => ({ ...r, cost: times(data, sets, r.id, clock, agg) }))
    .filter((r) => r.cost != null);
  const tools = `<select aria-label="Compute measure" id="clock">${options(Object.fromEntries(phases.map((k) => [k, label(k)])), clock)}</select><button data-zoom="2" aria-label="Zoom in">＋</button><button data-zoom=".5" aria-label="Zoom out">−</button><button data-zoom="0">Fit</button>`;
  panel.innerHTML = head(
    'Efficiency frontier',
    `${summary()} · ${direction()} · ${timed.length} of ${visible.length} methods with comparable timing`,
    tools,
  );
  $('clock').onchange = (e) => {
    clock = e.target.value;
    zoom = 1;
    render();
  };
  if (rank && rows.length === 1) {
    panel.insertAdjacentHTML('beforeend', note('At least two ranked methods are needed.'));
    return;
  }
  if (!timed.length) {
    panel.insertAdjacentHTML(
      'beforeend',
      note('No complete timing data for this selection. Try another family.'),
    );
    return;
  }
  const efficient = frontier(timed),
    front = new Set(efficient.map((r) => r.id));
  if (timed.every((r) => r.cost === 0)) {
    panel.insertAdjacentHTML(
      'beforeend',
      note(
        'No search time was recorded because tuning was skipped for all eligible methods. Choose inference or total compute time for a useful comparison.',
      ) +
        table(
          '<th class="left">Method</th><th>' + summary() + '</th><th>Search time</th>',
          timed.map(
            (r) => `<tr><td class="left">${method(r)}</td><td>${showValue(r.value)}</td><td>0 s</td></tr>`,
          ),
        ),
    );
    return;
  }
  const log = timed.every((r) => r.cost > 0);
  const project = (r) => (log ? Math.log10(r.cost) : r.cost);
  const transform = (xs, mid, lower = -Infinity, upper = Infinity) => {
    const lo = Math.min(...xs),
      hi = Math.max(...xs),
      width = (hi - lo || Math.max(Math.abs(lo) * 0.1, 0.01)) * 1.18;
    const start = Math.max(lower, (lo + hi - width) / 2),
      end = Math.min(upper, (lo + hi + width) / 2);
    const span = (end - start || 0.1) / zoom;
    const offset = Math.min(end - span, Math.max(start, start + (end - start) * mid - span / 2));
    return {
      to: (x) => (x - offset) / span,
      from: (p) => offset + p * span,
      mid: (offset + span / 2 - start) / (end - start),
    };
  };
  if (zoom === 1) center = [0.5, 0.5];
  const tx = transform(timed.map(project), center[0], log ? -Infinity : 0);
  const bounded =
    norm || ['AUC', 'F1', 'AP', 'Recall', 'Accuracy', 'Balanced_Accuracy', 'Precision'].includes(key);
  const ty = transform(
    timed.map((r) => r.value),
    center[1],
    rank ? 1 : bounded || key.endsWith('_time') ? 0 : -Infinity,
    rank ? rows.length : bounded ? 1 : Infinity,
  );
  center = [tx.mid, ty.mid];
  const x = (r) => 94 + 885 * tx.to(project(r)),
    y = (r) => 363 - 330 * ty.to(r.value);
  const dotText = (r) =>
    `${r.name} · ${secs(r.cost)}&#10;${summary()} ${showValue(r.value)}${front.has(r.id) ? ' · Frontier' : ''}`;
  let svg = '';
  for (let i = 0; i <= 5; i++) {
    const a = 94 + 177 * i,
      b = 363 - 66 * i,
      v = tx.from(i / 5);
    svg += `<path d="M${a} 33V363 M94 ${b}H979" stroke="#e2e8ef" fill="none"/><text x="${a}" y="385" text-anchor="middle">${secs(log ? 10 ** v : v)}</text><text x="84" y="${b + 4}" text-anchor="end">${showValue(ty.from(i / 5))}</text>`;
  }
  if (!rank && !norm && key === 'CalibrationBias' && ty.from(0) < 0 && ty.from(1) > 0) {
    const zero = 363 - 330 * ty.to(0);
    svg += `<path d="M94 ${zero}H979" stroke="#74879d" stroke-dasharray="3 4"/><text x="982" y="${zero + 4}">Zero</text>`;
  }
  const points = timed.filter((r) => x(r) >= 94 && x(r) <= 979 && y(r) >= 33 && y(r) <= 363);
  const labels = [],
    boxes = points.map((r) => [x(r) - 9, y(r) - 9, 18, 18]);
  const free = (a, b) =>
    a[0] > b[0] + b[2] || b[0] > a[0] + a[2] || a[1] > b[1] + b[3] || b[1] > a[1] + a[3];
  for (const r of points
    .slice()
    .sort(
      (a, b) =>
        Number(b.id === focus) - Number(a.id === focus) ||
        Number(front.has(b.id)) - Number(front.has(a.id)),
    )) {
    if (!front.has(r.id) && r.id !== focus && points.length > 12) continue;
    const w = 8 * r.name.length + 10;
    for (const [dx, dy] of [
      [12, -10],
      [-w - 10, -9],
      [12, 24],
      [-w - 10, 25],
      [-w / 2, -27],
      [-w / 2, 40],
      [18, 1],
    ]) {
      const u = x(r) + dx,
        v = y(r) + dy,
        box = [u - 3, v - 15, w + 4, 21];
      if (u < 75 || u + w > 1048 || v < 16 || v > 365 || !boxes.every((b) => free(box, b))) continue;
      boxes.push(box);
      labels.push(
        `<g data-id="${r.id}"><path d="M${x(r)} ${y(r)}L${Math.max(u, Math.min(x(r), u + w - 5))} ${v - 4}" stroke="#59728b"/><text x="${u}" y="${v}" class="label">${r.name}</text></g>`,
      );
      break;
    }
  }
  const layer = (r) => (r.id === focus ? 2 : front.has(r.id) ? 1 : 0);
  const circles = points
    .slice()
    .sort((a, b) => layer(a) - layer(b))
    .map(
      (r) =>
        `<g tabindex="0" role="button" aria-label="${r.name}" data-id="${r.id}" data-tip="${dotText(r)}"><circle cx="${x(r)}" cy="${y(r)}" r="${r.id === focus ? 11 : front.has(r.id) ? 8 : 6.5}" stroke="${r.id === focus ? '#152942' : 'white'}" stroke-width="2" fill="${families[r.family]}"/></g>`,
    );
  panel.insertAdjacentHTML(
    'beforeend',
    `<div class="inline">${[...new Set(timed.map((r) => r.family))].map(dot).join('')}<span class="family">┄ Efficient methods</span></div>
 <figure><svg id="chart" viewBox="0 0 1050 430" aria-label="${summary()} against ${label(clock)}"><defs><clipPath id="window"><rect x="94" y="33" width="885" height="330"/></clipPath></defs>${svg}
 <text class="label" x="94" y="17">${summary()}</text><text class="label" x="537" y="420" text-anchor="middle">${label(clock)} per fold · ${log ? 'log' : 'linear'} scale</text>
 <polyline clip-path="url(#window)" fill="none" stroke="var(--a)" stroke-dasharray="6 4" stroke-width="2" points="${efficient.map((r) => x(r) + ',' + y(r)).join(' ')}"/>${labels.join('')}${circles.join('')}</svg></figure>` +
      note(
        'Select empty space to zoom or a dot for details. Scroll sideways on narrow screens. The frontier includes methods no other displayed method beats on time or quality while matching or improving the other. Missing times are excluded. Total = search + fit + test inference. A skipped search counts as zero.',
      ) +
      table(
        '<th class="left">Method</th><th>' +
          summary() +
          '</th><th>' +
          label(clock) +
          '</th><th>On frontier</th><th>Locate</th>',
        timed.map(
          (r) =>
            `<tr><td class="left">${method(r)}</td><td>${showValue(r.value)}</td><td>${secs(r.cost)}</td><td>${front.has(r.id) ? 'Yes' : '—'}</td><td><button data-locate="${r.id}">Show</button></td></tr>`,
        ),
      ),
  );
  $('chart').onclick = (e) => {
    if (e.target.closest('[data-id]')) return;
    const box = $('chart').getBoundingClientRect();
    center = [
      center[0] + ((((e.clientX - box.left) * 1050) / box.width - 94) / 885 - 0.5) / zoom,
      center[1] + ((363 - ((e.clientY - box.top) * 430) / box.height) / 330 - 0.5) / zoom,
    ];
    zoom = Math.min(16, zoom * 2);
    render();
  };
  panel.querySelectorAll('[data-locate]').forEach(
    (b) =>
      (b.onclick = () => {
        focus = b.dataset.locate;
        zoom = 1;
        render();
        $('chart')
          .querySelector('[data-id="' + CSS.escape(focus) + '"] circle')
          ?.scrollIntoView({ block: 'center', inline: 'center' });
      }),
  );
}

function draw() {
  for (const canvas of $$('canvas')) {
    const b = canvas.parentElement,
      active = b.getAttribute('aria-pressed') === 'true',
      pd = b.dataset.go === 'pd';
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      ctx = canvas.getContext('2d');
    canvas.width = w * 2;
    canvas.height = h * 2;
    ctx.scale(2, 2);
    const rgb = active ? (pd ? '114,221,255' : '255,210,113') : pd ? '31,123,238' : '246,126,37';
    for (let i = 0; i < 24; i++) {
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(' + rgb + ',' + (active ? 0.53 : 0.43) + ')';
      ctx.lineWidth = 0.85;
      for (let x = 0; x <= w; x++) {
        const u = x / w,
          y =
            h *
            (0.84 +
              0.018 * i -
              0.6 * u +
              0.16 * Math.sin(u * 8.7 + i * 0.105 + (pd ? 0 : 1)) -
              0.1 * Math.sin(u * 4.8 + i * 0.19));
        ctx.lineTo(x, y);
        if (i % 6 === 0 && x % 16 === 0) {
          ctx.fillStyle = active ? '#ffffffbb' : 'rgba(' + rgb + ',.8)';
          ctx.fillRect(x - 1, y - 1, 2, 2);
        }
      }
      ctx.stroke();
    }
  }
}
function burst(e) {
  if (!e.detail || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  for (let i = 0; i < 15; i++) {
    const el = document.createElement('i');
    el.className = 'burst';
    el.style.cssText = `left:${e.clientX}px;top:${e.clientY}px;background:${i % 2 ? 'var(--a)' : task === 'pd' ? '#65d9ff' : '#ffb946'}`;
    document.body.append(el);
    el.animate(
      [
        { opacity: 1 },
        {
          transform: `translate(${Math.cos(i * 2.4) * (30 + i * 3)}px,${Math.sin(i * 2.4) * (30 + i * 3)}px)`,
          opacity: 0,
        },
      ],
      { duration: 500, easing: 'ease-out' },
    ).onfinish = () => el.remove();
  }
}
$('pick').onclick = () => {
  dialog(
    'Compare datasets',
    `<div class="checks">${Object.entries(data.datasets)
      .map(
        ([id, name]) =>
          `<label><input type="checkbox" value="${id}" ${sets.includes(id) ? 'checked' : ''}> ${name}</label>`,
      )
      .join('')}</div>
 <div class="tools"><button id="all">Select all</button><button id="none">Clear</button><button id="apply" class="primary">Apply</button></div>`,
  );
  const boxes = $$('.checks input');
  const validate = () => {
    $('apply').disabled = !boxes.some((b) => b.checked);
  };
  boxes.forEach((b) => (b.onchange = validate));
  for (const id of ['all', 'none'])
    $(id).onclick = () => {
      boxes.forEach((b) => (b.checked = id === 'all'));
      validate();
    };
  $('apply').onclick = () => {
    sets = boxes.filter((b) => b.checked).map((b) => b.value);
    $('modal').close();
    zoom = 1;
    render();
  };
};
$('join').onclick = () =>
  dialog(
    'Propose a contribution',
    `<p>Suggest a public resource with a link, or discuss your own work privately. The maintainers run the official evaluations.</p>
<div class="cards">${['method', 'dataset'].map((kind) => `<div class="card"><h3>Propose a ${kind}</h3><p>${kind === 'method' ? 'Share the paper, code or checkpoint and the task it supports.' : 'Share the source, terms of use and definition of the outcome.'}</p><p>${link(repo + '/issues/new?template=' + kind + '.yml', 'Public proposal')}</p><a href="mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20${kind}">Private enquiry ↗</a></div>`).join('')}</div>
<p>Keep private code, credentials and borrower records out of issues and email. Agree on access with the maintainers first.</p><h3>Test locally with Experiment 0</h3><p>Check a Python adapter on synthetic portfolios for PD, LGD or both. You can also validate a dataset on your own machine.</p>${link(repo + '/blob/main/docs/CONTRIBUTING.md', 'Open the contribution guide')}`,
  );
$('guide').onclick = () =>
  dialog(
    'How to read CreditArena',
    `<h3>1 · Choose a prediction task</h3><p>PD predicts whether a borrower defaults. LGD estimates the share lost following default. AUC and R² are the primary scores. Arrows mark which direction is better.</p>
<h3>2 · Choose how to compare</h3><p>Each dataset contributes the mean of five held-out folds. Summarize those means or their within-dataset ranks by mean or median. The best rank is 1. Ties share the average of their rank positions. Each fold contributes one win, divided equally among methods tied for best.</p>
<p>Normalized scores put each dataset on a scale from 0 (worst) to 1 (best). Equal-score datasets contribute no normalized value. Signed bias is ranked and scaled by distance from zero. A rank or score always uses the complete eligible field, even when you hide model families.</p>
<h3>3 · Inspect the evidence</h3><p>Select a method for its fold scores. Compare individual datasets, inspect timing or use the statistical tests. Only methods with complete measurements are compared. Empty timings are unavailable. A zero search time means tuning was skipped.</p>
<p>TFM stands for tabular foundation model. Use the results for research comparisons. Performance on a particular lending portfolio may differ.</p>${link(repo, 'Benchmark protocol')} · ${link($('source').href, 'Fold data')}`,
  );
$('close').onclick = () => $('modal').close();
$('reset').onclick = () => reset(task);
for (const b of $$('[data-go]'))
  b.onclick = (e) => {
    if (task !== b.dataset.go) reset(b.dataset.go);
    burst(e);
  };
for (const b of $$('[data-view]'))
  b.onclick = () => {
    view = b.dataset.view;
    zoom = 1;
    render();
  };
for (const s of $$('#filters select'))
  s.onchange = () => {
    zoom = 1;
    sort = 'score';
    ascending = false;
    render();
  };
panel.onclick = (e) => {
  const b = e.target.closest('[data-sort],[data-test],[data-id],[data-dataset],[data-zoom]');
  if (!b) return;
  const d = b.dataset;
  if (d.sort) {
    ascending = sort === d.sort ? !ascending : ['name', 'family', 'avgRank'].includes(d.sort);
    sort = d.sort;
    rankTable();
  } else if (d.test) {
    familyTest = d.test === 'family';
    render();
  } else if (d.dataset) {
    sets = [d.dataset];
    view = 'board';
    query = '';
    render();
  } else if (d.id) {
    $('tip').hidden = true;
    details(d.id, d.cell);
  } else if (d.zoom) {
    zoom = Math.min(16, Math.max(1, zoom * Number(d.zoom)));
    focus = null;
    render();
  }
};
panel.onkeydown = (e) => {
  if (['Enter', ' '].includes(e.key) && e.target.matches('g[data-id]')) {
    e.preventDefault();
    details(e.target.dataset.id);
  }
};
document.onpointermove = (e) => {
  const t = e.target.closest('[data-tip]'),
    el = $('tip');
  el.hidden = !t || $('modal').open || e.pointerType === 'touch';
  if (!el.hidden) {
    el.textContent = t.dataset.tip;
    el.style.left = Math.max(2, Math.min(innerWidth - el.offsetWidth - 6, e.clientX + 13)) + 'px';
    el.style.top = Math.max(2, Math.min(innerHeight - el.offsetHeight - 6, e.clientY + 13)) + 'px';
  }
};
document.addEventListener(
  'scroll',
  () => {
    $('tip').hidden = true;
  },
  true,
);
window.addEventListener('resize', draw);
async function read(path) {
  const r = await fetch(path, { cache: 'no-cache' });
  if (!r.ok) throw Error('Missing ' + path);
  return r.json();
}
async function selectVersion(version) {
  release.version = version;
  const [pd, lgd] = await Promise.all(['pd', 'lgd'].map((t) => read(release.version + '/' + t + '.json')));
  all = { pd, lgd };
  $('source').href = 'https://huggingface.co/datasets/' + release.dataset + '/tree/' + release.version;
  for (const t of ['pd', 'lgd'])
    $(t).textContent =
      Object.keys(all[t].methods).length +
      ' methods · ' +
      Object.keys(all[t].datasets).length +
      ' datasets';
  reset(task);
}
async function start() {
  release = await read('release.json');
  const versions = Object.keys(release.versions || { [release.version]: release.revision }).reverse();
  if (versions.length > 1) {
    $('tag').innerHTML =
      '<select aria-label="Benchmark release" id="version">' +
      options(Object.fromEntries(versions.map((t) => [t, t])), release.version) +
      '</select>';
    $('version').onchange = async (e) => {
      e.target.disabled = true;
      try {
        await selectVersion(e.target.value);
      } catch (err) {
        panel.textContent = 'Could not load this release. Refresh to retry.';
      } finally {
        e.target.disabled = false;
      }
    };
  } else $('tag').textContent = release.version;
  await selectVersion(release.version);
}
start().catch((e) => {
  panel.textContent = 'Could not load this release. Refresh to retry.';
  console.error(e);
});
