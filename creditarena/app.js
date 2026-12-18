import { analyze, loss, quantile, times, frontier, champions, ranks } from './analysis.js';
import { plot, markers, ordinate } from './frontier.js';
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
const families = Object.fromEntries(Object.entries(markers).map(([name, [color]]) => [name, color]));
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
  plots = [],
  axis = 'log',
  annotations = 'best',
  costAgg = 'median',
  chart = 'Table',
  whiskers = true,
  rates;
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
    ? $('agg').selectedOptions[0].text + ' · ' + label(key)
    : `${agg === 'mean' ? 'Mean' : 'Median'} ${norm ? 'normalized ' : ''}${label(key)}`;
const cols = () => Object.fromEntries(rows.map((r) => [r.id, r.name]));
const byId = (id) => rows.find((r) => r.id === id);
const family = () => $('family').value;
const metricDirection = (k) => (k === 'CalibrationBias' ? '≈ 0' : loss(k) ? '↓' : '↑');

const metricGroups = {
  pd: {
    Discrimination: ['AUC', 'Gini', 'KS', 'H_Measure'],
    'Precision–recall': ['AP', 'AP_adjusted', 'AP_minus_baseline'],
    'Probability & calibration': ['Brier', 'LogLoss', 'ECE', 'CalibrationBias'],
    Classification: ['Accuracy', 'Balanced_Accuracy', 'F1', 'MCC', 'Precision', 'Recall'],
    'Cost & return': ['Expected_Loss_Normalized', 'Optimal_Profit'],
  },
  lgd: {
    'Goodness of fit': ['R2', 'Explained_Variance'],
    'Prediction error': ['MAE', 'MedAE', 'MAPE', 'MaxError', 'RMSE', 'MSE'],
    Association: ['Pearson_Corr', 'Spearman_Corr'],
    Calibration: ['CalibrationBias'],
  },
};
function metrics(selected) {
  const groups = { ...metricGroups[task] };
  if (view !== 'frontier') groups['Compute time'] = ['total_time', 'fit_time', 'predict_time', 'hpo_time'];
  $('metric').innerHTML = Object.entries(groups)
    .map(([group, items]) => {
      const fields = items
        .filter((k) => data.keys.includes(k))
        .map((k) => [k, label(k) + ' ' + metricDirection(k)]);
      return fields.length
        ? `<optgroup label="${group}">${options(Object.fromEntries(fields), selected)}</optgroup>`
        : '';
    })
    .join('');
}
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

  clock = 'total_time';
  axis = 'log';
  costAgg = 'median';
  annotations = 'best';
  metrics();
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
  for (const g of plots) g.destroy();
  plots = [];
  $('tip').hidden = true;
  metrics($('metric').value);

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
  rows.forEach((r, i) => {
    r.place = places[i];
    r.position = rows.findIndex((a) => a.score === r.score) + 1;
    r.top = r.r.filter((x) => x <= 3).length;
    r.rawValue = r.raw[0];
  });
  if (
    !['score', 'wins', 'name', 'family'].includes(sort) &&
    !(
      (sort === 'rawValue' && rank && single()) ||
      (sort === 'top' && !single()) ||
      (sort === 'value' && !(rank && single()))
    )
  ) {
    sort = 'score';
    ascending = false;
  }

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
  if (key === 'hpo_time')
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        'Zero search time means tuning was skipped. Tied methods receive the average of their positions.',
      ),
    );
  if (rows.length < Object.keys(data.methods).length)
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        rows.length +
          ' of ' +
          Object.keys(data.methods).length +
          ' methods have complete measurements. Missing values never count as zero.',
      ),
    );
  if (key === 'Optimal_Profit')
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        'Profit is a retrospective total at the best threshold on each test fold, in the benchmark’s relative cost units. It is not a forecast of deployed profit.',
      ),
    );
  if (key === 'MAPE')
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        'MAPE is a percentage. Exact zeros are excluded. Values close to zero can make the percentage very large.',
      ),
    );
  if (key === 'CalibrationBias')
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        'Bias = observed minus predicted. Positive values indicate underprediction. Ranks use distance to zero. Opposite signs can cancel in signed averages.',
      ),
    );
}

const noun = (n, s) => n + ' ' + s + (n === 1 ? '' : 's');
function badge(r) {
  const metals = [
    ['#ffce42', '#ad6601'],
    ['#c4d2e0', '#66788b'],
    ['#e7995b', '#90431e'],
  ];
  const medal = r.place <= 3 ? metals[r.position - 1] : null;
  const crown = medal
    ? `<svg aria-hidden="true" viewBox="0 0 32 19" fill="${medal[0]}" stroke="${medal[1]}" stroke-width="1.25" stroke-linejoin="round"><path d="M5 14 2 5l8 4 6-7 6 7 8-4-3 9z"/><rect x="5" y="14" width="22" height="3.5" rx="1.5"/><circle cx="2" cy="5" r="1.5"/><circle cx="16" cy="2" r="1.5"/><circle cx="30" cy="5" r="1.5"/><path d="M14 10l2-3 2 3-2 2z" stroke="none" fill="white"/></svg>`
    : '';
  return `<td class="place"><span>${crown}${r.place}</span></td>`;
}
const single = () => sets.length === 1;
const spread = (r) =>
  single()
    ? data.folds[sets[0]][r.id].map((f) => f[data.keys.indexOf(key)])
    : r.values.filter(Number.isFinite);
const spreadValue = (x) => (single() ? (key.endsWith('_time') ? secs(x) : fmt(x)) : showValue(x));
const spreadLabel = () => (single() ? 'Fold range · original' : 'Dataset range');
function board() {
  const title = `${task === 'pd' ? 'Default' : 'Loss'} prediction`;
  const switcher = `<div class="seg switch" role="group" aria-label="Leaderboard view">${['Table', 'Bars'].map((name, i) => `<button data-chart="${name}" aria-pressed="${chart === name}"><svg width="15" height="14" aria-hidden="true" viewBox="0 0 16 16" stroke="currentColor" fill="none">${i ? '<path stroke-width="3" d="M1 3h14M1 8h10M1 13h6"/>' : '<path stroke-width="1.5" d="M1 2h14v12H1zM1 6h14M1 10h14M6 2v12"/>'}</svg>${name}</button>`).join('')}</div>`;
  panel.innerHTML =
    head(
      title,
      `${summary()} · ${direction()} · Select a method for fold scores`,
      switcher +
        '<input type="search" aria-label="Find a method" placeholder="Find a method…" id="search"><button id="csv">↓ CSV</button>',
    ) +
    '<div id="ranking"></div>' +
    note(
      'Positions and fold wins use all eligible methods, including hidden families. Ties share the fold win equally.' +
        (!single() ? ' Top 3 counts datasets where the method ranks third or better.' : ''),
    );
  for (const b of $$('[data-chart]'))
    b.onclick = () => {
      chart = b.dataset.chart;
      render();
    };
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
function bars(shown) {
  const canRange = !single() || (!rank && !norm);
  const range = whiskers && canRange;
  const vals = rows.flatMap((r) => (range ? spread(r) : [r.value]));
  const lo = Math.min(0, ...vals),
    hi = Math.max(0, ...vals);
  const pos = (x) => (100 * (x - lo)) / (hi - lo || 1),
    zero = pos(0);
  const marks = [...new Set([lo, hi])]
    .map(
      (x) =>
        `<span style="left:${pos(x)}%;transform:translateX(-${pos(x)}%)">${x === 0 ? '0' : showValue(x)}</span>`,
    )
    .join('');
  const header = `<th class="place">#</th><th class="left">Method</th><th class="barfield"><div class="bar-axis">${marks}</div></th><th>${rank && !single() ? 'Rank' : 'Score'}</th>`;
  const items = shown.map((r) => {
    const values = spread(r),
      a = Math.min(...values),
      b = Math.max(...values);
    const detail =
      `${r.name} · ${r.family}&#10;${summary()}: ${showValue(r.value)}` +
      (range ? `&#10;${spreadLabel()}: ${showValue(a)} to ${showValue(b)}` : '');
    return `<tr data-id="${r.id}" data-tip="${detail}">${badge(r)}<td class="left">${method(r)}</td><td class="barfield"><div class="bar-track" style="--zero:${zero}%"><b style="left:${Math.min(zero, pos(r.value))}%;width:${Math.abs(pos(r.value) - zero)}%;background:${families[r.family]}"></b>${range ? `<i style="left:${pos(a)}%;width:${pos(b) - pos(a)}%"></i>` : ''}</div></td><td class="val">${single() && rank ? spreadValue(r.raw[0]) : showValue(r.value)}</td></tr>`;
  });
  $('ranking').innerHTML =
    `<div class="bar-key">${Object.keys(families)
      .filter((f) => shown.some((r) => r.family === f))
      .map(dot)
      .join(
        '',
      )}${canRange ? `<label><input id="whiskers" type="checkbox" ${range ? 'checked' : ''}/> ${spreadLabel()} (min–max)</label>` : ''}<button id="order" class="plain">${sort === 'score' ? (ascending ? 'Last first ↑' : 'Best first ↓') : 'Sort by position'}</button></div>` +
    table(header, items, 'bars');
  if (canRange)
    $('whiskers').onchange = (e) => {
      whiskers = e.target.checked;
      bars(shown);
    };
  $('order').onclick = () => {
    ascending = sort === 'score' ? !ascending : false;
    sort = 'score';
    rankTable();
  };
}
function rankTable() {
  const shown = sorted();
  if (!shown.length) {
    $('ranking').textContent = 'No matching methods. Clear the search or change family.';
    return;
  }
  if (chart === 'Bars') return bars(shown);
  const range = rows.flatMap(spread),
    min = Math.min(...range),
    max = Math.max(...range);
  const pos = (x) => (max === min ? 50 : (100 * (x - min)) / (max - min));
  const th = (k, t, cls = '') =>
    `<th class="${cls}" ${k === sort ? 'aria-sort="' + (ascending ? 'ascending' : 'descending') + '"' : ''}><button class="sort" data-sort="${k}">${t} ${k === sort ? (ascending ? '↑' : '↓') : '↕'}</button></th>`;
  const title = rank && !single() ? 'Rank' : norm ? 'Scaled' : label(key);
  const header =
    th('score', '#', 'place') +
    th('name', 'Method', 'left') +
    th('family', 'Family', 'left optional') +
    `<th class="plot optional"><div class="head"><span>${spreadValue(min)}</span> <span>${spreadLabel()}</span> <span>${spreadValue(max)}</span></div></th>` +
    th(single() && rank ? 'rawValue' : 'value', title, 'metric-col') +
    (single() ? '' : th('top', 'Top 3', 'optional')) +
    th('wins', 'Fold wins');
  $('ranking').innerHTML =
    table(
      header,
      shown.map((r) => {
        const a = spread(r),
          [lo, q1, q3, hi] = [0, 0.25, 0.75, 1].map((p) => pos(quantile(a, p)));
        const value = rank && single() ? spreadValue(r.raw[0]) : showValue(r.value);
        return `<tr data-id="${r.id}">${badge(r)}<td class="left">${method(r)}</td><td class="left optional">${dot(r.family)}</td>
   <td class="plot optional" data-tip="${r.name} · ${summary()} = ${showValue(r.value)}&#10;${spreadLabel()} ${spreadValue(Math.min(...a))} to ${spreadValue(Math.max(...a))}"><div class="range" style="--c:${families[r.family]}"><i style="left:${lo}%;width:${hi - lo}%"></i><b style="left:${q1}%;width:${q3 - q1}%"></b><em style="left:${pos(single() ? r.raw[0] : r.value)}%"></em></div></td>
   <td class="val">${value}</td>${single() ? '' : `<td class="optional">${r.top} / ${sets.length}</td>`}<td>${pct(r.wins)}</td></tr>`;
      }),
      'leaders',
    ) +
    `<p class="note optional">The dot marks the ${single() ? 'five-fold mean' : 'summary'}, the thick line the middle 50% and the thin line the full range.</p>`;
}
function download() {
  const numbers = sorted().map((r) => [
    r.name,
    r.family,
    r.place,
    single() && rank ? r.raw[0] : r.value,
    ...(single() ? [] : [r.top]),
    r.wins,
    ...(single() ? spread(r) : r.values),
  ]);
  const csv = [
    [
      'Method',
      'Family',
      'Position',
      single() && rank ? label(key) : summary(),
      ...(single() ? [] : ['Top 3 datasets']),
      'Fold win share',
      ...(single() ? [1, 2, 3, 4, 5].map((i) => sets[0] + ' fold ' + i + ' (original)') : sets),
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
  const timing =
    view === 'frontier' ? (['both', 'notebook', 'rate'].includes(clock) ? 'median' : costAgg) : agg;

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
      `<h3>Compute per fold</h3><div class="cards">${['total_time', 'predict_time', 'fit_time', 'hpo_time'].map((k) => card(label(k), secs(times(data, only ? [only] : sets, id, k, timing)))).join('')}</div>` +
      note(
        `${timing.startsWith('median') ? 'Median' : 'Mean'} across ${only ? 'this dataset' : 'selected datasets'}. Missing times appear as dashes.`,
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
      `${summary()} determines row order. Darker cells are better. Scroll sideways and select a dataset heading to rank methods or a score to see its five folds.`,
    ) +
    table(
      '<th class="left stick">Method</th>' + names,
      visible.map(
        (r) =>
          `<tr><td class="left stick">${method(r)}</td>${r.values.map((x, i) => `<td class="heat" data-cell="${sets[i]}" style="--pct:${x == null ? 0 : 4 + 36 * (1 - (r.r[i] - 1) / Math.max(1, rows.length - 1))}%" data-id="${r.id}"><button class="plain" data-tip="${r.name} · ${data.datasets[sets[i]]}&#10;Rank ${r.r[i]} · ${label(key)} ${fmt(r.raw[i])}">${showValue(x)}</button></td>`).join('')}</tr>`,
      ),
      'matrix',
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
    `<div class="inline">${pick(1, a)}<b>vs</b>${pick(2, b)}</div><h3>${noun(diff.filter((x) => x > 0).length, 'win')} for ${a.name} · ${diff.filter((x) => x < 0).length} for ${b.name} · ${noun(diff.filter((x) => x === 0).length, 'tie')}</h3>` +
    table(
      `<th class="left">Dataset</th><th class="duelist">${a.name}</th><th class="plot optional">← Advantage →</th><th class="duelist">${b.name}</th><th>Abs. gap</th>`,
      sets.map(
        (d, i) =>
          `<tr><td class="left"><button class="plain" data-dataset="${d}">${data.datasets[d]}</button></td><td class="${diff[i] > 0 ? 'winner' : ''}">${fmt(a.raw[i], 4)}</td>
 <td class="plot optional" data-tip="${diff[i] === 0 ? 'Tie' : (diff[i] > 0 ? a : b).name + ' leads by ' + fmt(Math.abs(diff[i]), 5)}"><div class="range" style="--c:${diff[i] > 0 ? '#1666d4' : '#dc681b'}"><b style="left:${50 - (50 * Math.max(0, diff[i])) / max}%;width:${(50 * Math.abs(diff[i])) / max}%"></b><i style="left:50%;height:16px;width:1px;background:#627792"></i></div></td><td class="${diff[i] < 0 ? 'winner' : ''}">${fmt(b.raw[i], 4)}</td><td class="val">${fmt(Math.abs(diff[i]), 4)}</td></tr>`,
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
  const toggle = `<div class="tools seg"><button data-test="all" aria-pressed="${!familyTest}">All methods</button><button data-test="family" aria-pressed="${familyTest}">Family representatives · exploratory</button></div>`;
  const title = head(
    'Statistical tests',
    `Within-dataset ranks by ${label(key)} · ${noun(sets.length, 'dataset')} · ${group.length} methods`,
    toggle,
  );
  if (sets.length < 2 || group.length < 2 || group.length > 100 || (familyTest && group.length !== 4)) {
    panel.innerHTML =
      title +
      note(
        sets.length < 2
          ? 'Select at least two datasets to compare ranks.'
          : familyTest && group.length !== 4
            ? 'Only ' +
              group.length +
              ' of four representatives have complete data. Choose another metric or compare all eligible methods.'
            : 'Select a metric with between two and 100 eligible methods.',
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
    `<h3>Overall · ${p < 0.05 ? 'Evidence against equal performance' : 'No rejection at the 5% level'}</h3>` +
    note(
      'Below, each gap compares the method’s mean rank with that of ' +
        list[0].name +
        '. A gap above the critical difference (CD) clears the Nemenyi threshold.',
    ) +
    table(
      '<th class="left">Method</th><th>Mean rank</th><th class="plot optional">1 → ' +
        total +
        '</th><th>Gap</th><th>Above CD?</th>',
      list.map(
        (r) =>
          `<tr data-id="${r.id}"><td class="left">${method(r)}</td><td class="val">${fmt(r.mr, 2)}</td><td class="plot optional"><div class="range" style="--c:${families[r.family]}"><b style="left:${(100 * (list[0].mr - 1)) / (total - 1)}%;width:${(100 * Math.min(total - list[0].mr, cd)) / (total - 1)}%;background:#c2d0e0"></b><em style="left:${(100 * (r.mr - 1)) / (total - 1)}%"></em></div></td><td>${fmt(r.mr - list[0].mr, 2)}</td><td>${r === list[0] ? '—' : r.mr - list[0].mr > cd ? 'Yes' : 'No'}</td></tr>`,
      ),
      'statistics',
    );
}

function efficiency() {
  const published = release.version === 'v1' && sets.length === Object.keys(data.datasets).length && rates;
  const measures = {
    total_time: 'Total compute',
    predict_time: 'Inference',
    fit_time: 'Fit',
    hpo_time: 'Search',
  };
  if (published)
    Object.assign(measures, {
      rate: 'Inference / 1,000',
      both: 'Total + inference / 1,000',
      notebook: 'Notebook · four panels',
    });
  if (!measures[clock]) clock = 'total_time';
  const notebook = clock === 'notebook';
  const withRate = ['rate', 'both', 'notebook'].includes(clock);
  const phases = notebook || clock === 'both' ? ['total_time', 'rate'] : [clock];
  const timing = withRate ? 'median' : costAgg;
  const name = (k) => (k === 'rate' ? 'Inference per 1,000 observations' : measures[k] + ' per fold');
  const title = (k) => (timing === 'mean' ? 'Mean ' : 'Median ') + name(k).toLowerCase();
  function points(k) {
    return visible
      .map((r) => ({
        ...r,
        y: ordinate(key, rank, norm, r.value),
        cost: k === 'rate' ? rates[task][r.id] : times(data, sets, r.id, k, timing),
      }))
      .filter((r) => Number.isFinite(r.cost));
  }
  const panels = phases.map(points);
  const timed = panels[0];
  const zero = timed.some((r) => r.cost === 0);
  const control = (id, title, items, sel, disabled = false) =>
    `<label>${title}<select id="${id}" ${disabled ? 'disabled' : ''}>${options(items, sel)}</select></label>`;
  const yTitle = rank
    ? summary()
    : norm
      ? '1 − ' + summary()
      : key === 'CalibrationBias'
        ? '|' + summary() + '|'
        : key === 'Optimal_Profit'
          ? '−' + summary()
          : loss(key)
            ? summary()
            : '1 − ' + summary();
  panel.innerHTML =
    head(
      'Efficiency frontier',
      `${timed.length} of ${visible.length} methods with complete timing · Lower left is better. The steps trace the best performance within each time budget.`,
    ) +
    `<div class="plot-controls">${control('clock', 'Compute measure', measures, clock)}${control('costAgg', 'Time across datasets', { median: 'Median', mean: 'Mean' }, timing, withRate)}${control('axis', 'Time axis', { log: 'Logarithmic', linear: 'Linear' }, zero ? 'linear' : axis, zero)}${control('labels', 'Method labels', { best: notebook ? 'Automatic' : 'Frontier', all: 'All that fit', none: 'Off' }, annotations)}</div>`;
  for (const [id, set] of [
    ['clock', (v) => (clock = v)],
    ['costAgg', (v) => (costAgg = v)],
    ['axis', (v) => (axis = v)],
    ['labels', (v) => (annotations = v)],
  ]) {
    $(id).onchange = (e) => {
      set(e.target.value);
      render();
    };
  }
  if (!timed.length) {
    panel.insertAdjacentHTML(
      'beforeend',
      note('No complete timing data for this selection. Try another family.'),
    );
    return;
  }
  const legend = Object.entries(markers)
    .filter(([f]) => timed.some((r) => r.family === f))
    .map(
      ([f, [color, mark]]) =>
        `<span class="family"><svg width="16" height="16" viewBox="-8 -8 16 16" fill="${color}" aria-hidden="true">${mark}</svg>${f}</span>`,
    )
    .join('');
  const fronts = panels.map((a) => new Set(frontier(a).map((r) => r.id)));
  const allZero = timed.every((r) => r.cost === 0);
  const info = zero
    ? note('A zero means tuning was skipped. The time axis is linear because zero has no logarithm.')
    : '';
  const extra = withRate
    ? note(
        (notebook ? 'The box in each overview follows the corresponding detail panel. ' : '') +
          'Inference per 1,000 observations uses the published v1 median across all datasets. Choose inference per fold for other selections or a mean.',
      )
    : '';
  const layout = panels.flatMap((a, i) =>
    notebook
      ? [
          { i, detail: false },
          { i, detail: true },
        ]
      : [{ i, detail: false }],
  );
  const charts = layout.map((k, i) => `<section class="plot-panel" id="chart${i}"></section>`).join('');
  const header =
    '<th class="left">Method</th><th>' +
    summary() +
    '</th>' +
    phases.map((k) => `<th>${title(k)}</th>${allZero ? '' : '<th>Frontier</th>'}`).join('');
  const costs = panels.map((a) => new Map(a.map((r) => [r.id, r.cost])));
  const records = timed.map(
    (r) =>
      `<tr><td class="left">${method(r)}</td><td class="val">${showValue(r.value)}</td>${phases.map((k, i) => `<td>${secs(costs[i].get(r.id))}</td>${allZero ? '' : `<td>${fronts[i].has(r.id) ? '<strong>Yes</strong>' : 'No'}</td>`}`).join('')}${allZero ? '' : `<td><button class="plain" data-locate="${r.id}" aria-label="Locate ${r.name} in chart">Locate ↗</button></td>`}</tr>`,
  );
  panel.insertAdjacentHTML(
    'beforeend',
    allZero
      ? note('All methods skipped tuning. Choose inference or total compute for a timing comparison.')
      : info + `<div class="bar-key">${legend}</div><div class="plots">${charts}</div>` + extra,
  );
  panel.insertAdjacentHTML(
    'beforeend',
    `<h3>${summary()} · ${direction()}</h3>` +
      table(header + (allZero ? '' : '<th>Plot</th>'), records, 'costs'),
  );
  if (allZero) return;
  for (const [index, { i, detail }] of layout.entries()) {
    const a = panels[i];
    const overview = detail ? plots[index - 1] : null;
    plots.push(
      plot($('chart' + index), a, {
        detail,
        overview: notebook && !detail,
        onViewport: overview?.mark,
        title: detail ? 'Frontier detail · ' + (i === 0 ? 'total' : 'inference') : title(phases[i]),
        xTitle: name(phases[i]),
        yTitle,
        log: axis === 'log' && !zero,
        mode: annotations,
        open: details,
        metric: summary(),
        format: showValue,
        seconds: secs,
        floor: rank ? 1 : !norm && key === 'Optimal_Profit' ? -Infinity : Math.min(0, ...a.map((r) => r.y)),
        ceiling: norm ? 1 : Infinity,
        filename: `CreditArena-${release.version}-${task}-${key}-${phases[i]}${detail ? '-detail' : ''}`,
      }),
    );
  }
  for (const b of $$('[data-locate]'))
    b.onclick = () => {
      for (const g of plots) g.locate(b.dataset.locate);
      $('chart0').scrollIntoView({
        block: 'center',
        behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
      });
    };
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
    render();
  };
};
$('join').onclick = () =>
  dialog(
    'Propose a method or dataset',
    `<p>Suggest a public resource with a link, or discuss your own work privately. The maintainers run the official evaluations.</p>
<div class="cards">${['method', 'dataset'].map((kind) => `<div class="card"><h3>Propose a ${kind}</h3><p>${kind === 'method' ? 'Share the paper, code or checkpoint and the task it supports.' : 'Share the source, terms of use and definition of the outcome.'}</p><p>${link(repo + '/issues/new?template=' + kind + '.yml', 'Public proposal')}</p><a href="mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20${kind}">Private enquiry ↗</a></div>`).join('')}</div>
<p>Keep private code, credentials and borrower records out of issues and email. First agree on access with the maintainers at andreas.goethals@kuleuven.be.</p><h3>Optional checks with Experiment 0</h3><p>Try a Python adapter on synthetic PD or LGD portfolios, or validate a CSV on your own machine. No code or data upload is required.</p>${link(repo + '/blob/main/docs/CONTRIBUTING.md', 'Open the contribution guide')} · ${link(repo + '/blob/main/docs/CONTRIBUTING.md#try-your-adapter-locally', 'Test a method')} · ${link(repo + '/blob/main/docs/CONTRIBUTING.md#check-a-csv-locally', 'Validate a CSV')}`,
  );
$('guide').onclick = () =>
  dialog(
    'How to read CreditArena',
    `<h3>1 · Choose a prediction task</h3><p>PD predicts whether a borrower defaults. LGD estimates the share lost following default. AUC and R² are the primary scores. Arrows mark which direction is better.</p>
<h3>2 · Choose how to compare</h3><p>Each dataset contributes the mean of five held-out folds. Summarize those means or their within-dataset ranks by mean or median. The best rank is 1. Ties share the average of their rank positions. Each fold contributes one win, divided equally among methods tied for best.</p>
<p>Normalized scores put each dataset on a scale from 0 (worst) to 1 (best). Equal-score datasets contribute no normalized value. Signed bias is ranked and scaled by distance from zero. A rank or score always uses the complete eligible field, even when you hide model families.</p>
<h3>3 · Inspect the evidence</h3><p>Select a method for its fold scores. Compare individual datasets, inspect timing or use the statistical tests. The frontier plots prediction error or rank against time. For AUC and R² it uses one minus the score, so lower and farther left is better. The default uses mean performance and median time across datasets. Select Frontier detail to zoom in, or Locate to highlight any method. Only methods with complete measurements are compared. Empty timings are unavailable. A zero search time means tuning was skipped.</p>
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
    render();
  };
for (const s of $$('#filters select'))
  s.onchange = () => {
    sort = 'score';
    ascending = false;
    render();
  };
panel.onclick = (e) => {
  const b = e.target.closest('[data-sort],[data-test],[data-id],[data-dataset]');
  if (!b) return;
  const d = b.dataset;
  if (d.sort) {
    ascending =
      sort === d.sort
        ? !ascending
        : ['name', 'family'].includes(d.sort) ||
          (d.sort === 'value' && (rank || (!norm && loss(key)))) ||
          (d.sort === 'rawValue' && loss(key));
    sort = d.sort;
    rankTable();
  } else if (d.test) {
    familyTest = d.test === 'family';
    render();
  } else if (d.dataset) {
    if (view === 'pair') {
      $('family').value = '';
      $('agg').value = 'mean';
      $('scale').value = 'raw';
    }
    sort = 'score';
    ascending = false;
    sets = [d.dataset];
    view = 'board';
    query = '';
    render();
  } else if (d.id) {
    $('tip').hidden = true;
    details(d.id, d.cell);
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
  rates = await read('inference-v1.json').catch(() => null);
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
