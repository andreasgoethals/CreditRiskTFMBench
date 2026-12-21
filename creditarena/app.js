import {
  analyze,
  loss,
  quantile,
  times,
  frontier,
  champions,
  ranks,
  matchup,
  selectMethods,
} from './analysis.js';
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
  rows;
let sort = 'score',
  ascending = false,
  query = '',
  pair = [],
  clock = 'total_time',
  metricBeforeFrontier,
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
  single()
    ? (rank ? 'Rank' : norm ? 'Normalized score' : 'Five-fold mean') + ' · ' + label(key)
    : rank
      ? (agg === 'meanRank' ? 'Mean rank' : 'Median rank') + ' · ' + label(key)
      : `${agg === 'mean' ? 'Mean' : 'Median'} ${norm ? 'normalized ' : ''}${label(key)}`;
const byId = (id) => rows.find((r) => r.id === id);

const allFamilies = Object.keys(families);
let selectedFamilies = allFamilies;
function toggle(id, name, off, on, explanation) {
  return `<div class="option" id="${id}Option">
 <div class="option-title">${name}<button class="explain" aria-label="Explain ${name}" aria-describedby="${id}Hint">?</button>
 <span class="hint" role="tooltip" id="${id}Hint">${explanation}</span></div>
 <label class="choice">
 <input id="${id}" type="checkbox" aria-label="${name}: ${on}" aria-describedby="${id}Hint">
 <span data-state="off">${off}</span><span data-state="on">${on}</span>
 </label></div>`;
}
$('versionSwitch').innerHTML = toggle(
  'latest',
  'Versions',
  'All',
  'Latest only',
  'Latest only keeps each model’s newest generation tested on this task in the selected release. Variants stay together, including TabPFN-3.5 and TabPFN-3.5-Fast.',
);
$('summarySwitches').innerHTML = [
  toggle(
    'rank',
    'Compare',
    'Score',
    'Rank',
    'Score shows performance in the chosen metric. Rank orders methods within each dataset. The best earns rank 1 and ties share their average position.',
  ),
  toggle(
    'median',
    'Across datasets',
    'Mean',
    'Median',
    'We average five folds within each dataset first. Mean gives each dataset equal weight. Median shows the middle score or rank and is less sensitive to extreme values.',
  ),
  toggle(
    'normalized',
    'Scale',
    'Raw',
    'Normalized',
    'Raw keeps the original units. Normalized maps the worst method to 0 and the best to 1 within each dataset. We skip datasets where all methods tie. Scaling does not affect ranks.',
  ),
].join('');
for (const box of $$('.choice input')) {
  const label = box.parentElement;
  label.onclick = (e) => {
    if (e.target.dataset.state === (box.checked ? 'on' : 'off')) e.preventDefault();
  };
  box.onchange = () => {
    sort = 'score';
    ascending = false;
    render();
  };
}
function showHint(button) {
  const hint = button.nextElementSibling;
  const rect = button.getBoundingClientRect();
  if (rect.bottom < 0 || rect.top > innerHeight) {
    button.classList.add('dismissed');
    return;
  }
  hint.style.left = Math.max(8, Math.min(innerWidth - hint.offsetWidth - 8, rect.left - 20)) + 'px';
  hint.style.top =
    (rect.bottom + hint.offsetHeight + 12 < innerHeight
      ? rect.bottom + 7
      : Math.max(8, rect.top - hint.offsetHeight - 7)) + 'px';
}
for (const button of $$('.explain')) {
  button.onfocus = button.onpointerenter = () => {
    for (const other of $$('.explain:focus,.explain:hover')) {
      if (other !== button) other.classList.add('dismissed');
    }
    button.classList.remove('dismissed');
    showHint(button);
  };
  button.onclick = () => {
    button.focus();
    button.classList.remove('dismissed');
    showHint(button);
  };
  button.onpointerleave = (e) => {
    if (e.pointerType === 'mouse' && !button.matches(':focus-visible')) button.classList.add('dismissed');
  };
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape')
    for (const button of $$('.explain:focus,.explain:hover')) button.classList.add('dismissed');
});
function alignHints() {
  for (const button of $$('.explain:focus,.explain:hover')) showHint(button);
}
window.addEventListener('resize', alignHints);
window.addEventListener('scroll', alignHints, true);
function resetSummary() {
  for (const id of ['rank', 'median', 'normalized']) $(id).checked = false;
}
function familyLabel(list, pool) {
  if (list.length === 1) return list[0];
  return list.length === pool.length ? 'All families' : list.length + ' families';
}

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
function reset(t, clear = false) {
  if (clear) {
    $('latest').checked = false;
    selectedFamilies = allFamilies;
    resetSummary();
  }
  familyTest = false;
  matrixMode = false;
  rowGroup = [];
  columnGroup = [];
  cellMode = 'rate';
  catalogOrder = 'paper';
  catalogReverse = false;
  task = t;
  data = all[t];
  document.body.dataset.task = t;
  sets = Object.keys(data.datasets);
  query = '';
  sort = 'score';
  ascending = false;
  pair = [];

  clock = 'total_time';
  metricBeforeFrontier = null;
  axis = 'log';
  costAgg = 'median';
  annotations = 'best';
  metrics();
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

  const fixed = ['tests', 'pair', 'datasets'].includes(view);
  key = $('metric').value;
  data = { ...all[task], methods: selectMethods(all[task].methods, selectedFamilies, $('latest').checked) };
  pair = pair.map((id) => (Object.hasOwn(data.methods, id) ? id : null));
  rank = !fixed && $('rank').checked;
  agg = (!fixed && !single() && $('median').checked ? 'median' : 'mean') + (rank ? 'Rank' : '');
  norm = !fixed && !rank && $('normalized').checked;
  $('summarySwitches').hidden = fixed;
  $('fixedSummary').hidden = !fixed;
  $('fixedSummary').textContent =
    view === 'tests'
      ? 'Ranks use five-fold means within each dataset.'
      : 'Each dataset contributes its five-fold mean.';
  $('median').disabled = single();
  $('medianOption').classList.toggle('inactive', single());
  $('normalized').disabled = rank;
  $('normalizedOption').classList.toggle('inactive', rank);
  $('family').textContent = familyLabel(selectedFamilies, allFamilies);
  $('family').title = selectedFamilies.join(', ');
  for (const name of ['pd', 'lgd']) {
    const size = Object.keys(
      selectMethods(all[name].methods, selectedFamilies, $('latest').checked),
    ).length;
    $(name).textContent =
      noun(size, 'method') +
      ' · ' +
      noun(name === task ? sets.length : Object.keys(all[name].datasets).length, 'dataset');
  }
  $('pick').title = sets.map((id) => data.datasets[id]).join(', ');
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

  const hint = fixed
    ? 'Using the original five-fold mean for each dataset.'
    : rank
      ? 'Ranks use eligible methods in the selected families and versions.'
      : norm
        ? 'Scaled within each dataset across eligible methods in the selection. Datasets where all methods tie are omitted.'
        : single()
          ? 'Each score is the mean of five test folds.'
          : 'Five folds averaged first. Each dataset has equal weight.';
  $('status').textContent =
    `${task.toUpperCase()} · ${sets.length} dataset${sets.length === 1 ? '' : 's'} · ${rows.length} eligible methods. ${hint}`;
  if (view === 'datasets')
    $('status').textContent =
      task.toUpperCase() +
      ' · ' +
      noun(sets.length, 'dataset') +
      ' · Five test folds per method and dataset.';
  if (!rows.length && view !== 'datasets') {
    panel.innerHTML = head(
      'No comparable results',
      norm
        ? 'Choose Raw or include more families. Normalization requires at least two methods with different complete scores.'
        : 'Choose another metric or model family. Only complete five-fold results enter the comparison.',
    );
    return;
  }
  ({ board, frontier: efficiency, matrix: heatmap, pair: compareViews, tests: statistics, datasets })[
    view
  ]();
  if (key === 'hpo_time')
    panel.insertAdjacentHTML(
      'afterbegin',
      note(
        'Zero search time means tuning was skipped. Tied methods receive the average of their positions.',
      ),
    );
  if (view !== 'datasets' && rows.length < Object.keys(data.methods).length)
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

const noun = (n, s, plural = s + 's') => n + ' ' + (n === 1 ? s : plural);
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
  const title = single()
    ? data.datasets[sets[0]]
    : task === 'pd'
      ? 'Default prediction'
      : 'Loss prediction';
  const switcher = `<div class="seg switch" role="group" aria-label="Leaderboard view">${['Table', 'Bars'].map((name, i) => `<button data-chart="${name}" aria-pressed="${chart === name}"><svg width="15" height="14" aria-hidden="true" viewBox="0 0 16 16" stroke="currentColor" fill="none">${i ? '<path stroke-width="3" d="M1 3h14M1 8h10M1 13h6"/>' : '<path stroke-width="1.5" d="M1 2h14v12H1zM1 6h14M1 10h14M6 2v12"/>'}</svg>${name}</button>`).join('')}</div>`;
  panel.innerHTML =
    head(
      title,
      `${summary()} · ${direction()} · ${noun(rows.length, 'method')}`,
      switcher +
        '<label class="find"><svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg><input type="search" aria-label="Find a method" placeholder="Find a method…" id="search"></label><button id="csv" title="Download the visible leaderboard" aria-label="Download leaderboard CSV">↓ CSV</button>',
    ) +
    '<div id="ranking"></div>' +
    note(
      'Positions and fold wins use eligible methods in the selected families and versions. Search only changes which rows are visible. Ties share the fold win equally.' +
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
  return rows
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
  const barLabel = rank ? 'Rank' : norm ? 'Normalized score' : 'Score';
  const header = `<th class="place">#</th><th class="left">Method</th><th class="barfield"><div class="bar-axis">${marks}</div></th><th>${rank ? 'Rank' : 'Score'}</th>`;
  const items = shown.map((r) => {
    const values = spread(r),
      a = Math.min(...values),
      b = Math.max(...values);
    const detail =
      `${r.name} · ${r.family}&#10;${summary()}: ${showValue(r.value)}` +
      (range ? `&#10;${spreadLabel()}: ${showValue(a)} to ${showValue(b)}` : '');
    return `<tr data-id="${r.id}" data-tip="${detail}">${badge(r)}<td class="left">${method(r)}</td><td class="barfield"><div class="bar-track" style="--zero:${zero}%"><b style="left:${Math.min(zero, pos(r.value))}%;width:${Math.abs(pos(r.value) - zero)}%;background:${families[r.family]}"></b>${range ? `<i style="left:${pos(a)}%;width:${pos(b) - pos(a)}%"></i>` : ''}</div></td><td class="val">${showValue(r.value)}</td></tr>`;
  });
  $('ranking').innerHTML =
    `<div class="bar-key"><strong>${barLabel} ${rank || (!norm && loss(key)) ? '↓' : key === 'CalibrationBias' && !norm ? '≈ 0' : '↑'}</strong>${Object.keys(
      families,
    )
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
  $('csv').disabled = !shown.length;
  if (!shown.length) {
    $('ranking').innerHTML =
      '<div class="no-match">No matching methods in this selection. <button id="clearSearch">Clear search</button></div>';
    $('clearSearch').onclick = () => {
      query = $('search').value = '';
      rankTable();
      $('search').focus();
    };
    return;
  }
  if (chart === 'Bars') return bars(shown);
  const range = rows.flatMap(spread),
    min = Math.min(...range),
    max = Math.max(...range);
  const pos = (x) => (max === min ? 50 : (100 * (x - min)) / (max - min));
  const th = (k, t, cls = '') => {
    const up = k === 'score' ? !ascending : ascending;
    return `<th class="${cls}" ${k === sort ? 'aria-sort="' + (up ? 'ascending' : 'descending') + '"' : ''}><button class="sort" data-sort="${k}">${t} ${k === sort ? (up ? '↑' : '↓') : '↕'}</button></th>`;
  };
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
    `<div class="range-key"><span>Select a method for fold scores</span><span class="optional"><i class="key-dot"></i>${single() ? 'Five-fold mean' : agg.startsWith('median') ? 'Median' : 'Mean'}<i class="key-mid"></i>Middle 50%<i class="key-end"></i>Min–max</span></div>` +
    table(
      header,
      shown.map((r) => {
        const a = spread(r),
          [lo, q1, q3, hi] = [0, 0.25, 0.75, 1].map((p) => pos(quantile(a, p)));
        const value = rank && single() ? spreadValue(r.raw[0]) : showValue(r.value);
        return `<tr data-id="${r.id}">${badge(r)}<td class="left">${method(r)}</td><td class="left optional">${dot(r.family)}</td>
   <td class="plot optional" data-tip="${r.name} · ${summary()} = ${showValue(r.value)}&#10;${spreadLabel()} ${spreadValue(Math.min(...a))} to ${spreadValue(Math.max(...a))}"><div class="range" style="--c:${families[r.family]}"><i style="left:${lo}%;width:${hi - lo}%"></i><b style="left:${q1}%;width:${q3 - q1}%"></b><em style="left:${pos(single() ? r.raw[0] : r.value)}%"></em></div></td>
   <td class="val">${value}</td>${single() ? '' : `<td class="optional">${r.top} / ${sets.length}</td>`}<td><span class="wins-share" style="--share:${100 * r.wins}%">${pct(r.wins)}</span></td></tr>`;
      }),
      'leaders',
    );
}
function download() {
  const columns = datasetOrder();
  const numbers = sorted().map((r) => [
    r.name,
    r.family,
    r.place,
    single() && rank ? r.raw[0] : r.value,
    ...(single() ? [] : [r.top]),
    r.wins,
    ...(single() ? spread(r) : columns.map(({ i }) => r.values[i])),
  ]);
  const csv = [
    [
      'Method',
      'Family',
      'Position',
      single() && rank ? label(key) : summary(),
      ...(single() ? [] : ['Top 3 datasets']),
      'Fold win share',
      ...(single()
        ? [1, 2, 3, 4, 5].map((i) => sets[0] + ' fold ' + i + ' (original)')
        : columns.map(({ id }) => id)),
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

  const local = view === 'datasets' && only;
  const r = local ? analyze(data, [only], key, 'mean', false).find((r) => r.id === id) : byId(id),
    j = data.keys.indexOf(key);
  if (!r) return;
  const header =
    '<th class="left">Dataset</th>' +
    [1, 2, 3, 4, 5].map((i) => '<th>F' + i + '</th>').join('') +
    '<th>Mean</th><th>Rank</th>';
  const rows = datasetOrder().map(({ id: d, i }) =>
    only && only !== d
      ? ''
      : `<tr><td class="left">${data.datasets[d]}</td>${data.folds[d][id].map((row) => '<td>' + fmt(row[j], 4) + '</td>').join('')}<td class="val">${fmt(r.raw[local ? 0 : i], 4)}</td><td>${r.r[local ? 0 : i]}</td></tr>`,
  );
  dialog(
    r.name,
    dot(r.family) +
      `<h3>${label(key)} · original fold scores${key.endsWith('_time') ? ' in seconds' : ''}</h3>` +
      table(header, rows, 'details') +
      note(
        'Ranks compare five-fold means within the selected families and versions. Scroll across to see all folds.',
      ) +
      `<h3>Compute per fold</h3><div class="cards">${['total_time', 'predict_time', 'fit_time', 'hpo_time'].map((k) => card(label(k), secs(times(data, only ? [only] : sets, id, k, timing)))).join('')}</div>` +
      note(
        `${only || single() ? 'Mean of five folds' : (timing.startsWith('median') ? 'Median' : 'Mean') + ' across selected datasets'}. Missing times appear as dashes.`,
      ) +
      `<button class="primary" id="versus">Compare with another method →</button>`,
  );
  $('versus').onclick = () => {
    if (only) sets = [only];
    metricBeforeFrontier = null;
    pair = [id];
    $('modal').close();
    matrixMode = false;
    view = 'pair';
    render();
  };
}
// Keep analysis arrays in release order and reorder only the displayed datasets.
function datasetOrder(ids = sets) {
  const profilesForTask = profiles[release.version]?.[task] || {};
  return ids
    .map((id, i) => ({ id, i, code: profilesForTask[id]?.paper || '' }))
    .sort((a, b) => a.code.localeCompare(b.code, 'en', { numeric: true }));
}
function heatmap() {
  const columns = datasetOrder();
  const names = columns
    .map(
      ({ id: d, code }) =>
        `<th scope="col"><button data-dataset="${d}" class="sort" title="Open leaderboard">${code ? `<small>${code}</small>` : ''}${data.datasets[d]}</button></th>`,
    )
    .join('');
  const best = sets.map((_, i) => Math.min(...rows.map((r) => r.r[i])));
  const worst = sets.map((_, i) => Math.max(...rows.map((r) => r.r[i])));
  function cell(r, i) {
    const id = sets[i],
      value = r.values[i],
      place = r.r[i];
    const lead = best[i] !== worst[i] && place === best[i];
    const strength = value == null ? 0 : 4 + (32 * (rows.length - place)) / Math.max(1, rows.length - 1);
    const raw = key.endsWith('_time') ? secs(r.raw[i]) : fmt(r.raw[i], 5);
    const detail = `${r.name} · ${data.datasets[id]}&#10;Rank ${place} · ${label(key)} ${raw}`;
    return `<td class="heat${lead ? ' best' : ''}" data-cell="${id}" data-id="${r.id}" style="--pct:${strength}%"><button class="plain" data-tip="${detail}" aria-label="${detail} · Open folds">${showValue(value)}</button></td>`;
  }
  panel.innerHTML =
    head(
      'Performance by dataset',
      `Rows sorted by ${summary()}. Select a column heading for its leaderboard or a cell for fold scores.`,
    ) +
    `<div class="matrix-key"><span>Weaker</span><i></i><span>Stronger</span><b>Best in column</b></div>` +
    table(
      '<th class="left stick" scope="col">Method</th>' + names,
      rows.map(
        (r) =>
          `<tr><td class="left stick">${method(r)}</td>${columns.map(({ i }) => cell(r, i)).join('')}</tr>`,
      ),
      'matrix',
    );
  const grid = panel.querySelector('.matrix');
  let column;
  grid.onpointerover = grid.onfocusin = (e) => {
    column?.classList.remove('lit');
    const td = e.target.closest('td.heat');
    if (!td) return;
    column = grid.tHead.rows[0].cells[td.cellIndex];
    column.classList.add('lit');
  };
  grid.onpointerleave = grid.onfocusout = () => column?.classList.remove('lit');
}

let profiles = {},
  catalogOrder = 'paper',
  catalogReverse = false;
function datasets() {
  const profile = profiles[release.version]?.[task] || {};
  const rateLabel = task === 'pd' ? 'Default rate' : 'Mean LGD';
  const items = sets.map((id) => {
    const meta = profile[id];
    const scores = analyze(data, [id], key, 'mean', false);
    const best = scores[0];
    const ties = best ? scores.filter((r) => r.score === best.score).length - 1 : 0;
    return {
      id,
      name: data.datasets[id],
      ...meta,
      total: meta ? meta.numeric + meta.categorical : null,
      value: best?.score,
      leader: best,
      ties,
    };
  });
  items.sort((a, b) => {
    const x = a[catalogOrder] ?? a.name,
      y = b[catalogOrder] ?? b.name;
    if (typeof x !== typeof y) return (a[catalogOrder] == null) - (b[catalogOrder] == null);
    const order = typeof x === 'string' ? x.localeCompare(y, 'en', { numeric: true }) : x - y;
    return catalogReverse ? -order : order;
  });
  const available = items.filter((d) => d.rows != null);
  const other = items.filter((d) => d.rows == null);
  const maxRows = Math.max(1, ...available.map((d) => d.rows));
  const number = (x) => x.toLocaleString('en-US');
  const bar = (v, max, display) =>
    `<div class="explore-track"><i style="width:${(100 * v) / max}%"></i><b>${display}</b></div>`;
  const headers = (columns) =>
    Object.entries(columns)
      .map(([v, name]) => {
        return `<th ${v === catalogOrder ? 'aria-sort="' + (catalogReverse ? 'descending' : 'ascending') + '"' : ''}><button class="sort" data-order="${v}">${name} ${v === catalogOrder ? (catalogReverse ? '↓' : '↑') : '↕'}</button></th>`;
      })
      .join('');
  const bestTitle = 'Best ' + label(key);
  function line(d, cols) {
    const name = `<td><button class="plain" data-dataset="${d.id}">${d.paper ? `<small>${d.paper}</small>` : ''}${d.name} ↗</button></td>`;
    const best = d.leader
      ? `<button class="plain" data-id="${d.leader.id}" data-cell="${d.id}"><b>${showValue(d.leader.value)}</b><span>${d.leader.name}${d.ties ? ' + ' + d.ties + ' tied' : ''}</span></button>`
      : '—';
    return `<tr>${name}${cols}<td>${best}</td></tr>`;
  }
  const lines = available.map((d) => {
    const breakdown = d.categorical
      ? `${number(d.numeric)} num · ${number(d.categorical)} cat`
      : 'all numerical';
    return line(
      d,
      `<td data-field="Rows">${bar(d.rows, maxRows, number(d.rows))}</td>
      <td data-field="Predictors"><div class="features"><div><i style="width:${(100 * d.numeric) / d.total}%"></i></div></div><b>${number(d.total)}</b> <small> · ${breakdown}</small></td>
      <td data-field="${rateLabel}">${bar(d.rate, 100, d.rate.toFixed(2) + '%')}</td>`,
    );
  });
  const tools =
    sets.length < Object.keys(data.datasets).length
      ? '<button id="allProfiles">Show all datasets</button>'
      : '';
  let content = head(
    'Datasets',
    `${noun(items.length, 'dataset')} · ${label(key)} · ${direction()} · Select a dataset for its leaderboard or a winning score for its five folds.`,
    tools,
  );
  if (available.length)
    content +=
      `<div class="catalog-key"><span class="family"><i class="dot" style="--c:var(--a)"></i>Numerical predictors</span><span class="family"><i class="dot" style="--c:#899bb4"></i>Categorical predictors</span>${link(repo + '/blob/main/output/All_Results.md#the-credit-datasets', 'Data summary')}</div>` +
      table(
        headers({ paper: 'Dataset', rows: 'Rows', total: 'Predictors', rate: rateLabel, value: bestTitle }),
        lines,
        'catalog',
      ) +
      note(
        'Profiles describe the processed benchmark data. Row bars are relative to the largest displayed dataset. Stacked bars show the mix of predictors.',
      );
  if (other.length) {
    content +=
      note('Dataset profiles are unavailable for this selection. Select a dataset to see its results.') +
      table(
        '<th>Dataset</th><th>' + bestTitle + '</th>',
        other.map((d) => line(d, '')),
        'catalog',
      );
  }
  panel.innerHTML = content;
  if ($('allProfiles'))
    $('allProfiles').onclick = () => {
      sets = Object.keys(data.datasets);
      render();
    };
  for (const b of $$('[data-order]'))
    b.onclick = () => {
      const v = b.dataset.order;
      catalogReverse = v === catalogOrder ? !catalogReverse : !['paper', 'name'].includes(v);
      catalogOrder = v;
      render();
    };
}
function methodOptions(id) {
  return Object.keys(families)
    .map((f) => {
      const members = rows
        .filter((r) => r.family === f)
        .sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));
      if (!members.length) return '';
      return `<optgroup label="${f}">${options(Object.fromEntries(members.map((r) => [r.id, r.name])), id)}</optgroup>`;
    })
    .join('');
}
let matrixMode = false,
  rowGroup = [],
  columnGroup = [],
  cellMode = 'rate';
function compareViews() {
  const toggle = `<div class="tools seg" role="group" aria-label="Comparison view"><button data-pair-mode="pair" aria-pressed="${!matrixMode}">Two methods</button><button data-pair-mode="matrix" aria-pressed="${matrixMode}">Win/loss matrix</button></div>`;
  const title = head(
    'Head to head',
    `${label(key)}${key.endsWith('_time') ? ' in seconds' : ''} · ${noun(sets.length, 'dataset')} · ${direction()}`,
    toggle,
  );
  if (matrixMode) winMatrix(title);
  else duel(title);
  for (const b of $$('[data-pair-mode]'))
    b.onclick = () => {
      matrixMode = b.dataset.pairMode === 'matrix';
      render();
    };
}

function winMatrix(title) {
  const pool = allFamilies.filter((f) => rows.some((r) => r.family === f));
  const active = (list) =>
    list.some((f) => pool.includes(f)) ? list.filter((f) => pool.includes(f)) : pool;
  const rowSelection = active(rowGroup),
    columnSelection = active(columnGroup);
  const across = rows.filter((r) => columnSelection.includes(r.family));
  const down = rows.filter((r) => rowSelection.includes(r.family));
  const axisPicker = (id, title, selected) =>
    `<label>${title}<button class="field" id="${id}" aria-haspopup="dialog">${familyLabel(selected, pool)}</button></label>`;
  const picker = (id, label, pool, value) =>
    `<label>${label}<select id="${id}">${options(pool, value)}</select></label>`;
  const controls = `<div class="comparison-tools">${axisPicker('rowGroup', 'Row methods', rowSelection)}${axisPicker('columnGroup', 'Column methods', columnSelection)}${picker('cellMode', 'Show', { rate: 'Win rate', counts: 'Wins – losses' }, cellMode)}<button id="swapAxes" title="Swap row and column families">⇄ Swap</button></div>`;
  const legend = `<div class="wl-legend"><span>More losses</span><i></i><span>More wins</span><small>Scroll across or down for more methods.</small></div>`;
  const names = across
    .map((b) => `<th scope="col" data-column="${b.id}"><span>${b.name}</span></th>`)
    .join('');
  const cells = down.map((a) => {
    const values = across.map((b) => {
      if (a === b) return '<td class="self">—</td>';
      const { wins, losses, ties, rate } = matchup(a, b);
      const desc = `${a.name} vs ${b.name}&#10;${noun(wins, 'win')} · ${noun(losses, 'loss', 'losses')} · ${noun(ties, 'tie')} · ${pct(rate)} won`;
      const color = wins > losses ? '#007965' : '#bc4815';
      const delta = Math.abs(wins - losses) / sets.length;
      const tone =
        delta === 0
          ? '#f1f4f8'
          : `color-mix(in srgb,${color} ${Math.round(delta >= 0.7 ? 86 + 14 * delta : 9 + delta * 51)}%,white)`;
      return `<td><button class="plain" data-a="${a.id}" data-b="${b.id}" style="background:${tone};color:${delta >= 0.7 ? 'white' : '#13293f'}" data-tip="${desc}" aria-label="${desc}">${cellMode === 'rate' ? Math.round(100 * rate) + '%' : wins + '–' + losses}</button></td>`;
    });
    return `<tr><th scope="row">${a.name}</th>${values.join('')}</tr>`;
  });
  panel.innerHTML =
    title +
    controls +
    note(
      `${cellMode === 'rate' ? 'Each cell shows how often the row method beats the column method across selected datasets.' : 'Each cell shows wins and losses for the row method against the column method.'} Ties count for neither side and stay in the denominator. Select a cell for the dataset breakdown.`,
    ) +
    legend +
    table(
      '<th scope="col" class="corner">Row vs column<br><small>' +
        down.length +
        ' × ' +
        across.length +
        ' methods</small></th>' +
        names,
      cells,
      'win-grid',
    ) +
    note(
      'Methods are ordered by mean ' + label(key) + ' across datasets. Colour reflects wins minus losses.',
    );
  $('rowGroup').onclick = () =>
    chooseFamilies(
      'Row methods',
      pool,
      rowSelection,
      (v) => (rowGroup = v.length === pool.length ? [] : v),
      rows,
    );
  $('columnGroup').onclick = () =>
    chooseFamilies(
      'Column methods',
      pool,
      columnSelection,
      (v) => (columnGroup = v.length === pool.length ? [] : v),
      rows,
    );
  $('cellMode').onchange = (e) => {
    cellMode = e.target.value;
    render();
  };
  $('swapAxes').onclick = () => {
    [rowGroup, columnGroup] = [columnGroup, rowGroup];
    render();
  };
  const grid = panel.querySelector('.win-grid');
  let column;
  function highlight(e) {
    column?.classList.remove('lit');
    const b = e.target.closest('[data-b]');
    if (!b) return;
    column = grid.tHead.rows[0].cells[b.parentElement.cellIndex];
    column.classList.add('lit');
  }
  grid.onpointerover = grid.onfocusin = highlight;
  grid.onpointerleave = grid.onfocusout = () => column?.classList.remove('lit');
  grid.onclick = (e) => {
    const cell = e.target.closest('[data-a]');
    if (!cell) return;
    pair = [cell.dataset.a, cell.dataset.b];
    matrixMode = false;
    render();
    panel.scrollIntoView({ block: 'start' });
  };
}

function duel(title) {
  if (rows.length < 2) {
    panel.innerHTML =
      title + head('Choose a broader comparison', 'At least two eligible methods are required.');
    return;
  }
  const absent = pair.filter((id) => id && !byId(id));
  if (absent.length) {
    panel.innerHTML =
      title +
      head(
        'Comparison unavailable',
        absent.map((id) => data.methods[id].name).join(', ') +
          (absent.length === 1 ? ' lacks' : ' lack') +
          ' complete measurements for ' +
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
  const a = byId(pair[0]) || rows.find((r) => r.id !== pair[1]),
    b = rows.find((r) => r.id === pair[1] && r !== a) || rows.find((r) => r !== a);
  pair = [a.id, b.id];
  const { diff, wins, losses, ties } = matchup(a, b);
  const max = Math.max(...diff.map(Math.abs)) || 1;
  const pick = (n, r) => `<label>Method ${n}<select id="side${n}">${methodOptions(r.id)}</select></label>`;
  panel.innerHTML =
    title +
    `<div class="inline">${pick(1, a)}<button id="swapPair" aria-label="Swap methods" title="Swap methods">⇄</button>${pick(2, b)}</div>
     <div class="matchup">
       <div><strong>${noun(wins, 'win')}</strong> <span>${a.name}</span></div>
       <span>${noun(ties, 'tie')}</span>
       <div><strong>${noun(losses, 'win')}</strong> <span>${b.name}</span></div>
       <div class="result-bar" aria-hidden="true"><i style="flex:${wins}"></i><i style="flex:${ties}"></i><i style="flex:${losses}"></i></div>
     </div>` +
    table(
      `<th class="left">Dataset</th><th class="duelist">${a.name}</th><th class="plot optional">← Advantage →</th><th class="duelist">${b.name}</th><th>Abs. gap</th>`,
      datasetOrder().map(
        ({ id: d, i }) =>
          `<tr><td class="left"><button class="plain" data-dataset="${d}">${data.datasets[d]}</button></td><td class="${diff[i] > 0 ? 'winner first' : ''}">${fmt(a.raw[i], 4)}</td>
 <td class="plot optional" data-tip="${diff[i] === 0 ? 'Tie' : (diff[i] > 0 ? a : b).name + ' leads by ' + fmt(Math.abs(diff[i]), 5)}"><div class="range" style="--c:${diff[i] > 0 ? 'var(--left)' : 'var(--right)'}"><b style="left:${50 - (50 * Math.max(0, diff[i])) / max}%;width:${(50 * Math.abs(diff[i])) / max}%"></b><i style="left:50%;height:16px;width:1px;background:#627792"></i></div></td><td class="${diff[i] < 0 ? 'winner second' : ''}">${fmt(b.raw[i], 4)}</td><td class="val">${fmt(Math.abs(diff[i]), 4)}</td></tr>`,
      ),
      'duel',
    ) +
    note(
      'The gap is the absolute difference in scores, or in distances from zero for bias. Select a dataset name to see its leaderboard.',
    );
  $('swapPair').onclick = () => {
    pair.reverse();
    render();
  };
  for (const n of [1, 2])
    $('side' + n).onchange = (e) => {
      if (pair.includes(e.target.value)) pair.reverse();
      else pair[n - 1] = e.target.value;
      render();
    };
}
function statistics() {
  const group = familyTest ? champions(rows, task) : rows;
  const toggle = `<div class="tools seg" role="group" aria-label="Statistical comparison"><button data-test="all" aria-pressed="${!familyTest}">Included methods</button><button data-test="family" aria-pressed="${familyTest}">Family representatives</button></div>`;
  const title = head(
    'Statistical tests',
    `Within-dataset ranks by ${label(key)} · ${noun(sets.length, 'dataset')} · ${noun(group.length, 'method')}${familyTest ? ' · Exploratory' : ''}`,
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
              ' of four representatives are available. Include all four model families and choose a metric with complete results for each representative.'
            : 'Select a metric with between two and 100 eligible methods.',
      );
    return;
  }
  const result = compare(sets.map((_, i) => group.map((r) => r.qualityValues[i])));
  const { statistic, p, cd, df1, df2 } = result;
  const list = group.map((r, i) => ({ ...r, mr: result.ranks[i] })).sort((a, b) => a.mr - b.mr);
  const total = group.length;
  const explanation = familyTest
    ? 'We select the best mean rank within TFMs, gradient boosting and deep tabular models, breaking ties by median rank. We add the regression baseline and rerank these four methods. Selection and testing use the same datasets, so this comparison is exploratory.'
    : 'Each dataset contributes one ranking. Ties receive their average rank. The omnibus test asks whether the methods perform equally. It does not identify which pairs differ.';
  panel.innerHTML =
    title +
    `<div class="cards">${card('Iman–Davenport F (' + df1 + ', ' + df2 + ')', statistic === Infinity ? '∞' : fmt(statistic))}${card('p-value', p < 0.0001 ? '&lt; 0.0001' : fmt(p, 4))}${card('Friedman χ²', fmt(result.friedman, 2))}${card('Nemenyi CD · α = 0.05', fmt(cd, 2))}</div>` +
    note(explanation) +
    `<h3>${p < 0.05 ? 'Evidence against equal performance' : 'No rejection at the 5% level'}</h3>` +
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
          `<tr data-id="${r.id}"><td class="left">${method(r)}</td><td class="val">${fmt(r.mr, 2)}</td><td class="plot optional"><div class="range" style="--c:${families[r.family]}"><b style="left:${(100 * (list[0].mr - 1)) / (total - 1)}%;width:${(100 * Math.min(total - list[0].mr, cd)) / (total - 1)}%;background:#c2d0e0"></b><em style="left:${(100 * (r.mr - 1)) / (total - 1)}%"></em></div></td><td>${fmt(r.mr - list[0].mr, 2)}</td><td>${r === list[0] ? '—' : r.mr - list[0].mr > cd ? '<strong class="above-cd">Yes</strong>' : 'No'}</td></tr>`,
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
  const timing = single() ? 'mean' : withRate ? 'median' : costAgg;
  const name = (k) => (k === 'rate' ? 'Inference per 1,000 observations' : measures[k] + ' per fold');
  const title = (k) => (timing === 'mean' ? 'Mean ' : 'Median ') + name(k).toLowerCase();
  function points(k) {
    return rows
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
      `${timed.length} of ${rows.length} methods with complete timing · Lower left is better. The steps trace the best performance within each time budget.`,
    ) +
    `<div class="plot-controls">${control('clock', 'Compute measure', measures, clock)}${control('costAgg', 'Time across datasets', { median: 'Median', mean: 'Mean' }, timing, withRate || single())}${control('axis', 'Time axis', { log: 'Logarithmic', linear: 'Linear' }, zero ? 'linear' : axis, zero)}${control('labels', 'Method labels', { best: notebook ? 'Automatic' : 'Frontier', all: 'All that fit', none: 'Off' }, annotations)}</div>`;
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

function chooseMany(title, entries, selected, apply, description = '') {
  dialog(
    title,
    (description ? note(description) : '') +
      `<div class="checks">${entries.map(([id, text]) => `<label><input type="checkbox" value="${id}" ${selected.includes(id) ? 'checked' : ''}> ${text}</label>`).join('')}</div>
 <div class="tools selection-tools"><button id="all">Select all</button><button id="none">Clear</button><button id="apply" class="primary">Apply</button></div>`,
  );
  const boxes = $$('.checks input');
  const validate = () => {
    const n = boxes.filter((b) => b.checked).length;
    $('apply').disabled = !n;
    $('apply').textContent = n ? 'Apply (' + n + ')' : 'Apply';
  };
  boxes.forEach((b) => (b.onchange = validate));
  for (const id of ['all', 'none'])
    $(id).onclick = () => {
      boxes.forEach((b) => (b.checked = id === 'all'));
      validate();
    };
  validate();
  $('apply').onclick = () => {
    apply(boxes.filter((b) => b.checked).map((b) => b.value));
    $('modal').close();
    render();
  };
}
function chooseFamilies(title, pool, current, apply, methods) {
  const choices = pool.map((f) => [
    f,
    `${dot(f)}<small>${noun(methods.filter((m) => m.family === f).length, 'method')}</small>`,
  ]);
  chooseMany(
    title,
    choices,
    current,
    apply,
    pool === allFamilies
      ? 'Ranks, normalization, fold wins and tests use the chosen families and versions.'
      : 'Choose among the families included in this comparison.',
  );
}
$('pick').onclick = () =>
  chooseMany(
    'Compare datasets',
    datasetOrder(Object.keys(data.datasets)).map(({ id, code }) => [
      id,
      `${data.datasets[id]}<small>${code}</small>`,
    ]),
    sets,
    (chosen) => (sets = Object.keys(data.datasets).filter((id) => chosen.includes(id))),
  );
$('family').onclick = () => {
  const available = selectMethods(all[task].methods, allFamilies, $('latest').checked);
  chooseFamilies(
    'Compare model families',
    allFamilies,
    selectedFamilies,
    (chosen) => {
      selectedFamilies = chosen;
      rowGroup = [];
      columnGroup = [];
      query = '';
    },
    Object.values(available),
  );
};
const docs = repo + '/blob/main/docs/';
const guide = docs + 'CONTRIBUTING.md';
$('docs').onclick = () =>
  dialog(
    'Documentation',
    `<div class="doc-list">${[
      [repo + '#readme', 'Benchmark overview', 'Installation, experiments and citation'],
      [guide, 'Contribute', 'Suggest a method or dataset and run the local checks'],
      [
        docs + 'CREDITARENA.md',
        'CreditArena release guide',
        'Verify results and publish a new benchmark version',
      ],
      [docs + 'VSC_RUN.md', 'VSC runbook', 'Prepare, run and recover cluster jobs'],
      [
        repo + '/tree/main/notebooks',
        'Analysis notebooks',
        'Explore data, reproduce plots and inspect the paper analyses',
      ],
      [
        repo + '/blob/main/output/All_Results.md',
        'Benchmark results',
        'Dataset summaries and numerical results',
      ],
      [repo + '/blob/main/output/figures/CAPTIONS.md', 'Figure guide', 'Captions and interpretation'],
      [
        'https://huggingface.co/datasets/AndreasG2001/CreditArena',
        'Dataset card',
        'Fold files, schema and access conditions',
      ],
    ]
      .map(([url, title, description]) => `<div>${link(url, title)}<small>${description}</small></div>`)
      .join('')}</div>`,
  );
function contribute(kind) {
  const isMethod = kind === 'method',
    email = 'andreas.goethals@kuleuven.be';
  const taskName = task.toUpperCase();
  const intro = isMethod
    ? 'A paper, checkpoint or public implementation is enough. Maintainers handle integration and evaluation.'
    : 'You can suggest an existing source or a portfolio you manage. Maintainers review access, prepare the data and run the benchmark.';
  const publicFields = isMethod
    ? 'Include a public link, the prediction task and why the comparison matters.'
    : 'Include a public link, the prediction task and how the outcome is defined.';
  const privateFields = isMethod
    ? 'Describe the method, runtime needs and publication limits. We can discuss an offline Python adapter.'
    : 'Describe the portfolio, how the outcome is defined and where evaluation is allowed.';
  const subject = 'CreditArena · confidential ' + kind + ' enquiry';
  const content = [
    'Hello CreditArena team,',
    '',
    'I would like to discuss a confidential ' + kind + ' for CreditArena.',
    '',
    'Task: ' + taskName + ' (edit for PD, LGD or both)',
    isMethod ? 'Method and motivation: ' : 'Portfolio and prediction point: ',
    isMethod ? 'Hardware, offline execution and tuning requirements: ' : 'Outcome and time horizon: ',
    'Access restrictions: ',
    'Which fold-level results may be published: ',
    '',
    'Could we agree on a suitable review and secure transfer process?',
    '',
    'Best regards,',
  ].join('\r\n');
  const mail =
    'mailto:' + email + '?subject=' + encodeURIComponent(subject) + '&body=' + encodeURIComponent(content);
  const check = isMethod ? 'try-your-adapter-locally' : 'check-a-csv-locally';
  dialog(
    'Contribute a ' + kind,
    `<p>${intro} You can contribute to PD, LGD or both.</p>
 <div class="intake"><article><h3>Public suggestion</h3><p>${publicFields}</p><small>GitHub sign-in required. Anyone can read the issue.</small>
 ${link(repo + '/issues/new?template=' + kind + '.yml', 'Open ' + kind + ' form')}</article>
 <article><h3>Confidential enquiry</h3><p>${privateFields}</p><small>Send a general description only. Agree on access first.</small>
 <a href="${mail}" id="mail">Start email ↗</a></article></div>
 <p class="safety">Keep borrower records, private links, code, weights and credentials out of issues and email.</p>
 <details class="draft"><summary>Copy the email template</summary><p>To <b>${email}</b><br>Subject <b>${subject}</b></p><textarea aria-label="Email template" readonly rows="9">${content}</textarea></details>
 <h3>Try it locally</h3><p>${isMethod ? 'Test your adapter on synthetic portfolios.' : 'Validate a CSV without sharing it or fitting a model.'} These checks are optional.</p>
 <div class="intake-links">${link(guide + '#' + check, isMethod ? 'Test an adapter' : 'Check a CSV')} ${link(guide + '#propose-a-' + kind, 'Contribution guide')}</div>`,
  );
  const field = document.querySelector('.draft textarea');
  field.onfocus = () => field.select();
}
for (const button of $$('[data-contribute]')) button.onclick = () => contribute(button.dataset.contribute);
$('guide').onclick = () =>
  dialog(
    'How to read CreditArena',
    `<h3>1 · Choose a prediction task</h3><p>PD predicts whether a borrower defaults. LGD estimates the share lost following default. AUC and R² are the primary scores. Arrows mark which direction is better.</p>
<h3>2 · Choose how to compare</h3><p>Each dataset contributes the mean of five held-out folds. Summarize those means or their within-dataset ranks by mean or median. The best rank is 1. Ties share the average of their rank positions. Each fold contributes one win, divided equally among methods tied for best.</p>
<p>Normalized scores put each dataset on a scale from 0 (worst) to 1 (best). Equal-score datasets contribute no normalized value. Signed bias is ranked and scaled by distance from zero. Change families or versions to recompute ranks, normalized scores, wins and tests for those methods. Search only hides rows. Latest only refers to each model’s newest generation evaluated in this benchmark release.</p>
<h3>3 · Explore datasets and methods</h3><p>Open Datasets for portfolio summaries or Score matrix to compare methods on individual datasets. Under Head to head, choose Win/loss matrix to compare every pair. A method wins a dataset only if its five-fold mean is strictly better. Ties count for neither method.</p><h3>4 · Inspect the evidence</h3><p>Select a method for its fold scores. Compare individual datasets, inspect timing or use the statistical tests. The frontier plots prediction error or rank against time. For AUC and R² it uses one minus the score, so lower and farther left is better. The default uses mean performance and median time across datasets. Select Frontier detail to zoom in, or Locate to highlight any method. Only methods with complete measurements are compared. Empty timings are unavailable. A zero search time means tuning was skipped.</p>
<p>TFM stands for tabular foundation model. Use the results for research comparisons. Performance on a particular lending portfolio may differ.</p>${link(repo, 'Benchmark protocol')} · ${link($('source').href, 'Fold data')}`,
  );
$('close').onclick = () => $('modal').close();
$('reset').onclick = () => reset(task, true);
for (const b of $$('[data-go]'))
  b.onclick = (e) => {
    if (task !== b.dataset.go) reset(b.dataset.go);
    burst(e);
  };
for (const b of $$('[data-view]'))
  b.onclick = () => {
    const next = b.dataset.view;
    if (next === view) return;
    if (next === 'frontier' && key?.endsWith('_time')) {
      // A time metric belongs on the cost axis. Keep the table choice for the return trip.
      metricBeforeFrontier = key;
      clock = key;
    }
    view = next;
    if (next !== 'frontier' && metricBeforeFrontier) {
      metrics(metricBeforeFrontier);
      metricBeforeFrontier = null;
    }
    render();
  };
for (const s of $$('#filters select'))
  s.onchange = () => {
    metricBeforeFrontier = null;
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
    if (view === 'pair' || view === 'datasets') {
      resetSummary();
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
  reset(task);
}
async function start() {
  release = await read('release.json');
  [rates, profiles.v1] = await Promise.all([
    read('inference-v1.json').catch(() => null),
    read('datasets-v1.json').catch(() => null),
  ]);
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
