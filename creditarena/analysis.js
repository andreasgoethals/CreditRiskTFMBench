// Pure calculations, independent of the table ordering and search.
export const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
export function quantile(a, p) {
  const b = a.slice().sort((x, y) => x - y),
    at = p * (b.length - 1),
    i = Math.floor(at);
  return b[i] + (at - i) * ((b[i + 1] ?? b[i]) - b[i]);
}
export const median = (a) => quantile(a, 0.5);
export const loss = (key) =>
  [
    'LogLoss',
    'Brier',
    'ECE',
    'Expected_Loss_Normalized',
    'MSE',
    'RMSE',
    'MAE',
    'MedAE',
    'MaxError',
    'MAPE',
  ].includes(key) || key.endsWith('_time');
export const quality = (key, x) => (key === 'CalibrationBias' ? -Math.abs(x) : loss(key) ? -x : x);
export function ranks(a) {
  return a.map((x) => 1 + a.filter((t) => t > x).length + (a.filter((t) => t === x).length - 1) / 2);
}
// The adjacent smaller float. A perfect AUC can be stored one step below 1, so
// fold wins allow this single step, as in src/utils/statistical_testing.py.
const cell = new DataView(new ArrayBuffer(8));
export function nextDown(x) {
  if (!Number.isFinite(x)) return x;
  if (x === 0) return -Number.MIN_VALUE;
  cell.setFloat64(0, x);
  cell.setBigInt64(0, cell.getBigInt64(0) + (x > 0 ? -1n : 1n));
  return cell.getFloat64(0);
}
export function analyze(data, sets, key, agg, norm) {
  const ids = Object.keys(data.methods),
    j = data.keys.indexOf(key),
    rank = agg.endsWith('Rank'),
    summarize = agg.startsWith('median') ? median : mean;
  const byDataset = sets.map((d) => ids.map((id) => data.folds[d][id].map((row) => row[j])));
  const valid = ids.map((_, i) => i).filter((i) => byDataset.every((row) => row[i].every(Number.isFinite)));
  if (!valid.length) return [];
  const wins = ids.map(() => 0);
  const panels = byDataset.map((row) => {
    const values = valid.map((i) => mean(row[i])),
      q = values.map((x) => quality(key, x)),
      r = ranks(q);
    const worst = Math.min(...q),
      span = Math.max(...q) - worst;
    for (let f = 0; f < 5; f++) {
      const scores = valid.map((i) => quality(key, row[i][f])),
        limit = nextDown(Math.max(...scores));
      const winners = valid.filter((i, k) => scores[k] >= limit);
      winners.forEach((i) => (wins[i] += 1 / winners.length));
    }
    return { values, q, r, scaled: q.map((x) => (span ? (x - worst) / span : null)) };
  });
  return valid
    .map((i, k) => {
      const id = ids[i],
        raw = panels.map((p) => p.values[k]),
        qualityValues = panels.map((p) => p.q[k]),
        r = panels.map((p) => p.r[k]);
      const values = rank ? r : norm ? panels.map((p) => p.scaled[k]) : raw;
      const usable = values.filter(Number.isFinite);
      if (!usable.length) return null;
      const value = summarize(usable);
      return {
        id,
        ...data.methods[id],
        value,
        raw,
        values,
        r,
        qualityValues,
        score: rank ? -value : norm ? value : quality(key, value),
        avgRank: mean(r),
        wins: wins[i] / (5 * sets.length),
      };
    })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score || a.avgRank - b.avgRank || a.name.localeCompare(b.name));
}
export function times(data, sets, id, key, agg, profiles = null) {
  const j = data.keys.indexOf(key);
  const rows = sets.map((d) => {
    const folds = data.folds[d][id];
    const n = profiles?.[d]?.rows;
    if (profiles && (!Number.isInteger(n) || n < folds.length)) return [null];
    return folds.map((row, i) => {
      const seconds = row[j];
      if (!profiles || !Number.isFinite(seconds)) return seconds;
      // The first n % k test folds each have one extra row in the verified v1 split.
      const count = Math.floor(n / folds.length) + Number(i < n % folds.length);
      return (seconds * 1000) / count;
    });
  });
  if (!rows.flat().every(Number.isFinite)) return null;
  return (agg.startsWith('median') ? median : mean)(rows.map(mean));
}
export function frontier(rows) {
  return rows
    .filter(
      (a) =>
        !rows.some((b) => b.cost <= a.cost && b.score >= a.score && (b.cost < a.cost || b.score > a.score)),
    )
    .sort((a, b) => a.cost - b.cost);
}
export function champions(rows, task) {
  const baseline = task === 'pd' ? 'logistic-regression' : 'linear-regression';
  const choices = ['TFM', 'Gradient boosting', 'Deep tabular'].map(
    (f) =>
      rows
        .filter((r) => r.family === f)
        .sort(
          (a, b) => a.avgRank - b.avgRank || median(a.r) - median(b.r) || a.name.localeCompare(b.name),
        )[0],
  );
  return [...choices, rows.find((r) => r.id === baseline)].filter(Boolean);
}

/** Compare five-fold means. Each selected dataset contributes exactly one outcome. */
export function matchup(a, b) {
  const diff = a.qualityValues.map((q, i) => q - b.qualityValues[i]);
  const wins = diff.filter((x) => x > 0).length;
  const losses = diff.filter((x) => x < 0).length;
  return { diff, wins, losses, ties: diff.length - wins - losses, rate: wins / diff.length };
}

// Oldest to newest, with sibling variants in the same generation. Use the
// newest available in this task and benchmark release, before metric filtering.
export const generations = {
  TabPFN: [
    ['tabpfn'],
    ['tabpfn-v2', 'tabpfn-real'],
    ['tabpfn-2.5'],
    ['tabpfn-v3'],
    ['tabpfn-3.5', 'tabpfn-3.5-fast'],
  ],
  Causilo: [['causilo-v1-0'], ['causilo']],
  TabICL: [['tabicl'], ['tabicl-v2']],
  Mitra: [['mitra'], ['mitra-v2']],
  Kumo: [['kumo-tabular-small', 'kumo-tabular-medium', 'kumo-tabular']],
};

export function selectMethods(methods, families, latest) {
  const hidden = new Set();
  if (latest) {
    for (const versions of Object.values(generations)) {
      let found = false;
      for (const siblings of versions.slice().reverse()) {
        if (found) siblings.forEach((id) => hidden.add(id));
        else found = siblings.some((id) => Object.hasOwn(methods, id));
      }
    }
  }
  return Object.fromEntries(
    Object.entries(methods).filter(([id, m]) => families.includes(m.family) && !hidden.has(id)),
  );
}
