// Numerical counterpart of src/utils/statistical_testing.py for the static Space.
// Index k holds scipy.stats.studentized_range.ppf(.95, k, np.inf) / np.sqrt(2).
const nemenyiQ = [
  null, null,
  1.95996398454005, 2.34370058637841, 2.56903177254648, 2.72777437087038, 2.84970541961,
  2.94832001752967, 3.03087844961441, 3.10173034130338, 3.16368357705337, 3.21865360732915,
  3.26800392446614, 3.31273859335082, 3.3536177518523, 3.39123028376526, 3.42604137937061,
  3.45842470734732, 3.4886847993792, 3.51707300869181, 3.54379913151778, 3.5690400299507,
  3.59294613698479, 3.61564643722671, 3.63725233168857, 3.65786067307199, 3.67755617585307,
  3.69641334918501, 3.7144980613753, 3.73186881688657, 3.74857780683098, 3.76467177938549,
  3.78019276584075, 3.79517869001397, 3.80966388274652, 3.82367951863944, 3.83725398867634,
  3.85041321967301, 3.86318094938005, 3.87557896440513, 3.88762730680862, 3.89934445418045,
  3.91074747716892, 3.92185217775659, 3.9326732110312, 3.94322419275353, 3.95351779465896,
  3.96356582912885, 3.97337932461918, 3.98296859302778, 3.99234329000941, 4.00151246910338,
  4.0104846304183, 4.01926776451537, 4.02786939204612, 4.03629659962634, 4.04455607236603,
  4.0526541234213, 4.06059672088864, 4.06838951232227, 4.0760378471217, 4.08354679700692,
  4.09092117477341, 4.09816555149703, 4.10528427233957, 4.11228147108886, 4.11916108355281,
  4.12592685991379, 4.13258237613834, 4.1391310445274, 4.14557612348333, 4.15192072656223,
  4.15816783087333, 4.1643202848808, 4.17038081565843, 4.17635203564208, 4.18223644892121,
  4.18803645710656, 4.19375436480756, 4.19939238475028, 4.20495264256368, 4.21043718125964,
  4.21584796542972, 4.22118688518011, 4.2264557598237, 4.23165634134745, 4.23679031767069,
  4.24185931570969, 4.24686490426194, 4.25180859672267, 4.25669185364507, 4.26151608515522,
  4.26628265323089, 4.27099287385389, 4.27564801904383, 4.28024931878122, 4.28479796282705,
  4.2892951024454, 4.29374185203509, 4.29813929067634, 4.30248846359736,
];

// Both arguments are half-integers or integers. Reduce B(a,b) by recurrence
// to B(1,b) = 1/b or B(1/2,1/2) = π, without forming large factorials.
function logBeta(a, b) {
  let total = 0;
  while (a > 1) {
    a--;
    total += Math.log(a / (a + b));
  }
  if (a === 1) return total - Math.log(b);
  while (b > 1) {
    b--;
    total += Math.log(b / (a + b));
  }
  return total + Math.log(b === 1 ? 2 : Math.PI);
}

// Regularized incomplete beta I_x(a,b). Evaluate the continued fraction on
// its faster-converging side (https://dlmf.nist.gov/8.17#v).
function betaCDF(x, a, b) {
  if (x === 0 || x === 1) return x;
  const complement = x > (a + 1) / (a + b + 2);
  if (complement) {
    x = 1 - x;
    [a, b] = [b, a];
  }

  const logScale = a * Math.log(x) + b * Math.log1p(-x) - Math.log(a) - logBeta(a, b);
  let c = 1, d = 0, denominator = 1;
  for (let i = 1; i <= 512; i++) {
    const m = Math.floor(i / 2);
    const numerator = i % 2 ? -(a + m) * (a + b + m) : m * (b - m);
    const coefficient = x * numerator / ((a + i - 1) * (a + i));
    c = 1 + coefficient / c;
    d = 1 + coefficient * d;
    if (c === 0) c = 1e-300;
    d = 1 / (d === 0 ? 1e-300 : d);
    const change = c * d;
    denominator *= change;
    if (i > 1 && Math.abs(change - 1) < 1e-14) {
      const value = Math.exp(logScale - Math.log(denominator));
      return complement ? 1 - value : value;
    }
  }
  throw new RangeError("F survival probability failed to converge");
}

/**
 * Compare a complete panel of dataset scores (rows) by method (columns).
 * Higher scores are better. Supply one fold mean per cell, before rounding.
 * Exact ties share their average rank. The Nemenyi CD is two-sided at 5%.
 * All ties give F=0, p=1. Identical nonconstant rankings give F=∞, p=0.
 */
export function compare(scores) {
  const n = scores?.length;
  const k = scores?.[0]?.length;
  if (!Array.isArray(scores) || n < 2 || !(k >= 2 && k < nemenyiQ.length)) {
    throw new RangeError("Select at least two datasets and 2–100 methods");
  }
  const sums = Array(k).fill(0);
  let variance = 0;
  for (const row of scores) {
    if (!Array.isArray(row) || row.length !== k || !Array.from(row).every(Number.isFinite)) {
      throw new RangeError("Each method needs a finite score on every selected dataset");
    }
    const order = row.map((_, i) => i).sort((i, j) => row[j] - row[i]);
    let start = 0;
    while (start < k) {
      let end = start + 1;
      while (end < k && row[order[end]] === row[order[start]]) end++;
      const rank = (start + 1 + end) / 2;
      for (let i = start; i < end; i++) sums[order[i]] += rank;
      variance += (end - start) * (rank - (k + 1) / 2) ** 2;
      start = end;
    }
  }
  const df1 = k - 1, df2 = df1 * (n - 1);
  // Observed rank variance accounts for ties. Center sums before dividing by
  // n so perfect agreement has an exactly zero residual, even with midranks.
  const between = sums.reduce((total, sum) => total + (sum - n * (k + 1) / 2) ** 2, 0);
  const residual = n * variance - between;
  const friedman = variance ? df1 * between / variance : 0;
  const statistic = variance ? (n - 1) * between / residual : 0;
  // F survival function at this statistic: I_{df2/(df2 + df1*F)}(df2/2, df1/2).
  const p = variance ? betaCDF(residual / (n * variance), df2 / 2, df1 / 2) : 1;
  const cd = nemenyiQ[k] * Math.sqrt(k * (k + 1) / (6 * n));
  return {ranks: sums.map(sum => sum / n), statistic, p, cd, friedman, df1, df2};
}
