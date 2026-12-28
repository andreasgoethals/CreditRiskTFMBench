// Only reviewed release IDs enter asset paths and links. Descriptions are plain text.
export const dataset = 'AndreasG2001/CreditArena';
const validId = (id) => /^[a-z0-9][a-z0-9._-]*$/.test(id);
const validLabel = (label) => typeof label === 'string' && /^[A-Za-z0-9][A-Za-z0-9 .()+_-]*$/.test(label);

export function releaseOrder(manifest) {
  const { version, revision, versions, notes, profiles } = manifest;
  const tags = Object.keys(versions);
  if (
    manifest.dataset !== dataset ||
    manifest.format !== 'parquet' ||
    !Object.hasOwn(versions, version) ||
    versions[version] !== revision ||
    !Array.isArray(profiles) ||
    !profiles.every((tag) => tags.includes(tag)) ||
    !tags.every((tag) =>
      /^v[1-9][0-9]*(?:\.[0-9]+)*$/.test(tag) &&
      (/^[a-f0-9]{40}$/.test(versions[tag]) || (tags.length === 1 && revision === 'preview')) &&
      typeof notes[tag]?.title === 'string' && notes[tag].title.trim() &&
      typeof notes[tag]?.summary === 'string' && notes[tag].summary.trim(),
    )
  ) throw Error('Invalid benchmark release');
  return tags.sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
}

// Check both panels before switching. A failed download must leave the active comparison intact.
export function checkPanel(panel, primary, families) {
  const { methods, datasets, folds, keys } = panel;
  const ids = Object.keys(methods);
  const sets = Object.keys(datasets);
  if (
    !ids.length || !sets.length || !Array.isArray(keys) ||
    !keys.includes(primary) || !keys.includes('CalibrationBias') ||
    !keys.every((key) => typeof key === 'string' && /^[A-Za-z][A-Za-z0-9_]*$/.test(key)) ||
    new Set(keys).size !== keys.length ||
    !ids.every((id) => validId(id) && validLabel(methods[id].name) &&
      families.includes(methods[id].family) && Object.keys(methods[id]).length === 2) ||
    !sets.every((id) => validId(id) && validLabel(datasets[id]))
  ) throw Error('Invalid method or dataset list');
  const metric = keys.indexOf(primary);
  const bias = keys.indexOf('CalibrationBias');
  for (const set of sets) {
    for (const id of ids) {
      const rows = folds[set][id];
      if (!Array.isArray(rows) || rows.length !== 5 || !rows.every((row) =>
        Array.isArray(row) && row.length === keys.length &&
        Number.isFinite(row[metric]) && Number.isFinite(row[bias]) &&
        row.every((x) => x === null || Number.isFinite(x)),
      )) throw Error('Incomplete fold results');
    }
  }
}

export function checkProfiles(profiles, panels) {
  for (const task of ['pd', 'lgd']) {
    const datasets = Object.keys(panels[task].datasets);
    if (datasets.length !== Object.keys(profiles[task]).length)
      throw Error('Dataset profile count differs from the release');
    const codes = new Set();
    for (const id of datasets) {
      const profile = profiles[task][id];
      if (
        !profile || typeof profile.paper !== 'string' || codes.has(profile.paper) ||
        !/^(?:PD|LGD)[1-9][0-9]*$/.test(profile.paper) || !profile.paper.startsWith(task.toUpperCase()) ||
        !['rows', 'numeric', 'categorical', 'missing'].every((k) =>
          Number.isSafeInteger(profile[k]) && profile[k] >= 0,
        ) ||
        profile.rows < 5 || !Number.isFinite(profile.rate) || profile.rate < 0 || profile.rate > 100 ||
        profile.missing > profile.rows * (profile.numeric + profile.categorical)
      ) throw Error('Invalid dataset profile');
      codes.add(profile.paper);
    }
  }
}
