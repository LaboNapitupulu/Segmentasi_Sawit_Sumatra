export const SPECTRAL_BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];

export function probabilityHistogram(probability, mask, count = 20) {
  if (probability.length !== mask.length) throw new Error('Ukuran probabilitas dan mask berbeda.');
  const bins = Array.from({length: count}, (_, i) => ({low: i / count, high: (i + 1) / count, count: 0}));
  let valid = 0, nearThreshold = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const p = probability[i];
    if (!Number.isFinite(p) || p < 0 || p > 1) throw new Error('Probabilitas di luar rentang 0–1.');
    bins[Math.min(count - 1, Math.floor(p * count))].count++;
    valid++;
    if (p >= .4 && p <= .6) nearThreshold++;
  }
  return {bins, valid, nearThreshold};
}

export function pixelSpectrum(raster, x, y) {
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= raster.width || y >= raster.height) return null;
  const index = y * raster.width + x;
  if (!raster.mask[index]) return null;
  return SPECTRAL_BANDS.map((band, i) => ({band, value: raster.channels[i][index]}));
}

export function cropWindow(width, height, x, y, radius = 24) {
  const left = Math.max(0, x - radius), top = Math.max(0, y - radius);
  const right = Math.min(width, x + radius + 1), bottom = Math.min(height, y + radius + 1);
  return {left, top, width: right - left, height: bottom - top, markerX: x - left, markerY: y - top};
}
