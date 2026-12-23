export function probabilitySpotlight(probability, mask, bin) {
  if (probability.length !== mask.length) throw new Error('Probability and mask lengths differ');
  if (!Number.isInteger(bin) || bin < 0 || bin > 19) throw new Error('Invalid probability bin');
  const rgba = new Uint8ClampedArray(mask.length * 4);
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    if (!Number.isFinite(probability[i]) || probability[i] < 0 || probability[i] > 1) throw new Error('Invalid probability');
    const match = Math.min(19, Math.floor(probability[i] * 20)) === bin;
    if (match) count++;
    rgba.set(match ? [255, 221, 85, 220] : [14, 31, 21, 155], i * 4);
  }
  return {rgba, count};
}
