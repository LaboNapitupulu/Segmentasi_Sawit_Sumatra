import {rgbaImage} from './raster.mjs';

const limits = new WeakMap();
const rgbBands = [2, 1, 0];

export function rgbDisplayLimits(raster) {
  if (limits.has(raster)) return limits.get(raster);
  const stride = Math.max(1, Math.ceil(raster.mask.length / 50000));
  const result = rgbBands.map(band => {
    const sample = [];
    for (let i=0; i<raster.mask.length; i+=stride) if (raster.mask[i]) sample.push(raster.channels[band][i]);
    if (!sample.length) {
      for (let i=0; i<raster.mask.length && sample.length<50000; i++) if (raster.mask[i]) sample.push(raster.channels[band][i]);
    }
    sample.sort((a,b)=>a-b);
    const low = sample[Math.floor((sample.length-1)*.02)];
    const high = sample[Math.floor((sample.length-1)*.98)];
    return Number.isFinite(low) && high>low ? [low,high] : [0,.3];
  });
  limits.set(raster,result);
  return result;
}

export function displayRgba(raster, probability=null, mode='classes', contrast=true) {
  if (probability || !contrast) return rgbaImage(raster,probability,mode);
  const ranges = rgbDisplayLimits(raster);
  const rgba = new Uint8ClampedArray(raster.mask.length*4);
  for (let i=0; i<raster.mask.length; i++) {
    if (!raster.mask[i]) continue;
    for (let c=0; c<3; c++) {
      const [low,high] = ranges[c];
      rgba[i*4+c] = Math.round(255*Math.max(0,Math.min(1,(raster.channels[rgbBands[c]][i]-low)/(high-low))));
    }
    rgba[i*4+3] = 255;
  }
  return rgba;
}
