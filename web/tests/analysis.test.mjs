import {test} from 'node:test';
import assert from 'node:assert/strict';
import {probabilityHistogram, pixelSpectrum, cropWindow} from '../src/analysis.mjs';

test('histogram includes endpoints, conserves valid pixels and excludes nodata', () => {
  const p = [0, .049, .05, .4, .5, .6, .999, 1, NaN];
  const h = probabilityHistogram(p, [1,1,1,1,1,1,1,1,0]);
  assert.equal(h.valid, 8);
  assert.equal(h.bins.reduce((sum,b)=>sum+b.count,0),8);
  assert.equal(h.bins[0].count,2); assert.equal(h.bins[1].count,1);
  assert.equal(h.bins[19].count,2); assert.equal(h.nearThreshold,3);
  assert.throws(()=>probabilityHistogram([NaN],[1]));
  assert.throws(()=>probabilityHistogram([1],[1,1]));
});

test('profile reads reflectance in band order and suppresses masked pixels', () => {
  const raster={width:2,height:2,mask:[1,0,1,1],channels:Array.from({length:10},(_,b)=>[b/10,99,b/20,b/30])};
  const spectrum=pixelSpectrum(raster,0,1);
  assert.deepEqual(spectrum.map(p=>p.band),['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']);
  assert.equal(spectrum[9].value,.45);
  assert.equal(pixelSpectrum(raster,1,0),null);
  assert.equal(pixelSpectrum(raster,-1,0),null);
});

test('crop preserves edge registration without invented padding', () => {
  assert.deepEqual(cropWindow(600,600,300,300),{left:276,top:276,width:49,height:49,markerX:24,markerY:24});
  assert.deepEqual(cropWindow(600,600,0,599),{left:0,top:575,width:25,height:25,markerX:0,markerY:24});
  assert.deepEqual(cropWindow(2,2,1,1),{left:0,top:0,width:2,height:2,markerX:1,markerY:1});
});
