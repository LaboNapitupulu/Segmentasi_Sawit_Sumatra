import test from 'node:test';
import assert from 'node:assert/strict';
import {probabilitySpotlight} from '../src/exploration.mjs';
import {probabilityHistogram} from '../src/analysis.mjs';

test('map spotlight agrees with every histogram bin including 0 and 1', () => {
  const probability = Float32Array.from([0,.049,.05,.1,.15,.499,.5,.55,.96,1,NaN,.5]);
  const mask = Uint8Array.from([1,1,1,1,1,1,1,1,1,1,0,0]);
  const histogram = probabilityHistogram(probability, mask);
  const original = new Uint8Array(probability.buffer).slice();
  for (let bin=0; bin<20; bin++) {
    const {rgba,count} = probabilitySpotlight(probability,mask,bin);
    assert.equal(count,histogram.bins[bin].count);
    assert.deepEqual([...rgba.slice(-8)],[0,0,0,0,0,0,0,0]);
  }
  assert.deepEqual(new Uint8Array(probability.buffer),original);
  assert.equal(probabilitySpotlight(probability,mask,0).count,2);
  assert.equal(probabilitySpotlight(probability,mask,19).count,2);
});

test('map spotlight rejects incompatible inputs and out-of-range selections', () => {
  assert.throws(()=>probabilitySpotlight([.5],[],10));
  for (const bin of [-1,20,1.5,null]) assert.throws(()=>probabilitySpotlight([.5],[1],bin));
  assert.throws(()=>probabilitySpotlight([NaN],[1],10));
});
