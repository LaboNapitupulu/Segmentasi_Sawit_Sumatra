import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {evaluationFor} from '../src/evaluation.mjs';

test('every offered region has explicit evaluation coverage; absent evidence has no numeric score', async () => {
  const catalogue = JSON.parse(await readFile('public/evaluations.json', 'utf8'));
  const examples = JSON.parse(await readFile('public/examples/manifest.json', 'utf8'));
  assert.equal(Object.keys(catalogue.regions).length, examples.length);
  assert.equal(Object.values(catalogue.regions).filter(x => x.status === 'available').length, 4);
  for (const example of examples) {
    const entry = evaluationFor(catalogue, example.id);
    assert.ok(entry);
    if (entry.status === 'unavailable') { assert.equal(entry.metrics, undefined); assert.ok(entry.reason); }
  }
  assert.equal(evaluationFor(catalogue, 'local'), null);
  assert.equal(evaluationFor(catalogue, 'referensi').status, 'unavailable');
});

test('regional accuracy and IoU reproduce held-out confusion matrices and seed summaries', async () => {
  const catalogue = JSON.parse(await readFile('public/evaluations.json', 'utf8'));
  const close = (a, b) => assert.ok(Math.abs(a-b) < 1e-10, `${a} != ${b}`);
  for (const entry of Object.values(catalogue.regions).filter(x => x.status === 'available')) {
    assert.deepEqual(entry.seeds.map(x => x.seed), [42,123,2026]);
    for (const seed of entry.seeds) {
      const [[tn,fp],[fn,tp]] = seed.confusion;
      assert.equal(tn+fp+fn+tp, entry.valid_pixels);
      close(seed.accuracy, (tn+tp)/entry.valid_pixels);
      close(seed.iou_palm, tp/(tp+fp+fn));
      close(seed.iou_nonpalm, tn/(tn+fp+fn));
      close(seed.miou, (seed.iou_palm+seed.iou_nonpalm)/2);
    }
    for (const [metric, summary] of Object.entries(entry.metrics)) {
      const mean = entry.seeds.reduce((sum, x) => sum+x[metric], 0)/3;
      close(summary.mean, mean);
      close(summary.sd, Math.sqrt(entry.seeds.reduce((sum,x) => sum+(x[metric]-mean)**2,0)/2));
    }
  }
});
