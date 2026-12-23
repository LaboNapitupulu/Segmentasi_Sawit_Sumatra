import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {regionGroups} from '../src/regions.mjs';
import {decodeRaster} from '../src/raster.mjs';

test('regional catalogue covers the audited five provinces without duplicate grids',async()=>{
  const entries=JSON.parse(await readFile(new URL('../public/examples/manifest.json',import.meta.url),'utf8'));
  const groups=regionGroups(entries);
  assert.deepEqual(groups.map(x=>x.name),['Riau','Jambi','Sumatera Barat','Sumatera Selatan','Bengkulu','Referensi 2019']);
  const grids=entries.filter(x=>x.grid_id);
  assert.equal(grids.length,5);
  assert.equal(new Set(grids.map(x=>x.grid_id)).size,5);
  assert.equal(entries.find(x=>x.id==='referensi').description,'Komposit Sentinel-2 · Juli–Desember 2019');
  for(const entry of grids){
    assert.match(entry.scene_date,/^\d{4}-\d{2}-\d{2}$/);
    assert.equal(entry.training_example,true);
    assert.equal(entry.bands.length,10);
    assert.ok(entry.epsg>=32601 && entry.epsg<=32660 || entry.epsg>=32701 && entry.epsg<=32760);
  }
  assert.throws(()=>regionGroups([{id:'a'},{id:'a'}]));
});

test('each province has an input accepted by the actual browser raster decoder',async()=>{
  const entries=JSON.parse(await readFile(new URL('../public/examples/manifest.json',import.meta.url),'utf8'));
  for(const province of ['Riau','Jambi','Sumatera Barat','Sumatera Selatan','Bengkulu']){
    const entry=entries.find(x=>x.province===province);
    const bytes=await readFile(new URL(`../public/${entry.file}`,import.meta.url));
    assert.equal(createHash('sha256').update(bytes).digest('hex'),entry.input_sha256);
    const input=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
    const raster=await decodeRaster(input,1,entry.name);
    assert.equal(raster.epsg,entry.epsg);
    assert.equal(raster.validPixels,entry.valid_pixels);
    assert.deepEqual([raster.width,raster.height],[600,600]);
  }
});
