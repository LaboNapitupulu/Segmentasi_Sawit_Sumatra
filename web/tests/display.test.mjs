import test from 'node:test';
import assert from 'node:assert/strict';
import {displayRgba,rgbDisplayLimits} from '../src/display.mjs';
import {rgbaImage} from '../src/raster.mjs';

function fixture() {
  return {width:101,height:1,mask:Uint8Array.from({length:101},(_,i)=>i<100?1:0),channels:Array.from({length:10},(_,b)=>Float32Array.from({length:101},(_,i)=>i===100?999:(i+b)/1000))};
}
test('RGB display stretches valid band ranges and leaves source values untouched',()=>{
  const raster=fixture(), channels=raster.channels.map(c=>c.slice()), mask=raster.mask.slice();
  const ranges=rgbDisplayLimits(raster), rendered=displayRgba(raster);
  assert.deepEqual(ranges.map(([low,high])=>[Math.round(low*1000),Math.round(high*1000)]),[[3,99],[2,98],[1,97]]);
  assert.equal(rendered[0],0); assert.equal(rendered[99*4],255); assert.deepEqual([...rendered.slice(-4)],[0,0,0,0]);
  for(let b=0;b<10;b++)assert.deepEqual(raster.channels[b],channels[b]);
  assert.deepEqual(raster.mask,mask);
});
test('display contrast preserves class colors, probability rendering and the original RGB mode',()=>{
  const raster=fixture(), p=Float32Array.from({length:101},(_,i)=>i/100), original=p.slice();
  for (const mode of ['classes','probability']) assert.deepEqual(displayRgba(raster,p,mode,true),rgbaImage(raster,p,mode));
  assert.deepEqual(displayRgba(raster,null,'classes',false),rgbaImage(raster));
  assert.deepEqual(p,original);
});
test('constant RGB channels use the fixed reflectance scale without invalid output',()=>{
  const raster=fixture(); for (const c of raster.channels)c.fill(.15);
  assert.deepEqual(rgbDisplayLimits(raster),[[0,.3],[0,.3],[0,.3]]);
  assert.deepEqual([...displayRgba(raster).slice(0,4)],[128,128,128,255]);
});
