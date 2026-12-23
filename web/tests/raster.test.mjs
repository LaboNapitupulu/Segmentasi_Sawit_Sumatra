import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {fromArrayBuffer,writeArrayBuffer} from 'geotiff';
import {validateGeometry,decodeRaster,reflectIndex,normalizedPatch,summarize,exportGeoTiff} from '../src/raster.mjs';

const geometry={width:128,height:128,bands:10,epsg:32647,units:9001,scale:[10,10,0],tiepoint:[0,0,0,500000,150000,0]};
const metadata={mean:Array(10).fill(.1),std:Array(10).fill(.2),model_package_sha256:'test',onnx_sha256:'test'};
test('north-up UTM grid keeps extent and affine',()=>{assert.deepEqual(validateGeometry(geometry).extent,[500000,148720,501280,150000]);assert.deepEqual(validateGeometry(geometry).transform,[10,0,500000,0,-10,150000]);});
test('RGB, angular CRS, wrong resolution and PixelIsPoint are rejected',()=>{
  for(const patch of [{bands:3},{epsg:4326},{scale:[20,20,0]},{rasterType:2},{units:9002},{transformation:Array(16).fill(0)},{width:2049},{tiepoint:[1,0,0,500000,150000,0]}])assert.throws(()=>validateGeometry({...geometry,...patch}));
});
test('reflection matches NumPy reflect including images smaller than patch',()=>{assert.deepEqual(Array.from({length:10},(_,i)=>reflectIndex(i,4)),[0,1,2,3,2,1,0,1,2,3]);assert.equal(reflectIndex(600,600),598);assert.equal(reflectIndex(639,600),559);});
test('normalization uses float32 arithmetic and source mask, then reflect padding',()=>{
  const raster={width:2,height:2,channels:Array.from({length:10},()=>Float32Array.from([.1,.3,.5,.7])),mask:Uint8Array.from([1,0,1,1])};
  const p=normalizedPatch(raster,0,0,metadata);assert.equal(p.length,163840);assert.equal(p[0],0);assert.equal(p[1],0);assert.equal(p[128],2);assert.equal(p[129],2.999999761581421);assert.equal(p[130],2);
});
test('summary excludes nodata and labels uncertain interval descriptively',()=>{const r={mask:Uint8Array.from([1,1,1,0])};const s=summarize(Float32Array.from([.9,.5,.1,NaN]),r);assert.equal(s.palm,2);assert.equal(s.nonpalm,1);assert.equal(s.nodata,1);assert.equal(s.uncertain,1);assert.equal(s.palmHa,.02);assert.throws(()=>summarize(Float32Array.from([NaN,.5,.1,0]),r));});
test('GeoTIFF export preserves float probability, nodata, EPSG and grid',async()=>{
  const raster={...validateGeometry({...geometry,width:2,height:2}),mask:Uint8Array.from([1,1,0,1])};const p=Float32Array.from([.123456,.5,NaN,.9]);
  for(const kind of ['classes','probability']){
    const buffer=exportGeoTiff(p,raster,kind,metadata),image=await(await fromArrayBuffer(buffer)).getImage(),values=await image.readRasters({interleave:true});
    assert.equal(image.getGeoKeys().ProjectedCSTypeGeoKey,32647);assert.deepEqual(image.getOrigin(),[500000,150000,0]);assert.deepEqual(image.getResolution(),[10,-10,0]);
    if(kind==='classes')assert.deepEqual(Array.from(values),[0,1,255,1]);else{assert.equal(values[0],p[0]);assert.equal(values[2],-9999);assert.equal(image.getGDALNoData(),-9999);}
  }
});
test('actual example can be read and its saved output summarized exactly',async()=>{
  const manifest=JSON.parse(await readFile('public/examples/manifest.json','utf8'));
  assert.equal(manifest.filter(item=>item.probability).length,2);
  for(const item of manifest.filter(item=>item.probability)){
    const bytes=await readFile('public/'+item.file);const raster=await decodeRaster(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),1,item.file);
    const raw=await readFile('public/'+item.probability);const probability=new Float32Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength));const stats=summarize(probability,raster);
    assert.equal(stats.valid,item.valid_pixels);assert.equal(stats.palm,item.palm_pixels);assert.equal(raster.epsg,item.epsg);
    if(item.id==='referensi'){
      await mkdir('test-output',{recursive:true});
      for(const kind of ['classes','probability'])await writeFile(`test-output/${kind}.tif`,new Uint8Array(exportGeoTiff(probability,raster,kind,metadata)));
    }
  }
});
test('integer DN and float reflectance produce the same normalized input',async()=>{
  const values=new Uint16Array(2*2*10).fill(1000);
  const data=writeArrayBuffer(values,{width:2,height:2,ModelPixelScale:[10,10,0],ModelTiepoint:[0,0,0,500000,150000,0],GTModelTypeGeoKey:1,GTRasterTypeGeoKey:1,ProjectedCSTypeGeoKey:32647,ProjLinearUnitsGeoKey:9001});
  const raster=await decodeRaster(data,.0001);
  assert.equal(raster.channels[0][0],Math.fround(.1));assert.equal(normalizedPatch(raster,0,0,metadata)[0],0);
  await assert.rejects(()=>decodeRaster(data,1),/Rentang nilai/);
});
test('invalid file and unsupported scale are rejected before model execution',async()=>{await assert.rejects(()=>decodeRaster(new ArrayBuffer(12),1),/GeoTIFF/);await assert.rejects(()=>decodeRaster(new ArrayBuffer(12),.1),/Skala/);});
