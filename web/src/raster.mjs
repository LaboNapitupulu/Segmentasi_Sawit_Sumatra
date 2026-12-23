import {fromArrayBuffer, writeArrayBuffer} from 'geotiff';

export const BANDS=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];
export const MAX_DIMENSION=2048;
export const MAX_BYTES=128*1024*1024;

export function validateGeometry({width,height,bands,epsg,units=9001,scale,tiepoint,transformation,rasterType=1}) {
  if(bands!==10)throw new Error(`Citra memiliki ${bands} band. Model memerlukan tepat 10 band Sentinel-2 dalam urutan yang ditentukan.`);
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<2||height<2||width>MAX_DIMENSION||height>MAX_DIMENSION)throw new Error('Ukuran citra harus antara 2 dan 2.048 piksel pada setiap sisi. Potong citra lebih dahulu jika terlalu besar.');
  if(!Number.isInteger(epsg)||!((epsg>=32601&&epsg<=32660)||(epsg>=32701&&epsg<=32760)))throw new Error('Gunakan GeoTIFF WGS 84 / UTM (EPSG 326xx atau 327xx). Citra tanpa CRS dan koordinat lintang–bujur tidak dapat diproses.');
  if(units!==9001)throw new Error('Satuan proyeksi citra harus meter.');
  if(transformation)throw new Error('Citra dengan transformasi matriks/rotasi belum didukung. Ekspor ulang sebagai grid north-up 10 meter.');
  if(rasterType!==1)throw new Error('GeoTIFF harus menggunakan registrasi PixelIsArea, bukan PixelIsPoint.');
  if(!scale||Math.abs(scale[0]-10)>1e-6||Math.abs(scale[1]-10)>1e-6)throw new Error('Resolusi grid harus 10 × 10 meter. Susun seluruh band pada grid yang sama.');
  if(!tiepoint||tiepoint.length!==6||!tiepoint.every(Number.isFinite)||tiepoint[0]!==0||tiepoint[1]!==0)throw new Error('GeoTIFF memerlukan satu tiepoint valid pada piksel asal [0,0].');
  return {width,height,epsg,transform:[10,0,tiepoint[3],0,-10,tiepoint[4]],extent:[tiepoint[3],tiepoint[4]-height*10,tiepoint[3]+width*10,tiepoint[4]]};
}

export async function decodeRaster(buffer,scale=1,name='citra.tif') {
  if(!(buffer instanceof ArrayBuffer)||buffer.byteLength>MAX_BYTES)throw new Error('Ukuran berkas maksimum 128 MB.');
  if(![1,.0001].includes(scale))throw new Error('Skala input harus reflectance atau DN Sentinel-2.');
  let tiff,image;
  try {tiff=await fromArrayBuffer(buffer);image=await tiff.getImage();} catch {throw new Error('Berkas tidak dapat dibaca sebagai GeoTIFF. Pilih berkas .tif atau .tiff yang valid.');}
  for(let n=1;n<await tiff.getImageCount();n++){
    const extra=await tiff.getImage(n);
    if((Number(extra.fileDirectory.getValue('NewSubfileType')??0)&4)!==0)throw new Error('Mask internal TIFF belum didukung. Ekspor ulang dengan piksel invalid bernilai NoData pada seluruh band.');
  }
  if(Array.from(image.fileDirectory.getValue('ExtraSamples')??[]).some(v=>v===1||v===2))throw new Error('Band alpha tidak didukung. Sediakan sepuluh band spektral dengan nilai NoData.');
  const keys=image.getGeoKeys(),fd=image.fileDirectory;
  const geometry=validateGeometry({width:image.getWidth(),height:image.getHeight(),bands:image.getSamplesPerPixel(),epsg:keys.ProjectedCSTypeGeoKey,units:keys.ProjLinearUnitsGeoKey??9001,scale:Array.from(fd.getValue('ModelPixelScale')??[]),tiepoint:Array.from(fd.getValue('ModelTiepoint')??[]),transformation:fd.getValue('ModelTransformation'),rasterType:keys.GTRasterTypeGeoKey??1});
  const arrays=await image.readRasters({interleave:false});
  const size=geometry.width*geometry.height,mask=new Uint8Array(size),channels=arrays.map(a=>Float32Array.from(a,v=>v*scale));
  const nodata=image.getGDALNoData();let valid=0,min=Infinity,max=-Infinity;
  for(let i=0;i<size;i++){
    let observed=true;
    for(let c=0;c<10;c++)if(!Number.isFinite(arrays[c][i])||(nodata!==null&&arrays[c][i]===nodata)){observed=false;break;}
    if(observed){mask[i]=1;valid++;for(let c=0;c<10;c++){min=Math.min(min,channels[c][i]);max=Math.max(max,channels[c][i]);}}
  }
  if(!valid)throw new Error('Citra tidak memiliki piksel sumber valid. Periksa nilai NoData.');
  if(max>3||min<-.5)throw new Error('Rentang nilai tidak sesuai surface reflectance. Jika citra berisi DN Sentinel-2, pilih skala DN × 0,0001 lalu muat kembali.');
  return {...geometry,name,channels,mask,validPixels:valid,scale,inputBytes:buffer.byteLength,nodata,range:[min,max]};
}

export function reflectIndex(i,size){
  const period=2*(size-1);const p=((i%period)+period)%period;
  return p<size?p:period-p;
}

export function normalizedPatch(raster,x0,y0,metadata){
  const patch=new Float32Array(10*128*128);
  for(let c=0;c<10;c++)for(let y=0;y<128;y++)for(let x=0;x<128;x++){
    const index=reflectIndex(y0+y,raster.height)*raster.width+reflectIndex(x0+x,raster.width);
    // Math.fround matches NumPy's separate FP32 subtraction and division.
    const mean=Math.fround(metadata.mean[c]),std=Math.fround(metadata.std[c]);
    patch[c*16384+y*128+x]=raster.mask[index]?Math.fround(Math.fround(raster.channels[c][index]-mean)/std):0;
  }
  return patch;
}

export function summarize(probability,raster){
  if(probability.length!==raster.mask.length)throw new Error('Ukuran hasil tidak cocok dengan citra.');
  let palm=0,nonpalm=0,uncertain=0;
  for(let i=0;i<probability.length;i++)if(raster.mask[i]){
    const p=probability[i];if(!Number.isFinite(p)||p<0||p>1)throw new Error('Model menghasilkan probabilitas tidak valid.');
    if(p>=.5)palm++;else nonpalm++;
    if(p>=.4&&p<=.6)uncertain++;
  }
  return {palm,nonpalm,valid:palm+nonpalm,nodata:probability.length-palm-nonpalm,palmHa:palm*.01,nonpalmHa:nonpalm*.01,palmPercent:100*palm/(palm+nonpalm),uncertain,uncertainPercent:100*uncertain/(palm+nonpalm)};
}

export function exportGeoTiff(probability,raster,kind,metadata){
  if(!['probability','classes'].includes(kind))throw new Error('Jenis ekspor tidak dikenal.');
  const isProbability=kind==='probability';
  const values=isProbability?new Float32Array(probability.length):new Uint8Array(probability.length);
  for(let i=0;i<values.length;i++)values[i]=!raster.mask[i]?(isProbability?-9999:255):(isProbability?probability[i]:(probability[i]>=.5?1:0));
  return writeArrayBuffer(values,{
    width:raster.width,height:raster.height,SamplesPerPixel:[1],BitsPerSample:[isProbability?32:8],SampleFormat:[isProbability?3:1],PhotometricInterpretation:1,
    ModelPixelScale:[10,10,0],ModelTiepoint:[0,0,0,raster.transform[2],raster.transform[5],0],GTModelTypeGeoKey:1,GTRasterTypeGeoKey:1,ProjectedCSTypeGeoKey:raster.epsg,ProjLinearUnitsGeoKey:9001,
    GDAL_NODATA:isProbability?'-9999':'255',ImageDescription:JSON.stringify({model_package_sha256:metadata.model_package_sha256,onnx_sha256:metadata.onnx_sha256,threshold:.5,bands:BANDS,scope:'research prediction on supplied image; area is unadjusted model count, not accuracy or verified plantation area'})
  });
}

export function rgbaImage(raster,probability=null,mode='classes'){
  const image=new Uint8ClampedArray(raster.width*raster.height*4);
  for(let i=0;i<raster.mask.length;i++){
    const at=i*4;if(!raster.mask[i]){image.set([230,235,230,0],at);continue;}
    if(!probability){for(const [c,b] of [[0,2],[1,1],[2,0]])image[at+c]=Math.round(255*Math.min(1,Math.max(0,raster.channels[b][i]/.3)));image[at+3]=255;}
    else if(mode==='classes')image.set(probability[i]>=.5?[22,140,107,255]:[202,173,112,255],at);
    else {const p=probability[i];image.set([Math.round(43+201*p),Math.round(44+177*p),Math.round(113-70*p),255],at);}
  }
  return image;
}
