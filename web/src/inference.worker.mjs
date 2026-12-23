import * as ort from 'onnxruntime-web/wasm';
import {normalizedPatch} from './raster.mjs';

let session;
self.onmessage=async ({data})=>{
  try {
    const {raster,metadata,assetBase}=data;
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=new URL('runtime/',assetBase).href;
    if(!session){
      self.postMessage({type:'progress',phase:'Mengunduh dan menyiapkan model',completed:0,total:0});
      const response=await fetch(new URL('models/sawit-sumatra.onnx',assetBase));
      if(!response.ok)throw new Error('Bobot model tidak dapat diunduh. Periksa koneksi lalu coba lagi.');
      const buffer=await response.arrayBuffer();
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer))).map(v=>v.toString(16).padStart(2,'0')).join('');
      if(hash!==metadata.onnx_sha256)throw new Error('Checksum bobot model tidak cocok. Muat ulang aplikasi.');
      session=await ort.InferenceSession.create(buffer,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    }
    const probability=new Float32Array(raster.width*raster.height);probability.fill(NaN);
    const total=Math.ceil(raster.width/128)*Math.ceil(raster.height/128);let completed=0;
    const start=performance.now();
    for(let y=0;y<raster.height;y+=128)for(let x=0;x<raster.width;x+=128){
      const input=normalizedPatch(raster,x,y,metadata);
      const output=await session.run({reflectance_normalized:new ort.Tensor('float32',input,[1,10,128,128])});
      const values=output.probability.data;
      for(let j=0;j<128&&y+j<raster.height;j++)for(let i=0;i<128&&x+i<raster.width;i++){
        const index=(y+j)*raster.width+x+i;if(raster.mask[index])probability[index]=values[j*128+i];
      }
      for(const tensor of Object.values(output))tensor.dispose();
      completed++;self.postMessage({type:'progress',phase:'Memprediksi tutupan sawit',completed,total});
    }
    self.postMessage({type:'result',probability,seconds:(performance.now()-start)/1000,engine:'ONNX Runtime Web · WASM CPU'},[probability.buffer]);
  }catch(error){self.postMessage({type:'error',message:error.message||'Prediksi tidak dapat diselesaikan.'});}
};
