import {build} from 'esbuild';
import {mkdir,rm,cp,copyFile,writeFile,readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';

const root=process.cwd(),dist=path.join(root,'dist');
if(!dist.startsWith(root+path.sep))throw new Error('Invalid build directory');
await rm(dist,{recursive:true,force:true});await mkdir(dist,{recursive:true});
await cp('public',dist,{recursive:true});
await build({entryPoints:['src/app.mjs','src/inference.worker.mjs'],outdir:dist,bundle:true,format:'esm',platform:'browser',target:'es2022',minify:true,entryNames:'[name]',assetNames:'assets/[name]-[hash]',external:['./fonts/*'],logLevel:'info'});
for (const page of ['index.html','analisis.html']) {
  let html=await readFile(page,'utf8');
  for(const name of ['app.js','app.css']) {
    const version=createHash('sha256').update(await readFile(path.join(dist,name))).digest('hex').slice(0,12);
    html=html.replace(`"./${name}"`,`"./${name}?v=${version}"`);
  }
  await writeFile(path.join(dist,page),html);
}
await mkdir(path.join(dist,'runtime'),{recursive:true});
for(const name of ['ort-wasm-simd-threaded.wasm','ort-wasm-simd-threaded.mjs'])await copyFile('node_modules/onnxruntime-web/dist/'+name,path.join(dist,'runtime',name));
await writeFile(path.join(dist,'_headers'),'/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: same-origin\n  Permissions-Policy: camera=(), microphone=(), geolocation=()\n/models/*\n  Cache-Control: public, max-age=3600\n/runtime/*\n  Cache-Control: public, max-age=86400\n');
console.log('Built local-inference application');
