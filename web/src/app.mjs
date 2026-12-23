import {renderRegionalEvaluation, evaluationFor} from './evaluation.mjs';
import './style.css';
import OLMap from 'ol/Map.js';
import View from 'ol/View.js';
import Overlay from 'ol/Overlay.js';
import ImageLayer from 'ol/layer/Image.js';
import Static from 'ol/source/ImageStatic.js';
import ScaleLine from 'ol/control/ScaleLine.js';
import DragPan from 'ol/interaction/DragPan.js';
import MouseWheelZoom from 'ol/interaction/MouseWheelZoom.js';
import PinchZoom from 'ol/interaction/PinchZoom.js';
import {defaults as defaultInteractions} from 'ol/interaction/defaults.js';
import {register} from 'ol/proj/proj4.js';
import proj4 from 'proj4';
import {decodeRaster, summarize, exportGeoTiff} from './raster.mjs';
import {createDashboard} from './dashboard.mjs';
import {probabilitySpotlight} from './exploration.mjs';
import {displayRgba} from './display.mjs';
import {regionGroups} from './regions.mjs';
import {easeOut} from 'ol/easing.js';

const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat('id-ID', {maximumFractionDigits: 2});
const integer = new Intl.NumberFormat('id-ID');
const decimal = new Intl.NumberFormat('id-ID', {minimumFractionDigits: 4, maximumFractionDigits: 4});
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
const activeTransitions = new Map();
function reveal(element) {
  if (motionPreference.matches) return;
  const previous = activeTransitions.get(element);
  const opacity = previous ? getComputedStyle(element).opacity : .72;
  previous?.cancel();
  const animation = element.animate([{opacity},{opacity:1}],{duration:140,easing:'ease-out'});
  activeTransitions.set(element,animation);
  const clear = () => { if (activeTransitions.get(element) === animation) activeTransitions.delete(element); };
  animation.onfinish = clear; animation.oncancel = clear;
}
motionPreference.addEventListener('change',event=>{
  if (event.matches) { for (const animation of activeTransitions.values()) animation.cancel(); activeTransitions.clear(); }
});
function updateNavigation() {
  const active = location.hash || '#peta';
  for (const link of document.querySelectorAll('.site-header nav a')) {
    if (link.getAttribute('href') === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange', updateNavigation);
updateNavigation();
const topObserver = new ResizeObserver(() => {
  const height = window.innerWidth > 859 ? document.querySelector('.site-header').offsetHeight + document.querySelector('.control-bar').offsetHeight + 20 : 20;
  document.documentElement.style.setProperty('--top-clearance', `${height}px`);
});
topObserver.observe(document.querySelector('.site-header'));
topObserver.observe(document.querySelector('.control-bar'));
const state = {
  metadata: null, examples: [], raster: null, probability: null, stats: null,
  sources: {}, buffer: null, local: null, sourceId: null, fromExample: true,
  mode: 'classes', view: 'compare', loading: false, loadToken: 0, busy: false, worker: null,
  engine: '', computedAt: null, selectedPixel: null, brushBin: null, contrast: true
};

const rgbLayer = new ImageLayer();
const resultBaseLayer = new ImageLayer();
const predictionLayer = new ImageLayer();
const sourceSpotlight = new ImageLayer();
const resultSpotlight = new ImageLayer();
let sharedView = new View({center: [0, 0], zoom: 2, enableRotation: false});

function makeMap(target, layer, showScale) {
  const interactions = defaultInteractions({
    altShiftDragRotate: false, pinchRotate: false, doubleClickZoom: false,
    shiftDragZoom: false, mouseWheelZoom: false, dragPan: false,
    keyboard: false, pinchZoom: false
  });
  interactions.push(new DragPan());
  interactions.push(new PinchZoom({duration: 0}));
  interactions.push(new MouseWheelZoom({duration: 0, timeout: 80, maxDelta: 1, condition: event => event.originalEvent.ctrlKey || event.originalEvent.metaKey}));
  return new OLMap({target, layers: [layer].flat(), interactions, view: sharedView,
    controls: showScale ? [new ScaleLine({units: 'metric'})] : []});
}

const sourceMap = makeMap('source-map', [rgbLayer, sourceSpotlight], true);
const resultMap = makeMap('result-map', [resultBaseLayer, predictionLayer, resultSpotlight], true);
const maps = [sourceMap, resultMap];
const dashboard = createDashboard({onBinSelect: showProbabilityRange});
const markers = maps.map((map, i) => {
  const marker = new Overlay({element: $(i ? 'result-marker' : 'source-marker'), positioning: 'center-center', stopEvent: false});
  map.addOverlay(marker);
  return marker;
});

function status(message) { $('status-message').textContent = message; }
function error(message) {
  $('error-message').textContent = message;
  $('error-message').hidden = false;
}
function clearError() { $('error-message').hidden = true; $('error-message').textContent = ''; }

function controls() {
  const locked = state.loading || state.busy;
  $('source-select').disabled = locked;
  $('file-pick').disabled = locked;
  $('input-scale').disabled = locked || !state.local?.buffer;
  $('bands-confirm').disabled = locked;
  $('run-button').disabled = state.loading || !state.raster || !state.metadata || (!state.fromExample && !$('bands-confirm').checked);
  $('run-button').textContent = state.busy ? 'Batalkan' : 'Jalankan model';
  $('inference-progress').hidden = !state.busy;
  $('sample-download').disabled = locked || !state.examples.length;
  $('export-button').disabled = locked || !state.probability;
  $('export-kind').disabled = locked || !state.probability;
  $('layer-opacity').disabled = locked || !state.probability;
  for (const button of document.querySelectorAll('button[data-view]')) button.disabled = state.loading || !state.raster || (button.dataset.view !== 'source' && !state.probability);
  for (const button of document.querySelectorAll('[data-result]')) button.disabled = state.loading || !state.probability;
  for (const id of ['zoom-in', 'zoom-out', 'fit-view']) $(id).disabled = state.loading || !state.raster;
  $('compare-handle').disabled = state.loading || !state.raster;
  $('rgb-contrast').disabled = locked || !state.raster;
  $('comparison-stage').setAttribute('aria-busy', String(state.loading));
  document.querySelector('.results').setAttribute('aria-busy', String(locked));
}

function resetPixel() {
  state.selectedPixel = null;
  for (const marker of markers) { marker.setPosition(undefined); marker.getElement().hidden = true; }
  $('pixel-info').textContent = 'Pilih piksel pada citra.';
  $('pixel-inspector').hidden = true;
  $('pixel-tab').disabled = true; $('pixel-jump').hidden = true; $('map-hint').hidden = false;
  setEvidenceTab('overview');
  dashboard.resetSelection();
}

function emptyResults() {
  dashboard.clearResults();
  state.probability = null; state.stats = null; state.engine = ''; state.computedAt = null;
  delete state.sources.classes; delete state.sources.probability;
  predictionLayer.setSource(null);
  for (const id of ['palm-pixels', 'palm-area', 'palm-percent', 'other-pixels', 'other-area', 'other-percent', 'nodata-pixels', 'valid-pixels', 'valid-area', 'valid-percent']) $(id).textContent = '…';
  $('result-origin').textContent = 'Belum ada hasil';
  $('result-placeholder').hidden = false;
  $('class-legend').hidden = true; $('probability-legend').hidden = true;
  document.querySelector('.map-legend').hidden = true;
  resetPixel();
}

function projection(epsg) {
  const code = `EPSG:${epsg}`;
  proj4.defs(code, `+proj=utm +zone=${epsg % 100} ${epsg >= 32700 ? '+south' : ''} +datum=WGS84 +units=m +no_defs`);
  register(proj4);
  return code;
}

function imageSource(raster, probability = null, mode = 'classes') {
  const canvas = document.createElement('canvas');
  canvas.width = raster.width; canvas.height = raster.height;
  canvas.getContext('2d').putImageData(new ImageData(displayRgba(raster, probability, mode, state.contrast), raster.width, raster.height), 0, 0);
  return new Static({url: canvas.toDataURL('image/png'), projection: `EPSG:${raster.epsg}`, imageExtent: raster.extent, interpolate: false});
}

function fit({animate=false} = {}) {
  if (!state.raster) return;
  sharedView.cancelAnimations();
  const size = maps.map(map => map.getTargetElement()).filter(element => element.clientWidth && element.clientHeight).map(element => [element.clientWidth, element.clientHeight]);
  if (!size.length) return;
  const compact = window.innerWidth < 800;
  const padding = state.view === 'compare' && compact ? [36, 16, 40, 16] : state.view === 'compare' ? [40, 16, 56, 16] : [40, 56, 64, 24];
  sharedView.fit(state.raster.extent, {size: [Math.min(...size.map(s => s[0])), Math.min(...size.map(s => s[1]))], padding, duration: animate && !motionPreference.matches ? 220 : 0, easing:easeOut});
  $('view-resolution').textContent = `${number.format(sharedView.getResolution())} m/px`;
}

function setMode(mode, {animate=false} = {}) {
  const changed = state.mode !== mode;
  state.mode = mode;
  for (const button of document.querySelectorAll('[data-result]')) button.setAttribute('aria-pressed', String(button.dataset.result === mode));
  predictionLayer.setSource(state.sources[mode] ?? null);
  $('class-legend').hidden = !state.probability || mode !== 'classes';
  $('probability-legend').hidden = !state.probability || mode !== 'probability';
  document.querySelector('.map-legend').hidden = !state.probability || state.view === 'source';
  if (changed && animate) reveal(document.querySelector('.result-pane'));
}

function fillInitialView() {
  if (!state.raster) return;
  const targets = maps.map(map => map.getTargetElement()).filter(element => element.clientWidth && element.clientHeight);
  if (!targets.length) return;
  const extent = state.raster.extent;
  const width = Math.min(...targets.map(element => element.clientWidth));
  const height = Math.min(...targets.map(element => element.clientHeight));
  sharedView.setResolution(Math.min((extent[2] - extent[0]) / width, (extent[3] - extent[1]) / height));
  sharedView.setCenter([(extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2]);
}

function setView(view, {animate=false} = {}) {
  const changed = state.view !== view;
  const center = sharedView.getCenter()?.slice(), resolution = sharedView.getResolution();
  state.view = view;
  $('analysis').dataset.view = view;
  for (const button of document.querySelectorAll('button[data-view]')) button.setAttribute('aria-pressed', String(button.dataset.view === view));
  document.querySelector('.map-legend').hidden = !state.probability || view === 'source';
  for (const map of maps) map.updateSize();
  if (center) sharedView.setCenter(center);
  if (resolution) sharedView.setResolution(resolution);
  if (changed && animate) reveal($('comparison-stage'));
}

for (const button of document.querySelectorAll('button[data-view]')) button.addEventListener('click', () => setView(button.dataset.view,{animate:true}));
$('layer-opacity').addEventListener('input', event => {
  const opacity = Number(event.target.value);
  predictionLayer.setOpacity(opacity / 100);
  $('opacity-value').textContent = `${opacity}%`;
});
$('rgb-contrast').addEventListener('change', () => {
  state.contrast = $('rgb-contrast').checked;
  $('rgb-display-mode').textContent = state.contrast ? 'RGB · kontras 2–98%' : 'RGB · skala 0–0,3';
  if (!state.raster) return;
  const source = imageSource(state.raster);
  rgbLayer.setSource(source); resultBaseLayer.setSource(source); state.sources.rgb = source;
  dashboard.setContrast(state.contrast);
  if (state.brushBin !== null) showProbabilityRange({bin:state.brushBin,low:state.brushBin/20,high:(state.brushBin+1)/20});
});
$('layer-options').addEventListener('keydown', event => {
  if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); $('layer-options').open = false; $('layer-options').querySelector('summary').focus({preventScroll:true}); }
});
document.addEventListener('pointerdown', event => { if (!event.target.closest('#layer-options')) $('layer-options').open = false; });
$('pixel-close').addEventListener('click', () => { resetPixel(); focusMap(); });
setView(state.view);

function focusMap() {
  maps.find(map => map.getTargetElement().clientWidth)?.getTargetElement().focus({preventScroll:true});
}

function setWipe(value) {
  const percent = Math.max(0, Math.min(100, value));
  document.querySelector('.map-card').style.setProperty('--wipe', `${percent}%`);
  $('compare-handle').setAttribute('aria-valuenow', String(Math.round(percent)));
  $('compare-handle').setAttribute('aria-valuetext', `${number.format(percent)} persen citra, ${number.format(100-percent)} persen prediksi`);
}
let wipePointer = null;
const wipeHandle = $('compare-handle');
const dragWipe = event => {
  const rect = document.querySelector('.map-area').getBoundingClientRect();
  setWipe((event.clientX-rect.left)/rect.width*100);
};
wipeHandle.addEventListener('pointerdown', event => {
  if (event.button !== 0) return;
  event.preventDefault(); wipePointer = event.pointerId;
  wipeHandle.setPointerCapture(event.pointerId); dragWipe(event);
});
wipeHandle.addEventListener('pointermove', event => { if (event.pointerId === wipePointer) dragWipe(event); });
for (const type of ['pointerup','pointercancel','lostpointercapture']) wipeHandle.addEventListener(type, () => { wipePointer = null; });
wipeHandle.addEventListener('keydown', event => {
  const steps = {ArrowLeft:-1, ArrowDown:-1, ArrowRight:1, ArrowUp:1, PageDown:-10, PageUp:10};
  if (!(event.key in steps) && !['Home','End'].includes(event.key)) return;
  event.preventDefault();
  setWipe(event.key === 'Home' ? 0 : event.key === 'End' ? 100 : Number(wipeHandle.getAttribute('aria-valuenow')) + steps[event.key]);
});

function showInspectorTab(name, {animate=false} = {}) {
  $('pixel-inspector').dataset.tab = name;
  for (const button of document.querySelectorAll('[data-inspector]')) {
    const active = button.dataset.inspector === name;
    button.setAttribute('aria-selected', String(active)); button.tabIndex = active ? 0 : -1;
    const panel = $(button.getAttribute('aria-controls')), wasHidden = panel.hidden;
    panel.hidden = !active;
    if (active && wasHidden && animate) reveal(panel);
  }
}
function setEvidenceTab(name, {animate=false} = {}) {
  for (const button of document.querySelectorAll('[data-evidence]')) {
    const active = button.dataset.evidence === name;
    button.setAttribute('aria-selected',String(active)); button.tabIndex = active ? 0 : -1;
    const panel = $(button.getAttribute('aria-controls')), wasHidden = panel.hidden;
    panel.hidden = !active;
    if (active && wasHidden && animate) reveal(panel);
  }
}
for (const button of document.querySelectorAll('[data-evidence]')) {
  button.addEventListener('click',()=>setEvidenceTab(button.dataset.evidence,{animate:true}));
  button.addEventListener('keydown',event=>{
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key) || $('pixel-tab').disabled) return;
    event.preventDefault();
    const name = event.key === 'Home' ? 'overview' : event.key === 'End' ? 'pixel' : button.dataset.evidence === 'overview' ? 'pixel' : 'overview';
    setEvidenceTab(name,{animate:true}); $(`${name}-tab`).focus();
  });
}
const smallLegend = window.matchMedia('(max-width:479px)');
$('map-legend').open = !smallLegend.matches;
smallLegend.addEventListener('change',event=>{ $('map-legend').open = !event.matches; });
for (const button of document.querySelectorAll('[data-inspector]')) {
  button.addEventListener('click', () => showInspectorTab(button.dataset.inspector,{animate:true}));
  button.addEventListener('keydown', event => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
    event.preventDefault();
    const name = event.key === 'Home' ? 'crop' : event.key === 'End' ? 'spectrum' : button.dataset.inspector === 'crop' ? 'spectrum' : 'crop';
    showInspectorTab(name,{animate:true}); $(`${name}-tab`).focus();
  });
}
$('pixel-inspector').addEventListener('keydown', event => {
  if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); resetPixel(); focusMap(); }
});

function showProbabilityRange(selection) {
  state.brushBin = selection?.bin ?? null;
  if (!selection || !state.raster || !state.probability) {
    sourceSpotlight.setSource(null); resultSpotlight.setSource(null); $('brush-feedback').hidden = true; $('range-preview').hidden = true;
    return;
  }
  const {rgba,count} = probabilitySpotlight(state.probability, state.raster.mask, selection.bin);
  const canvas = document.createElement('canvas'); canvas.width = state.raster.width; canvas.height = state.raster.height;
  canvas.getContext('2d').putImageData(new ImageData(rgba,canvas.width,canvas.height),0,0);
  const source = new Static({url:canvas.toDataURL('image/png'),projection:`EPSG:${state.raster.epsg}`,imageExtent:state.raster.extent,interpolate:false});
  sourceSpotlight.setSource(source); resultSpotlight.setSource(source);
  const scene = document.createElement('canvas'); scene.width = canvas.width; scene.height = canvas.height;
  const sceneContext = scene.getContext('2d');
  sceneContext.putImageData(new ImageData(displayRgba(state.raster,null,'classes',state.contrast),scene.width,scene.height),0,0);
  sceneContext.drawImage(canvas,0,0);
  const preview = $('range-canvas'), previewContext = preview.getContext('2d');
  preview.width = 160; preview.height = 160;
  const scale = Math.min(160/scene.width,160/scene.height);
  const width = scene.width*scale, height = scene.height*scale;
  previewContext.imageSmoothingEnabled = false; previewContext.drawImage(scene,(160-width)/2,(160-height)/2,width,height);
  $('range-description').textContent = `${integer.format(count)} piksel ditandai kuning pada seluruh citra. Bagian lain diredupkan untuk memperjelas lokasinya.`;
  $('range-preview').hidden = false;
  $('brush-status').textContent = `Kuning: ${integer.format(count)} piksel pada ${number.format(selection.low)} ≤ P ${selection.bin===19?'≤':'<'} ${number.format(selection.high)}. Ringkasan tetap memakai seluruh citra.`;
  $('brush-feedback').hidden = false;
}
$('clear-filter').addEventListener('click', () => { dashboard.clearHighlight(); $('histogram-chart').focus({preventScroll:true}); });
$('clear-range').addEventListener('click', () => { dashboard.clearHighlight(); $('histogram-chart').focus({preventScroll:true}); });

function renderResult(probability, engine, {saved = false, seconds = null} = {}) {
  const stats = summarize(probability, state.raster);
  const classes = imageSource(state.raster, probability);
  const probabilities = imageSource(state.raster, probability, 'probability');
  state.probability = probability; state.stats = stats;
  state.sources.classes = classes; state.sources.probability = probabilities;
  state.engine = engine; state.computedAt = new Date().toISOString();
  $('palm-pixels').textContent = integer.format(stats.palm);
  $('palm-area').textContent = number.format(stats.palmHa);
  $('palm-percent').textContent = `${number.format(stats.palmPercent)}%`;
  $('other-pixels').textContent = integer.format(stats.nonpalm);
  $('other-area').textContent = number.format(stats.nonpalmHa);
  $('other-percent').textContent = `${number.format(100 - stats.palmPercent)}%`;
  $('nodata-pixels').textContent = integer.format(stats.nodata);
  $('valid-pixels').textContent = integer.format(stats.valid);
  $('valid-area').textContent = number.format(stats.valid * .01);
  $('valid-percent').textContent = '100%';
  $('result-origin').textContent = saved ? 'Contoh tersimpan' : `Prediksi baru · ${number.format(seconds)} detik`;
  $('result-placeholder').hidden = true;
  dashboard.setResult(probability, stats, $('result-origin').textContent);
  setMode(state.mode);
  if (!saved && state.view === 'source') setView('result');
  if (state.selectedPixel) inspectPixel(state.selectedPixel);
  controls();
}

async function sha(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))).map(v => v.toString(16).padStart(2, '0')).join('');
}

function beginLoad() {
  const token = ++state.loadToken;
  state.loading = true; renderRegionalEvaluation(null, null, 'loading'); clearError(); status('Membaca citra…'); controls();
  return token;
}

function finishLoad(token) {
  if (token !== state.loadToken) return;
  state.loading = false; controls();
}

function rejectLoad(token, name, exception) {
  if (token !== state.loadToken) return;
  renderRegionalEvaluation(null, null, 'error');
  state.raster = null; state.sources = {}; emptyResults(); rgbLayer.setSource(null); resultBaseLayer.setSource(null);
  dashboard.setRaster(null);
  $('dataset-name').textContent = name;
  $('dataset-date').textContent = 'Berkas tidak dapat dibuka';
  $('input-properties').textContent = '…'; $('view-resolution').textContent = '…';
  $('source-placeholder').textContent = 'Citra tidak tersedia.';
  $('source-placeholder').hidden = false;
  error(exception.message); status('Periksa format berkas.'); finishLoad(token);
}

async function commitBuffer(buffer, name, token, {example = null, scale = 1} = {}) {
  const raster = await decodeRaster(buffer, scale, name);
  let probability = null, savedError = null;
  if (example?.probability) {
    try {
      const response = await fetch(new URL(example.probability, document.baseURI));
      if (!response.ok) throw new Error('Hasil contoh gagal dibuka. Pilih Jalankan model untuk menghitung ulang.');
      const bytes = await response.arrayBuffer();
      if (await sha(bytes) !== example.probability_sha256) throw new Error('Checksum hasil contoh berbeda. Hitung ulang dengan Jalankan model.');
      probability = new Float32Array(bytes);
      summarize(probability, raster);
    } catch (exception) { savedError = exception; probability = null; }
  }
  if (token !== state.loadToken) return;
  const code = projection(raster.epsg);
  const source = imageSource(raster);
  state.raster = raster; state.buffer = buffer;
  dashboard.setRaster(raster);
  state.fromExample = !!example; state.sourceId = example?.id ?? null;
  const locationURL = new URL(location.href);
  if (example) locationURL.searchParams.set('daerah', example.id);
  else locationURL.searchParams.delete('daerah');
  history.replaceState(null, '', locationURL);
  renderRegionalEvaluation(state.evaluations, example);
  state.sources = {rgb: source}; emptyResults();
  $('dataset-name').textContent = example?.name ?? name;
  $('dataset-date').textContent = example?.description ?? 'GeoTIFF lokal';
  $('input-properties').textContent = `${integer.format(raster.width)} × ${integer.format(raster.height)} px · 10 m · EPSG:${raster.epsg}`;
  $('source-placeholder').hidden = true;
  $('file-options').hidden = !!example;
  $('source-select').value = example?.id ?? 'local';
  $('input-scale').value = String(scale);
  sharedView = new View({projection: code, center: [(raster.extent[0] + raster.extent[2]) / 2, (raster.extent[1] + raster.extent[3]) / 2], resolution: 10, minResolution: .5, maxResolution: 10000, enableRotation: false});
  for (const map of maps) map.setView(sharedView);
  rgbLayer.setSource(source);
  resultBaseLayer.setSource(source);
  if (!probability) setView('source');
  else if (state.view === 'source') setView('compare');
  if (probability) renderResult(probability, 'TorchScript CPU; stored research example', {saved: true});
  fit();
  if (example) fillInitialView();
  if (savedError) error(savedError.message);
  status(example ? (probability ? 'Menampilkan hasil tersimpan.' : 'Citra terbuka. Jalankan model untuk membuat prediksi.') : $('bands-confirm').checked ? 'Citra siap diproses.' : 'Konfirmasi urutan band sebelum memproses.');
  finishLoad(token);
}

async function loadExample(id) {
  if (state.loading || state.busy) return;
  const example = state.examples.find(item => item.id === id);
  if (!example) return;
  const token = beginLoad();
  try {
    const response = await fetch(new URL(example.file, document.baseURI));
    if (!response.ok) throw new Error('Citra contoh gagal dimuat. Pilih lokasi kembali.');
    const buffer = await response.arrayBuffer();
    if (await sha(buffer) !== example.input_sha256) throw new Error('Checksum citra berbeda. Muat ulang halaman.');
    await commitBuffer(buffer, `${example.id}.tif`, token, {example});
  } catch (exception) { rejectLoad(token, example.name, exception); }
}

async function loadLocal() {
  if (!state.local?.buffer || state.loading || state.busy) return;
  const {buffer, name, scale, confirmed} = state.local;
  const token = beginLoad();
  $('bands-confirm').checked = confirmed;
  try { await commitBuffer(buffer, name, token, {scale}); }
  catch (exception) { rejectLoad(token, name, exception); }
}

async function loadFile(file) {
  if (!file || state.loading || state.busy) return;
  const token = beginLoad();
  state.local = {buffer: null, name: file.name, scale: 1, confirmed: false};
  state.fromExample = false;
  $('local-option').hidden = false; $('local-option').textContent = file.name;
  $('source-select').value = 'local'; $('file-options').hidden = false;
  $('input-scale').value = '1'; $('bands-confirm').checked = false;
  try {
    if (!/\.tiff?$/i.test(file.name) || file.size > 128 * 1024 * 1024) throw new Error('Gunakan berkas .tif atau .tiff, maksimum 128 MB.');
    const buffer = await file.arrayBuffer(); state.local.buffer = buffer;
    await commitBuffer(buffer, file.name, token);
  } catch (exception) { rejectLoad(token, file.name, exception); }
}

function worker() {
  if (state.worker) return state.worker;
  const instance = new Worker(new URL('./inference.worker.js', document.baseURI), {type: 'module'});
  instance.onmessage = ({data}) => {
    if (state.worker !== instance || !state.busy) return;
    if (data.type === 'progress') {
      status(data.total ? 'Menghitung prediksi…' : 'Menyiapkan model…');
      $('progress-text').textContent = data.total ? `${data.completed}/${data.total} patch` : '';
      if (data.total) $('progress-bar').value = 100 * data.completed / data.total;
      else $('progress-bar').removeAttribute('value');
    } else if (data.type === 'result') {
      state.busy = false;
      try {
        renderResult(data.probability, `Browser WASM; ${data.seconds} seconds`, {seconds: data.seconds});
        status('Prediksi selesai.');
      } catch (exception) { error(exception.message); status('Hasil tidak valid. Coba proses kembali.'); controls(); }
    } else if (data.type === 'error') {
      state.busy = false; error(data.message); status('Proses terhenti.');
      instance.terminate(); state.worker = null; controls();
    }
  };
  instance.onerror = event => {
    if (state.worker !== instance) return;
    state.busy = false;
    error('Model gagal dijalankan. Muat ulang halaman dan coba kembali.');
    status('Proses terhenti.'); instance.terminate(); state.worker = null; controls();
    console.error(event.message);
  };
  state.worker = instance;
  return instance;
}

$('run-button').addEventListener('click', () => {
  if (state.busy) {
    state.worker?.terminate(); state.worker = null; state.busy = false;
    status(state.probability ? 'Proses dibatalkan. Hasil sebelumnya tetap tampil.' : 'Proses dibatalkan.'); controls();
    return;
  }
  if ($('run-button').disabled) return;
  clearError(); state.busy = true; controls(); status('Menyiapkan model…');
  $('progress-text').textContent = ''; $('progress-bar').removeAttribute('value');
  try { worker().postMessage({raster: state.raster, metadata: state.metadata, assetBase: document.baseURI}); }
  catch (exception) { state.busy = false; error(exception.message); controls(); }
});
$('source-select').addEventListener('change', event => event.target.value === 'local' ? loadLocal() : loadExample(event.target.value));
$('file-pick').addEventListener('click', () => $('file-input').click());
$('file-input').addEventListener('change', event => {
  const file = event.target.files[0]; event.target.value = ''; loadFile(file);
});
$('bands-confirm').addEventListener('change', () => {
  if (state.local) state.local.confirmed = $('bands-confirm').checked;
  if (state.raster) status($('bands-confirm').checked ? 'Citra siap diproses.' : 'Konfirmasi urutan band sebelum memproses.');
  controls();
});
$('input-scale').addEventListener('change', () => {
  if (!state.local) return;
  state.local.scale = Number($('input-scale').value); loadLocal();
});
for (const button of document.querySelectorAll('[data-result]')) button.addEventListener('click', () => setMode(button.dataset.result,{animate:true}));

function zoom(delta) {
  if (!state.raster || state.loading) return;
  sharedView.cancelAnimations();
  sharedView.animate({zoom:sharedView.getZoom() + delta,duration:motionPreference.matches ? 0 : 180,easing:easeOut});
}
$('zoom-in').addEventListener('click', () => zoom(1));
$('zoom-out').addEventListener('click', () => zoom(-1));
$('fit-view').addEventListener('click', () => fit({animate:true}));
for (const map of maps) {
  map.on('moveend', () => {
    if (state.raster) $('view-resolution').textContent = `${number.format(sharedView.getResolution())} m/px`;
  });
  map.on('singleclick', event => { if (!state.loading) inspectPixel(event.coordinate, {animate:true}); });
  map.getTargetElement().addEventListener('keydown', event => {
    if (!state.raster || state.loading || event.target !== map.getTargetElement()) return;
    const directions = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]};
    if (directions[event.key]) {
      event.preventDefault();
      const center = sharedView.getCenter(), step = sharedView.getResolution() * 64;
      const [dx, dy] = directions[event.key];
      sharedView.setCenter([center[0] + dx * step, center[1] + dy * step]);
    } else if (event.key === '+' || event.key === '=') { event.preventDefault(); zoom(1); }
    else if (event.key === '-') { event.preventDefault(); zoom(-1); }
    else if (event.key === 'Enter') { event.preventDefault(); inspectPixel(sharedView.getCenter()); }
    else if (event.key === 'Escape') {
      event.preventDefault();
      if (state.brushBin !== null) dashboard.clearHighlight(); else resetPixel();
    }
  });
}

function inspectPixel(coordinate, {animate=false} = {}) {
  const raster = state.raster;
  if (!raster) return;
  const x = Math.floor((coordinate[0] - raster.transform[2]) / 10);
  const y = Math.floor((raster.transform[5] - coordinate[1]) / 10);
  if (x < 0 || y < 0 || x >= raster.width || y >= raster.height) return;
  state.selectedPixel = coordinate;
  const index = y * raster.width + x;
  const value = raster.mask[index] && state.probability ? state.probability[index] : null;
  const label = !raster.mask[index] ? 'Tanpa data' : value === null ? 'Belum diprediksi' : value >= .5 ? 'Sawit' : 'Bukan sawit';
  const [lon, lat] = proj4(`EPSG:${raster.epsg}`, 'EPSG:4326', coordinate);
  $('pixel-info').textContent = `${label}${value === null ? '' : ` · P(sawit) ${decimal.format(value)}`} · baris ${y}, kolom ${x} · ${lat.toFixed(5)}°, ${lon.toFixed(5)}°`;
  const wasHidden = $('pixel-inspector').hidden;
  $('pixel-tab').disabled = false; setEvidenceTab('pixel');
  $('pixel-jump').hidden = false; $('map-hint').hidden = true;
  $('pixel-jump').textContent = `Piksel ${y}, ${x} · Lihat detail ↓`;
  if (wasHidden && animate) reveal($('pixel-inspector'));
  const center = [raster.transform[2] + (x + .5) * 10, raster.transform[5] - (y + .5) * 10];
  for (const marker of markers) { marker.getElement().hidden = false; marker.setPosition(center); }
  dashboard.selectPixel(x, y, `${label}${value === null ? '' : ` · P(sawit) ${decimal.format(value)}`}`);
}

function download(bytes, name, type) {
  const url = URL.createObjectURL(new Blob([bytes], {type}));
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = name; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}

$('export-button').addEventListener('click', async () => {
  if (!state.stats || state.loading || state.busy) return;
  const raster = state.raster, kind = $('export-kind').value;
  const stem = raster.name.replace(/\.tiff?$/i, '').replace(/[^\w.-]/g, '_');
  try {
    if (kind !== 'summary') {
      download(exportGeoTiff(state.probability, raster, kind, state.metadata), `${stem}_${kind}.tif`, 'image/tiff');
    } else {
      const buffer = state.buffer;
      const summary = {created_utc: state.computedAt, input: raster.name, source: state.fromExample ? 'provided research example' : 'local user file', width: raster.width, height: raster.height, epsg: raster.epsg, transform: raster.transform, scale: raster.scale, bands: state.metadata.bands, model_package_sha256: state.metadata.model_package_sha256, onnx_sha256: state.metadata.onnx_sha256, threshold: .5, inference: state.engine, statistics: state.stats, area_method: 'unadjusted predicted pixel count × 100 m²; not verified plantation area', uncertain_range: [.4, .6], probability_calibrated: false, accuracy_of_uploaded_image: 'not measured; no reference labels supplied'};
      summary.regional_evaluation = evaluationFor(state.evaluations, state.sourceId);
      summary.input_sha256 = await sha(buffer);
      download(JSON.stringify(summary, null, 2), 'ringkasan_prediksi.json', 'application/json');
    }
  } catch (exception) { error(`Berkas gagal diekspor: ${exception.message}`); }
});

$('sample-download').addEventListener('click', async () => {
  const example = state.examples.find(item => item.id === state.sourceId) ?? state.examples[0];
  if (!example || state.loading || state.busy) return;
  try {
    let buffer = state.buffer;
    if (!state.fromExample) {
      const response = await fetch(new URL(example.file, document.baseURI));
      if (!response.ok) throw new Error('Citra contoh gagal dimuat.');
      buffer = await response.arrayBuffer();
    }
    if (await sha(buffer) !== example.input_sha256) throw new Error('Checksum citra contoh berbeda.');
    download(buffer, `${example.id}.tif`, 'image/tiff');
  } catch (exception) { error(exception.message); }
});

for (const [button, dialog] of [['model-open', 'model-dialog'], ['format-open', 'format-dialog'], ['input-order-open', 'format-dialog']]) {
  $(button).addEventListener('click', () => $(dialog).showModal());
}
for (const button of document.querySelectorAll('.dialog-close')) button.addEventListener('click', () => button.closest('dialog').close());

async function start() {
  controls();
  try {
    const responses = await Promise.all(['models/metadata.json', 'examples/manifest.json', 'evaluations.json'].map(path => fetch(new URL(path, document.baseURI))));
    if (responses.some(response => !response.ok)) throw new Error('Aset aplikasi tidak lengkap. Muat ulang halaman.');
    [state.metadata, state.examples, state.evaluations] = await Promise.all(responses.map(response => response.json()));
    for (const group of regionGroups(state.examples)) {
      const element = document.createElement('optgroup');
      element.label = group.name;
      for (const item of group.options) {
        const option = document.createElement('option');
        option.value = item.id; option.textContent = item.label; element.append(option);
      }
      $('source-select').insertBefore(element, $('local-option'));
    }
    const requested = new URLSearchParams(location.search).get('daerah');
    await loadExample(state.examples.some(x => x.id === requested) ? requested : 'riau');
  } catch (exception) { error(exception.message); status('Aplikasi gagal dimuat.'); controls(); }
}
start();
