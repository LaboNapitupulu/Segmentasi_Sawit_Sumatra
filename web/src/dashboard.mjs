import {probabilityHistogram, pixelSpectrum, cropWindow} from './analysis.mjs';
import {displayRgba} from './display.mjs';

const el = id => document.getElementById(id);
const n = new Intl.NumberFormat('id-ID', {maximumFractionDigits: 2});
const f = value => n.format(value);

export function createDashboard({onBinSelect = () => {}} = {}) {
  let raster = null, probability = null, histogram = null, rgb = null, classes = null, selected = null, activeBin = 0;
  let spectrum = null;
  let contrast = true;
  let highlightedBin = null;
  function clearHighlight() {
    highlightedBin = null; onBinSelect(null);
    for (const bar of el('histogram-chart').querySelectorAll('[data-bin]')) bar.classList.remove('highlight-bin');
  }
  function highlightBin(index) {
    if (!histogram) return;
    if (highlightedBin === index) { clearHighlight(); return; }
    highlightedBin = index;
    for (const bar of el('histogram-chart').querySelectorAll('[data-bin]')) bar.classList.toggle('highlight-bin', Number(bar.dataset.bin) === index);
    onBinSelect({bin:index, ...histogram.bins[index]});
  }
  function describeBin(index) {
    if (!histogram) return;
    activeBin = Math.max(0, Math.min(19, index));
    const b = histogram.bins[activeBin];
    el('histogram-detail').textContent = `${f(b.low)} ≤ P ${activeBin === 19 ? '≤' : '<'} ${f(b.high)}: ${f(b.count)} piksel (${f(100 * b.count / histogram.valid)}%).`;
    for (const bar of el('histogram-chart').querySelectorAll('[data-bin]')) bar.classList.toggle('active-bin', Number(bar.dataset.bin) === activeBin);
  }
  el('histogram-chart').addEventListener('pointerover', event => {
    const bin = event.target.closest('[data-bin]');
    if (bin) describeBin(Number(bin.dataset.bin));
  });
  el('histogram-chart').addEventListener('click', event => {
    const bin = event.target.closest('[data-bin]');
    if (bin) { describeBin(Number(bin.dataset.bin)); highlightBin(activeBin); }
  });
  el('histogram-chart').addEventListener('keydown', event => {
    if (['Enter',' '].includes(event.key)) { event.preventDefault(); highlightBin(activeBin); return; }
    if (event.key === 'Escape') { event.preventDefault(); clearHighlight(); return; }
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
    event.preventDefault();
    describeBin(event.key === 'Home' ? 0 : event.key === 'End' ? 19 : activeBin + (event.key === 'ArrowRight' ? 1 : -1));
  });
  function resetSelection() {
    selected = null; spectrum = null;
    el('pixel-empty').hidden = false; el('pixel-details').hidden = true;
  }
  function clearResults() {
    clearHighlight();
    probability = null; histogram = null; classes = null;
    el('composition-bar').replaceChildren();
    el('composition-bar').setAttribute('aria-label', 'Belum ada hasil prediksi');
    el('summary-share').textContent = '…';
    el('coverage-bar').replaceChildren();
    el('coverage-bar').setAttribute('aria-label', 'Belum ada hasil prediksi');
    el('composition-values').textContent = 'Belum ada hasil prediksi.';
    el('coverage-values').textContent = raster ? `${f(raster.validPixels)} piksel sumber valid.` : 'Belum ada citra.';
    el('histogram-chart').textContent = 'Jalankan model untuk menampilkan distribusi.';
    el('histogram-detail').textContent = '';
    el('histogram-rows').replaceChildren(); el('threshold-note').textContent = '';
    resetSelection();
  }
  function sourceCanvas(mode) {
    const canvas = document.createElement('canvas');
    canvas.width = raster.width; canvas.height = raster.height;
    canvas.getContext('2d').putImageData(new ImageData(displayRgba(raster, mode ? probability : null, 'classes', contrast), raster.width, raster.height), 0, 0);
    return canvas;
  }
  function setRaster(value) {
    raster = value; rgb = null; clearResults();
    el('analysis-source').textContent = value ? value.name : 'Belum ada citra';
  }
  function setContrast(value) {
    contrast = value; rgb = null;
    if (selected) selectPixel(selected.x,selected.y,selected.label);
  }
  function renderHistogram() {
    const width = el('histogram-chart').clientWidth;
    if (!histogram || !width) return;
    const max = Math.max(1, ...histogram.bins.map(b => b.count));
    const left = 48, right = width - 16, step = (right-left)/20, base = 230;
    const bars = histogram.bins.map((b,i) => {
      const height = b.count/max*190;
      return `<rect data-bin="${i}" x="${left+i*step}" y="${base-height}" width="${Math.max(1,step-2)}" height="${Math.max(.5,height)}" fill="${i<10?'var(--ochre)':'var(--green)'}"><title>${f(b.low)}–${f(b.high)}: ${f(b.count)} piksel</title></rect>`;
    }).join('');
    const middle = left+(right-left)/2;
    const guides = [0,.5,1].map(v=>{const y=base-v*190; return `<path d="M${left} ${y}H${right}" class="chart-grid"/><text x="${left-6}" y="${y+4}" text-anchor="end">${f(Math.round(max*v))}</text>`;}).join('');
    el('histogram-chart').innerHTML=`<svg viewBox="0 0 ${width} 280" role="img" aria-label="Histogram probabilitas sawit"><text x="0" y="18">Piksel</text>${guides}<path d="M${left} 32V${base}H${right}" class="chart-axis"/>${bars}<path d="M${middle} 30V234" class="threshold-line"/><text x="${middle+6}" y="27">Ambang 0,5</text>${[0,.25,.5,.75,1].map(v=>`<text x="${left+v*(right-left)}" y="251" text-anchor="middle">${f(v)}</text>`).join('')}<text x="${middle}" y="275" text-anchor="middle">Probabilitas sawit</text></svg>`;
    describeBin(activeBin);
    for (const bar of el('histogram-chart').querySelectorAll('[data-bin]')) bar.classList.toggle('highlight-bin', Number(bar.dataset.bin) === highlightedBin);
  }
  function renderSpectrum() {
    const width = el('spectral-chart').clientWidth;
    if (!spectrum || !width) return;
    const narrow = width < 360, height = narrow ? 300 : 280;
    const low=Math.min(0,...spectrum.map(p=>p.value)), high=Math.max(.1,...spectrum.map(p=>p.value));
    const range=high-low || .1, toY=v=>228-(v-low)/range*194;
    const left=44, step=(width-62)/9, middle=(left+width-18)/2;
    const points=spectrum.map((p,i)=>`${left+i*step},${toY(p.value)}`).join(' ');
    el('spectral-chart').innerHTML=`<svg viewBox="0 0 ${width} ${height}" style="height:${height}px" role="img" aria-label="Reflektansi sepuluh band piksel terpilih"><path d="M${left} 28V228H${width-18}" class="chart-axis"/><text x="0" y="38">${f(high)}</text><text x="0" y="229">${f(low)}</text><polyline points="${points}" fill="none" stroke="var(--curve)" stroke-width="2"/>${spectrum.map((p,i)=>`<circle cx="${left+i*step}" cy="${toY(p.value)}" r="3.5" fill="var(--curve)"><title>${p.band}: ${p.value.toFixed(4)}</title></circle><text x="${left+i*step}" y="${narrow && i % 2 ? 272 : 252}" text-anchor="middle">${p.band}</text>`).join('')}<text x="${middle}" y="${narrow ? 296 : 276}" text-anchor="middle">Band Sentinel-2</text></svg>`;
  }
  const chartWidths = new WeakMap();
  const chartObserver = new ResizeObserver(entries => {
    for (const entry of entries) {
      const width = entry.contentRect.width;
      if (width === 0) chartWidths.set(entry.target, 0);
      if (width > 0 && chartWidths.get(entry.target) !== width) {
        chartWidths.set(entry.target, width);
        if (entry.target.id === 'histogram-chart') renderHistogram(); else renderSpectrum();
      }
    }
  });
  chartObserver.observe(el('histogram-chart')); chartObserver.observe(el('spectral-chart'));
  function setResult(values, stats, origin = '') {
    clearHighlight();
    probability = values; histogram = probabilityHistogram(values, raster.mask); classes = null;
    el('analysis-source').textContent = `${raster.name}${origin ? ` · ${origin}` : ''}`;
    el('summary-share').textContent = `${f(stats.palmPercent)}%`;
    const coverage = 100 * stats.valid / raster.mask.length;
    el('coverage-bar').innerHTML = `<span class="coverage-valid" style="width:${coverage}%"></span><span class="coverage-nodata" style="width:${100-coverage}%"></span>`;
    el('coverage-bar').setAttribute('aria-label', `${f(coverage)}% piksel sumber valid; ${f(100-coverage)}% tanpa data`);
    el('composition-bar').innerHTML = `<span class="composition-palm" style="width:${stats.palmPercent}%"></span><span class="composition-other" style="width:${100 - stats.palmPercent}%"></span>`;
    el('composition-bar').setAttribute('aria-label', `Sawit ${f(stats.palmPercent)}%; bukan sawit ${f(100-stats.palmPercent)}% dari piksel valid`);
    el('composition-values').innerHTML = `<div><span><i class="swatch palm"></i>Sawit</span><strong>${f(stats.palmPercent)}%</strong><span>${f(stats.palmHa)} ha</span></div><div><span><i class="swatch other"></i>Bukan sawit</span><strong>${f(100-stats.palmPercent)}%</strong><span>${f(stats.nonpalmHa)} ha</span></div>`;
    el('coverage-values').textContent = `${f(stats.valid)} piksel valid · ${f(stats.nodata)} tanpa data, dikecualikan.`;
    renderHistogram();
    el('histogram-rows').innerHTML = histogram.bins.map((b,i)=>`<tr><td>${f(b.low)}–${f(b.high)}${i===19?' (termasuk 1)':''}</td><td>${f(b.count)}</td><td>${f(100*b.count/histogram.valid)}%</td></tr>`).join('');
    el('threshold-note').textContent = `${f(histogram.nearThreshold)} piksel (${f(100*histogram.nearThreshold/histogram.valid)}%) berada pada P 0,4–0,6.`;
    describeBin(activeBin);
    if (selected) selectPixel(selected.x, selected.y, selected.label);
  }
  function drawCrop(canvas, source, window) {
    canvas.width = 196; canvas.height = 196;
    const ctx = canvas.getContext('2d'); ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0,0,196,196);
    ctx.drawImage(source,window.left,window.top,window.width,window.height,0,0,196,196);
    const x = (window.markerX+.5)/window.width*196, y=(window.markerY+.5)/window.height*196;
    ctx.strokeStyle='white';ctx.lineWidth=3;ctx.strokeRect(x-4,y-4,8,8);
    ctx.strokeStyle='#252525';ctx.lineWidth=1;ctx.strokeRect(x-4,y-4,8,8);
  }
  function selectPixel(x,y,label) {
    if (!raster) return;
    selected = {x,y,label};
    el('pixel-empty').hidden=true; el('pixel-details').hidden=false;
    const values = pixelSpectrum(raster,x,y), window=cropWindow(raster.width,raster.height,x,y);
    spectrum = values;
    el('spectral-chart').classList.toggle('is-missing', !values);
    el('spectral-values').closest('details').hidden = !values;
    el('spectral-location').textContent=`Baris ${y}, kolom ${x} · ${label}`;
    el('crop-extent').textContent=`Cuplikan ${window.width} × ${window.height} piksel · batas citra dipertahankan.`;
    if (!rgb) rgb=sourceCanvas(false);
    drawCrop(el('crop-rgb'),rgb,window);
    el('crop-prediction').hidden=!probability; el('crop-missing').hidden=!!probability;
    if (probability) { if(!classes) classes=sourceCanvas(true); drawCrop(el('crop-classes'),classes,window); }
    if (!values) {
      el('spectral-chart').textContent='Piksel tanpa data. Profil spektral tidak tersedia.';
      el('spectral-values').replaceChildren(); return;
    }
    renderSpectrum();
    el('spectral-values').innerHTML=values.map(p=>`<tr><th scope="row">${p.band}</th><td>${p.value.toFixed(4)}</td></tr>`).join('');
  }
  clearResults();
  return {setRaster, setResult, selectPixel, resetSelection, clearResults, clearHighlight, setContrast};
}
