const format = new Intl.NumberFormat('id-ID', {maximumFractionDigits: 2, minimumFractionDigits: 2});
export function evaluationFor(catalogue, id) {
  return catalogue?.regions?.[id] ?? null;
}
export function renderRegionalEvaluation(catalogue, example, phase) {
  const root = document.getElementById('regional-content');
  root.replaceChildren();
  const add = (tag, text, parent = root) => {
    const node = document.createElement(tag); node.textContent = text; parent.append(node); return node;
  };
  if (phase) { add('p', phase === 'loading' ? 'Memuat evaluasi daerah…' : 'Evaluasi tidak ditampilkan karena citra gagal dimuat.'); return; }
  const entry = evaluationFor(catalogue, example?.id);
  if (!entry) { add('p', 'Belum tersedia evaluasi untuk berkas lokal. Label referensi diperlukan untuk menghitung akurasi.'); return; }
  add('h3', entry.name);
  if (entry.status !== 'available') { add('p', entry.reason); return; }
  add('p', `Uji geografis · kelompok ${entry.group} · fold ${entry.outer} · ${entry.valid_pixels.toLocaleString('id-ID')} piksel berlabel · tiga seed.`);
  const wrap = add('div', ''); wrap.className = 'table-wrap';
  const table = add('table', '', wrap); table.className = 'model-table';
  add('caption', 'U-Net sepuluh band — rerata dan simpangan baku antar-seed', table);
  const head = add('tr', '', add('thead', '', table));
  for (const name of ['Metrik', 'Rerata', 'SD']) { const th = add('th', name, head); th.scope = 'col'; }
  const body = add('tbody', '', table);
  for (const [key, label] of Object.entries({accuracy:'Accuracy', miou:'mIoU', iou_palm:'IoU sawit', iou_nonpalm:'IoU bukan sawit', precision:'Precision sawit', recall:'Recall sawit', f1:'F1 sawit'})) {
    const row = add('tr', '', body); const th = add('th', label, row); th.scope = 'row';
    add('td', `${format.format(entry.metrics[key].mean * 100)}%`, row);
    add('td', `${format.format(entry.metrics[key].sd * 100)} pp`, row);
  }
  const detail = add('details', ''); add('summary', 'Hasil masing-masing seed', detail);
  for (const seed of entry.seeds) add('p', `Seed ${seed.seed}: accuracy ${format.format(seed.accuracy * 100)}% · mIoU ${format.format(seed.miou * 100)}%`, detail);
  add('p', 'Lokasi ini menjadi data uji bagi model evaluasi. Peta interaktif memakai model yang dilatih ulang pada seluruh data; angka di atas tidak mengukur prediksi peta yang sedang tampil. SD menunjukkan variasi antar-seed, bukan interval kepercayaan.');
}
