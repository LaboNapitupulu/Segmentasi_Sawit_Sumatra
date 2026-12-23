export function regionGroups(examples) {
  const groups = new Map();
  const ids = new Set();
  for (const item of examples) {
    if (!item.id || ids.has(item.id)) throw new Error('ID daerah tidak unik.');
    ids.add(item.id);
    const name = item.province || 'Contoh';
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push({id:item.id, label:item.grid_id
      ? `${item.province} · Grid ${String(item.grid_id).padStart(2,'0')} · ${item.scene_date}`
      : item.name});
  }
  return [...groups].map(([name, options])=>({name, options}));
}
