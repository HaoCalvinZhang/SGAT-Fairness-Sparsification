(() => {
  const list = document.getElementById('catalog-list');
  async function refresh() {
    try {
      const response = await fetch('catalog', {cache: 'no-store'});
      if (!response.ok) throw new Error('Catalog unavailable');
      const rows = await response.json();
      list.replaceChildren();
      if (!rows.length) list.textContent = 'No runs recorded yet.';
      for (const row of rows) {
        const item = document.createElement('details');
        const title = document.createElement('summary');
        const description = [row.graph, row.task, row.method];
        if (row.task === 'sparse') description.push(row.backbone === 'tuned_gcn' ? 'Tuned GCN' : 'Legacy GCN');
        if (row.mixing) description.push(row.mixing.metric + ' ' + row.mixing.target, row.mixing.attribute);
        title.textContent = [...description, row.status].join(' · ');
        item.append(title);
        const size = document.createElement('p');
        size.textContent = row.nodes.toLocaleString() + ' nodes · ' + row.edges.toLocaleString() + ' original edges';
        item.append(size);
        const labels = {'Data': row.data_path, 'Run': row.run_path, 'Completed':row.finished_utc};
        for (const [key, text] of Object.entries(labels)) {
          const line = document.createElement('div');
          line.style.overflowWrap = 'anywhere';
          line.textContent = key + ': ' + text;
          item.append(line);
        }
        const stats = document.createElement('p');
        const metricText = Object.entries(row.metrics).filter(([,v]) => v !== null)
          .map(([k,v]) => k + ' ' + Number(v.toFixed(4))).join(' · ');
        stats.textContent = row.metric_split ? row.metric_split+' · '+metricText : metricText;
        item.append(stats);
        if (row.replay) {
          const open = document.createElement('button');
          open.textContent = 'Load recording';
          open.onclick = async () => {
            try {
              const res = await fetch('catalog/' + encodeURIComponent(row.run_id));
              if (!res.ok) throw new Error('Recording unavailable');
              const record = await res.json();
              mode(record.meta.cfg.task);
              loadRecord(record);
              document.getElementById('title').scrollIntoView({block:'center'});
            } catch (e) { infoError(e.message); }
          };
          item.append(open);
        }
        list.append(item);
      }
    } catch (e) { list.textContent = e.message; }
  }
  document.getElementById('catalog-refresh').onclick = refresh;
  refresh();
})();
