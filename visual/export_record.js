function downloadRecord(blob, name) {
  if (window.downloadInNotebook) {
    window.downloadInNotebook(blob, name);
    return;
  }
  const link = document.createElement('a');
  link.download = name;
  link.href = URL.createObjectURL(blob);
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 3000);
}

$('save').onclick = () => {
  const cfg = active.meta.cfg;
  const file = ['FairGNN', cfg.task, cfg.graph, cfg.method, Date.now()].join('_');
  const record = graphVisualizer.recordForExport(active);
  downloadRecord(new Blob([JSON.stringify(record)], {type: 'application/json'}), file + '.json');
};

$('savePage').onclick = () => {
  const page = document.documentElement.cloneNode(true);
  page.querySelector('#partition-boundaries').toggleAttribute('checked', $('partition-boundaries').checked);
  page.querySelectorAll('#embedded, #run-catalog, #catalog-script, [data-notebook]').forEach(el => el.remove());
  const labScript = page.querySelector('script:not([type="application/json"])');
  labScript.textContent = labScript.textContent.replace('const LIVE=true;', 'const LIVE=false;');
  const payload = document.createElement('script');
  payload.type = 'application/json';
  payload.id = 'embedded';
  payload.textContent = JSON.stringify(graphVisualizer.recordForExport(active)).replaceAll('<', '\\u003c');
  page.querySelector('body').prepend(payload);
  const cfg = active.meta.cfg;
  const name = ['Replay', cfg.graph, cfg.task, Date.now()].join('_') + '.html';
  downloadRecord(new Blob(['<!doctype html>\n', page.outerHTML], {type: 'text/html'}), name);
};
