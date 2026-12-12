function backboneName(config, source) {
  if (config.task !== 'sparse') return '';
  if (source === 'Offline demo') return 'Browser logistic readout';
  if (config.backbone === 'tuned_gcn') return 'Tuned GCN · '+config.gnn_layers+' layers × '+config.gnn_hidden;
  if (!config.backbone && !source && !LIVE) return 'Browser logistic readout';
  return 'Legacy two-layer GCN';
}

function coraSplitLabel(id) {
  if (id === 'cora') return 'Cora (public split)';
  if (id === 'cora-tunedgnn') return 'Cora (tunedGNN split)';
  return null;
}

function backboneCLI(config) {
  if (config.task !== 'sparse') return '';
  const historical = active?.meta.cfg === config && active.meta.source?.startsWith('PyTorch');
  const name = config.backbone || (historical ? 'gcn' : '');
  if (!name) return '';
  const flags = [' --backbone '+name];
  if (name === 'tuned_gcn') flags.push(' --gnn-layers '+config.gnn_layers, ' --gnn-hidden '+config.gnn_hidden);
  if (config.dropout != null) flags.push(' --dropout '+config.dropout);
  if (config.weight_decay != null) flags.push(' --weight-decay '+config.weight_decay);
  return flags.join('');
}

const labBackbone = (() => {
  if (!LIVE) return null;
  const fields = ['epochs','lr','dropout','weight_decay','gnn_layers','gnn_hidden'];
  const presets = __BACKBONE_PRESETS__;
  const settings = new Map();
  let current = null;

  // Form overrides are scoped to task and graph. Users can change the model
  // without losing an explicit value, or switch datasets and return to it.
  function refresh() {
    const graph = $('graph').value, sparse = task === 'sparse', key = task+'/'+graph;
    const changingGraph = current?.key !== key;
    if (changingGraph) {
      if (!settings.has(key)) settings.set(key,{key, selection:'auto', overrides:{}, model:null});
      current = settings.get(key);
      $('backbone').value = current.selection;
    }
    current.selection = $('backbone').value;
    const datasetModel = coraSplitLabel(graph) ? 'tuned_gcn' : 'gcn';
    const model = sparse ? (current.selection === 'auto' ? datasetModel : current.selection) : 'partition';
    $('backbone').options[0].text = 'Dataset default · '+(datasetModel === 'tuned_gcn' ? 'Tuned GCN' : 'Legacy GCN');
    $('classifier-settings').hidden = !sparse;
    $('tuned-dimensions').hidden = model !== 'tuned_gcn';
    $('accuracy-only').hidden = !sparse;
    if (changingGraph || model !== current.model) {
      const tuned = graph === 'cora' ? presets.public_cora :
        graph === 'cora-tunedgnn' ? presets.tunedgnn_cora : presets.tuned_gcn;
      const preset = model === 'tuned_gcn' ? tuned : presets.gcn;
      for (const id of fields) $(id).value = current.overrides[id] ?? preset[id];
    }
    current.model = model;
  }

  for (const id of fields) {
    for (const event of ['input','change']) $(id).addEventListener(event,() => {
      if (current) current.overrides[id] = $(id).value;
    });
  }
  $('accuracy-only').onclick = () => {
    for (const key of Object.keys(defaults.sparse)) {
      const input = $('w_'+key);
      input.value = key === 'acc' ? 1 : 0;
      input.oninput();
    }
    change();
  };
  function config(c) {
    if (c.task !== 'sparse') return;
    c.backbone = current.model;
    c.dropout = val('dropout');
    c.weight_decay = val('weight_decay');
    if (c.backbone === 'tuned_gcn') {
      c.gnn_layers = val('gnn_layers');
      c.gnn_hidden = val('gnn_hidden');
    }
  }
  function seed(options, epochs) {
    if (options.backbone) {
      $('backbone').value = options.backbone;
      if ($('backbone').value !== options.backbone) throw Error('Unknown notebook classifier backbone.');
      refresh();
    }
    for (const id of fields) {
      const value = options[id] ?? (id === 'epochs' ? epochs : null);
      if (value != null) { current.overrides[id] = value; $(id).value = value; }
    }
  }
  return {refresh,config,seed};
})();
