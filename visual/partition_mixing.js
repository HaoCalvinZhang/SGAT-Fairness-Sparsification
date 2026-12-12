// Exact induced-subgraph rates for the small standalone balanced-swap solver.
function createPartitionMixing(graph, cfg) {
  if (cfg.task !== 'partition' || !cfg.mixing_target || cfg.mixing_target === 'off') return null;
  const {mixing_target:target, mixing_metric:metric, mixing_attribute:attribute, K} = cfg;
  const n = graph.group.length;
  if (!['homophily','heterophily'].includes(target) || !['edge','node'].includes(metric) ||
      !['group','train_label'].includes(attribute)) throw Error('Invalid partition mixing settings.');
  let labels = graph.group;
  if (attribute === 'train_label') {
    if (!graph.y || !graph.train) throw Error('Training labels and a training split are required for class mixing.');
    labels = Array(n).fill(-1);
    for (const id of graph.train) labels[id] = graph.y[id];
  }
  const known = x => Number.isInteger(x) && x >= 0;
  const eligible = graph.edges.filter(([i,j]) => known(labels[i]) && known(labels[j]));
  if (!eligible.length) throw Error('No original edge has two known values for the selected attribute. Change the attribute or turn the mixing target off.');
  return owners => {
    const edges = Array(K).fill(0), equal = Array(K).fill(0);
    const degree = Array(n).fill(0), same = Array(n).fill(0);
    for (const [i,j] of eligible) {
      const k = owners[i];
      if (k !== owners[j]) continue;
      edges[k]++;
      degree[i]++; degree[j]++;
      if (labels[i] === labels[j]) { equal[k]++; same[i]++; same[j]++; }
    }
    const support = Array(K).fill(0), nodeSum = Array(K).fill(0);
    for (let i=0; i<n; i++) if (degree[i]) {
      support[owners[i]]++;
      nodeSum[owners[i]] += same[i]/degree[i];
    }
    const rows = edges.map((count, part) => {
      const edgeRate = count ? equal[part]/count : null;
      const nodeRate = support[part] ? nodeSum[part]/support[part] : null;
      const observed = metric === 'edge' ? edgeRate : nodeRate;
      const rate = observed === null || target === 'homophily' ? observed : 1-observed;
      return {part, eligible_edges:count, supported_nodes:support[part], equal_edges:equal[part],
        edge_homophily:edgeRate, node_homophily:nodeRate, target_rate:rate, shortfall:1-(rate ?? 0)};
    });
    const rates = rows.map(row => row.target_rate ?? 0);
    const mean = rates.reduce((a,b) => a+b,0)/K, worst = Math.min(...rates);
    const gamma = cfg.gamma ?? 1;
    const result = {mixing:gamma*(1-worst)+(1-gamma)*(1-mean), mixing_rate:mean, mixing_worst_rate:worst,
      mixing_audit:{target,metric,attribute,per_part:rows,unsupported_parts:rows.filter(row=>row.target_rate===null).map(row=>row.part)}};
    if (cfg.min_part_mixing != null) {
      const violation = Math.max(0, cfg.min_part_mixing-worst);
      result.constraint_violations = {min_part_mixing:violation};
      result.constraint_violation = violation;
      result.constraints_satisfied = violation === 0;
    }
    return result;
  };
}

function comparePartitionCandidates(a, b) {
  const violation = (a.constraint_violation ?? 0) - (b.constraint_violation ?? 0);
  if (violation !== 0) return violation;
  const delta = a.loss-b.loss;
  return Math.abs(delta)>1e-11 ? delta : 0;
}

function partitionMixingEnabled(c) {
  return c.task === 'partition' && !!c.mixing_target && c.mixing_target !== 'off';
}

function configureMixingControls(isPartition) {
  $('mix-controls').hidden = !isPartition;
  $('mix-options').hidden = !isPartition || $('mixing_target').value === 'off';
}

function partitionMixingConfig(c) {
  const target = $('mixing_target').value;
  if (c.task !== 'partition' || target === 'off') return;
  c.mixing_target = target;
  c.mixing_metric = $('mixing_metric').value;
  c.mixing_attribute = $('mixing_attribute').value;
  c.weights.mixing = val('w_mixing');
  const minimum = $('min_part_mixing');
  if (minimum.value !== '' || minimum.validity.badInput) c.min_part_mixing = val('min_part_mixing');
}

function partitionMixingCLI(c) {
  if (!partitionMixingEnabled(c)) return '';
  const minimum = c.min_part_mixing == null ? '' : ' --min-part-mixing '+c.min_part_mixing;
  return ' --mixing-target '+c.mixing_target+' --mixing-metric '+c.mixing_metric+
    ' --mixing-attribute '+c.mixing_attribute+minimum;
}

function mixingDescription(c) {
  if (!partitionMixingEnabled(c)) return 'Off';
  return (c.mixing_target === 'homophily' ? 'High homophily' : 'High heterophily')+' · '+
    (c.mixing_metric === 'node' ? 'node' : 'edge')+' · '+
    (c.mixing_attribute === 'train_label' ? 'training labels' : 'groups');
}

function displayMixingAudit(box, cfg, metrics) {
  if (!partitionMixingEnabled(cfg)) return;
  const audit = metrics.mixing_audit;
  if (!audit?.per_part) return;
  const section = el('section','');
  section.id = 'mixing-audit';
  section.append(el('strong',mixingDescription(cfg)));
  const stat = el('p','Mean target rate '+pct(metrics.mixing_rate)+' · worst part '+pct(metrics.mixing_worst_rate));
  stat.className = 'tiny';
  section.append(stat);
  const table = el('table','');
  table.setAttribute('aria-label','Within-part mixing');
  const header = el('tr','');
  for (const name of ['Part','Target rate','Eligible edges','Supported nodes']) header.append(el('th',name));
  table.append(header);
  for (const row of audit.per_part) {
    const tr = el('tr','');
    for (const value of [row.part+1, row.target_rate == null ? 'No support' : pct(row.target_rate),
                         row.eligible_edges, row.supported_nodes]) tr.append(el('td',value));
    table.append(tr);
  }
  section.append(table);
  if (audit.unsupported_parts?.length) section.append(el('p','Parts with no eligible internal edge receive zero credit in the mean and worst-part rates.'));
  if (cfg.min_part_mixing != null) {
    const gap = metrics.constraint_violations?.min_part_mixing;
    if (gap != null) {
      let status = cfg.min_part_mixing === 0 ? 'no positive minimum' : 'met in every part';
      if (gap > 0) status = 'shortfall of '+fmt(100*gap,1)+' percentage points';
      section.append(el('p','Minimum target rate '+pct(cfg.min_part_mixing)+' · '+status));
    }
  }
  box.append(section);
}
