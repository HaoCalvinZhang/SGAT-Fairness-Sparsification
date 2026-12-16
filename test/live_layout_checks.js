const assert = require('node:assert/strict');
const window = {innerWidth: 900}, LIVE = true;
const controls = {};
const $ = id => controls[id] ??= {};
const task = 'sparse', opts = {sparse: {learned: 'Learned', random: 'Random'}};
let busy = false, paused, canceled, abort;
function disable(value) { busy = value; }
function config(method) { return {method, graph: 'cora'}; }
function labMethodTitle(config) { return opts.sparse[config.method]; }
function infoError(message) { if (message) throw Error(message); }
function drawGraph() {}
function stopReplay() {}
function text() {}
function rows() {}
function paint() {}
// BEGIN ASSERTIONS
const preview = {n: 4, m: 2, edges: [], ids: [], xy: []};
const original = {...preview, edges: [[0, 1], [2, 3]]};
const live = {...original, edges: [[3, 2], [1, 0]], ids: [0], xy: [[0, 0]]};
const layout = {ids: [2, 0], xy: [[0.15, 0.6], [0.9, 0.2]], communities: 2};
const calls = [];
let runs = 0;
async function communityLayout() { return layout; }
window.graphLayoutStore = async action => {
  calls.push(action);
  await new Promise(resolve => setImmediate(resolve));
  if (action === 'get') return {graph: original, layout};
  return {layout: action === 'save' ? layout : null};
};

async function remote(config) {
  // The training kernel cannot answer layout requests until the last epoch.
  const graph = {...live};
  graphVisualizer.select(graph, config.graph);
  const view = graphVisualizer.view(graph);
  assert.equal(view.graph, graph);
  assert.deepEqual(view.graph.edges, [[3, 2], [1, 0]]);
  assert.equal(view.ids, layout.ids);
  assert.equal(view.xy, layout.xy);
  assert.equal(graphVisualizer.recordForExport({meta: {graph}}).view_layout, layout);
  runs++;
}

async function check() {
  $('method').value = 'learned';
  graphVisualizer.select(preview, 'cora');
  await go(true); // Run immediately, while the preview is loading.
  assert.equal(runs, 2);
  assert.deepEqual(calls, ['get']);
  $('layout-reset').onclick();
  await graphVisualizer.ready();
  graphVisualizer.select(live, 'cora');
  assert.equal(graphVisualizer.view(live).xy, live.xy);

  graphVisualizer.select(preview, 'cora');
  $('layout-compute').onclick();
  await go(false); // Run while the computed layout is being saved.
  assert.equal(runs, 3);
  assert.deepEqual(calls, ['get', 'reset', 'save']);

  const other = {...live, edges: [[0, 2], [1, 3]]};
  graphVisualizer.select(other, 'cora');
  assert.equal(graphVisualizer.view(other).xy, other.xy);
  assert.deepEqual(calls, ['get', 'reset', 'save', 'get']);
}

check().catch(error => { console.error(error); process.exitCode = 1; });
