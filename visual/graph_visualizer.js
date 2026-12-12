// Display state is independent of the original graph, fitted model and replay frames.
const graphVisualizer = (() => {
  const states = new Map();
  const graphKeys = new WeakMap();
  let current = null;

  function keyFor(graph, id) {
    // The same graph can arrive as a preview, a live trace or a saved record.
    // Never reuse coordinates solely by a display name or experiment seed.
    if (!graphKeys.has(graph)) {
      graphKeys.set(graph, JSON.stringify([id, graph.n, graph.m, graph.edges]));
    }
    return graphKeys.get(graph);
  }

  function verified(layout, n) {
    if (!layout || !Array.isArray(layout.ids) || !layout.ids.length ||
        !Array.isArray(layout.xy) || layout.ids.length !== layout.xy.length ||
        new Set(layout.ids).size !== layout.ids.length ||
        !layout.ids.every(id => Number.isSafeInteger(id) && id >= 0 && id < n) ||
        !layout.xy.every(p => Array.isArray(p) && p.length === 2 &&
          p.every(v => Number.isFinite(v) && v >= 0 && v <= 1))) {
      throw Error('The layout contains invalid node IDs or coordinates.');
    }
    return layout;
  }

  function refresh(state, redraw = true) {
    if (state !== current) return;
    $('layout-summary').textContent = state.layout ? 'Computed layout' : 'Default layout';
    const count = state.layout?.ids.length;
    const graph = state.loaded || state.graph;
    const sample = count && count < graph.n ? ' Showing ' + count + ' of ' + graph.n + ' nodes.' : '';
    const clusters = state.layout?.communities;
    const computed = 'Saved community layout.' +
      (Number.isInteger(clusters) ? ' ' + clusters + ' communities.' : '') + sample;
    $('layout-message').textContent = state.message || (state.layout ? computed :
      'Compute a layout from the original graph and reuse it across runs.');
    $('layout-compute').disabled = state.pending;
    $('layout-reset').disabled = state.pending || !state.layout && !state.error;
    if (redraw) drawGraph();
  }

  async function read(state) {
    state.pending = true;
    state.message = 'Checking for a saved layout…';
    refresh(state, false);
    try {
      const saved = await window.graphLayoutStore('get', state.request);
      const chosen = saved.layout || (saved.allowSnapshot && state.snapshot);
      state.layout = chosen ? verified(chosen, state.graph.n) : null;
      if (saved.graph) state.loaded = saved.graph;
      state.message = '';
      state.error = false;
    } catch (error) {
      state.error = true;
      state.message = 'Could not load the saved layout. ' + error.message;
    } finally {
      state.pending = false;
      refresh(state);
    }
  }

  function select(graph, id, snapshot) {
    const name = graph.id || id;
    const key = keyFor(graph, name);
    if (current?.key === key) {
      current.graph = graph;
      const changed = current.snapshot !== snapshot;
      current.snapshot = snapshot;
      if (changed && !current.pending) read(current);
      else refresh(current, false);
      return;
    }
    let state = states.get(key);
    if (!state) {
      state = {key, graph, request: {...graph, id: name}, loaded: null, layout: null, pending: false};
      states.set(key, state);
    }
    state.graph = graph;
    state.snapshot = snapshot;
    current = state;
    // Recheck persistent state on re-entry; Reset may have come from a different view.
    if (state.pending) refresh(state, false);
    else read(state);
    if (states.size > 12) {
      for (const [k, item] of states) {
        if (!item.pending && item !== current) states.delete(k);
        if (states.size <= 12) break;
      }
    }
  }

  function view(graph) {
    if (!current || !current.layout || current.graph !== graph) return {graph, ids: graph.ids, xy: graph.xy};
    // Cora's initial placeholder has no topology; the store resolves it without
    // overwriting the original, so Reset restores the exact initial view.
    const data = graph.edges.length === graph.m ? graph : current.loaded || graph;
    return {graph: data, ids: current.layout.ids, xy: current.layout.xy};
  }

  async function update(action) {
    const state = current;
    if (!state || state.pending) return;
    state.pending = true;
    state.error = false;
    state.message = action === 'reset' ? 'Restoring the default layout…' : 'Computing the community layout…';
    refresh(state, false);
    try {
      if (action === 'reset') {
        await window.graphLayoutStore('reset', state.request);
        state.layout = null;
      } else {
        let graph = state.graph;
        if (graph.edges.length !== graph.m) {
          if (!state.loaded) state.loaded = (await window.graphLayoutStore('get', state.request)).graph;
          graph = state.loaded;
        }
        if (!graph || graph.edges.length !== graph.m) throw Error('The original topology is unavailable.');
        const layout = verified(await communityLayout({n: graph.n, edges: graph.edges}), graph.n);
        state.message = 'Saving the computed layout…';
        refresh(state, false);
        const saved = await window.graphLayoutStore('save', {...graph, id: state.request.id}, layout);
        state.layout = verified(saved.layout, graph.n);
      }
      state.message = '';
    } catch (error) {
      state.error = true;
      state.message = 'Layout ' + (action === 'reset' ? 'reset' : 'computation or save') +
        ' failed. ' + error.message;
    } finally {
      state.pending = false;
      refresh(state);
      // A Cora run may start while its placeholder layout is being computed.
      if (current !== state && current?.request.id === state.request.id && !current.pending) read(current);
    }
  }

  function edgeLegend(frame, isPartition, original) {
    const legend = $('edge-legend');
    legend.hidden = !Array.isArray(frame?.mask) || original;
    if (legend.hidden) return;
    $('edge-kept-label').textContent = isPartition ? 'Internal edge' : 'Retained edge';
    $('edge-removed-label').textContent = isPartition ? 'Cut edge' : 'Removed edge';
    $('removed-edge-key').hidden = !$('faint').checked;
  }

  $('layout-compute').onclick = () => update('save');
  $('layout-reset').onclick = () => update('reset');
  function recordForExport(record) {
    const portable = {...record};
    delete portable.view_layout;
    if (current?.graph === record.meta.graph && current.layout) portable.view_layout = current.layout;
    return portable;
  }
  return {select, view, edgeLegend, recordForExport};
})();
