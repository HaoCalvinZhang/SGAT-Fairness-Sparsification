// Two-level drawing of the original undirected graph. Node IDs are row indices
// shared by the original graph, masks and every epoch of the experiment.
async function communityLayout({n, edges}) {
  const maxVisible = 320;
  const yieldFrame = () => new Promise(resolve => setTimeout(resolve, 0));
  let seed = 271828;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const original = Array.from({length:n}, () => new Map());
  function add(map, id, weight) { map.set(id, (map.get(id) || 0) + weight); }
  const ordered = edges.map(([u,v]) => u<v ? [u,v] : [v,u]).sort((a,b) => a[0]-b[0] || a[1]-b[1]);
  for (const [u, v] of ordered) {
    if (u === v) continue;
    add(original[u], v, 1);
    add(original[v], u, 1);
  }

  // Louvain local modularity moves followed by aggregation. Adjacency maps
  // count both directions, including twice the internal weight on a coarse loop.
  let network = original;
  const membership = Array.from({length:n}, (_, i) => i);
  for (let level = 0; level < 12 && network.length > 1; level++) {
    const degree = network.map(row => Array.from(row.values()).reduce((a,b) => a+b, 0));
    const volume = degree.reduce((a,b) => a+b, 0);
    if (!volume) break;
    const totals = degree.slice();
    const group = network.map((_, i) => i);
    const order = group.slice();
    for (let sweep = 0; sweep < 20; sweep++) {
      let moves = 0;
      for (let i=order.length-1; i>0; i--) {
        const j = Math.floor(random() * (i+1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      for (const u of order) {
        if (!degree[u]) continue;
        const current = group[u];
        const links = new Map();
        for (const [v, w] of network[u]) if (v !== u) add(links, group[v], w);
        totals[current] -= degree[u];
        const gain = (c, w) => w - degree[u] * totals[c] / volume;
        let best = current, bestGain = gain(current, links.get(current) || 0);
        for (const [c, w] of links) {
          const score = gain(c, w);
          if (score > bestGain + 1e-10) { best = c; bestGain = score; }
        }
        totals[best] += degree[u];
        group[u] = best;
        if (best !== current) moves++;
      }
      if (!moves) break;
      await yieldFrame();
    }
    const dense = new Map();
    const next = group.map(c => {
      if (!dense.has(c)) dense.set(c, dense.size);
      return dense.get(c);
    });
    if (dense.size === network.length) break;
    for (let i=0; i<n; i++) membership[i] = next[membership[i]];
    const coarse = Array.from({length:dense.size}, () => new Map());
    network.forEach((row,u) => {
      for (const [v,w] of row) add(coarse[next[u]], next[v], w);
    });
    network = coarse;
  }
  const groups = Array.from({length:network.length}, () => []);
  membership.forEach((c,i) => groups[c].push(i));

  // Allocate the display budget by largest remainder; grow neighborhoods from
  // high-degree nodes within each community so displayed nodes share real edges.
  const limit = Math.min(n, maxVisible);
  const quota = groups.map(g => Math.floor(g.length * limit / n));
  const byRemainder = groups.map((_, i) => i).sort((a,b) =>
    (groups[b].length * limit % n) - (groups[a].length * limit % n) || a-b);
  const remaining = limit - quota.reduce((a,b) => a+b, 0);
  for (let i=0; i<remaining; i++) quota[byRemainder[i]]++;
  const ids = [];
  const degreeOrder = (a,b) => original[b].size - original[a].size || a - b;
  groups.forEach((nodes,c) => {
    if (!quota[c]) return;
    if (quota[c] === nodes.length) { ids.push(...nodes); return; }
    nodes.sort(degreeOrder);
    const seen = new Set();
    let count = 0;
    for (const root of nodes) {
      if (seen.has(root)) continue;
      const queue = [root];
      seen.add(root);
      for (let i=0; i<queue.length; i++) {
        const u = queue[i];
        ids.push(u);
        if (++count === quota[c]) return;
        const neighbors = Array.from(original[u].keys()).filter(v => membership[v]===c && !seen.has(v));
        neighbors.sort(degreeOrder);
        for (const v of neighbors) { seen.add(v); queue.push(v); }
      }
    }
  });
  ids.sort((a,b) => a-b);

  // Fruchterman-Reingold forces on the visible quotient and then on the sample.
  // Each quadratic repulsion pass is bounded by maxVisible squared.
  async function spring(points, links, anchors, iterations) {
    const k = 1.4 / Math.sqrt(points.length);
    for (let t=0; t<iterations; t++) {
      const dx = new Float64Array(points.length), dy = new Float64Array(points.length);
      function pair(i,j,mult,x,y) {
        dx[i] += mult*x; dy[i] += mult*y;
        dx[j] -= mult*x; dy[j] -= mult*y;
      }
      for (let i=0; i<points.length; i++) {
        for (let j=0; j<i; j++) {
          const x = points[i][0]-points[j][0], y = points[i][1]-points[j][1];
          pair(i,j,k*k/(x*x+y*y+1e-8),x,y);
        }
      }
      for (const [i,j,w] of links) {
        const x = points[i][0]-points[j][0], y = points[i][1]-points[j][1];
        pair(i,j,-w*Math.hypot(x,y)/k,x,y);
      }
      const step = 0.1 * (1-t/iterations);
      points.forEach((p,i) => {
        dx[i] -= 0.18*p[0]; dy[i] -= 0.18*p[1];
        if (anchors) {
          dx[i] += 1.5*(anchors[i][0]-p[0]);
          dy[i] += 1.5*(anchors[i][1]-p[1]);
        }
        const fraction = Math.min(1, step/(Math.hypot(dx[i],dy[i]) || 1));
        p[0] += fraction*dx[i]; p[1] += fraction*dy[i];
      });
      if (t % 8 === 7) await yieldFrame();
    }
  }
  function normalize(points, radius) {
    const x = points.map(p=>p[0]), y = points.map(p=>p[1]);
    const xmin=Math.min(...x), xmax=Math.max(...x), ymin=Math.min(...y), ymax=Math.max(...y);
    const scale = 2*radius / Math.max(xmax-xmin, ymax-ymin, 1e-9);
    return points.map(([a,b]) => [(a-(xmin+xmax)/2)*scale,(b-(ymin+ymax)/2)*scale]);
  }
  const displayed = byRemainder.filter(c => quota[c] > 0);
  const index = new Map(displayed.map((c,i) => [c,i]));
  const quotient = [];
  for (const c of displayed) for (const [d,w] of network[c]) {
    if (d>c && index.has(d)) quotient.push([index.get(c),index.get(d),Math.log1p(w)]);
  }
  const centers = displayed.map(() => [random()-0.5,random()-0.5]);
  await spring(centers, quotient, null, 60);
  const scaled = normalize(centers, 1);
  const anchors = ids.map(i => scaled[index.get(membership[i])]);
  const points = anchors.map(([x,y]) => [x+0.25*(random()-0.5),y+0.25*(random()-0.5)]);
  const local = new Map(ids.map((u,i) => [u,i]));
  const links = [];
  ids.forEach((u,i) => {
    for (const v of original[u].keys()) if (v>u && local.has(v)) links.push([i,local.get(v),1]);
  });
  await spring(points, links, anchors, 90);
  const xy = normalize(points, 0.46).map(([x,y]) => [x+0.5,y+0.5]);
  // Leave room for the node marks at a typical notebook canvas size. Short,
  // local corrections preserve community placement while revealing short edges.
  if (ids.length > 160) {
    const width = 450, height = 300, spacing = 6;
    for (let pass = 0; pass < 32; pass++) {
      for (let i = 0; i < xy.length; i++) {
        for (let j = 0; j < i; j++) {
          const dx = (xy[i][0] - xy[j][0]) * width;
          const dy = (xy[i][1] - xy[j][1]) * height;
          const distance = Math.hypot(dx, dy);
          if (distance >= spacing) continue;
          const shift = (spacing - distance) * 0.48;
          const x = shift * (distance ? dx / distance : 1) / width;
          const y = shift * (distance ? dy / distance : 0) / height;
          xy[i][0] += x; xy[i][1] += y;
          xy[j][0] -= x; xy[j][1] -= y;
        }
      }
      for (const p of xy) {
        p[0] = Math.max(0.02, Math.min(0.98, p[0]));
        p[1] = Math.max(0.02, Math.min(0.98, p[1]));
      }
      if (pass % 8 === 7) await yieldFrame();
    }
  }
  return {ids, xy, communities:groups.length};
}
