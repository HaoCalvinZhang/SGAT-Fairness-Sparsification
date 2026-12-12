const assert = require('node:assert/strict');

async function check() {
  const edges = [[4, 5]];
  for (const start of [0, 5]) {
    for (let i = start; i < start + 5; i++) {
      for (let j = i + 1; j < start + 5; j++) edges.push([i, j]);
    }
  }
  const original = {n: 11, edges}; // Two cliques with a bridge, plus one isolate.
  const snapshot = JSON.stringify(original);
  const layout = await communityLayout(original);
  assert.equal(JSON.stringify(original), snapshot);
  assert.equal(layout.communities, 3);
  assert.deepEqual(layout.ids, Array.from({length: 11}, (_, i) => i));
  const reordered = edges.map(([u, v]) => [v, u]).reverse();
  assert.deepEqual(await communityLayout({n: 11, edges: reordered}), layout);
  const distance = (u, v) => Math.hypot(layout.xy[u][0] - layout.xy[v][0], layout.xy[u][1] - layout.xy[v][1]);
  let within = 0, across = 0;
  for (let u = 0; u < 10; u++) {
    for (let v = 0; v < u; v++) {
      if ((u < 5) === (v < 5)) within += distance(u, v);
      else across += distance(u, v);
    }
  }
  assert.ok(within / 20 < across / 25);
  const chain = {n: 401, edges: Array.from({length: 400}, (_, u) => [u, u + 1])};
  const sample = await communityLayout(chain);
  assert.equal(new Set(sample.ids).size, 320);
  assert.ok(sample.ids.every(id => Number.isInteger(id) && id >= 0 && id < chain.n));
  assert.ok(sample.xy.length === 320 && sample.xy.flat().every(v => v >= 0 && v <= 1));
  const single = await communityLayout({n: 1, edges: []});
  assert.deepEqual(single, {ids: [0], xy: [[0.5, 0.5]], communities: 1});
}

check().catch(error => { console.error(error); process.exitCode = 1; });
