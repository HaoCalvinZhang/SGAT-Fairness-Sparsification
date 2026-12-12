const assert = require('node:assert/strict');
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-10, `${a} differs from ${b}`);
const graph = {n:6, edges:[[0,1],[0,2],[1,2],[0,3],[3,4],[4,5]], group:[0,0,0,1,1,1],
  train:[0,1,2,3], y:new Proxy([5,5,5,6,7,7],{get(y,k){
    if (k==='4' || k==='5') throw Error('read a held-out class label');
    return y[k];
  }})};
const owners = [0,0,0,0,1,1];
const cfg = {K:2, task:'partition', mixing_target:'heterophily', mixing_metric:'node',
  mixing_attribute:'train_label', min_part_mixing:.1, gamma:.5};
const node = createPartitionMixing(graph,cfg)(owners);
const [first,last] = node.mixing_audit.per_part;
assert.deepEqual([first.eligible_edges,first.supported_nodes,first.equal_edges],[4,4,3]);
close(first.edge_homophily,.75); close(first.node_homophily,2/3); close(first.target_rate,1/3);
assert.deepEqual([last.target_rate,last.shortfall,last.eligible_edges,last.supported_nodes],[null,1,0,0]);
assert.deepEqual(node.mixing_audit.unsupported_parts,[1]);
close(node.mixing_rate,1/6); close(node.mixing_worst_rate,0); close(node.mixing,11/12);
close(node.constraint_violation,.1); assert.equal(node.constraints_satisfied,false);
const edge = createPartitionMixing(graph,{...cfg,mixing_target:'homophily',mixing_metric:'edge',
  mixing_attribute:'group',min_part_mixing:0})(owners);
close(edge.mixing_audit.per_part[0].target_rate,.75);close(edge.mixing_audit.per_part[1].target_rate,1);
assert.equal(edge.constraints_satisfied,true);
assert.throws(()=>createPartitionMixing({...graph,train:[0]},cfg), /two known/);
assert.equal(createPartitionMixing(graph,{...cfg,mixing_target:'off'}),null);

const base = {task:'partition',method:'random',K:3,seed:7,epochs:4,gamma:.5};
const active = {...base,mixing_target:'heterophily',mixing_metric:'node',mixing_attribute:'group',
  weights:{mixing:2},min_part_mixing:.3};
const fixed = FairEngine.create(BANK.karate,base).step(), scored = FairEngine.create(BANK.karate,active).step();
assert.deepEqual(scored.part,fixed.part);
close(scored.metrics.loss, fixed.metrics.loss+2*scored.metrics.mixing);
assert.deepEqual(scored.metrics.per_part.mixing,scored.metrics.mixing_audit.per_part.map(row=>row.shortfall));
const learned = FairEngine.create(BANK.karate,{...active,method:'learned'});
let prev = learned.initial().metrics;
while (!learned.finished) {
  const next = learned.step().metrics;
  assert.ok(comparePartitionCandidates(next,prev)<=0);
  prev = next;
}
