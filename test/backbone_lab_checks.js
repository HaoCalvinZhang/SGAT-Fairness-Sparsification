const assert = require('node:assert/strict');
const LIVE = true;
let task = 'sparse', active = null;
const form = new Map();
function $(id) {
  if (!form.has(id)) form.set(id,{value:'',options:[{}],handlers:{},
    addEventListener(type,fn){this.handlers[type]=fn}});
  return form.get(id);
}
const val = id => Number($(id).value);
function edit(id,value) { $(id).value=String(value); $(id).handlers.change?.(); }
function sparseConfig(method) {
  const c={task,method,epochs:val('epochs'),lr:val('lr')};
  labBackbone.config(c);return c;
}
// BEGIN ASSERTIONS
$('graph').value='karate';
labBackbone.refresh();
assert.equal(sparseConfig('full').backbone,'gcn');
assert.equal(val('epochs'),40);
$('backbone').value='tuned_gcn';labBackbone.refresh();
assert.equal(val('gnn_hidden'),512);assert.equal(val('lr'),.001);assert.equal(val('dropout'),.7);
$('backbone').value='auto';labBackbone.refresh();
$('graph').value='cora';labBackbone.refresh();
for (const method of ['learned','random','knn','mst','full']) {
  const c=sparseConfig(method);
  assert.equal(c.backbone,'tuned_gcn');assert.equal(c.gnn_layers,3);assert.equal(c.gnn_hidden,256);
  assert.equal(c.epochs,500);assert.equal(c.lr,.003);assert.equal(c.dropout,.5);
}
$('graph').value='cora-tunedgnn';labBackbone.refresh();
assert.equal(sparseConfig('full').backbone,'tuned_gcn');assert.equal(val('gnn_hidden'),512);
assert.equal(val('lr'),.001);assert.equal(val('dropout'),.7);assert.equal(val('epochs'),500);
edit('epochs',29);$('graph').value='cora';labBackbone.refresh();assert.equal(val('epochs'),500);
edit('epochs',19);edit('gnn_hidden',80);$('backbone').value='gcn';labBackbone.refresh();
assert.equal(val('epochs'),19);assert.equal(val('dropout'),.3);
assert.equal(sparseConfig('knn').gnn_hidden,undefined);
task='partition';labBackbone.refresh();
assert.equal(val('epochs'),40);assert.equal(sparseConfig('random').backbone,undefined);
task='sparse';labBackbone.refresh();assert.equal(sparseConfig('full').backbone,'gcn');
assert.equal(val('epochs'),19);
$('graph').value='karate';labBackbone.refresh();assert.equal(val('epochs'),40);
$('graph').value='cora';labBackbone.refresh();
labBackbone.seed({backbone:'tuned_gcn',gnn_hidden:128,lr:.002},7);
const chosen=sparseConfig('random');
assert.equal(chosen.gnn_hidden,128);assert.equal(chosen.epochs,7);assert.equal(chosen.lr,.002);
assert.match(backboneCLI(chosen), /--backbone tuned_gcn --gnn-layers 3 --gnn-hidden 128/);
const old={task:'sparse'};active={meta:{cfg:old,source:'PyTorch reference'}};
assert.equal(backboneName(old,active.meta.source),'Legacy two-layer GCN');
assert.equal(backboneCLI(old),' --backbone gcn');
assert.equal(backboneName(old,'Offline demo'),'Browser logistic readout');
