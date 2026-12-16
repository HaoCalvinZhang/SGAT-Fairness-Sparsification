"""Loopback-only live backend for the supplied FairGNN graph lab."""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .config import PARTITION, SPARSE, WEIGHTS, resolve
from .data import BUILTINS, LAB
from .layouts import layout_request
from .runner import execute
from .storage import ROOT, catalog_records, public_record

MAX_LAB_PARTS = 16


def _method_labels_and_partition_controls(page):
    """Use the same method identifier in both engines and name the objective where it is used."""
    start = page.index('<select id="parts">')
    end = page.index("</select>", start) + len("</select>")
    page = (
        page[:start]
        + f""" (2–{MAX_LAB_PARTS})<input type="number" id="parts" min="2" max="{MAX_LAB_PARTS}" step="1" value="3" required>
<span class="tiny" id="parts-note" hidden>Offline METIS is available only for 2, 3, 4 or 6 parts. Comparisons skip it for other counts.</span>"""
        + page[end:]
    )
    page = page.replace(
        "c.K=val('parts');",
        """const parts=$('parts');
    if(!parts.checkValidity())throw Error('Enter a whole number of parts from 2 to '+parts.max+'.');
    c.K=parts.valueAsNumber;""",
        1,
    )
    # The standalone viewer only has METIS assignments for the original presets.
    page = page.replace(
        "  let c;try{c=config()}catch{return}",
        """  if(!LIVE&&!s){
    const missing=$('parts').checkValidity() && !BANK[g].metis[$('parts').valueAsNumber];
    $('parts-note').hidden=!missing;
    $('method').querySelector('option[value="metis"]').disabled=missing;
  }
  let c;try{c=config()}catch{return}""",
        1,
    )
    page = page.replace(
        "    let inputs=all.map(k=>config(k));",
        """    if(!LIVE && task==='partition' && !$('parts-note').hidden){
      if(multi) all=all.filter(k=>k!=='metis');
      else if(all[0]==='metis') throw Error('Choose another method or a cached METIS part count.');
    }
    let inputs=all.map(k=>config(k));""",
        1,
    )
    # Use distinct six-digit colors for every part. Edge rendering appends alpha.
    page = page.replace(
        "'#3c979a'];",
        "'#3c979a','#b7428c','#68953a','#875337','#5577cc','#d45523','#715b95','#137aaf','#50565e'];",
        1,
    )
    page = page.replace(
        "LIVE?'Learned · balanced GNN':'Learned · fair swaps'",
        "LIVE?'Structural fairness partitioning':'Structural fairness partitioning (balanced swaps)'",
    )
    page = page.replace(
        "function mode(t){",
        """function labMethodTitle(c) {
  if(c.task==='sparse' && c.method==='learned') {
    if(c.sparse_policy==='gumbel') return 'Plain Gumbel sparsification';
    if(c.sparse_policy==='task_guided') return 'Task-guided sparsification';
  }
  return c.task==='partition' && c.method==='learned' ? 'Structural fairness partitioning' : (methodTitles[c.method] || c.method);
}
function partitionWeightHelp(method) {
  if(method==='learned') return 'Fit equal-size parts by matching the original graph’s group mix, edge types, degrees and clustering. The retention gap compares the fraction of neighbors kept by each group; cut measures edges lost between parts.';
  if(['teacher','fair_swap'].includes(method)) return 'These weights guide the selection of initial partitions and balanced swaps.';
  if(['teacher_only','gap_style'].includes(method)) return 'These weights select a checkpoint by its structural fairness score.';
  return 'These weights score the resulting partition. Choose Structural fairness partitioning to train on this objective.';
}
function mode(t){""",
    )
    page = page.replace("(methodTitles[c.method]||c.method)", "labMethodTitle(c)")
    page = page.replace(
        "'Running '+methodTitles[c.method]", "'Running '+labMethodTitle(c)"
    )
    page = page.replace("let name=methodTitles[x.method]", "let name=labMethodTitle(x)")
    page = page.replace(
        '<div class="htext">Objective weights</div>',
        '<div class="htext" id="weight-title">Objective weights</div>',
    )
    page = page.replace(
        "function makeWeights(){",
        """function makeWeights(){
  text('weight-title',task==='partition'?'Structural fairness weights':'Objective weights');
  const partitionLabels={node:'Node group mix',edge:'Edge group-pair mix',degree:'Degree distribution',cluster:'Local clustering',cut:'Edge cut',retention:'Group retention gap'};""",
    )
    page = page.replace(
        "key==='acc'?'Classification':names[key]",
        "task==='partition'?partitionLabels[key]:key==='acc'?'Classification':names[key]",
    )
    page = page.replace(
        "'Weights score every result. Only the learned method optimizes them.'",
        "partitionWeightHelp(m)",
    )
    return page.replace("'Inside each part'", "'Structural fairness by part'")


def _sparse_policy_controls(page, live):
    page = page.replace(
        "+' --seed '+c.seed",
        "+(c.sparse_policy?' --sparse-policy '+c.sparse_policy:'')+' --seed '+c.seed",
    )
    if not live:
        return page
    page = page.replace(
        "<summary>Training settings</summary>",
        """<summary>Training settings</summary>
<label class="field" id="sparsePolicyLabel">Sparse edge policy
<select id="sparsePolicy">
<option value="task_guided" selected>Task-guided (default)</option>
<option value="gumbel">Plain Gumbel (no task prior)</option>
</select></label>""",
        1,
    )
    page = page.replace(
        "$('bud').hidden=!s;",
        "$('sparsePolicyLabel').hidden=!LIVE||!s||m!=='learned';$('bud').hidden=!s;",
    )
    # config(method) receives each comparator ID even when another method
    # is selected in the panel. Only the learned run should receive the flag.
    return page.replace(
        "if(task==='sparse'){c.B=",
        "if(LIVE&&task==='sparse'&&method==='learned')c.sparse_policy=$('sparsePolicy').value;\n  if(task==='sparse'){c.B=",
    )


def _classifier_controls(page, live):
    page = page.replace("{cora:'Cora · full graph'}", "{cora:coraSplitLabel('cora'),'cora-tunedgnn':coraSplitLabel('cora-tunedgnn')}", 1)
    page = page.replace("name:'Cora · 7 classes'", "id:c.graph,name:coraSplitLabel(c.graph)+' · 7 classes'", 1)
    page = page.replace("text('title',g.name+", "text('title',(coraSplitLabel(c.graph)||g.name)+", 1)
    page = page.replace("&&g!=='cora'?", "&&!coraSplitLabel(g)?", 1)
    page = page.replace(
        "if(s&&c.graph==='cora')extra.push('Macro one-vs-rest gaps. Custom stratified splits.');",
        "if(s&&coraSplitLabel(c.graph))extra.push('Macro one-vs-rest gaps. '+coraSplitLabel(c.graph)+' · 140 training, 500 validation and 1,000 test nodes.');",
        1,
    )
    if live:
        settings = """<div id="classifier-settings" data-pytorch-training>
<label class="field">Classifier backbone<select id="backbone">
<option value="auto">Dataset default</option><option value="gcn">Legacy two-layer GCN</option>
<option value="tuned_gcn">Tuned GCN</option></select></label>
<div class="pair" id="tuned-dimensions"><label class="field">GCN layers<input type="number" id="gnn_layers" min="1" max="8" step="1" value="3"></label>
<label class="field">Hidden channels<input type="number" id="gnn_hidden" min="1" max="1024" step="1" value="512"></label></div>
<div class="pair"><label class="field">Dropout<input type="number" id="dropout" min="0" max="0.999999" step="any" value=".3"></label>
<label class="field">Weight decay<input type="number" id="weight_decay" min="0" step="any" value=".0005"></label></div></div>"""
        page = page.replace(
            "<summary>Training settings</summary>",
            "<summary>Training settings</summary>" + settings,
            1,
        )
        page = page.replace(
            '<div id="weights"></div>',
            '<button type="button" class="link" id="accuracy-only" data-pytorch-training>Set accuracy-only weights</button><div id="weights"></div>',
            1,
        )
    page = page.replace(
        "$('partsLab').hidden=s;",
        """$('partsLab').hidden=s;if(LIVE)labBackbone.refresh();else document.querySelectorAll('[data-pytorch-training]').forEach(e=>e.hidden=true);""",
        1,
    )
    page = page.replace(
        "if(task==='sparse'){c.B=",
        "if(LIVE)labBackbone.config(c);\n  if(task==='sparse'){c.B=",
        1,
    )
    page = page.replace(
        "+' --temperature '+c.temperature",
        "+backboneCLI(c)+' --temperature '+c.temperature",
        1,
    )
    page = page.replace(
        "+'   /   seed '+c.seed);",
        "+'   /   seed '+c.seed+(c.task==='sparse'?'   /   '+backboneName(c,m.source):'')+(c.frame_every>1?'   /   replay every '+c.frame_every+' epochs':''));",
        1,
    )
    page = page.replace(
        "'Seed',...keys.map",
        "'Seed',...(c.task==='sparse'?['Classifier']:[]),...keys.map",
        1,
    )
    page = page.replace(
        "7:x.seed,...keys.map",
        "7:x.seed,...(x.task==='sparse'?[backboneName(x,a.meta.source)]:[]),...keys.map",
        1,
    )
    presets = {}
    for key, graph, name in (
        ("gcn", "karate", "gcn"),
        ("tuned_gcn", "karate", "tuned_gcn"),
        ("public_cora", "cora", "tuned_gcn"),
        ("tunedgnn_cora", "cora-tunedgnn", "tuned_gcn"),
    ):
        cfg = resolve({"task": "sparse", "graph": graph, "backbone": name})
        presets[key] = {
            field: getattr(cfg, field)
            for field in (
                "epochs",
                "lr",
                "dropout",
                "weight_decay",
                "gnn_layers",
                "gnn_hidden",
            )
        }
    script = (
        (ROOT / "visual/backbone.js")
        .read_text()
        .replace("__BACKBONE_PRESETS__", json.dumps(presets))
    )
    return page.replace("\nmode('sparse');", "\n" + script + "\nmode('sparse');", 1)


def _partition_mixing_controls(page):
    panel = """<div class="line pad" id="mix-controls" hidden>
<label class="field">Within-part mixing target<select id="mixing_target">
<option value="off">Off</option><option value="homophily">High homophily (same value)</option>
<option value="heterophily">High heterophily (different values)</option></select></label>
<div id="mix-options" hidden><div class="pair">
<label class="field">Rate definition<select id="mixing_metric"><option value="edge">Edge-weighted</option><option value="node">Node-weighted</option></select></label>
<label class="field">Attribute<select id="mixing_attribute"><option value="group">Node group</option><option value="train_label">Training class label</option></select></label>
</div><div class="pair"><label class="field">Mixing weight<input type="number" id="w_mixing" min="0" max="10" value="1" step="any"></label>
<label class="field">Minimum target rate in every part<input type="number" id="min_part_mixing" min="0" max="1" step="any" placeholder="Optional, 0–1"></label></div>
<p class="tiny">Only internal edges with two known attributes count. Edge-weighted rates count each edge once. Node-weighted rates give each node with an eligible neighbor equal weight.</p>
</div></div>"""
    page = page.replace(
        "</style>",
        "#mixing-audit th{white-space:normal}#mixing-audit th,#mixing-audit td{padding:5px}#mixing-audit{min-width:0}</style>",
        1,
    )
    page = page.replace(
        '<details class="line pad" id="adv">',
        panel + '<details class="line pad" id="adv">',
        1,
    )
    page = page.replace(
        "$('partsLab').hidden=s;",
        "$('partsLab').hidden=s;configureMixingControls(!s);",
        1,
    )
    page = page.replace(
        "if(!Object.values(w).some(v=>v))",
        "if(!Object.values(w).some(v=>v) && !(task==='partition' && $('mixing_target').value!=='off' && val('w_mixing')>0))",
        1,
    )
    page = page.replace(
        "  return c;\n}\nfunction cli(c){",
        "  partitionMixingConfig(c);return c;\n}\nfunction cli(c){",
        1,
    )
    page = page.replace(
        "+' --epochs '+c.epochs", "+partitionMixingCLI(c)+' --epochs '+c.epochs", 1
    )
    page = page.replace(
        "const names={",
        "const names={mixing:'Mixing shortfall',mixing_rate:'Mean target rate',mixing_worst_rate:'Worst target rate',",
        1,
    )
    page = page.replace(
        "  const prev=$('metric').value;",
        "  const metrics=partitionMixingEnabled(c)?[...modes[c.task],'mixing','mixing_rate','mixing_worst_rate']:modes[c.task];const prev=$('metric').value;",
        1,
    )
    page = page.replace(
        "Object.fromEntries(modes[c.task].map", "Object.fromEntries(metrics.map", 1
    ).replace("if(modes[c.task].includes(prev))", "if(metrics.includes(prev))", 1)
    page = page.replace(
        "'worst_acc'].includes(k)?pct",
        "'worst_acc','mixing_rate','mixing_worst_rate'].includes(k)?pct",
        1,
    )
    page = page.replace(
        "  drawGraph();chart();",
        "  displayMixingAudit(box,c,p);drawGraph();chart();",
        1,
    )
    page = page.replace(
        "  for(let k of ['Method',",
        "  const hasMix=items.some(([a])=>partitionMixingEnabled(a.meta.cfg));if(hasMix)keys.push('mixing_rate','mixing_worst_rate');\n  for(let k of ['Method',...(hasMix?['Mixing target']:[]),",
        1,
    )
    page = page.replace(
        "for(let item of [name,x.task",
        "for(let item of [name,...(hasMix?[mixingDescription(x)]:[]),x.task",
        1,
    )
    page = page.replace(
        "  text('runinfo',[g.desc,...extra].join(' '));",
        """  if(partitionMixingEnabled(c) && c.mixing_attribute==='train_label'){
    for(let i=0;i<extra.length;i++) extra[i]=extra[i].replace('Graph objective only. No class labels.','Training labels supply the mixing attribute.');
  }
  text('runinfo',[g.desc,...extra].join(' '));""",
        1,
    )
    # Fixed browser baselines retain their native decisions. The balanced-swap
    # learner already compares exact candidate scores, including this term.
    page = page.replace(
        "    function partitionMetrics(p){",
        "    const mixAudit=createPartitionMixing(graph,cfg);\n    function partitionMetrics(p){",
        1,
    )
    page = page.replace(
        "      const loss=w.node*node+",
        "      const mix=mixAudit?mixAudit(p):{};if(mixAudit)per_part.mixing=mix.mixing_audit.per_part.map(row=>row.shortfall);\n      const loss=(cfg.weights?.mixing??1)*(mix.mixing??0)+w.node*node+",
        1,
    )
    page = page.replace(
        "      return {per_part,node,edge,degree,cluster:clusterGap",
        "      return {...mix,per_part,node,edge,degree,cluster:clusterGap",
        1,
    )
    page = page.replace(
        "sample.sort((a,b)=>a.stats.loss-b.stats.loss)[0]",
        "sample.sort((a,b)=>cfg.min_part_mixing==null?a.stats.loss-b.stats.loss:comparePartitionCandidates(a.stats,b.stats))[0]",
        1,
    )
    page = page.replace(
        "if(s.loss<best.loss-1e-11)", "if(comparePartitionCandidates(s,best)<0)", 1
    )
    page = page.replace(
        "$('reset').onclick=()=>{makeWeights();",
        "$('reset').onclick=()=>{if(task==='partition')$('w_mixing').value='1';makeWeights();",
        1,
    )
    script = (ROOT / "visual/partition_mixing.js").read_text()
    return page.replace("\nmode('sparse');", "\n" + script + "\nmode('sparse');", 1)


def _graph_visualizer(page):
    panel = """<details id="graph-visualizer" class="tools">
<summary id="visualizer-toggle">Graph Visualizer <span id="layout-summary" class="tiny">Default layout</span></summary>
<div class="bt visualizer-actions"><span id="layout-message" class="tiny" role="status" aria-live="polite"></span>
<div class="row"><button type="button" id="layout-compute">Compute</button><button type="button" id="layout-reset" disabled>Reset</button></div></div>
</details>"""
    legend = """<div class="row legend" id="edge-legend" aria-label="Edge types" hidden>
<span><i class="edge-key" aria-hidden="true"></i><span id="edge-kept-label">Retained edge</span></span>
<span id="removed-edge-key"><i class="edge-key removed" aria-hidden="true"></i><span id="edge-removed-label">Removed edge</span></span></div>"""
    style = """
#graph-visualizer{border-block-start:1px solid var(--line)}#visualizer-toggle{cursor:pointer;color:var(--text)}
#layout-summary{font-weight:400;margin-inline-start:.5rem}.visualizer-actions{gap:10px;margin-top:8px;flex-wrap:wrap}
.edge-key{display:inline-block;vertical-align:middle;width:20px;border-top:2px solid #537976;margin-right:4px}
.edge-key.removed{border-top:2px dashed #bf442b}
.graph-options{flex-wrap:wrap;row-gap:5px}
"""
    page = page.replace("</style>", style + "</style>", 1)
    page = page.replace(
        '<div class="stats" id="stats"></div>',
        panel + '<div class="stats" id="stats"></div>',
        1,
    )
    page = page.replace(
        '<div id="legend" class="row legend"></div>',
        '<div id="legend" class="row legend"></div>' + legend,
        1,
    )
    page = page.replace(
        '<div class="row"><label><input type="checkbox" id="faint"',
        '''<div class="row graph-options">
<label id="partition-boundaries-label" hidden title="Nearby nodes in the same part share an outline. One part can have several regions.">
<input type="checkbox" id="partition-boundaries" checked> Partition boundaries</label>
<label><input type="checkbox" id="faint"''',
        1,
    )
    page = page.replace(
        "const m=active.meta,c=m.cfg,g=m.graph;",
        "const m=active.meta,c=m.cfg,g=m.graph; graphVisualizer.select(g,c.graph,active.view_layout);",
        1,
    )
    # Finish any pending preview, compute or reset while the kernel can still
    # service layout requests. During training it is busy streaming epochs.
    page = page.replace(
        "let inputs=all.map(k=>config(k));disable(true);",
        "let inputs=all.map(k=>config(k));disable(true);await graphVisualizer.ready();",
        1,
    )
    save_start = page.index("$('save').onclick=")
    save_end = page.index("$('load').onclick=", save_start)
    page = (
        page[:save_start]
        + (ROOT / "visual/export_record.js").read_text()
        + page[save_end:]
    )
    page = page.replace("+(g.n>200?'   /   175-node view':'')", "", 1)
    page = page.replace(
        "On first use, Python downloads two checksum-verified Cora files. The view samples 175 vertices.",
        "Compute a layout to preview Cora, or run a method to see its default sample.",
        1,
    )
    page = page.replace("Run to load Cora", "Compute a layout or run to load Cora", 1)
    page = page.replace(
        "if(!g.ids.length){points=[];",
        """const view=graphVisualizer.view(g);g=view.graph;
  const isPartition=active.meta.cfg.task==='partition';
  graphVisualizer.edgeLegend(f,isPartition,show);
  const boundaries=partitionBoundaries.enabled(isPartition,f,show);
  if(!view.ids.length){points=[];""",
        1,
    )
    page = page.replace(
        "points=g.xy.map(([x,y],i)=>placed[g.ids[i]]={x:gap+x*ww,y:gap+y*hh,id:g.ids[i]});",
        """points=view.xy.map(([x,y],i)=>placed[view.ids[i]]={x:gap+x*ww,y:gap+y*hh,id:view.ids[i]});
  if(boundaries)partitionBoundaries.draw(pen,points,view,w,h,part);""",
        1,
    )
    page = page.replace(
        "const on=show||!f||!!f.mask[e]",
        "const on=show||!Array.isArray(f?.mask)||!!f.mask[e]",
        1,
    )
    page = page.replace("'#b9c6c67a'", "'#bf442bbc'", 1)
    page = page.replace(
        "g.n>200?.85:1.65):.9", "g.n>200?.85:1.65):(g.n>200?1.1:1.55)", 1
    )
    page = page.replace(
        "let i=a.id,r=g.n>200?3.8:",
        "const compact=view.xy!==g.xy && view.ids.length>160;"
        "let i=a.id,r=compact?Math.max(1.6,Math.min(3,Math.min(w,h)/140)):g.n>200?3.8:",
        1,
    ).replace(
        "pen.fill();pen.lineWidth=1.7;", "pen.fill();pen.lineWidth=compact?.75:1.7;", 1
    )
    scripts = "\n".join(
        (ROOT / "visual" / name).read_text()
        for name in (
            "community_layout.js",
            "layout_store.js",
            "graph_visualizer.js",
            "partition_boundaries.js",
        )
    )
    return page.replace("\nmode('sparse');", "\n" + scripts + "\nmode('sparse');", 1)


def html(live, record=None, *, catalog=True):
    page = (
        LAB.read_text()
        .replace("python fairgnn.py run", "python -m src run")
        .replace(" FairGNN <b>Graph Lab", " FairSparsePart <b>Graph Lab")
    )
    page = _method_labels_and_partition_controls(page)
    page = _sparse_policy_controls(page, live)
    page = _partition_mixing_controls(page)
    page = _classifier_controls(page, live)
    page = _graph_visualizer(page)
    # Keep the offline engine and export controls from the supplied lab intact.
    page = page.replace("fetch('/run'", "fetch('run'").replace(
        "FairGNN · Graph Lab", "FairSparsePart · Graph Lab"
    )
    page = page.replace(
        "const methodTitles={",
        "const methodTitles={teacher:'Teacher',teacher_only:'Imitation only',fair_swap:'Fair swaps',metis_multi:'METIS multi-constraint',gap_style:'GNN cut control',stratified_ldg:'Stratified LDG',",
    )
    # The reference viewer calls the per-part internal edge totals "counts".
    # Accept either trace schema, including saved traces made before this adapter.
    page = page.replace(
        "if(p.counts?.some", "const counts=p.edge_counts??p.counts; if(counts?.some"
    )
    page = page.replace("if(!s&&p.sizes){", "if(!s&&p.sizes&&counts){")
    page = page.replace("p.counts[j]", "counts[j]").replace(
        "Math.max(...p.counts,1)", "Math.max(...counts,1)"
    )
    # Saved Python runs should retain their phases and solver description offline.
    page = page.replace(
        "meta.source==='PyTorch reference'", "meta.source?.startsWith('PyTorch')"
    )
    page = page.replace(
        "(s?'Train ':'Step ')",
        "(f.phase==='validation'?'Validation ':s?'Train ':'Step ')",
    )
    page = page.replace(
        "(s?'Test':'Final')",
        "(f.phase==='validation_locked'?'Validation (locked)':f.phase==='test'?'Test':'Final')",
    )
    if live and catalog:
        panel = """<section class="card pad" id="run-catalog"><div class="bt">
        <strong class="big">Run catalog</strong><button id="catalog-refresh">Refresh</button></div>
        <p><a href="demo/">Open the recorded GPU demo</a></p>
        <div id="catalog-list" aria-live="polite"></div></section>"""
        page = page.replace(
            '<details class="card pad notes">',
            panel + '<details class="card pad notes">',
            1,
        )
        page = page.replace(
            "</body>",
            '<script id="catalog-script">'
            + (ROOT / "visual/catalog.js").read_text()
            + "</script></body>",
            1,
        )
    if live:
        page = page.replace("const LIVE=false;", "const LIVE=true;", 1)
        page = page.replace(
            "fennel:'FENNEL · capacity constrained'",
            "fennel:'FENNEL · capacity constrained',teacher:'LDG / stratified teacher',teacher_only:'Imitation only',fair_swap:'Fair swaps',metis_multi:'METIS · multi-constraint',gap_style:'GNN · normalized cut',stratified_ldg:'Stratified LDG'",
        )
        page = page.replace(
            "LIVE&&method==='learned'?val('teacher'):0",
            "LIVE&&['learned','teacher','teacher_only','fair_swap'].includes(method)?val('teacher'):0",
        )
        page = page.replace(
            "!LIVE||m!=='learned'",
            "!LIVE||!['learned','teacher','teacher_only','fair_swap'].includes(m)",
        )
    if record:
        payload = json.dumps(record, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        page = page.replace(
            "<body>",
            '<body><script type="application/json" id="embedded">'
            + payload
            + "</script>",
            1,
        )
    return page


def read_record(source):
    source = Path(source)
    if source.is_dir():
        source = source / "events.ndjson"
    if source.stat().st_size > 160_000_000:
        raise ValueError("full replay exceeds the viewer limit")
    with source.open() as f:
        meta = json.loads(next(f))
        frames = [json.loads(line) for line in f]
    if (
        "graph" not in meta
        or not frames
        or not frames[-1].get("done")
        or any("mask" not in f for f in frames)
    ):
        raise ValueError("a completed --trace full run is required for replay")
    return dict(meta=meta, frames=frames)


def replay(source, dest):
    Path(dest).write_text(html(False, read_record(source)))


def browser_request(data, device, out):
    classifier_fields = ("backbone", "gnn_hidden", "gnn_layers", "dropout", "weight_decay")
    mixing_fields = ("mixing_target", "mixing_metric", "mixing_attribute", "min_part_mixing")
    allowed = {
        "task",
        "graph",
        "method",
        "seed",
        "epochs",
        "weights",
        "lr",
        "temperature",
        "device",
        "B",
        "K",
        "gamma",
        "kNN",
        "teacher_steps",
        "sparse_policy",
        *classifier_fields,
        *mixing_fields,
    }
    if not isinstance(data, dict) or data.keys() - allowed:
        raise ValueError("invalid browser fields")
    task = data["task"]
    cora_splits = ("cora", "cora-tunedgnn")
    if task not in WEIGHTS or data["graph"] not in (*BUILTINS, *cora_splits):
        raise ValueError("unsupported lab dataset or task")
    if "sparse_policy" in data and (task != "sparse" or data["method"] != "learned"):
        raise ValueError("sparse_policy applies only to learned sparsification")
    if any(k in data for k in classifier_fields) and task != "sparse":
        raise ValueError("classifier settings require sparsification")
    for key, maximum in (("gnn_hidden", 1024), ("gnn_layers", 8)):
        if key in data and (type(data[key]) is not int or not 1 <= data[key] <= maximum):
            raise ValueError(f"lab {key} must be an integer from 1 to {maximum}")
    if data["method"] not in (
        set(SPARSE) - {"frozen"}
        if task == "sparse"
        else set(PARTITION) - {"frozen_transfer"}
    ):
        raise ValueError("unsupported lab method")
    if not 1 <= data["epochs"] <= 500 or not 0 <= data.get("teacher_steps", 0) <= 200:
        raise ValueError("lab limits are 500 epochs and 200 teacher attempts")
    if "K" in data and (
        type(data["K"]) is not int or not 2 <= data["K"] <= MAX_LAB_PARTS
    ):
        raise ValueError(f"number of parts must be an integer from 2 to {MAX_LAB_PARTS}")
    values = {
        k: data[k]
        for k in (
            "task",
            "method",
            "graph",
            "seed",
            "epochs",
            "lr",
            "temperature",
            "gamma",
            "teacher_steps",
            "sparse_policy",
            *classifier_fields,
            *mixing_fields,
        )
        if k in data
    }
    for k, v in data["weights"].items():
        if k not in WEIGHTS[task] or type(v) not in (float, int) or not 0 <= v <= 10:
            raise ValueError("invalid loss weight")
        values["w_" + k] = v
    for k, dst in (("B", "edges"), ("K", "parts"), ("kNN", "knn_k")):
        if k in data:
            values[dst] = data[k]
    return resolve(
        dict(
            **values,
            trace="full",
            frame_every=(data["epochs"] + 49) // 50 if data["graph"] in cora_splits and task == "sparse" else 1,
            device=device,
            out=str(Path(out) / uuid.uuid4().hex) if out else None,
        )
    )


def serve(port, device, out):
    gate = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            content_type = "application/json"
            if path in ("/", "/index.html"):
                content_type = "text/html; charset=utf-8"
                body = html(True).encode()
            elif path in ("/demo", "/demo/"):
                content_type = "text/html; charset=utf-8"
                body = (ROOT / "visual/FairSparsePart.html").read_bytes()
            elif path == "/health":
                body = json.dumps(
                    {"ready": True, "busy": gate.locked(), "device": device}
                ).encode()
            elif path == "/catalog":
                body = json.dumps(catalog_records(), allow_nan=False).encode()
            elif path.startswith("/catalog/"):
                try:
                    body = json.dumps(
                        public_record(path.rsplit("/", 1)[-1]),
                        allow_nan=False,
                        separators=(",", ":"),
                    ).encode()
                except (KeyError, OSError, ValueError):
                    self.send_error(404, "Verified public replay unavailable")
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host", "").split(":")[0] not in (
                "127.0.0.1",
                "localhost",
            ) or (origin and urlsplit(origin).netloc != self.headers["Host"]):
                self.send_error(403)
                return
            if self.path not in ("/run", "/layout") or self.headers.get_content_type() != "application/json":
                self.send_error(400)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                max_bytes = 1_000_000 if self.path == "/layout" else 8192
                if not 0 < size <= max_bytes:
                    raise ValueError("invalid request size")
                data = json.loads(self.rfile.read(size))
                if self.path == "/layout":
                    self.layout_response(200, layout_request(data))
                    return
                cfg = browser_request(data, device, out)
            except (KeyError, ValueError, TypeError, OSError) as ex:
                if self.path == "/layout":
                    self.layout_response(400, {"error": str(ex)})
                    return
                self.send_error(400, str(ex))
                return
            if not gate.acquire(blocking=False):
                self.send_error(409, "A run is already active")
                return

            def publish(obj):
                self.wfile.write((json.dumps(obj, allow_nan=False) + "\n").encode())
                self.wfile.flush()

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                execute(cfg, publish)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as ex:
                publish({"kind": "error", "message": str(ex)})
            finally:
                gate.release()

        def layout_response(self, status, value):
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"FairSparsePart lab on http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()
