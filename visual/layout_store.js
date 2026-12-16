// Match the Python store without changing the edge order used by frame masks.
function layoutTopology(graph) {
  const pairs = graph.edges.map(([u,v])=>u<v?[u,v]:[v,u]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  return JSON.stringify([graph.n, pairs]);
}

// The notebook and HTTP lab share per-user scratch storage. A standalone
// file stores its own layout preference in this browser's local storage.
window.graphLayoutStore = async function(action, graph, layout) {
  const preview = ['cora','cora-tunedgnn'].includes(graph.id) && !graph.edges.length && graph.m > 0;
  const topology = preview ? {id:graph.id, preview:true} : {n:graph.n, edges:graph.edges};
  const request = {action, graph:topology, layout};
  if (LIVE && document.querySelector('meta[name="fair-lab-kernel"]')) {
    const {port1, port2} = new MessageChannel();
    let timeout;
    try {
      return await new Promise((resolve, reject) => {
        timeout = setTimeout(() => reject(Error('No reply from the notebook kernel. Check its status and retry.')), 90000);
        port1.onmessage = ({data}) => data.error ? reject(Error(data.error)) : resolve(data.result);
        parent.postMessage({type:'fair-lab-layout', request}, '*', [port2]);
      });
    } finally {
      clearTimeout(timeout);
      port1.close();
    }
  }
  if (LIVE) {
    const response = await fetch('layout', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(request),
    });
    const data = await response.json();
    if (!response.ok) throw Error(data.error || 'Unable to access the saved layout.');
    return data;
  }
  const canonical = layoutTopology(graph);
  let key = canonical;
  if (globalThis.crypto?.subtle) {
    const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical));
    key = Array.from(new Uint8Array(bytes), b=>b.toString(16).padStart(2,'0')).join('');
  }
  key = 'FairSparsePart.layout.' + key;
  if (action === 'save') localStorage.setItem(key, JSON.stringify(layout));
  // A reset takes precedence over an embedded replay's portable coordinates
  // when the file is reopened. An absent preference can use its snapshot.
  if (action === 'reset') localStorage.setItem(key, 'null');
  const stored = localStorage.getItem(key);
  return {layout:JSON.parse(stored), allowSnapshot:stored === null};
};
