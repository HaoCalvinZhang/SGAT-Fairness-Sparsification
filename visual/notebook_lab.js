(() => {
  const initial = JSON.parse($('notebook-settings').textContent);
  const device = document.createElement('select');
  device.id = 'notebook-device';
  const gpu = new Option('GPU (CUDA)', 'cuda');
  gpu.disabled = initial.device === 'cpu';
  device.add(gpu);
  device.add(new Option('CPU', 'cpu'));
  device.value = initial.device;
  const label = el('label', 'Device');
  label.className = 'field';
  label.dataset.notebook = '';
  label.append(device);
  $('method').parentNode.after(label);
  const folder = el('p', '');
  folder.dataset.notebook = '';
  $('blurb').after(folder);

  $('graph').value = initial.graph;
  $('seed').value = initial.seed;
  const seeded = new Set();
  function configureTask(name) {
    mode(name);
    const options = initial.settings[name] || {};
    if ($('graph').value === initial.graph && !seeded.has(name)) {
      labBackbone.seed(options, initial.epochs);
      seeded.add(name);
    }
    const fields = {method: 'method', parts: 'parts', teacher_steps: 'teacher', sparse_policy: 'sparsePolicy',
                    mixing_target:'mixing_target', mixing_metric:'mixing_metric',
                    mixing_attribute:'mixing_attribute', min_part_mixing:'min_part_mixing'};
    for (const [key, value] of Object.entries(options)) {
      if (key === 'budget') $('budget').value = Math.round(100 * value);
      else if (key.startsWith('w_') && $(key)) {
        $(key).value = value;
        $(key).oninput?.();
      } else if (fields[key]) $(fields[key]).value = value;
    }
    change();
  }
  for (const name of ['sparse', 'partition']) $(name).onclick = () => configureTask(name);
  configureTask('sparse');

  // Let the host notebook own the download URL. A sandboxed output has an
  // opaque origin, and portal browsers can discard downloads created there.
  window.downloadInNotebook = (file, name) => {
    parent.postMessage({type: 'fair-lab-download', file, name}, '*');
  };

  // Feed the kernel's events into the same graph, metrics and replay functions
  // as the HTTP lab. The transferred port belongs to just this experiment.
  window.runInNotebook = async (config) => {
    config.device = device.value;
    const {port1, port2} = new MessageChannel();
    abort = new AbortController();
    const signal = abort.signal;
    let finished = false;
    const reader = new ReadableStream({
      start(controller) {
        signal.addEventListener('abort', () => controller.error(Error('Playback stopped.')), {once: true});
        port1.onmessage = ({data}) => {
          if (signal.aborted) return;
          if (data.event) controller.enqueue(data.event);
          else if (data.error !== undefined) controller.error(Error(data.error));
          else {
            folder.textContent = 'Last saved run · ' + data.run_dir;
            controller.close();
          }
        };
      },
    }).getReader();
    try {
      parent.postMessage({type: 'fair-lab-run', config}, '*', [port2]);
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        if (value.kind === 'start') start(value);
        else {
          await push(value);
          finished = value.done;
        }
      }
      if (!finished) throw Error('The kernel did not send a final frame.');
    } finally {
      port1.close();
      reader.releaseLock();
    }
  };
})();
