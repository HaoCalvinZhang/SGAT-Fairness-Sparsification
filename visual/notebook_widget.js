// Connect each sandboxed lab view to its own Jupyter widget model.
export default {
  render({ model, el }) {
    const frame = document.createElement('iframe');
    frame.title = 'FairSparsePart interactive graph lab';
    frame.setAttribute('sandbox', 'allow-scripts allow-downloads');
    frame.style.cssText = 'display:block;width:100%;height:850px;border:0';
    const ports = new Map();

    function request(event) {
      if (event.source !== frame.contentWindow || event.data?.type !== 'fair-lab-run') return;
      const [port] = event.ports;
      if (!port) return;
      const id = crypto.randomUUID();
      ports.set(id, port);
      model.send({ id, config: event.data.config });
    }

    function reply(message) {
      const port = ports.get(message.id);
      if (!port) return;
      port.postMessage(message);
      if (!message.event) {
        port.close();
        ports.delete(message.id);
      }
    }

    window.addEventListener('message', request);
    model.on('msg:custom', reply);
    frame.srcdoc = model.get('page');
    el.append(frame);
    return () => {
      window.removeEventListener('message', request);
      model.off('msg:custom', reply);
      for (const port of ports.values()) port.close();
      frame.remove();
    };
  },
};
