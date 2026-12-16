// Cut a convex polygon along a line, retaining the nonpositive side. Each
// vertex records which neighbor lies across its incoming edge, if any.
function clipCell(vertices, side, neighbor = null) {
  if (!vertices.length) return vertices;
  const clipped = [];
  let a = vertices.at(-1), da = side(a);
  for (const b of vertices) {
    const db = side(b);
    if ((da <= 0) !== (db <= 0)) {
      const t = da / (da - db);
      clipped.push({x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y),
        neighbor: da <= 0 ? b.neighbor : neighbor});
    }
    if (db <= 0) clipped.push(b);
    a = b;
    da = db;
  }
  return clipped;
}

// A visible node owns only the nearby area closer to it than to any other
// visible node. Clipping the disks keeps distant islands of a part separate.
function partitionCells(points, w, h) {
  if (!points.length) return [];
  const spacing = points.map(p => {
    let nearest = Infinity;
    for (const q of points) {
      const d2 = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
      if (d2 > 0) nearest = Math.min(nearest, d2);
    }
    return Math.sqrt(nearest);
  }).sort((a, b) => a - b);
  const radius = Math.max(points.length > 160 ? 9 : 17,
    Math.min(40, spacing[Math.floor(spacing.length / 2)]));
  const disk = Array.from({length: 40}, (_, i) => {
    const angle = 2 * Math.PI * i / 40;
    return [radius * Math.cos(angle), radius * Math.sin(angle)];
  });

  return points.map(p => {
    let vertices = disk.map(([x, y]) => ({x: p.x + x, y: p.y + y, neighbor: null}));
    // Close contours just inside the canvas without moving the graph.
    if (p.x - radius < 2) vertices = clipCell(vertices, v => 2 - v.x);
    if (p.y - radius < 2) vertices = clipCell(vertices, v => 2 - v.y);
    if (p.x + radius > w - 2) vertices = clipCell(vertices, v => v.x - w + 2);
    if (p.y + radius > h - 2) vertices = clipCell(vertices, v => v.y - h + 2);
    for (const q of points) {
      if (p === q) continue;
      const dx = q.x - p.x, dy = q.y - p.y, d2 = dx * dx + dy * dy;
      if (d2 >= 4 * radius * radius) continue;
      if (d2 === 0) {
        if (q.id < p.id) return {id: p.id, vertices: []};
        continue;
      }
      // Clip to p's side of the perpendicular bisector of p and q.
      vertices = clipCell(vertices, v => (v.x - p.x) * dx + (v.y - p.y) * dy - d2 / 2, q.id);
    }
    return {id: p.id, vertices};
  });
}

const partitionBoundaries = (() => {
  let cache;
  const toggle = $('partition-boundaries');
  toggle.onchange = drawGraph;

  function enabled(isPartition, frame, original) {
    $('partition-boundaries-label').hidden = !isPartition;
    toggle.disabled = original || !Array.isArray(frame?.part);
    return isPartition && toggle.checked && !toggle.disabled;
  }

  function draw(pen, points, view, w, h, part) {
    // Only the owners change between epochs. Keep one set of screen-space
    // cells until the visible sample, its positions or the canvas changes.
    if (!cache || cache.xy !== view.xy || cache.ids !== view.ids || cache.w !== w || cache.h !== h) {
      cache = {xy: view.xy, ids: view.ids, w, h, cells: partitionCells(points, w, h)};
    }
    const regions = new Map();
    for (const {id, vertices} of cache.cells) {
      const owner = part[id];
      if (!vertices.length || !Number.isInteger(owner) || owner < 0) continue;
      if (!regions.has(owner)) regions.set(owner, {fill: new Path2D(), border: new Path2D()});
      const {fill, border} = regions.get(owner);
      const start = vertices.at(-1);
      fill.moveTo(start.x, start.y);
      border.moveTo(start.x, start.y);
      for (const v of vertices) {
        fill.lineTo(v.x, v.y);
        // Omit shared edges within this part, including on a sampled graph.
        if (v.neighbor === null || part[v.neighbor] !== owner) {
          border.lineTo(v.x, v.y);
        } else {
          border.moveTo(v.x, v.y);
        }
      }
      fill.closePath();
    }
    for (const [owner, {fill, border}] of regions) {
      const color = colors[owner % colors.length];
      pen.save();
      pen.fillStyle = color + '1a';
      pen.fill(fill);
      // Keep each stroke on its own side of a shared boundary.
      pen.clip(fill);
      pen.strokeStyle = color + '99';
      pen.lineWidth = 2.4;
      pen.lineCap = 'round';
      pen.lineJoin = 'round';
      pen.stroke(border);
      pen.restore();
    }
  }
  return {enabled, draw};
})();
