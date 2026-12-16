const assert = require('node:assert/strict');
const controls = {}, colors = ['#286ba2', '#de8432'];
const $ = id => controls[id] ??= {checked: true};
function drawGraph() {}
class Path2D {
  segments = [];
  moveTo(x, y) { this.start = [x, y]; }
  lineTo(x, y) {
    this.segments.push([...this.start, x, y]);
    this.start = [x, y];
  }
  closePath() {}
}
// BEGIN ASSERTIONS
const {draw, enabled} = partitionBoundaries;
const points = [{id: 8, x: 40, y: 60}, {id: 3, x: 60, y: 60}, {id: 5, x: 200, y: 60}];
const view = {ids: points.map(p => p.id), xy: points.map(p => [p.x, p.y])};
const part = Array(9).fill(0);
const frame = {part};
assert.equal(enabled(false, frame, false), false);
assert.equal($('partition-boundaries-label').hidden, true);
assert.equal(enabled(true, null, false), false);
assert.equal(enabled(true, frame, true), false);
assert.equal(enabled(true, frame, false), true);
$('partition-boundaries').checked = false;
assert.equal(enabled(true, frame, false), false);
$('partition-boundaries').checked = true;

let builds = 0;
const cells = partitionCells;
partitionCells = (...args) => { builds++; return cells(...args); };
const fills = [], strokes = [];
const pen = {
  save() {}, restore() {}, clip() {},
  fill(path) { fills.push(this.fillStyle); },
  stroke(path) { strokes.push(...path.segments); },
};
const shared = ([x1, y1, x2, y2]) => x1 === 50 && x2 === 50 && y1 !== y2;
draw(pen, points, view, 240, 120, part);
assert.equal(strokes.some(shared), false, 'no seam inside the part');
assert.ok(strokes.every(([x]) => x <= 80 || x >= 180), 'distant island stays separate');
assert.deepEqual(fills, ['#286ba21a']);

// Only the part assignment at original node ID 3 changes in the next epoch.
part[3] = 1;
draw(pen, points, view, 240, 120, part);
assert.equal(builds, 1);
assert.ok(strokes.some(shared), 'the new boundary follows the perpendicular bisector');
assert.deepEqual(fills.slice(1), ['#286ba21a', '#de84321a']);
draw(pen, points, view, 240, 150, part);
draw(pen, points, {...view, xy: view.xy.slice()}, 240, 150, part);
assert.equal(builds, 3, 'resize and layout changes invalidate the geometry');
assert.deepEqual(cells([], 240, 120), []);
const corner = cells([{id: 4, x: 15, y: 20}], 50, 50)[0];
assert.ok(corner.vertices.length > 2);
assert.ok(corner.vertices.every(v => v.neighbor === null &&
  v.x >= 1.99 && v.x <= 48.01 && v.y >= 1.99 && v.y <= 48.01));
