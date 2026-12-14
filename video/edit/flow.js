// Advect fine tracers in The Well's measured periodic, two-dimensional velocity field.
// The time samples are 0.25 simulation seconds apart on a domain of length 10.
function coverFlow(bytes) {
  const field = new Float32Array(Uint8Array.from(atob(bytes), ch => ch.charCodeAt(0)).buffer);
  const canvas = document.createElement('canvas');
  canvas.width = 720;
  canvas.height = 1080;
  document.querySelector('.slide').append(canvas);
  const pen = canvas.getContext('2d', { alpha: false });
  const grid = 128, plane = grid * grid * 2;
  const dt = 0.25 / 12;
  const paper = '#0a3333';
  pen.fillStyle = paper;
  pen.fillRect(0, 0, 720, 1080);
  pen.lineCap = 'round';
  let seed = 4529;
  const random = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296;
  // Super-sample the periodic box and frame the central two thirds.
  const points = Array.from({length: 11500}, () => [random(), random(), random() * 50]);
  function component(base, i, j, u, v) {
    const a = base + 2 * (i * grid + j), b = base + 2 * ((i + 1 & 127) * grid + j);
    const step = j === 127 ? -254 : 2;
    return (1-u)*((1-v)*field[a] + v*field[a+step]) + u*((1-v)*field[b] + v*field[b+step]);
  }
  let t = 0;
  return function advanceFlow() {
    const offset = Math.floor(t / 12) * plane, mix = t % 12 / 12;
    pen.fillStyle = 'rgba(10,51,51,.089)';
    pen.fillRect(0, 0, 720, 1080);
    for (let k = 0; k < points.length; k++) {
      const p = points[k], x = p[0], y = p[1];
      const i = x * grid | 0, j = y * grid | 0, u = x * grid - i, v = y * grid - j;
      const sample = c => (1-mix) * component(offset+c, i,j,u,v) + mix * component(offset+plane+c, i,j,u,v);
      const dx = sample(0) * dt / 10, dy = sample(1) * dt / 10;
      if (k % 240 === 0) {
        pen.beginPath();
        const bright = k % 1200 === 0;
        pen.strokeStyle = bright ? 'rgba(210,255,231,.75)' : 'rgba(88,209,186,.52)';
        pen.lineWidth = bright ? 1.65 : 1.1;
      }
      pen.moveTo(x*1080-180, (1-y)*1080);
      pen.lineTo((x+dx)*1080-180, (1-y-dy)*1080);
      if (k % 240 === 239 || k === points.length - 1) pen.stroke();
      p[0] = (x + dx + 1) % 1;
      p[1] = (y + dy + 1) % 1;
      if (++p[2] > 50) { p[0] = random(); p[1] = random(); p[2] = 0; }
    }
    t++;
  };
}
