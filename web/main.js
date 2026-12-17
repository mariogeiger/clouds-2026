// main.js: puts clouds 2026 on the page: the canvas, the pointer, the controls, the frame loop.
import init, { Clouds } from './clouds.js';

const canvas = document.getElementById('view');
const status = document.getElementById('status');
const stats = document.getElementById('stats');
const query = new URLSearchParams(location.search);

// What this device was found to carry, remembered for its next visits: the pixels drawn and,
// unless the URL sets the grid, the grid's edge.
const remembered = { pixels: 'clouds-2026 pixels', edge: 'clouds-2026 edge' };
const PIXELS_MAX = 3.2e6, PIXELS_MIN = 0.25e6;
let pixels = Math.min(PIXELS_MAX, Math.max(PIXELS_MIN, +localStorage.getItem(remembered.pixels) || PIXELS_MAX));

// The grid's edge: the URL's, if it sets one (0: the most the GPU holds); else the one this
// device was found to step fast enough; else, at first, 128 on a touch screen, a phone's or a
// tablet's GPU, and the most the GPU holds elsewhere.
const automatic = !query.has('n');
function edge() {
  if (!automatic) return +query.get('n');
  return +localStorage.getItem(remembered.edge) || (matchMedia('(pointer: coarse)').matches ? 128 : 0);
}

// Draw at the screen's resolution, but not beyond `pixels`.
function fit(clouds) {
  const dpr = window.devicePixelRatio || 1;
  let w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  const scale = Math.min(1, Math.sqrt(pixels / (w * h)));
  w = Math.max(1, Math.round(w * scale));
  h = Math.max(1, Math.round(h * scale));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    if (clouds) clouds.resize(w, h);
  }
}

function pointer(clouds) {
  const down = new Map();
  let pinch = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    down.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey });
  });
  const lift = e => { down.delete(e.pointerId); pinch = null; };
  canvas.addEventListener('pointerup', lift);
  canvas.addEventListener('pointercancel', lift);
  canvas.addEventListener('pointermove', e => {
    const p = down.get(e.pointerId);
    if (!p) return;
    const dx = (e.clientX - p.x) / canvas.clientHeight, dy = (e.clientY - p.y) / canvas.clientHeight;
    p.x = e.clientX; p.y = e.clientY;
    if (down.size === 2) {
      const [a, b] = [...down.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch) clouds.zoom(pinch / d);
      pinch = d;
      clouds.pan(dx / 2, dy / 2);
    } else if (p.button === 2 || p.shift) {
      clouds.pan(dx, dy);
    } else {
      clouds.orbit(dx, dy);
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    clouds.zoom(Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.0015)));
  }, { passive: false });
}

// Frames come at the display's rate while the GPU keeps up. While they come slower than 25 a
// second, below the 30 a phone saving its battery allows, draw fewer pixels, down to
// PIXELS_MIN; faster than 50, more again.
function pace(fps) {
  const drawn = canvas.width * canvas.height;
  if (fps < 25 && drawn > PIXELS_MIN * 1.05) pixels = Math.max(PIXELS_MIN, drawn * 0.7);
  else if (fps > 50 && pixels < PIXELS_MAX && drawn >= pixels * 0.95) pixels = Math.min(PIXELS_MAX, drawn * 1.25);
  else return;
  localStorage.setItem(remembered.pixels, Math.round(pixels));
}

// A frame's steps leave most of a 60 Hz frame to drawing: they get 10 ms.
const STEP_BUDGET = 10;
const EDGES = [300, 256, 200, 160, 128, 100, 80, 64];

// What a frame's steps cost on this GPU (ms), timed with nothing drawn: the median of five
// frames, after two that warm up.
async function stepCost(clouds) {
  await clouds.advance(2);
  const times = [];
  for (let i = 0; i < 5; i++) {
    const start = performance.now();
    await clouds.advance(1);
    times.push(performance.now() - start);
  }
  return times.sort((a, b) => a - b)[2];
}

// The edge an automatic grid should have, from the cost of the built one's steps: the largest
// whose steps fit STEP_BUDGET, a step costing as its cells, edge³. The built edge stays while
// it costs at most a quarter beyond the budget, and the grid does not grow past what the GPU
// holds: the built edge if it is smaller than the one asked for.
function settle(asked, built, cost) {
  const held = asked === 0 || asked > built ? built : Infinity;
  const fits = EDGES.find(e => e <= held && cost * (e / built) ** 3 <= STEP_BUDGET) ?? EDGES.at(-1);
  return fits < built && cost <= 1.25 * STEP_BUDGET ? built : fits;
}

function hours(h) {
  const m = Math.floor((h % 1) * 60);
  return `${Math.floor(h)}:${String(m).padStart(2, '0')}`;
}

function controls(clouds) {
  const s = JSON.parse(clouds.status());
  const show = {
    humidity: v => `${Math.round(v * 100)} %`,
    wind: v => `${v} m/s`,
    temperature: v => `${(+v).toFixed(1)} °C at sea level`,
  };
  for (const key of ['humidity', 'wind', 'temperature']) {
    const input = document.getElementById(key), out = document.getElementById(key + '-out');
    input.value = s[key];
    out.textContent = show[key](input.value);
    input.addEventListener('input', () => { out.textContent = show[key](input.value); clouds.set(key, +input.value); });
  }
  const clock = document.getElementById('clock');
  clock.addEventListener('input', () => clouds.set('hour', +clock.value));
  clock.dataset.held = '';
  clock.addEventListener('pointerdown', () => { clock.dataset.held = '1'; });
  clock.addEventListener('pointerup', () => { clock.dataset.held = ''; });
  document.getElementById('speed').addEventListener('change', e => clouds.set('speed', +e.target.value));
  document.getElementById('restart').addEventListener('click', () => clouds.restart());
  for (const b of document.querySelectorAll('[data-view]')) b.addEventListener('click', () => clouds.view(b.dataset.view));
  const reload = (key, value) => { query.set(key, value); location.search = query.toString(); };
  const windFrom = document.getElementById('wind-from'), grid = document.getElementById('grid');
  windFrom.value = String(s.wind_from);
  grid.value = automatic ? '' : query.get('n');
  windFrom.addEventListener('change', () => reload('wind', windFrom.value));
  grid.addEventListener('change', () => {
    if (grid.value) return reload('n', grid.value);
    localStorage.removeItem(remembered.edge);
    query.delete('n');
    location.search = query.toString();
  });
}

// The panel folds to its button; it starts folded where the screen is small.
function fold() {
  const panel = document.getElementById('panel'), button = document.getElementById('fold');
  const set = folded => {
    panel.classList.toggle('folded', folded);
    button.textContent = folded ? 'Controls' : 'Hide controls';
    button.setAttribute('aria-expanded', String(!folded));
  };
  button.addEventListener('click', () => set(!panel.classList.contains('folded')));
  set(matchMedia('(max-width: 700px), (max-height: 500px)').matches);
}

function report(clouds, rate) {
  const s = JSON.parse(clouds.status());
  const clock = document.getElementById('clock');
  if (!clock.dataset.held) clock.value = s.clock;
  document.getElementById('clock-out').textContent = hours(s.clock);
  const cells = s.cells.toLocaleString('en-US');
  const times = s.cells / 27000;
  const minutes = s.time / 60;
  stats.textContent = `${s.edge}³ = ${cells} cells of ${s.d.toFixed(0)} m` +
    (s.edge === 30 ? ' (as in 2013)' : `, ${times >= 100 ? Math.round(times) : times.toFixed(1)} × 2013`) +
    ` · ${minutes < 60 ? minutes.toFixed(0) + ' min' : (minutes / 60).toFixed(1) + ' h'} simulated` +
    ` · ${rate.toFixed(0)} steps/s of ${s.dt.toFixed(1)} s`;
}

async function main() {
  if (!navigator.gpu) {
    status.textContent = 'clouds 2026 runs on WebGPU, which this browser does not offer. Chrome or Edge 113+, Safari 26+ or Firefox 141+ have it.';
    return;
  }
  status.textContent = 'Building the Matterhorn and the air above it…';
  fold();
  await init();
  fit(null);
  let clouds;
  try {
    clouds = await Clouds.create(canvas, edge(), +(query.get('wind') || 270));
  } catch (e) {
    status.textContent = `WebGPU failed: ${e.message || e}`;
    console.error(e);
    return;
  }
  if (automatic) {
    status.textContent = 'Timing the simulation on your GPU…';
    const asked = edge(), built = JSON.parse(clouds.status()).edge;
    const cost = await stepCost(clouds);
    const wanted = settle(asked, built, cost);
    console.info(`clouds 2026: a frame's steps on ${built}³ take ${cost.toFixed(1)} ms; ${wanted}³ fits ${STEP_BUDGET} ms`);
    localStorage.setItem(remembered.edge, wanted);
    // one rebuild at most in a row, lest timings that disagree make the page reload forever
    if (wanted !== built && sessionStorage.getItem(remembered.edge) !== String(built)) {
      sessionStorage.setItem(remembered.edge, String(wanted));
      status.textContent = `Rebuilding for your GPU: ${wanted}³ cells…`;
      location.reload();
      return;
    }
    sessionStorage.removeItem(remembered.edge);
  }
  status.remove();
  pointer(clouds);
  controls(clouds);
  window.addEventListener('resize', () => fit(clouds));
  const start = performance.now();
  let last = start, steps = JSON.parse(clouds.status()).steps, frames = 0, rate = 0;
  const tick = () => {
    fit(clouds);
    clouds.frame();
    frames += 1;
    const now = performance.now();
    if (now - last > 1000) {
      const s = JSON.parse(clouds.status());
      rate = (s.steps - steps) / ((now - last) / 1000);
      // the first 2 s compile and warm up; a hidden page draws no frames
      if (now - start > 2000 && document.visibilityState === 'visible') pace(frames / ((now - last) / 1000));
      steps = s.steps;
      frames = 0;
      last = now;
      report(clouds, rate);
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main();
