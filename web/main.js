// main.js: puts clouds 2026 on the page: the canvas, the pointer, the controls, the frame loop.
import init, { Clouds } from './clouds.js';

const canvas = document.getElementById('view');
const status = document.getElementById('status');
const stats = document.getElementById('stats');
const query = new URLSearchParams(location.search);

// Draw at the screen's resolution, but not beyond about 3 million pixels.
function fit(clouds) {
  const dpr = window.devicePixelRatio || 1;
  let w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  const scale = Math.min(1, Math.sqrt(3.2e6 / (w * h)));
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
  grid.value = query.get('n') || '0';
  windFrom.addEventListener('change', () => reload('wind', windFrom.value));
  grid.addEventListener('change', () => reload('n', grid.value));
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
  status.textContent = 'Building the Matterhorn and 27 million cells of air…';
  await init();
  fit(null);
  let clouds;
  try {
    clouds = await Clouds.create(canvas, +(query.get('n') || 0), +(query.get('wind') || 270));
  } catch (e) {
    status.textContent = `WebGPU failed: ${e.message || e}`;
    console.error(e);
    return;
  }
  status.remove();
  pointer(clouds);
  controls(clouds);
  window.addEventListener('resize', () => fit(clouds));
  let last = performance.now(), steps = JSON.parse(clouds.status()).steps, rate = 0;
  const tick = () => {
    fit(clouds);
    clouds.frame();
    const now = performance.now();
    if (now - last > 500) {
      const s = JSON.parse(clouds.status());
      rate = (s.steps - steps) / ((now - last) / 1000);
      steps = s.steps;
      last = now;
      report(clouds, rate);
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main();
