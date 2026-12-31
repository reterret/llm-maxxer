// Neural ring: model logos orbit the engine while signals travel inward.
(() => {
  const box = document.querySelector('.orbit');
  const canvas = box.querySelector('canvas');
  const chips = [...box.querySelectorAll('.ring li')];
  const ctx = canvas.getContext('2d');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const TAU = Math.PI * 2;
  const COLORS = ['#fab368', '#7aaff5', '#b59dff', '#7aaff5', '#54d6b6', '#76b900', '#5e7cff'];

  // Neurons sit on three shells; each links to its nearest neighbours.
  const nodes = [];
  [[0.22, 9], [0.4, 16], [0.56, 24]].forEach(([radius, count], shell) => {
    for (let i = 0; i < count; i++) {
      const a = (i / count) * TAU + shell * 0.7;
      nodes.push({ a, r: radius + Math.sin(i * 7.3 + shell) * 0.035, phase: i * 1.9 + shell, shell, x: 0, y: 0 });
    }
  });
  const edges = [];
  const seen = new Set();
  const at = n => [Math.cos(n.a) * n.r, Math.sin(n.a) * n.r];
  nodes.forEach((n, i) => {
    const [x, y] = at(n);
    nodes.map((m, j) => [Math.hypot(at(m)[0] - x, at(m)[1] - y), j])
      .filter(([, j]) => j !== i).sort((p, q) => p[0] - q[0]).slice(0, 3)
      .forEach(([, j]) => {
        const key = Math.min(i, j) + '-' + Math.max(i, j);
        if (!seen.has(key)) { seen.add(key); edges.push([i, j]); }
      });
  });

  let size = 0;
  let frame = 0;
  let visible = true;

  function resize() {
    size = box.clientWidth;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = canvas.height = Math.round(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw(performance.now());
  }

  function dot(x, y, radius, color, glow) {
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = glow;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, TAU);
    ctx.fill();
    ctx.shadowBlur = 0;
  }

  function draw(now) {
    const t = still.matches ? 0 : now / 1000;
    const c = size / 2;
    ctx.clearRect(0, 0, size, size);

    // Two dashed rings turning against each other.
    [[0.78, 1, '#b59dff44', [2, 10]], [0.66, -1.6, '#54d6b644', [26, 14]]].forEach(([r, speed, color, dash]) => {
      ctx.save();
      ctx.translate(c, c);
      ctx.rotate(t * 0.08 * speed);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.arc(0, 0, r * c, 0, TAU);
      ctx.stroke();
      ctx.restore();
    });

    for (const n of nodes) {
      const a = n.a + t * 0.05 * (n.shell % 2 ? -1 : 1);
      const r = (n.r + Math.sin(t * 0.9 + n.phase) * 0.018) * c;
      n.x = c + Math.cos(a) * r;
      n.y = c + Math.sin(a) * r;
    }

    ctx.lineWidth = 1;
    edges.forEach(([i, j], k) => {
      const a = nodes[i];
      const b = nodes[j];
      // Neighbours drift apart as shells counter-rotate; fade the long links out.
      const fade = 1 - Math.hypot(a.x - b.x, a.y - b.y) / (c * 0.42);
      if (fade <= 0) return;
      ctx.strokeStyle = `rgba(122, 175, 245, ${0.45 * fade})`;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      if (k % 4 === 0) {
        const p = (t * 0.55 + k * 0.137) % 1;
        dot(a.x + (b.x - a.x) * p, a.y + (b.y - a.y) * p, 1.8, COLORS[k % COLORS.length], 8);
      }
    });
    nodes.forEach((n, i) => {
      const beat = (Math.sin(t * 2.2 + n.phase * 2) + 1) / 2;
      dot(n.x, n.y, 1.6 + beat * 1.6, i % 3 ? '#a9c8f7' : '#54d6b6', 4 + beat * 10);
    });

    // Logos, each with a spoke carrying signals to the core.
    chips.forEach((chip, i) => {
      const a = (i / chips.length) * TAU - Math.PI / 2 + t * 0.12;
      const x = c + Math.cos(a) * c * 0.78;
      const y = c + Math.sin(a) * c * 0.78;
      chip.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      const color = COLORS[i % COLORS.length];
      const line = ctx.createLinearGradient(x, y, c, c);
      line.addColorStop(0, color + 'cc');
      line.addColorStop(1, color + '11');
      ctx.strokeStyle = line;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(c, c);
      ctx.stroke();
      for (let s = 0; s < 3; s++) {
        const p = (t * 0.45 + s / 3 + i * 0.21) % 1;
        dot(x + (c - x) * p, y + (c - y) * p, 3 - p * 1.6, color, 12);
      }
    });
  }

  function loop(now) {
    draw(now);
    frame = visible && !still.matches ? requestAnimationFrame(loop) : 0;
  }
  const start = () => { if (!frame) frame = requestAnimationFrame(loop); };

  new ResizeObserver(resize).observe(box);
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) start(); }).observe(box);
  still.addEventListener('change', start);
  resize();
  box.classList.add('ready');
  start();
})();
