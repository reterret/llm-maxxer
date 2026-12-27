// LLM Maxxer Landing Page — Interactive Desktop Preview, 3-Tier Simulator, Tabbed Terminal & Animations

const PREVIEW_RUNS = {
  m5nano148: {
    mode: 'FULL VRAM',
    modeClass: 'lime',
    title: 'Mistral 5 Nano 95B-A7B (pruned148)',
    msgMeta: '38.38 tok/s chat · RSS 273.4 MiB · NVMe 0.38 MiB',
    thinkTag: '[THINK]',
    thinkBody: 'The user asks for the capital of France. Paris is the capital city of France. Provide a clear, concise answer.',
    answer: 'The capital of France is <strong>Paris</strong>.',
    tps: '41.1',
    prefill: '42.8 tok/s',
    vram: '10,842 / 12,226 MiB',
    vramPct: 88.7,
    vramColor: 'var(--lime)',
    rssSide: '273 / 512 MiB',
    rssPct: 53.4,
    peak: '289.9 MiB',
    experts: '3,996 / 3,996',
    nvme: '0.38 MiB',
    spark: '0,34 22,26 44,18 66,14 88,16 110,12 132,14 154,11 180,12'
  },
  m5nano256: {
    mode: 'HYBRID SSD STREAM',
    modeClass: 'cyan',
    title: 'Mistral 5 Nano 95B-A7B (pruned256)',
    msgMeta: '15.19 tok/s · 90.7% hit · NVMe 1,097.8 MiB unbuffered',
    thinkTag: '[THINK]',
    thinkBody: 'Exceeds 12 GiB VRAM (13.50 GiB on disk). Hot experts remain in GDDR7 VramExpertPool while cold routed experts stream unbuffered off NVMe SSD inside the 512 MiB RAM ceiling.',
    answer: 'The capital of France is <strong>Paris</strong>.',
    tps: '15.2',
    prefill: '3.7 tok/s',
    vram: '10,913 / 12,226 MiB',
    vramPct: 89.3,
    vramColor: 'var(--cyan)',
    rssSide: '512 / 512 MiB',
    rssPct: 100,
    peak: '513.9 MiB',
    experts: '4,030 / 6,912 (90.7%)',
    nvme: '1,097.8 MiB',
    spark: '0,37 22,30 44,24 66,28 88,21 110,25 132,20 154,23 180,19'
  },
  muse: {
    mode: 'FULL VRAM + NVME EMBD',
    modeClass: 'cyan',
    title: 'Muse Glimmer 1.5 30B Uncensored (52L)',
    msgMeta: '42.11 tok/s raw (39.39 chat) · 239.8 MiB RSS · dp4a + CUDA Graphs',
    thinkTag: 'to=self',
    thinkBody: '52 dense layers with QK-norm, SWA 2048 + NoPE full layers, sigmoid attention gate, sandwich post-norms (eps=1e-8), and tanh logit softcapping (20.0).',
    answer: 'Rust is a systems programming language because it is designed to be fast and memory-efficient, compiled to native code for safe concurrency.',
    tps: '42.1',
    prefill: '43.9 tok/s',
    vram: '11,679 / 12,226 MiB',
    vramPct: 95.5,
    vramColor: 'var(--cyan)',
    rssSide: '240 / 512 MiB',
    rssPct: 46.8,
    peak: '239.8 MiB',
    experts: 'Dense 52L (CUDA Graph)',
    nvme: '0.34 MiB',
    spark: '0,35 22,28 44,24 66,22 88,20 110,21 132,18 154,19 180,18'
  },
  nanbeige: {
    mode: 'FULL VRAM',
    modeClass: 'lime',
    title: 'Nanbeige 4.3 3B Uncensored (Looped 2x)',
    msgMeta: '59.67 tok/s CLI (67.44 serve) · RSS 142.6 MiB · 44L',
    thinkTag: '<think>',
    thinkBody: 'Dense 22 physical layers looped 2x = 44 logical layers (Q4_K_M, 2.39 GiB). Fits entirely in RTX 5070 VRAM with over 8 GiB free.',
    answer: 'The capital of France is <strong>Paris</strong>.',
    tps: '67.4',
    prefill: '70.7 tok/s',
    vram: '3,848 / 12,226 MiB',
    vramPct: 31.5,
    vramColor: 'var(--lime)',
    rssSide: '143 / 512 MiB',
    rssPct: 27.9,
    peak: '146.2 MiB',
    experts: 'Dense (22×2 loops)',
    nvme: '0.42 MiB',
    spark: '0,28 22,18 44,12 66,9 88,10 110,8 132,9 154,7 180,8'
  }
};

const MODELS = {
  qwen4: {
    name: 'Qwen4 35B A3B Uncensored (UD-Q4_K_M + Engram)',
    trunkGb: 2.3,
    expertsGb: 18.7,
    engramGb: 11.5,
    note: '30/40 layers use constant-memory Gated DeltaNet; Engram PLE rows stream directly off NVMe with 0 bytes of RAM cache pollution.'
  },
  m5nano148: {
    name: 'Mistral 5 Nano 95B-A7B Unbound (pruned148, IQ2_XXS/Q2_K)',
    trunkGb: 1.72,
    expertsGb: 6.86,
    engramGb: 0.42,
    note: 'Fits 100% inside RTX 5070 12 GB VRAM! After preload: 0 SSD expert reads per token, pure GDDR7 throughput.'
  },
  m5nano256: {
    name: 'Mistral 5 Nano 95B-A7B Unbound (pruned256, IQ2_XXS/Q2_K)',
    trunkGb: 1.72,
    expertsGb: 11.86,
    engramGb: 0.42,
    note: 'Exceeds 12 GB VRAM: hot experts live in GDDR7 VramExpertPool while cold experts stream unbuffered off NVMe SSD inside your hard RAM cap.'
  },
  deepseek: {
    name: 'DeepSeek MoE / V3-style (Q4_K_M estimate)',
    trunkGb: 2.6,
    expertsGb: 26.4,
    engramGb: 0.0,
    note: 'Hot experts pin in GDDR7; cold routed experts stream through BoundedRamPool + unbuffered Direct-NVMe without OS page-cache blowup.'
  },
  muse: {
    name: 'Muse Glimmer 1.5 30B Uncensored (52L dense, IQ3_S / IQ4_XS / Q5_K)',
    trunkGb: 9.45,
    expertsGb: 0.0,
    engramGb: 0.45,
    note: '52 dense layers fit inside RTX 5070 12 GB VRAM while token_embd (Q2_K, 422 MiB) streams straight off NVMe Direct-IO (~2.1 KiB/token).'
  },
  nanbeige: {
    name: 'Nanbeige 4.3 3B Uncensored (Dense Looped 2x, Q4_K_M)',
    trunkGb: 2.15,
    expertsGb: 0.0,
    engramGb: 0.25,
    note: '22 physical layers looped 2x = 44 logical layers. Fits completely inside 12 GB VRAM with massive headroom for long context.'
  }
};

const TERM_OUTPUTS = {
  doctor: `$ ./target/release/llm-maxxer doctor
LLM Maxxer Doctor — Big models. Tiny RAM. Pure Rust.
Host RAM : 15.92 GiB total | RSS now: 3.3 MiB
GPU      : NVIDIA GeForce RTX 5070 (index 0)
Arch     : sm_120 (48 SMs, L2 48.0 MiB)
VRAM     : 12.0 GiB total (GDDR7, 672.0 GB/s theoretical)
PTX JIT  : 59 clean-room kernels compiled in 4.5 ms cached (zero nvcc!)`,

  inspect: `$ ./target/release/llm-maxxer inspect Mistral-5-Nano-Unbound-pruned256-hybrid.gguf --vram-mb 10600 --ram-cap-mb 512
=== LLM Maxxer Model Inspector ===
Architecture : nemochonk
Disk size    : 13.50 GiB
MoE Experts  : 256 total (exceeds 12 GiB VRAM)

3-Tier Placement Plan (VRAM 10600 MiB | Hard RAM Cap 512 MiB):
  -> Tier 1 VRAM: 4,030 / 6,912 experts loaded (90.7% live hit rate)
  -> Tier 2 RAM : RSS-aware BoundedRamPool capped at 512 MiB
  -> Tier 3 NVMe: Unbuffered DirectFileReader (4 MiB bounce buffer)
  Mode          : HYBRID VRAM + DIRECT-NVME STREAM`,

  run: `$ ./target/release/llm-maxxer run -m Mistral-5-Nano-Unbound-pruned256-hybrid.gguf \\
    -p "Hello" --n-predict 64 --ram-cap-mb 512
Loaded in 10.44s: 4,030/6,912 experts in VRAM, Direct-NVMe=true

--- LLM Maxxer Telemetry (NVIDIA GeForce RTX 5070 / sm_120) ---
  Prefill : 3.7 tok/s
  Decode  : 15.19 tok/s
  VRAM    : 10913 / 12226 MiB
  Host RAM: 512.3 MiB RSS | 513.9 MiB Peak (cap 512 MiB)
  Experts : 90.7% VRAM hit (6884 hit / 706 miss)
  NVMe IO : 1097.82 MiB read (unbuffered=true)`,

  serve: `$ ./target/release/llm-maxxer serve -m Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf --port 8080
LLM Maxxer Server listening on http://127.0.0.1:8080
  GET  /health
  GET  /stats
  GET  /v1/models
  POST /v1/chat/completions  (OpenAI-compatible, SSE & JSON)

# Live smoke test captured on RTX 5070:
  /health              -> 200 OK
  /v1/chat/completions -> 200 OK (70.71 tok/s prefill, 67.44 tok/s decode)
  Host RSS             -> 142.97 MiB`
};

function fmtGb(v) {
  if (v < 0.01) return '0.00 GiB';
  if (v < 1.0) return `${Math.round(v * 1024)} MiB`;
  return `${v.toFixed(2)} GiB`;
}

function setPreview(key) {
  const d = PREVIEW_RUNS[key];
  if (!d) return;

  document.querySelectorAll('.win-tab, .win-model-chip').forEach((el) => {
    const active = el.dataset.preview === key;
    el.classList.toggle('active', active);
    if (el.hasAttribute('aria-selected')) el.setAttribute('aria-selected', String(active));
  });

  const badge = document.getElementById('pv-mode-pill');
  badge.textContent = d.mode;
  badge.className = `badge-chip ${d.modeClass}`;

  document.getElementById('pv-model-title').textContent = d.title;
  document.getElementById('pv-msg-meta').textContent = d.msgMeta;
  document.getElementById('pv-think-tag').textContent = d.thinkTag;
  document.getElementById('pv-think-body').textContent = d.thinkBody;
  document.getElementById('pv-answer').innerHTML = d.answer;
  document.getElementById('pv-tps').textContent = d.tps;
  document.getElementById('pv-prefill').textContent = d.prefill;
  document.getElementById('pv-vram').textContent = d.vram;
  document.getElementById('pv-vram-bar').style.width = `${d.vramPct}%`;
  document.getElementById('pv-vram-bar').style.background = d.vramColor;
  document.getElementById('pv-rss-side').textContent = d.rssSide;
  document.getElementById('pv-rss-bar').style.width = `${d.rssPct}%`;
  document.getElementById('pv-peak').textContent = d.peak;
  document.getElementById('pv-experts').textContent = d.experts;
  document.getElementById('pv-nvme').textContent = d.nvme;

  const line = document.getElementById('pv-spark-line');
  const area = document.getElementById('pv-spark-area');
  if (line && area) {
    line.setAttribute('points', d.spark);
    area.setAttribute('d', `M${d.spark.replace(/ /g, ' L')} L180,42 L0,42 Z`);
  }
}

function updateSim() {
  const key = document.getElementById('sim-model').value;
  const vram = parseFloat(document.getElementById('sim-vram').value);
  const ramCap = parseFloat(document.getElementById('sim-ram').value) / 1024.0;

  document.getElementById('sim-vram-val').textContent = `${vram.toFixed(1)} GiB`;
  document.getElementById('sim-ram-val').textContent = `${Math.round(ramCap * 1024)} MiB`;

  const m = MODELS[key];
  const kvReserve = 0.5;
  const total = m.trunkGb + m.expertsGb + m.engramGb;

  const availVram = Math.max(0, vram - m.trunkGb - kvReserve);
  const expInVram = Math.min(m.expertsGb, availVram);
  const remAfterVram = Math.max(0, m.expertsGb - expInVram);

  const ramHeadroom = Math.min(0.18, ramCap * 0.25);
  const expInRam = Math.min(remAfterVram, Math.max(0, ramCap - ramHeadroom));
  const expOnNvme = Math.max(0, remAfterVram - expInRam);
  const nvmeTotal = expOnNvme + m.engramGb;

  const pct = (x) => (total > 0 ? Math.max(0, (x / total) * 100) : 0);

  const sTrunk = document.getElementById('seg-trunk');
  const sVram = document.getElementById('seg-vram');
  const sRam = document.getElementById('seg-ram');
  const sNvme = document.getElementById('seg-nvme');

  sTrunk.style.width = `${pct(m.trunkGb)}%`;
  sVram.style.width = `${pct(expInVram)}%`;
  sRam.style.width = `${pct(expInRam)}%`;
  sNvme.style.width = `${pct(nvmeTotal)}%`;

  sTrunk.textContent = pct(m.trunkGb) > 10 ? 'Trunk' : '';
  sVram.textContent = pct(expInVram) > 12 ? 'VRAM Cache' : '';
  sRam.textContent = pct(expInRam) > 10 ? 'RAM' : '';
  sNvme.textContent = pct(nvmeTotal) > 12 ? 'Direct-NVMe' : '';

  document.getElementById('leg-trunk').textContent = fmtGb(m.trunkGb);
  document.getElementById('leg-vram').textContent = fmtGb(expInVram);
  document.getElementById('leg-ram').textContent = fmtGb(expInRam);
  document.getElementById('leg-nvme').textContent = fmtGb(nvmeTotal);
  document.getElementById('sim-disk-total').textContent = `Total: ${fmtGb(total)}`;

  const badge = document.getElementById('sim-mode-badge');
  const isFullVram = expOnNvme <= 0.001 && remAfterVram <= 0.001;
  badge.textContent = isFullVram ? 'FULL VRAM' : 'HYBRID SSD STREAM';
  badge.className = `badge-chip ${isFullVram ? 'lime' : 'cyan'}`;

  document.getElementById('sim-note').textContent =
    `${m.note} Host RAM cap strictly bounded at ${Math.round(ramCap * 1024)} MiB.`;
}

function animateCounter(el) {
  const target = parseFloat(el.dataset.count);
  const dec = parseInt(el.dataset.dec || '0', 10);
  if (Number.isNaN(target)) return;
  const dur = 750;
  const start = performance.now();
  function tick(now) {
    const t = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (target * eased).toFixed(dec);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

document.addEventListener('DOMContentLoaded', () => {
  // Sticky header shadow
  const header = document.getElementById('site-header');
  const onScroll = () => header.classList.toggle('scrolled', window.scrollY > 18);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // Mobile nav menu
  const menuBtn = document.getElementById('menu-toggle');
  const mobileNav = document.getElementById('mobile-nav');
  if (menuBtn && mobileNav) {
    menuBtn.addEventListener('click', () => {
      const open = mobileNav.hidden;
      mobileNav.hidden = !open;
      menuBtn.setAttribute('aria-expanded', String(open));
    });
    mobileNav.querySelectorAll('a').forEach((a) => {
      a.addEventListener('click', () => {
        mobileNav.hidden = true;
        menuBtn.setAttribute('aria-expanded', 'false');
      });
    });
  }

  // Interactive Desktop App preview
  document.querySelectorAll('[data-preview]').forEach((el) => {
    el.addEventListener('click', () => setPreview(el.dataset.preview));
  });
  const thinkBtn = document.getElementById('pv-think-btn');
  const thinkBody = document.getElementById('pv-think-body');
  if (thinkBtn && thinkBody) {
    thinkBtn.addEventListener('click', () => {
      const exp = thinkBtn.getAttribute('aria-expanded') === 'true';
      thinkBtn.setAttribute('aria-expanded', String(!exp));
      thinkBody.hidden = exp;
    });
  }

  // Interactive 3-Tier Simulator + Presets
  const sel = document.getElementById('sim-model');
  const vram = document.getElementById('sim-vram');
  const ram = document.getElementById('sim-ram');
  if (sel && vram && ram) {
    [sel, vram, ram].forEach((el) => {
      el.addEventListener('input', () => {
        updateSim();
        document.querySelectorAll('.preset-btn').forEach((b) => {
          const match = parseFloat(b.dataset.vram) === parseFloat(vram.value) && parseInt(b.dataset.ram, 10) === parseInt(ram.value, 10);
          b.classList.toggle('active', match);
        });
      });
    });
    document.querySelectorAll('.preset-btn').forEach((b) => {
      b.addEventListener('click', () => {
        vram.value = b.dataset.vram;
        ram.value = b.dataset.ram;
        document.querySelectorAll('.preset-btn').forEach((x) => x.classList.toggle('active', x === b));
        updateSim();
      });
    });
    updateSim();
  }

  // Tabbed Terminal
  const termOut = document.getElementById('term-out');
  if (termOut) {
    termOut.textContent = TERM_OUTPUTS.doctor;
    document.querySelectorAll('.term-tab').forEach((tab) => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.term-tab').forEach((t) => {
          const active = t === tab;
          t.classList.toggle('active', active);
          t.setAttribute('aria-selected', String(active));
        });
        termOut.textContent = TERM_OUTPUTS[tab.dataset.term] || '';
      });
    });
  }

  // Copy buttons (code-box, desktop-card, terminal)
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const container = btn.closest('.code-box, .desktop-card, .term-box');
      const pre = container ? container.querySelector('pre') : null;
      if (!pre || !navigator.clipboard) return;
      navigator.clipboard.writeText(pre.innerText).then(() => {
        const prev = btn.textContent;
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = prev; }, 1400);
      });
    });
  });

  // Scroll-reveal + animated bars + counters
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const revealAll = () => {
    document.querySelectorAll('.reveal').forEach((el) => el.classList.add('in'));
    document.querySelectorAll('.bar-fill[data-width]').forEach((bar) => {
      bar.style.width = bar.dataset.width;
    });
  };

  if (reduceMotion || !('IntersectionObserver' in window)) {
    revealAll();
  } else {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        el.classList.add('in');
        el.querySelectorAll('.bar-fill[data-width]').forEach((bar) => {
          bar.style.width = bar.dataset.width;
        });
        el.querySelectorAll('[data-count]').forEach(animateCounter);
        io.unobserve(el);
      });
    }, { threshold: 0.14 });
    document.querySelectorAll('.reveal').forEach((el) => io.observe(el));
  }

  // Active nav highlighting on scroll
  const sections = ['desktop', 'architecture', 'simulator', 'benchmarks', 'models', 'quickstart']
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  if ('IntersectionObserver' in window && sections.length) {
    const navIo = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const id = entry.target.id;
        document.querySelectorAll('.nav-links a').forEach((a) => {
          a.classList.toggle('active', a.getAttribute('href') === `#${id}`);
        });
      });
    }, { rootMargin: '-40% 0px -50% 0px' });
    sections.forEach((s) => navIo.observe(s));
  }
});
