const PREVIEW_RUNS = {
  m5nano148: {
    mode: 'Full VRAM',
    title: 'Mistral 5 Nano 95B-A7B (pruned148)',
    question: 'What is a mixture of experts?',
    answer: 'A router chooses a few specialized networks for each token. That lets the model use a small fraction of its total weights at each step.',
    details: 'All 3,996 expert slots fit in VRAM on this run. The engine could reuse them without fetching more experts from disk.',
    tps: '41.1',
    prefill: '42.8 tok/s',
    vram: '10,842 / 12,226 MiB',
    vramPct: 88.7,
    rssSide: '273 / 512 MiB',
    rssPct: 53.4,
    peak: '289.9 MiB',
    experts: '3,996 / 3,996',
    nvme: '0.38 MiB',
    spark: '0,34 22,26 44,18 66,14 88,16 110,12 132,14 154,11 180,12'
  },
  m5nano256: {
    mode: 'Hybrid streaming',
    title: 'Mistral 5 Nano 95B-A7B (pruned256)',
    question: 'What happens when a model exceeds VRAM?',
    answer: 'The engine can keep frequently used weights on the GPU and fetch the rest from RAM or storage as needed.',
    details: 'The 13.50 GiB checkpoint exceeded the GPU budget. The 4,030 cached slots covered 90.7% of expert requests.',
    tps: '15.2',
    prefill: '3.7 tok/s',
    vram: '10,913 / 12,226 MiB',
    vramPct: 89.3,
    rssSide: '512 / 512 MiB',
    rssPct: 100,
    peak: '513.9 MiB',
    experts: '4,030 / 6,912 (90.7%)',
    nvme: '1,097.8 MiB',
    spark: '0,37 22,30 44,24 66,28 88,21 110,25 132,20 154,23 180,19'
  },
  muse: {
    mode: 'NVMe embeddings',
    title: 'Muse Glimmer 1.5 30B Uncensored (52L)',
    question: 'What is sliding window attention?',
    answer: 'Each token attends to a fixed number of recent tokens. As the sequence grows, that window moves forward.',
    details: 'Muse alternates local attention with full attention across 52 layers. The engine reads token embeddings from NVMe.',
    tps: '42.1',
    prefill: '43.9 tok/s',
    vram: '11,679 / 12,226 MiB',
    vramPct: 95.5,
    rssSide: '240 / 512 MiB',
    rssPct: 46.8,
    peak: '239.8 MiB',
    experts: 'Dense 52L (CUDA Graph)',
    nvme: '0.34 MiB',
    spark: '0,35 22,28 44,24 66,22 88,20 110,21 132,18 154,19 180,18'
  },
  nanbeige: {
    mode: 'Full VRAM',
    title: 'Nanbeige 4.3 3B Uncensored (Looped 2x)',
    question: 'How can a model reuse a layer?',
    answer: 'It can pass the hidden state through the same weights again. Each pass adds computation without storing another set of weights.',
    details: 'Nanbeige loops over 22 physical layers twice for 44 logical layers. This 2.39 GiB checkpoint fit in VRAM.',
    tps: '67.4',
    prefill: '70.7 tok/s',
    vram: '3,848 / 12,226 MiB',
    vramPct: 31.5,
    rssSide: '143 / 512 MiB',
    rssPct: 27.9,
    peak: '146.2 MiB',
    experts: 'Dense (22×2 loops)',
    nvme: '0.42 MiB',
    spark: '0,28 22,18 44,12 66,9 88,10 110,8 132,9 154,7 180,8'
  }
};

const TERM_OUTPUTS = {
  doctor: `$ ./target/release/llm-maxxer doctor
LLM Maxxer Doctor — Big models. Tiny RAM. Pure Rust.
Host RAM : 15.92 GiB total | RSS now: 3.3 MiB
GPU      : NVIDIA GeForce RTX 5070 (index 0)
Arch     : sm_120 (48 SMs, L2 48.0 MiB)
VRAM     : 12.0 GiB total (GDDR7, 672.0 GB/s theoretical)
PTX JIT  : 135 clean-room kernels compiled in 17.2 ms (zero nvcc!)`,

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

const byId = id => document.getElementById(id);

function setPreview(key) {
  const run = PREVIEW_RUNS[key];
  for (const [id, field] of Object.entries({
    'model-title': 'title', 'mode-pill': 'mode', details: 'details', 'rss-side': 'rssSide',
    question: 'question', answer: 'answer', tps: 'tps', prefill: 'prefill',
    vram: 'vram', peak: 'peak', experts: 'experts', nvme: 'nvme'
  })) {
    byId('pv-' + id).textContent = run[field];
  }
  byId('pv-bar-tps').textContent = run.tps + ' tok/s';
  byId('pv-bar-vram').textContent = 'VRAM ' + run.vram;
  byId('pv-bar-rss').textContent = 'RAM ' + run.rssSide;
  byId('pv-vram-bar').style.width = run.vramPct + '%';
  byId('pv-rss-bar').style.width = run.rssPct + '%';
  byId('pv-spark-line').setAttribute('points', run.spark);
  byId('pv-spark-area').setAttribute('d', 'M0,42 L' + run.spark + ' L180,42 Z');
}

function bindSelector(key, render) {
  const buttons = document.querySelectorAll('[data-' + key + ']');
  for (const button of buttons) {
    if (button.getAttribute('aria-pressed') === 'true') render(button.dataset[key]);
    button.addEventListener('click', () => {
      for (const other of buttons) other.setAttribute('aria-pressed', other === button);
      render(button.dataset[key]);
    });
  }
}
bindSelector('preview', setPreview);
bindSelector('term', key => { byId('term-out').textContent = TERM_OUTPUTS[key]; });

// Approximate packed weights in GiB. Lookup rows are streamed separately.
const profiles = {
  m5nano148: { trunk: 1.72, experts: 6.83, lookup: 0.42 },
  m5nano256: { trunk: 1.72, experts: 11.36, lookup: 0.42 },
  muse:      { trunk: 9.46, experts: 0, lookup: 0.45 },
  nanbeige:  { trunk: 2.14, experts: 0, lookup: 0.25 },
  qwen4:     { trunk: 2.30, experts: 18.70, lookup: 11.50 },
  agnes31:   { trunk: 2.38, experts: 19.10, lookup: 11.12 },
  deepseek:  { trunk: 2.60, experts: 26.40, lookup: 0 }
};

function placement(profile, vram, ramMiB) {
  const { trunk, experts, lookup } = profile;
  const capacity = Math.max(0, vram - 0.5);
  const gpuTrunk = Math.min(trunk, capacity);
  const gpuExperts = Math.min(experts, capacity - gpuTrunk);
  const trunkOver = trunk - gpuTrunk;
  const expertOver = experts - gpuExperts;
  const overflow = trunkOver + expertOver;
  const host = Math.min(overflow, (ramMiB - Math.min(184, ramMiB / 4)) / 1024);
  return { gpuTrunk, gpuExperts, host, disk: overflow - host, lookup, total: trunk + experts + lookup };
}

const vram = byId('sim-vram');
const ram = byId('sim-ram');
const presets = document.querySelectorAll('[data-vram]');
const gib = value => value.toFixed(2) + ' GiB';
let model = 'm5nano256';

// One block is 256 MiB. Any non-zero amount gets at least one block.
const squares = value => value > 0.001 ? Math.max(1, Math.round(value * 4)) : 0;

function paint(id, groups) {
  const lane = byId(id);
  const kinds = groups.flatMap(([kind, count]) => Array(Math.max(0, count)).fill(kind));
  while (lane.children.length > kinds.length) lane.lastChild.remove();
  while (lane.children.length < kinds.length) lane.append(document.createElement('i'));
  kinds.forEach((kind, i) => {
    lane.children[i].className = kind;
    lane.children[i].style.transitionDelay = Math.min(i * 5, 400) + 'ms';
  });
}

function updateSim() {
  const p = placement(profiles[model], vram.valueAsNumber, ram.valueAsNumber);
  const budget = vram.valueAsNumber;
  const limit = ram.valueAsNumber / 1024;
  byId('sim-vram-val').textContent = vram.value + ' GiB';
  byId('sim-ram-val').textContent = ram.value + ' MiB';

  const cardCells = Math.round(budget * 4);
  const usable = cardCells - 2;
  const trunkCells = Math.min(usable, squares(p.gpuTrunk));
  const expertCells = Math.min(usable - trunkCells, squares(p.gpuExperts));
  paint('cells-gpu', [['trunk', trunkCells], ['experts', expertCells],
    ['free', usable - trunkCells - expertCells], ['reserve', 2]]);
  const ramCells = Math.round(limit * 4);
  const hostCells = Math.min(ramCells, squares(p.host));
  paint('cells-ram', [['host', hostCells], ['free', ramCells - hostCells]]);
  paint('cells-nvme', [['disk', squares(p.disk)], ['lookup', squares(p.lookup)]]);

  const onGpu = p.gpuTrunk + p.gpuExperts;
  byId('val-gpu').textContent = gib(onGpu);
  byId('sub-gpu').textContent = 'of ' + vram.value + ' GiB';
  byId('val-ram').textContent = gib(p.host);
  byId('sub-ram').textContent = 'of ' + gib(limit);
  byId('val-nvme').textContent = gib(p.disk + p.lookup);
  byId('sub-nvme').textContent = 'read on demand';

  const weights = p.total - p.lookup;
  byId('sim-verdict').textContent = p.disk > 0.001 ? 'It runs, streaming ' + gib(p.disk) + ' from the SSD.'
    : p.host > 0.001 ? 'It runs, with ' + gib(p.host) + ' waiting in host RAM.'
    : 'All of its weights fit on the GPU.';
  byId('sim-detail').textContent = 'The GPU holds ' + gib(onGpu) + ' of ' + gib(weights) + ' of weights.' +
    (p.lookup ? ' ' + gib(p.lookup) + ' of lookup rows stay on the SSD.' : '');

  for (const button of presets) {
    button.setAttribute('aria-pressed', button.dataset.vram === vram.value && button.dataset.ram === ram.value);
  }
}

for (const control of [vram, ram]) control.addEventListener('input', updateSim);
for (const button of presets) {
  button.addEventListener('click', () => {
    vram.value = button.dataset.vram;
    ram.value = button.dataset.ram;
    updateSim();
  });
}
bindSelector('model', key => { model = key; updateSim(); });

for (const bar of document.querySelectorAll('[data-width]')) bar.style.width = bar.dataset.width;

for (const button of document.querySelectorAll('.copy-btn')) {
  let timer;
  button.addEventListener('click', async () => {
    const code = button.closest('.code-box').querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = 'Copied';
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = 'Selected';
    }
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = 'Copy'; }, 2200);
  });
}

const menu = byId('links');
const toggle = byId('menu-toggle');
function showMenu(open) {
  menu.classList.toggle('open', open);
  toggle.setAttribute('aria-expanded', open);
}
toggle.addEventListener('click', () => showMenu(!menu.classList.contains('open')));
document.addEventListener('click', event => {
  if (!toggle.contains(event.target)) showMenu(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.classList.contains('open')) {
    showMenu(false);
    toggle.focus();
  }
});
