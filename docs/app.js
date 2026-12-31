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
PTX JIT  : 134 clean-room kernels compiled in 12.4 ms (zero nvcc!)`,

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
  deepseek:  { trunk: 2.60, experts: 26.40, lookup: 0 }
};

function placement(profile, vram, ramMiB) {
  const { trunk, experts, lookup } = profile;
  const capacity = Math.max(0, vram - 0.5);
  const gpuTrunk = Math.min(trunk, capacity);
  const gpuExperts = Math.min(experts, capacity - gpuTrunk);
  const overflow = (trunk - gpuTrunk) + (experts - gpuExperts);
  const host = Math.min(overflow, (ramMiB - Math.min(184, ramMiB / 4)) / 1024);
  const disk = overflow - host;
  return {
    total: trunk + experts + lookup,
    parts: { trunk: gpuTrunk, vram: gpuExperts, ram: host, nvme: disk + lookup },
    mode: disk > 0 ? 'SSD streaming' : host > 0 ? 'GPU + RAM' : 'Core on GPU'
  };
}

const model = byId('sim-model');
const vram = byId('sim-vram');
const ram = byId('sim-ram');
const presets = document.querySelectorAll('[data-vram]');
const gib = value => value.toFixed(2) + ' GiB';

function updateSim() {
  const profile = profiles[model.value];
  const { total, parts, mode } = placement(profile, vram.valueAsNumber, ram.valueAsNumber);
  byId('sim-vram-val').textContent = vram.value + ' GiB';
  byId('sim-ram-val').textContent = ram.value + ' MiB';
  byId('sim-disk-total').textContent = gib(total);
  byId('sim-mode-badge').textContent = mode;
  for (const [key, value] of Object.entries(parts)) {
    byId('seg-' + key).style.width = 100 * value / total + '%';
    byId('leg-' + key).textContent = gib(value);
  }
  byId('sim-note').textContent = profile.lookup
    ? 'Placement refers to trunk and expert weights. The estimate includes ' + gib(profile.lookup) + ' of lookup rows on NVMe.'
    : 'The GPU holds the trunk first. Remaining VRAM goes to experts, then the host cache takes what fits.';
  for (const button of presets) {
    button.setAttribute('aria-pressed', button.dataset.vram === vram.value && button.dataset.ram === ram.value);
  }
}

for (const control of [model, vram, ram]) control.addEventListener('input', updateSim);
for (const button of presets) {
  button.addEventListener('click', () => {
    vram.value = button.dataset.vram;
    ram.value = button.dataset.ram;
    updateSim();
  });
}
updateSim();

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
