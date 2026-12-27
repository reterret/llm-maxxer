// LLM Maxxer Landing Page — Interactive 3-Tier VRAM / RAM / Direct-NVMe Planner

const MODELS = {
  qwen4: {
    name: 'Qwen4 35B A3B Uncensored (UD-Q4_K_M + Engram)',
    trunkGb: 2.3,
    expertsGb: 18.7,
    engramGb: 11.5, // optional Engram PLE table streamed directly off NVMe (0 RAM bloat)
    note: '30/40 layers use constant-memory Gated DeltaNet; Engram PLE rows stream directly from NVMe with 0 bytes of RAM cache pollution.'
  },
  m5nano148: {
    name: 'Mistral 5 Nano 95B-A7B Unbound (pruned148, IQ2_XXS/Q2_K)',
    trunkGb: 1.72,
    expertsGb: 6.86,
    engramGb: 0.42, // token_embd kept on NVMe (1.7 KiB/tok read)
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
  nanbeige: {
    name: 'Nanbeige 4.3 3B Uncensored (Dense Looped 2x, Q4_K_M)',
    trunkGb: 2.15,
    expertsGb: 0.0,
    engramGb: 0.25,
    note: '22 physical layers looped 2x = 44 logical layers. Fits completely inside 12 GB VRAM with massive headroom for long context.'
  }
};

function fmtGb(v) {
  if (v < 0.01) return '0.00 GiB';
  if (v < 1.0) return `${Math.round(v * 1024)} MiB`;
  return `${v.toFixed(2)} GiB`;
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
  document.getElementById('sim-note').textContent =
    `${m.note} Total footprint: ${fmtGb(total)} on disk — host RAM capped at ${Math.round(ramCap * 1024)} MiB.`;
}

document.addEventListener('DOMContentLoaded', () => {
  const sel = document.getElementById('sim-model');
  const vram = document.getElementById('sim-vram');
  const ram = document.getElementById('sim-ram');
  if (sel && vram && ram) {
    [sel, vram, ram].forEach((el) => el.addEventListener('input', updateSim));
    updateSim();
  }

  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pre = btn.parentElement.querySelector('pre');
      if (!pre) return;
      navigator.clipboard.writeText(pre.innerText).then(() => {
        const prev = btn.textContent;
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = prev; }, 1400);
      });
    });
  });
});
