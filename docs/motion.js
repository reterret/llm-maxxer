// Sections rise in as they scroll into view, and the speed gains count up.
(() => {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  function countUp(node) {
    const final = node.textContent;
    const match = final.match(/[\d.]+/);
    const target = Number(match[0]);
    const start = performance.now();
    requestAnimationFrame(function step(now) {
      const p = Math.min((now - start) / 1100, 1);
      node.textContent = p < 1 ? final.replace(match[0], Math.round(target * (1 - (1 - p) ** 3))) : final;
      if (p < 1) requestAnimationFrame(step);
    });
  }

  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      entry.target.classList.add('seen');
      const gain = entry.target.querySelector('.gain strong');
      if (gain) countUp(gain);
    }
  }, { threshold: 0.15 });

  const targets = '.results li, .window, .engine h2, .engine-grid, #benchmarks h2, #models h2, .matrix, #quickstart h2, .setup, .terminal';
  for (const node of document.querySelectorAll(targets)) {
    node.classList.add('reveal');
    observer.observe(node);
  }
})();
