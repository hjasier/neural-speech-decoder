(() => {
  'use strict';

  const CALIB = {
    labels: ['2', '5', '10', '20', '50', 'Todas'],
    cero:   [79.76, 75.47, 67.74, 45.38, 31.64, 25.47],
    t12:    [75.92, 74.46, 69.31, 60.68, 55.75, 56.53]
  };

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  function buildCalibrationChart() {
    const svg = document.getElementById('calib-svg');
    if (!svg) return;

    const pad = { left: 76, right: 54, top: 26, bottom: 54 };
    const W = 1320, H = 400;
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const yMin = 15, yMax = 90;

    const xAt = (i) => pad.left + (i / (CALIB.labels.length - 1)) * plotW;
    const yAt = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;

    // Shaded zones revealed in Stage 3 (helpful k=2..5 vs stalled k=20..Todas)
    const zGood = svgEl('rect', {
      x: xAt(0) - 24, y: pad.top,
      width: (xAt(1) - xAt(0)) + 48, height: plotH,
      rx: 10, fill: 'rgba(12, 138, 94, 0.08)', class: 'zone-rect', id: 's4-zone-good'
    });
    svg.appendChild(zGood);
    const zGoodLbl = svgEl('text', {
      x: (xAt(0) + xAt(1)) / 2, y: pad.top + 22,
      'text-anchor': 'middle', fill: '#0c8a5e', class: 'zone-label', id: 's4-zone-good-lbl'
    });
    zGoodLbl.textContent = 'Ligera ventaja';
    svg.appendChild(zGoodLbl);

    const zStall = svgEl('rect', {
      x: xAt(3) - 34, y: yAt(66),
      width: (xAt(5) - xAt(3)) + 68, height: yAt(50) - yAt(66),
      rx: 12, fill: 'rgba(194, 65, 12, 0.09)', stroke: 'rgba(194, 65, 12, 0.35)', 'stroke-dasharray': '6 5',
      class: 'zone-rect', id: 's4-zone-stall'
    });
    svg.appendChild(zStall);
    const zStallLbl = svgEl('text', {
      x: (xAt(3) + xAt(5)) / 2, y: yAt(67.5),
      'text-anchor': 'middle', fill: '#c2410c', class: 'zone-label', id: 's4-zone-stall-lbl'
    });
    zStallLbl.textContent = 'Estancado (55–61 % PER)';
    svg.appendChild(zStallLbl);

    // Horizontal grid + Y ticks
    [20, 40, 60, 80].forEach((val) => {
      const y = yAt(val);
      svg.appendChild(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, class: 'grid-line' }));
      const txt = svgEl('text', { x: pad.left - 14, y: y + 6, 'text-anchor': 'end', class: 'tick-text' });
      txt.textContent = `${val}%`;
      svg.appendChild(txt);
    });

    // Axes
    svg.appendChild(svgEl('line', { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, class: 'axis-line' }));
    svg.appendChild(svgEl('line', { x1: pad.left, y1: pad.top, x2: pad.left, y2: H - pad.bottom, class: 'axis-line' }));

    // X ticks
    CALIB.labels.forEach((lbl, i) => {
      const x = xAt(i);
      const txt = svgEl('text', { x, y: H - pad.bottom + 26, 'text-anchor': 'middle', class: 'tick-text' });
      txt.textContent = lbl;
      svg.appendChild(txt);
    });

    const xTitle = svgEl('text', { x: pad.left + plotW / 2, y: H - 4, 'text-anchor': 'middle', class: 'axis-title' });
    xTitle.textContent = 'Frases de entrenamiento por día (k)';
    svg.appendChild(xTitle);

    function addSeries(values, cls, color, id, labelOffsets) {
      const d = values.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`).join(' ');
      const path = svgEl('path', { d, class: `curve-path ${cls}`, id });
      svg.appendChild(path);
      const len = path.getTotalLength();
      path.style.strokeDasharray = `${len}`;
      path.style.strokeDashoffset = `${len}`;
      path.dataset.len = `${len}`;

      const g = svgEl('g', { id: `${id}-pts` });
      values.forEach((v, i) => {
        const cx = xAt(i), cy = yAt(v);
        g.appendChild(svgEl('circle', { cx, cy, r: 7.5, fill: color, class: 'pt' }));
        const dy = labelOffsets[i];
        const lbl = svgEl('text', {
          x: cx,
          y: cy + dy,
          'text-anchor': 'middle',
          fill: color,
          class: 'pt-label'
        });
        lbl.textContent = `${v.toFixed(1).replace('.', ',')}%`;
        g.appendChild(lbl);
      });
      svg.appendChild(g);
    }

    addSeries(CALIB.cero, 'curve-cero', '#0069d2', 'curve-cero', [-17, -17, 28, 28, 28, 28]);
    addSeries(CALIB.t12,  'curve-t12',  '#c2410c', 'curve-t12',  [28, 28, -17, -17, -17, -17]);
  }

  function setCurveVisible(id, show) {
    const path = document.getElementById(id);
    const pts = document.getElementById(`${id}-pts`);
    if (!path || !pts) return;
    path.style.strokeDashoffset = show ? '0' : path.dataset.len;
    pts.querySelectorAll('.pt, .pt-label').forEach((el) => {
      el.classList.toggle('show', show);
    });
  }

  function syncSlide4(slide) {
    const root = document.getElementById('s4-root');
    if (!root) return;
    let stage = 0;
    slide.querySelectorAll('.s4-trig').forEach((trig) => {
      if (trig.classList.contains('visible')) {
        stage = Math.max(stage, Number(trig.dataset.s4Step || 0));
      }
    });
    root.dataset.stage = String(stage);

    const tag1 = document.getElementById('s4-tag-1');
    if (tag1) {
      tag1.textContent = stage === 0
        ? 'Experimento 1 · Modelo compartido T12 + T15'
        : 'Experimento 1 · El control de 20k pasos desmonta el espejismo';
    }

    const sharedFill = document.getElementById('s4-shared-fill');
    if (sharedFill) {
      sharedFill.textContent = stage === 0 ? '−5,49 pts' : '20k pasos';
    }

    root.querySelectorAll('[data-s4-bar]').forEach((bar) => {
      const targetStage = Number(bar.dataset.s4Bar);
      const active =
        (targetStage === 0 && stage <= 1) ||
        (targetStage === 1 && stage === 1);
      bar.style.width = active ? bar.dataset.width : '0';
    });

    setCurveVisible('curve-cero', stage >= 2);
    setCurveVisible('curve-t12', stage >= 3);

    const legT12 = document.getElementById('s4-leg-t12');
    if (legT12) legT12.style.opacity = stage >= 3 ? '1' : '0.35';

    ['s4-zone-good', 's4-zone-good-lbl', 's4-zone-stall', 's4-zone-stall-lbl'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.classList.toggle('show', stage >= 3);
    });
  }

  function positionRefLine() {
    const panel = document.getElementById('s2-bars');
    const ref = document.getElementById('s2-ref');
    const track = panel && panel.querySelector('.bar-track');
    if (!panel || !ref || !track) return;
    const panelRect = panel.getBoundingClientRect();
    const trackRect = track.getBoundingClientRect();
    if (!trackRect.width) return;
    // Scale used in Slide 2 bars: max = 42%, so 26.53 / 42 = 63.17%
    const leftRatio = 26.53 / 42;
    const offset = (trackRect.left - panelRect.left) + trackRect.width * leftRatio;
    const scale = panel.offsetWidth / panelRect.width || 1;
    ref.style.left = `${offset * scale}px`;
  }

  function syncSlide3(slide) {
    const root = document.getElementById('s3-root');
    if (!root) return;
    let stage = 0;
    slide.querySelectorAll('.s3-trig').forEach((trig) => {
      if (trig.classList.contains('visible')) {
        stage = Math.max(stage, Number(trig.dataset.s3Step || 0));
      }
    });
    root.dataset.stage = String(stage);

    const modeTag = document.getElementById('s3-mode-tag');
    const gruSub  = document.getElementById('s3-gru-sub');
    const triSub  = document.getElementById('s3-tri-sub');
    const llmTit  = document.getElementById('s3-llm-title');
    const llmSub  = document.getElementById('s3-llm-sub');
    const outTit  = document.getElementById('s3-out-title');
    const outSub  = document.getElementById('s3-out-sub');

    if (stage === 0) {
      modeTag.textContent = 'Punto de partida · Cadena clásica';
      gruSub.textContent  = 'Probabilidades';
      triSub.textContent  = '1 frase final';
      outTit.textContent  = 'Texto';
      outSub.textContent  = '28,20 % WER';
    } else if (stage === 1) {
      modeTag.textContent = 'Intento 1 · Sustituir el trigrama por un LLM';
      gruSub.textContent  = '1 secuencia voraz';
      triSub.textContent  = 'Retirado';
      llmTit.textContent  = 'LLM directo';
      llmSub.textContent  = 'T5 / Qwen2.5-3B';
      outTit.textContent  = 'Texto';
      outSub.textContent  = '35,7–37,0 % WER';
    } else {
      modeTag.textContent = stage === 2
        ? 'Intento 2 · Complementar: 100 propuestas + LLM detrás'
        : 'Intento 2 · Reordenamiento + margen hasta el oráculo';
      gruSub.textContent  = 'Probabilidades';
      triSub.textContent  = '100 propuestas';
      llmTit.textContent  = 'Qwen2.5-3B';
      llmSub.textContent  = 'Base + LoRA fonemas';
      outTit.textContent  = 'Mejor frase';
      outSub.textContent  = '23,00 % WER';
    }

    root.querySelectorAll('[data-s3-bar]').forEach((bar) => {
      const targetStage = Number(bar.dataset.s3Bar);
      const active =
        (targetStage === 1 && stage === 1) ||
        (targetStage === 2 && stage >= 2) ||
        (targetStage === 3 && stage === 3);
      bar.style.width = active ? bar.dataset.width : '0';
    });
  }

  function animateBarsIn(container, show) {
    if (!container) return;
    container.querySelectorAll('[data-width]').forEach((el) => {
      if (el.dataset.s3Bar || el.dataset.s4Bar) return;
      const parentFrag = el.closest('.fragment');
      if (parentFrag && !parentFrag.classList.contains('visible')) {
        el.style.width = '0';
        return;
      }
      el.style.width = show ? el.dataset.width : '0';
    });
  }

  function syncSlide(slide) {
    if (!slide) return;
    const num = slide.dataset.slide;

    // Reset & animate visible bars on current slide
    animateBarsIn(slide, true);

    if (num === '2') {
      positionRefLine();
      const rodante = slide.querySelector('[data-trigger="s2-rodante"]');
      const ref = document.getElementById('s2-ref');
      if (ref) ref.classList.toggle('visible', !!(rodante && rodante.classList.contains('visible')));
    }

    if (num === '3') {
      syncSlide3(slide);
    }

    if (num === '4') {
      syncSlide4(slide);
    }
  }

  function resetSlide(slide) {
    if (!slide) return;
    slide.querySelectorAll('[data-width]').forEach((el) => { el.style.width = '0'; });
    if (slide.dataset.slide === '2') {
      const ref = document.getElementById('s2-ref');
      if (ref) ref.classList.remove('visible');
    }
    if (slide.dataset.slide === '3') {
      const root = document.getElementById('s3-root');
      if (root) root.dataset.stage = '0';
    }
    if (slide.dataset.slide === '4') {
      const root = document.getElementById('s4-root');
      if (root) root.dataset.stage = '0';
      setCurveVisible('curve-cero', false);
      setCurveVisible('curve-t12', false);
    }
  }

  buildCalibrationChart();

  Reveal.initialize({
    width: 1600,
    height: 900,
    margin: 0.03,
    minScale: 0.2,
    maxScale: 2.0,
    hash: true,
    controls: false,
    progress: true,
    slideNumber: false,
    center: false,
    transition: 'fade',
    transitionSpeed: 'fast',
    plugins: [RevealNotes]
  });

  Reveal.on('ready', (e) => {
    requestAnimationFrame(() => syncSlide(e.currentSlide));
  });

  Reveal.on('slidechanged', (e) => {
    resetSlide(e.previousSlide);
    requestAnimationFrame(() => syncSlide(e.currentSlide));
  });

  Reveal.on('fragmentshown', () => {
    syncSlide(Reveal.getCurrentSlide());
  });

  Reveal.on('fragmenthidden', () => {
    syncSlide(Reveal.getCurrentSlide());
  });

  window.addEventListener('resize', positionRefLine);
})();
