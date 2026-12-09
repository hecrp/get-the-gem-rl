// Research page: agents evaluated on fixed map panels against a baseline and a ceiling.
// Every chart compares agents on the same maps; win rates carry a 95 % interval and n.
import { getJSON } from './api.js';
import { LineChart } from './charts.js';
import { fmtPct, escapeHtml } from './format.js';

const OUTCOMES = [
  ['won', 'gana', '--s3'], ['hazard', 'peligro', '--s2'], ['fall', 'caída', '--s4'],
  ['timeout', 'tiempo', '--s1'], ['stuck', 'sin ruta', '--s7'], ['dead', 'muerte', '--s8'],
];
const LAYOUTS = { 'floor/spawn': 'suelo · puerta en la salida', 'floor/route': 'suelo · puerta en el camino',
  'ledge/spawn': 'cornisa · puerta en la salida', 'ledge/route': 'cornisa · puerta en el camino' };
const KIND = { network: 'red sola', hybrid: 'red + planificador', planner: 'planificador', human: 'humano' };
const pp = (d, digits = 1) => (d == null ? '–' : `${d >= 0 ? '+' : '−'}${Math.abs(100 * d).toFixed(digits)}`);
const pct = (p) => (p == null ? '–' : fmtPct(p, 1));
const pval = (p) => (p == null ? '–' : p < 0.001 ? '<0,001' : p.toFixed(3).replace('.', ','));

/** Fixed colour per agent: by series (arm), else by kind; the baseline is neutral. */
function colorOf(panel, agent) {
  if (agent.role === 'baseline') return 'var(--axis)';
  if (agent.kind === 'planner') return 'var(--s7)';
  if (agent.kind === 'hybrid') return 'var(--s3)';
  const series = [...new Set(panel.agents.filter((a) => a.series).map((a) => a.series))];
  const i = series.indexOf(agent.series);
  return `var(--s${i < 0 ? 5 : [1, 2, 5, 6][i % 4]})`;
}

export async function renderResearch(main) {
  let data;
  let preset = null;
  let timer = null;
  let etag = null;
  const charts = [];
  main.innerHTML = `<div class="page-head"><h1>Investigación</h1><span class="muted small" id="rs-sub"></span>
    <span class="spacer"></span><span class="muted small" id="rs-updated"></span></div><div id="rs-body"></div>
    <div class="rs-tip" hidden></div>`;
  const body = main.querySelector('#rs-body');
  const tip = main.querySelector('.rs-tip');

  async function load() {
    const r = await fetch('/api/research', { headers: { Accept: 'application/json', ...(etag ? { 'If-None-Match': etag } : {}) } });
    if (r.status === 304) return false;
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    etag = r.headers.get('ETag');
    data = await r.json();
    main.querySelector('#rs-updated').textContent = `actualizado ${new Date().toLocaleTimeString()}`;
    return true;
  }

  function draw() {
    charts.splice(0).forEach((c) => c.destroy());
    if (!data.available) {
      body.innerHTML = `<div class="empty">No hay registro de experimentos. Crea <code>runs/research.json</code>
        (formato en <code>dashboard/research.py</code>).</div>`;
      return;
    }
    main.querySelector('#rs-sub').textContent = data.title || '';
    const presets = [...new Set(data.panels.flatMap((p) => p.presets.map((x) => x.preset)))];
    if (!presets.includes(preset)) preset = presets[0];
    body.innerHTML = `<div class="chart-controls rs-filters" role="group" aria-label="Conjunto de mapas">
      <span class="muted">Mapas:</span>${presets.map((p) => `<button class="btn" data-preset="${escapeHtml(p)}" aria-pressed="${p === preset}">${escapeHtml(p)}</button>`).join('')}
      <span class="muted small">Todas las comparaciones son emparejadas: los agentes de un panel juegan los mismos mapas.</span></div>`;
    body.querySelectorAll('[data-preset]').forEach((b) => { b.onclick = () => { preset = b.dataset.preset; draw(); }; });
    for (const panel of data.panels) {
      const block = panel.presets.find((x) => x.preset === preset);
      if (block) drawPanel(panel, block);
    }
  }

  function drawPanel(panel, block) {
    const sec = document.createElement('section');
    sec.className = 'rs-panel';
    const byId = Object.fromEntries(panel.agents.map((a) => [a.id, a]));
    const stats = block.agents.filter((s) => s.done > 0);
    const base = stats.find((s) => s.id === panel.baseline);
    const ceil = stats.find((s) => s.id === panel.ceiling);
    const pending = block.agents.filter((s) => s.done < s.total);
    sec.innerHTML = `<div class="rs-panel-head"><h2>${escapeHtml(panel.label)}</h2>
      <span class="muted small">${escapeHtml(block.preset)} · ${block.count} mapas (semillas ${block.start}–${block.start + block.count - 1})</span>
      ${pending.length ? `<span class="badge warn" title="${escapeHtml(pending.map((s) => `${byId[s.id].label}: ${s.done}/${s.total}`).join('\n'))}">${pending.length} pendiente(s)</span>` : ''}</div>
      ${panel.note ? `<p class="muted small rs-note">${escapeHtml(panel.note)}</p>` : ''}
      <div class="rs-tiles"></div><div class="grid-cards rs-grid"></div>`;
    body.appendChild(sec);
    tiles(sec.querySelector('.rs-tiles'), panel, stats, base, ceil, byId);
    const grid = sec.querySelector('.rs-grid');
    if (!stats.length) { grid.innerHTML = '<div class="empty">Aún no hay episodios evaluados.</div>'; return; }
    const card = (title, sub, wide) => {
      const c = document.createElement('div');
      c.className = 'card' + (wide ? ' wide' : '');
      c.innerHTML = `<h2>${title}</h2>${sub ? `<p class="muted small rs-sub">${sub}</p>` : ''}<div class="card-body"></div>`;
      grid.appendChild(c);
      return c.querySelector('.card-body');
    };
    ladder(card('Victorias por agente', 'Punto = tasa de victoria; barra = IC 95 % (Wilson). Líneas discontinuas: referencia y techo.', true), panel, stats, base, ceil, byId);
    forest(card('Diferencia emparejada frente a la referencia', 'Puntos porcentuales; a la derecha, mapas que gana solo el agente / solo la referencia.', true), panel, stats, base, byId);
    if (panel.agents.some((a) => a.series)) rounds(card('Progreso por ronda', 'Ronda 0 = la referencia. Banda = IC 95 %.'), panel, block, base, ceil, byId);
    outcomes(card('Cómo terminan las partidas', 'Proporción de cada final por agente.'), panel, stats, byId);
    layouts(card('Victorias por disposición del mapa', 'Celda = tasa de victoria; n mapas por disposición.'), panel, stats, byId);
    if (panel.agents.some((a) => a.diagnostics && Object.keys(a.diagnostics).length)) diagnostics(card('Diagnóstico de DAgger', 'Recogida: el alumno juega y el planificador etiqueta cada estado. Entrenamiento: pérdida de imitación en validación.', true), panel);
    table(card('Tabla completa', null, true), panel, stats, base, ceil, byId);
  }

  function tiles(el, panel, stats, base, ceil, byId) {
    const nets = stats.filter((s) => byId[s.id].kind === 'network' && s.id !== panel.baseline && s.done === s.total);
    const best = nets.sort((a, b) => b.win.p - a.win.p)[0];
    const gap = best && base && ceil && ceil.win.p > base.win.p ? (best.win.p - base.win.p) / (ceil.win.p - base.win.p) : null;
    const partial = (s) => (s.done < s.total ? ` · <b>parcial ${s.done}/${s.total}</b>` : '');
    const tile = (label, value, sub) => `<div class="rs-stat"><div class="muted small">${label}</div><div class="rs-big">${value}</div><div class="muted small">${sub}</div></div>`;
    el.innerHTML = [
      base ? tile('Referencia', pct(base.win.p), escapeHtml(byId[base.id].label) + partial(base)) : '',
      best ? tile('Mejor red entrenada', pct(best.win.p), `${escapeHtml(byId[best.id].label)} · ${pp(best.vs_baseline?.diff)} pp [${pp(best.vs_baseline?.lo)}, ${pp(best.vs_baseline?.hi)}]`) : '',
      ceil ? tile('Techo', pct(ceil.win.p), escapeHtml(byId[ceil.id].label) + partial(ceil)) : '',
      gap != null && base.done === base.total && ceil.done === ceil.total ? tile('Hueco cerrado', fmtPct(gap, 0), 'de la referencia al techo') : '',
    ].join('');
  }

  function bindTips(el) {
    el.querySelectorAll('[data-tip]').forEach((n) => {
      n.addEventListener('mouseenter', () => { tip.innerHTML = n.dataset.tip; tip.hidden = false; });
      n.addEventListener('mousemove', (e) => {
        const w = tip.offsetWidth;
        tip.style.left = Math.min(window.innerWidth - w - 8, e.clientX + 14) + 'px';
        tip.style.top = (e.clientY + 14) + 'px';
      });
      n.addEventListener('mouseleave', () => { tip.hidden = true; });
    });
  }

  function axis(ticks, fmt) {
    return `<div class="rs-axis">${ticks.map(([v, x]) => `<span style="left:${x}%">${fmt(v)}</span>`).join('')}</div>`;
  }

  function ladder(el, panel, stats, base, ceil, byId) {
    const X = (p) => 100 * p;
    const refs = [[base, 'referencia'], [ceil, 'techo']].filter(([s]) => s)
      .map(([s, name]) => `<div class="rs-ref" style="left:${X(s.win.p)}%" title="${name}: ${pct(s.win.p)}"></div>`).join('');
    el.innerHTML = `<div class="rs-rows">${stats.map((s) => {
      const a = byId[s.id], c = colorOf(panel, a);
      const tipHtml = `<b>${escapeHtml(a.label)}</b> <span class="muted">(${KIND[a.kind] || a.kind})</span><br>${pct(s.win.p)} [${pct(s.win.lo)}–${pct(s.win.hi)}] · ${s.win.k}/${s.win.n} mapas${s.done < s.total ? ` · <b>evaluando ${s.done}/${s.total}</b>` : ''}`;
      return `<div class="rs-row" data-tip="${escapeHtml(tipHtml)}"><div class="rs-label"><span class="rs-sw" style="background:${c}"></span>${escapeHtml(a.label)}</div>
        <div class="rs-plot">${refs}<div class="rs-ci" style="left:${X(s.win.lo)}%;width:${X(s.win.hi - s.win.lo)}%;background:${c}"></div>
        <div class="rs-dot${a.role === 'baseline' ? ' hollow' : ''}" style="left:${X(s.win.p)}%;--c:${c}"></div></div>
        <div class="rs-val">${pct(s.win.p)}${s.done < s.total ? `<br><span class="muted small">${s.done}/${s.total}</span>` : ''}</div></div>`;
    }).join('')}<div class="rs-row rs-axis-row"><div></div>${axis([0, 0.25, 0.5, 0.75, 1].map((v) => [v, X(v)]), (v) => `${Math.round(100 * v)}%`)}<div></div></div></div>`;
    bindTips(el);
  }

  function forest(el, panel, stats, base, byId) {
    const rows = stats.filter((s) => s.vs_baseline);
    if (!base || !rows.length) { el.innerHTML = '<div class="empty">Falta la referencia o agentes que comparar.</div>'; return; }
    const span = Math.max(0.1, ...rows.map((s) => Math.max(Math.abs(s.vs_baseline.lo), Math.abs(s.vs_baseline.hi))));
    const lim = Math.min(1, Math.ceil(span * 10) / 10);
    const X = (d) => 50 + 50 * Math.max(-lim, Math.min(lim, d)) / lim;
    el.innerHTML = `<div class="rs-rows">${rows.map((s) => {
      const a = byId[s.id], v = s.vs_baseline, c = colorOf(panel, a);
      const tipHtml = `<b>${escapeHtml(a.label)}</b> − referencia<br>${pp(v.diff)} pp [${pp(v.lo)}, ${pp(v.hi)}] en ${v.n} mapas<br>solo gana el agente: ${v.gained} · solo gana la referencia: ${v.lost} · p = ${pval(v.p)}`;
      return `<div class="rs-row" data-tip="${escapeHtml(tipHtml)}"><div class="rs-label"><span class="rs-sw" style="background:${c}"></span>${escapeHtml(a.label)}</div>
        <div class="rs-plot"><div class="rs-ref zero" style="left:50%"></div><div class="rs-ci" style="left:${X(v.lo)}%;width:${X(v.hi) - X(v.lo)}%;background:${c}"></div>
        <div class="rs-dot" style="left:${X(v.diff)}%;--c:${c}"></div></div>
        <div class="rs-val">${pp(v.diff)} <span class="muted small">${v.gained}/${v.lost}</span></div></div>`;
    }).join('')}<div class="rs-row rs-axis-row"><div></div>${axis([-lim, -lim / 2, 0, lim / 2, lim].map((v) => [v, X(v)]), (v) => (v ? pp(v, 0) : '0'))}<div></div></div></div>`;
    bindTips(el);
  }

  function rounds(el, panel, block, base, ceil, byId) {
    el.style.height = '260px';
    const chart = new LineChart(el, {
      xFmt: (v) => `r${v}`, yFmt: (v) => fmtPct(v, 0), tipFmt: (v) => fmtPct(v, 1), legend: true,
      aria: 'Tasa de victoria por ronda de Expert Iteration',
    });
    charts.push(chart);
    const statOf = Object.fromEntries(block.agents.map((s) => [s.id, s]));
    const seriesNames = [...new Set(panel.agents.filter((a) => a.series).map((a) => a.series))];
    const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v.slice(4, -1)).trim();
    const out = [];
    seriesNames.forEach((name, i) => {
      const pts = panel.agents.filter((a) => a.series === name).sort((a, b) => a.step - b.step)
        .map((a) => [a.step, statOf[a.id]]).filter(([, s]) => s && s.done === s.total);
      if (base) pts.unshift([0, base]);
      const color = css(colorOf(panel, panel.agents.find((a) => a.series === name)));
      out.push({ label: name, idx: i, color, points: true, x: pts.map((p) => p[0]), y: pts.map((p) => p[1].win.p),
        band: { x: pts.map((p) => p[0]), lo: pts.map((p) => p[1].win.lo), hi: pts.map((p) => p[1].win.hi) } });
    });
    const maxStep = Math.max(1, ...panel.agents.filter((a) => a.series).map((a) => a.step));
    if (ceil) out.push({ label: `${byId[ceil.id].label} (techo)`, idx: 6, color: css('var(--s7)'), dash: [6, 4], x: [0, maxStep], y: [ceil.win.p, ceil.win.p] });
    if (base) out.push({ label: `${byId[base.id].label} (referencia)`, idx: 7, color: css('var(--axis)'), dash: [2, 3], x: [0, maxStep], y: [base.win.p, base.win.p] });
    chart.set(out, { yMin: 0, yMax: 1 });
    chart.note('Solo rondas con la evaluación completa.');
  }

  function outcomes(el, panel, stats, byId) {
    const present = OUTCOMES.filter(([k]) => stats.some((s) => s.outcomes[k]));
    el.innerHTML = `<div class="rs-legend">${present.map(([, label, c]) => `<span><i style="background:var(${c})"></i>${label}</span>`).join('')}</div>
      <div class="rs-rows">${stats.map((s) => {
      const a = byId[s.id];
      const segs = present.map(([k, label, c]) => {
        const n = s.outcomes[k] || 0;
        if (!n) return '';
        const w = 100 * n / s.done;
        return `<div class="rs-seg" style="width:${w}%;background:var(${c})" data-tip="${escapeHtml(`<b>${escapeHtml(a.label)}</b><br>${label}: ${n}/${s.done} (${fmtPct(n / s.done, 1)})`)}">${w >= 9 ? Math.round(w) : ''}</div>`;
      }).join('');
      return `<div class="rs-row"><div class="rs-label">${escapeHtml(a.label)}</div><div class="rs-stack">${segs}</div><div class="rs-val muted small">n=${s.done}</div></div>`;
    }).join('')}</div>`;
    bindTips(el);
  }

  function layouts(el, panel, stats, byId) {
    const keys = [...new Set(stats.flatMap((s) => Object.keys(s.by_layout)))].sort();
    if (!keys.length) { el.innerHTML = '<div class="empty">Sin información de disposición.</div>'; return; }
    el.innerHTML = `<div class="rs-heat" style="grid-template-columns:minmax(120px,1.4fr) repeat(${keys.length},1fr)">
      <div></div>${keys.map((k) => `<div class="rs-hh" title="${escapeHtml(LAYOUTS[k] || k)}">${escapeHtml(LAYOUTS[k] || k)}</div>`).join('')}
      ${stats.map((s) => `<div class="rs-label">${escapeHtml(byId[s.id].label)}</div>${keys.map((k) => {
        const c = s.by_layout[k];
        if (!c) return '<div class="rs-cell muted">–</div>';
        const tipHtml = `<b>${escapeHtml(byId[s.id].label)}</b><br>${escapeHtml(LAYOUTS[k] || k)}<br>${pct(c.p)} [${pct(c.lo)}–${pct(c.hi)}] · ${c.k}/${c.n}`;
        return `<div class="rs-cell" style="--p:${Math.round(100 * c.p)}%;${c.p > 0.55 ? 'color:#fff' : ''}" data-tip="${escapeHtml(tipHtml)}"><b>${Math.round(100 * c.p)}</b><span class="small">n=${c.n}</span></div>`;
      }).join('')}`).join('')}</div>`;
    bindTips(el);
  }

  function diagnostics(el, panel) {
    const rows = panel.agents.filter((a) => a.diagnostics && Object.keys(a.diagnostics).length);
    el.innerHTML = `<div style="overflow:auto"><table class="data"><thead><tr><th>alumno</th><th class="num">episodios recogidos</th>
      <th class="num">acuerdo con el planificador</th><th class="num">decisiones del planificador</th><th class="num">victorias al recoger</th>
      <th class="num">imitación (val) antes → después</th><th class="num">acierto de botón (val)</th></tr></thead><tbody>${rows.map((a) => {
      const c = a.diagnostics.collect, t = a.diagnostics.train;
      return `<tr><td>${escapeHtml(a.label)}</td><td class="num">${c ? c.episodes : '–'}</td><td class="num">${c ? fmtPct(c.agree, 1) : '–'}</td>
        <td class="num">${c ? fmtPct(c.teacher_share, 1) : '–'}</td><td class="num">${c ? `${c.wins}/${c.episodes}` : '–'}</td>
        <td class="num">${t ? `${t.before.imitation.toFixed(2)} → ${t.after.imitation.toFixed(2)}` : '–'}</td>
        <td class="num">${t ? `${fmtPct(t.before.button_agree, 1)} → ${fmtPct(t.after.button_agree, 1)}` : '–'}</td></tr>`;
    }).join('')}</tbody></table></div>
    <p class="muted small">El acuerdo y las victorias de la recogida son del alumno que jugó esa ronda (el de la ronda anterior), con parte de las decisiones tomadas por el planificador.</p>`;
  }

  function table(el, panel, stats, base, ceil, byId) {
    el.innerHTML = `<div style="overflow:auto"><table class="data"><thead><tr><th>agente</th><th>tipo</th><th class="num">mapas</th>
      <th class="num">victorias</th><th class="num">IC 95 %</th><th class="num">recoge la gema</th><th class="num">Δ vs referencia</th>
      <th class="num">IC 95 % Δ</th><th class="num">solo agente / solo ref.</th><th class="num">p</th><th class="num">hueco cerrado</th></tr></thead><tbody>${stats.map((s) => {
      const a = byId[s.id], v = s.vs_baseline;
      const gap = base && ceil && ceil.win.p > base.win.p && s.id !== base.id ? (s.win.p - base.win.p) / (ceil.win.p - base.win.p) : null;
      return `<tr><td>${escapeHtml(a.label)}${a.role ? ` <span class="badge">${a.role === 'baseline' ? 'referencia' : 'techo'}</span>` : ''}${s.hash_mismatch ? ` <span class="badge bad" title="Mapas distintos a los de la referencia">⚠ ${s.hash_mismatch} mapas distintos</span>` : ''}</td>
        <td class="small">${KIND[a.kind] || a.kind}</td><td class="num">${s.done}/${s.total}</td><td class="num">${s.win.k} (${pct(s.win.p)})</td>
        <td class="num">${pct(s.win.lo)}–${pct(s.win.hi)}</td><td class="num">${pct(s.gem.p)}</td>
        <td class="num">${v ? pp(v.diff) + ' pp' : '–'}</td><td class="num">${v ? `${pp(v.lo)}, ${pp(v.hi)}` : '–'}</td>
        <td class="num">${v ? `${v.gained} / ${v.lost}` : '–'}</td><td class="num">${v ? pval(v.p) : '–'}</td><td class="num">${gap == null ? '–' : fmtPct(gap, 0)}</td></tr>`;
    }).join('')}</tbody></table></div>
    <p class="muted small">Hueco cerrado = (agente − referencia) / (techo − referencia). Δ e IC sobre los mapas evaluados por ambos.</p>`;
  }

  try {
    await load();
    draw();
  } catch (e) {
    body.innerHTML = `<div class="empty error">✘ ${escapeHtml(e.message)}</div>`;
  }
  timer = setInterval(async () => { try { if (await load()) draw(); } catch (e) { console.error(e); } }, 20000);
  return () => { clearInterval(timer); charts.forEach((c) => c.destroy()); tip.remove(); };
}
