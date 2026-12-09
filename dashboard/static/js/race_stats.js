// Race statistics (#/race/stats): the human against the network on the same
// maps. The estimators run on the server (dashboard/stats.py); this page draws
// them with one axis per chart and the table of each chart underneath.
import { getJSON } from './api.js';
import { THEME } from './renderer.js';
import { openPlayerDialog } from './pages.js';
import { fmtProp, escapeHtml } from './format.js';
import { fmtTime, fmtDelta, RESULT_NAMES } from './race.js';

const MODE_NAMES = { sample: 'muestreo', free: 'libre', repeat: 'repetir' };
const WINNERS = { human: 'tú', ghost: 'IA', tie: 'empate', both_timeout: 'ninguno' };
const sec = (f) => (f == null ? '–' : (f / 60).toFixed(1).replace('.', ','));
const pval = (p) => (p == null ? '–' : p < 0.001 ? '<0,001' : p.toFixed(3).replace('.', ','));
const median = (v) => {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b), m = (s.length - 1) / 2;
  return (s[Math.floor(m)] + s[Math.ceil(m)]) / 2;
};

// -- SVG on the game's own background, so its palette reads in both themes ------
const W = 640, H = 240, PAD = { l: 46, r: 12, t: 10, b: 34 };
const svg = (body, label) => `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(label)}" class="race-chart">
  <rect width="${W}" height="${H}" rx="6" fill="${THEME.css.background}"/>${body}</svg>`;
const line = (x1, y1, x2, y2, color, extra = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" ${extra}/>`;
const text = (x, y, s, anchor = 'middle') => `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="#c9ccda" font-size="11">${escapeHtml(s)}</text>`;
const legend = (items) => `<div class="rs-legend">${items.map(([color, label]) => `<span><i style="background:${color}"></i>${escapeHtml(label)}</span>`).join('')}</div>`;
const niceStep = (span, n) => {
  const raw = span / n, mag = 10 ** Math.floor(Math.log10(raw || 1));
  return [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
};

function histogram(deltas) {
  if (!deltas.length) return '<p class="muted">Sin mapas en los que llegarais los dos.</p>';
  const secs = deltas.map((d) => d / 60);
  const reach = Math.max(1, ...secs.map(Math.abs));
  const step = niceStep(2 * reach, 14);
  const lo = -Math.ceil(reach / step) * step, bins = Math.round((-2 * lo) / step);
  const counts = new Array(bins).fill(0);
  for (const v of secs) counts[Math.max(0, Math.min(bins - 1, Math.floor((v - lo) / step)))] += 1;
  const top = Math.max(...counts), yStep = Math.max(1, Math.ceil(niceStep(top, 4)));
  const yMax = Math.ceil(top / yStep) * yStep;
  const X = (v) => PAD.l + ((v - lo) / (-2 * lo)) * (W - PAD.l - PAD.r);
  const Y = (n) => H - PAD.b - (n / yMax) * (H - PAD.t - PAD.b);
  const fmt = (v) => String(+v.toFixed(2)).replace('.', ',').replace('-', '−');
  let body = '';
  for (let n = 0; n <= yMax; n += yStep) body += line(PAD.l, Y(n), W - PAD.r, Y(n), 'rgba(255,255,255,.1)') + text(PAD.l - 6, Y(n) + 4, String(n), 'end');
  counts.forEach((n, i) => {
    const a = lo + i * step;
    if (n) body += `<rect x="${X(a) + 1}" y="${Y(n)}" width="${Math.max(1, X(a + step) - X(a) - 2)}" height="${Y(0) - Y(n)}" fill="${a < 0 ? THEME.css.player : THEME.css.gem}"><title>${fmt(a)} a ${fmt(a + step)} s: ${n}</title></rect>`;
  });
  const every = Math.max(1, Math.round(bins / 8));
  for (let i = 0; i <= bins; i += every) body += text(X(lo + i * step), H - PAD.b + 14, fmt(lo + i * step));
  body += line(X(0), PAD.t, X(0), Y(0), '#fff', 'stroke-dasharray="4 3"');
  body += text((PAD.l + W - PAD.r) / 2, H - 6, 'tu tiempo − el de la IA (s)');
  return legend([[THEME.css.player, 'tú más rápido'], [THEME.css.gem, 'IA más rápida (o igual)']])
    + svg(body, 'Histograma de la diferencia de tiempos')
    + `<table class="data"><thead><tr><th>diferencia (s)</th><th class="num">mapas</th></tr></thead><tbody>${counts.map((n, i) =>
      (n ? `<tr><td>${fmt(lo + i * step)} a ${fmt(lo + (i + 1) * step)}</td><td class="num">${n}</td></tr>` : '')).join('')}</tbody></table>`;
}

function learning(data) {
  if (!data.maps.length) return '<p class="muted">Repite algún mapa para ver cómo mejoras.</p>';
  const attempts = data.by_attempt.map((a) => a.attempt);
  const last = Math.max(2, ...attempts);
  const wins = data.maps.flatMap((m) => m.points.filter((p) => p.result === 'won').map((p) => p.frames));
  if (!wins.length) return '<p class="muted">Todavía no hay mapas repetidos que hayas completado.</p>';
  const ghost = median(data.maps.map((m) => m.ghost_frames).filter((f) => f != null));
  const top = Math.max(...wins, ghost || 0) / 60;
  const yStep = niceStep(top, 4), yMax = Math.ceil(top / yStep) * yStep;
  const X = (a) => PAD.l + 10 + ((a - 1) / (last - 1)) * (W - PAD.l - PAD.r - 20);
  const Y = (frames) => H - PAD.b - (frames / 60 / yMax) * (H - PAD.t - PAD.b);
  let body = '';
  for (let v = 0; v <= yMax; v += yStep) body += line(PAD.l, Y(v * 60), W - PAD.r, Y(v * 60), 'rgba(255,255,255,.1)') + text(PAD.l - 6, Y(v * 60) + 4, `${v} s`, 'end');
  for (let a = 1; a <= last; a += Math.max(1, Math.ceil(last / 15))) body += text(X(a), H - PAD.b + 14, String(a));
  for (const m of data.maps) {
    const pts = m.points.filter((p) => p.result === 'won');
    body += `<polyline fill="none" stroke="${THEME.css.player}" stroke-opacity=".35" points="${pts.map((p) => `${X(p.attempt)},${Y(p.frames)}`).join(' ')}"/>`;
    body += pts.map((p) => `<circle cx="${X(p.attempt)}" cy="${Y(p.frames)}" r="2.5" fill="${THEME.css.player}" fill-opacity=".55"><title>${m.preset} ${m.seed} · intento ${p.attempt}: ${fmtTime(p.frames)}</title></circle>`).join('');
  }
  const med = data.by_attempt.filter((a) => a.frames.n);
  body += `<polyline fill="none" stroke="${THEME.css.player}" stroke-width="3" points="${med.map((a) => `${X(a.attempt)},${Y(a.frames.median)}`).join(' ')}"/>`;
  body += med.map((a) => `<rect x="${X(a.attempt) - 4}" y="${Y(a.frames.median) - 4}" width="8" height="8" fill="${THEME.css.player}"/>`).join('');
  if (ghost != null) body += line(PAD.l, Y(ghost), W - PAD.r, Y(ghost), THEME.css.gem, 'stroke-width="2" stroke-dasharray="6 4"');
  body += text((PAD.l + W - PAD.r) / 2, H - 6, 'intento');
  return legend([[THEME.css.player, 'tu tiempo: mediana (gruesa) y cada mapa (fina)'], [THEME.css.gem, 'IA: mediana en esos mapas']])
    + svg(body, 'Tiempo por intento en los mapas repetidos')
    + `<table class="data"><thead><tr><th>intento</th><th class="num">mapas</th><th class="num">completados</th><th class="num">mediana (s)</th></tr></thead><tbody>${data.by_attempt.map((a) =>
      `<tr><td>${a.attempt}</td><td class="num">${a.n}</td><td class="num">${a.wins}</td><td class="num">${sec(a.frames.median)}</td></tr>`).join('')}</tbody></table>`;
}

function presetTable(data) {
  const row = (name, s) => `<tr><td>${name}</td><td class="num">${s.maps}</td><td class="num">${s.abandoned}</td><td class="num">${s.skipped}</td>
    <td class="num">${fmtProp(s.human)}</td><td class="num">${fmtProp(s.ghost)}</td>
    <td class="num">${sec(s.human_frames.median)}</td><td class="num">${sec(s.ghost_frames.median)}</td>
    <td class="num">${s.h2h.wins} / ${s.h2h.losses} / ${s.h2h.ties}</td><td class="num">${pval(s.h2h.p)}</td>
    <td class="num">${s.delta.n ? `${fmtDelta(s.delta.median)} (n=${s.delta.n})` : '–'}</td><td class="num">${pval(s.delta.p)}</td></tr>`;
  return `<div style="overflow:auto"><table class="data"><thead><tr><th>preset</th><th class="num">mapas</th><th class="num">abandonados</th><th class="num">saltados</th>
    <th class="num">completas tú</th><th class="num">completa la IA</th><th class="num">mediana tú (s)</th><th class="num">mediana IA (s)</th>
    <th class="num">ganas / pierdes / empates</th><th class="num">p (signos)</th><th class="num">diferencia mediana</th><th class="num">p (signos)</th></tr></thead>
    <tbody>${data.presets.map((s) => row(s.preset, s)).join('')}${data.presets.length > 1 ? row('<b>todos</b>', data.total) : ''}</tbody></table></div>
    <p class="muted small">Porcentajes con intervalo de Wilson al 95 % sobre las partidas terminadas (las abandonadas no cuentan). Las medianas de tiempo son sobre las partidas que cada uno completa; la diferencia mediana, sobre los mapas que completáis los dos (negativa = tú más rápido). Empates incluye los mapas que nadie completa.${data.total.unverified ? ` <b class="error">${data.total.unverified} partida(s) no verificadas excluidas.</b>` : ''}</p>`;
}

function raceTable(races) {
  if (!races.length) return '<p class="muted">Sin partidas.</p>';
  return `<div style="overflow:auto; max-height: 320px"><table class="data"><thead><tr><th>partida</th><th>jugador</th><th>modo</th><th>preset</th><th class="num">semilla</th>
    <th class="num">intento</th><th>resultado</th><th class="num">tiempo</th><th class="num">muertes</th><th>gana</th><th class="num">diferencia</th><th></th></tr></thead><tbody>${races.slice(-200).reverse().map((r) =>
    `<tr><td>${r.race_id}</td><td>${escapeHtml(r.player)}</td><td>${MODE_NAMES[r.mode] || r.mode}</td><td>${r.preset}</td><td class="num">${r.seed}</td>
     <td class="num">${r.attempt ?? '–'}</td><td>${RESULT_NAMES[r.result] || r.result}${r.verified === false ? ' <span class="badge bad">no verificada</span>' : ''}</td>
     <td class="num">${r.frames == null ? '–' : fmtTime(r.frames)}</td><td class="num">${r.deaths ?? '–'}</td><td>${WINNERS[r.head_to_head] || '–'}</td>
     <td class="num">${fmtDelta(r.delta_frames)}</td>
     <td>${r.result !== 'skipped' && r.steps ? `<button class="btn" data-replay="${r.race_id}" data-ghost="${escapeHtml(`${r.ghost.model_id}~${r.preset}~${r.seed}`)}">ver</button>` : ''}</td></tr>`).join('')}</tbody></table></div>`;
}

export async function renderRaceStats(main) {
  const filters = { player: '', mode: 'sample', model_id: '', first_only: true };
  try { Object.assign(filters, JSON.parse(localStorage.getItem('gtg.race.stats'))); } catch { /* first visit */ }
  let models;
  try {
    models = (await getJSON('/api/race/models')).models;
  } catch (e) {
    main.innerHTML = `<div class="empty error">✘ ${escapeHtml(e.message)}</div>`;
    return null;
  }
  main.innerHTML = `<div class="page-head"><h1>Carrera: estadísticas</h1><span class="spacer"></span><a class="btn" href="#/race">Jugar</a></div>
    <form class="filters">
      <label class="field">jugador<select name="player"></select></label>
      <label class="field">modo<select name="mode"><option value="">todos</option>${Object.entries(MODE_NAMES).map(([v, l]) => `<option value="${v}">${l}</option>`).join('')}</select></label>
      <label class="field">fantasma<select name="model_id"><option value="">todos</option>${models.map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label || m.id)}</option>`).join('')}</select></label>
      <label class="small"><input type="checkbox" name="first_only"> solo el primer intento de cada mapa</label>
      <a class="btn" data-x="csv" download>Exportar CSV</a><a class="btn" data-x="json" download>Exportar JSON</a>
    </form>
    <div data-r="body"></div>`;
  const form = main.querySelector('form');
  const body = main.querySelector('[data-r=body]');
  let sequence = 0;

  async function draw() {
    const mine = ++sequence;
    const query = new URLSearchParams({ ...filters, first_only: String(filters.first_only) }).toString();
    form.querySelector('[data-x=csv]').href = `/api/race/export.csv?${query}`;
    form.querySelector('[data-x=json]').href = `/api/race/export.json?${query}`;
    try {
      const [stats, list] = await Promise.all([getJSON(`/api/race/stats?${query}`), getJSON(`/api/race/races?${query}`)]);
      if (mine !== sequence) return;
      const players = [...new Set([...stats.players, filters.player].filter(Boolean))];
      form.elements.player.innerHTML = `<option value="">todos</option>${players.map((p) => `<option>${escapeHtml(p)}</option>`).join('')}`;
      form.elements.player.value = filters.player;
      if (!list.races.length) { body.innerHTML = '<div class="empty">No hay partidas con estos filtros.</div>'; return; }
      body.innerHTML = `<div class="card"><h2>Por preset</h2>${presetTable(stats)}</div>
        <div class="grid-cards race-charts">
          <div class="card"><h2>Diferencia de tiempos</h2>${histogram(stats.deltas)}</div>
          <div class="card"><h2>Curva de aprendizaje</h2>${learning(stats.learning)}</div>
        </div>
        <div class="card"><h2>Partidas</h2>${raceTable(list.races)}</div>`;
      body.querySelectorAll('[data-replay]').forEach((b) => {
        b.onclick = () => openPlayerDialog(`_race/${b.dataset.replay}`, { camera: 'full', ghosts: [`_ghost/${b.dataset.ghost}`] });
      });
    } catch (e) {
      if (mine === sequence) body.innerHTML = `<div class="empty error">✘ ${escapeHtml(e.message)}</div>`;
    }
  }

  form.elements.mode.value = filters.mode;
  form.elements.model_id.value = filters.model_id;
  form.elements.first_only.checked = filters.first_only;
  form.onchange = () => {
    Object.assign(filters, { player: form.elements.player.value, mode: form.elements.mode.value,
      model_id: form.elements.model_id.value, first_only: form.elements.first_only.checked });
    try { localStorage.setItem('gtg.race.stats', JSON.stringify(filters)); } catch { /* ignore */ }
    draw();
  };
  form.onsubmit = (e) => e.preventDefault();
  await draw();
  return null;
}
