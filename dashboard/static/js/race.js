// Race page: the human plays a room-chain map on the server's engine over a
// WebSocket and the network's episode on the same map is drawn as a ghost.
// The browser only sends the keys held and draws the frames it gets back.
import { TOKEN, getJSON, send } from './api.js';
import { drawFrame, THEME, FLAG } from './renderer.js';
import { fillPolygon, roundHalfUp, strokeRect1 } from './raster.js';
import { ReplayPlayer } from './player.js';
import { state } from './state.js';
import { escapeHtml, fmtInt } from './format.js';
import { toast } from './ui.js';

const VIEW_W = 240, VIEW_H = 160, TILE = 8, FPS = 60;
const PLAYER_KEY = 'gtg.race.player', SETUP_KEY = 'gtg.race.setup', KEYS_KEY = 'gtg.race.keys';
const DEFAULT_KEYS = { left: ['ArrowLeft', 'KeyA'], right: ['ArrowRight', 'KeyD'], jump: ['Space', 'KeyW', 'ArrowUp'] };
const ACTION_NAMES = { left: 'Izquierda', right: 'Derecha', jump: 'Saltar' };
const MODES = [['sample', 'Muestreo', 'El siguiente mapa sin jugar, en orden. Son los datos de la comparación.'],
  ['free', 'Libre', 'Elige preset y semilla.'],
  ['repeat', 'Repetir', 'Vuelve a un mapa ya jugado o saltado.']];

const load = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const save = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ } };

/** Engine frames -> "mm:ss.cc". */
export function fmtTime(frames) {
  if (frames == null) return '–';
  const cs = Math.round((frames * 100) / FPS);
  const two = (n) => String(n).padStart(2, '0');
  return `${two(Math.floor(cs / 6000))}:${two(Math.floor(cs / 100) % 60)}.${two(cs % 100)}`;
}
/** A difference of frames (human − network) -> "+1,23 s". */
export function fmtDelta(frames) {
  if (frames == null) return '–';
  return `${frames > 0 ? '+' : frames < 0 ? '−' : '±'}${(Math.abs(frames) / FPS).toFixed(2).replace('.', ',')} s`;
}
const deltaClass = (d) => (d < 0 ? 'ahead' : d > 0 ? 'behind' : '');
const keyName = (code) => ({ ArrowLeft: '←', ArrowRight: '→', ArrowUp: '↑', ArrowDown: '↓', Space: 'Espacio' }[code]
  || code.replace(/^Key|^Digit/, ''));
export const RESULT_NAMES = { won: 'llegó', timeout: 'sin tiempo', abandoned: 'abandonada', skipped: 'saltado' };

// -- a 3×5 pixel font for the labels drawn inside the 240×160 view --------------
const GLYPHS = {
  0: '111101101101111', 1: '010110010010111', 2: '111001111100111', 3: '111001111001111',
  4: '101101111001001', 5: '111100111001111', 6: '111100111101111', 7: '111001001001001',
  8: '111101111101111', 9: '111101111001111', ':': '000010000010000', '.': '000000000000010',
  A: '111101111101101', E: '111100110100111', I: '111010010010111', M: '101111111101101',
  T: '111010010010010', ' ': '000000000000000',
};
function pixelText(ctx, text, cx, y, color) {
  const x0 = Math.max(1, Math.min(VIEW_W - text.length * 4, Math.round(cx - (text.length * 4 - 1) / 2)));
  const y0 = Math.max(1, Math.min(VIEW_H - 6, Math.round(y)));
  ctx.fillStyle = 'rgba(0,0,0,.6)';
  ctx.fillRect(x0 - 1, y0 - 1, text.length * 4 + 1, 7);
  ctx.fillStyle = color;
  [...text].forEach((ch, k) => {
    const g = GLYPHS[ch] || GLYPHS[' '];
    for (let i = 0; i < 15; i++) if (g[i] === '1') ctx.fillRect(x0 + k * 4 + (i % 3), y0 + Math.floor(i / 3), 1, 1);
  });
}

// -- the ghost -------------------------------------------------------------------
function ghostModel(g) {
  const t = g.trajectory;
  const room = [];
  for (const [r, n] of t.room) for (let i = 0; i < n; i++) room.push(r);
  return {
    ...g, t, room, n: t.engine_steps,
    deathEvents: t.events.filter((e) => e.type === 'death'),
    gemFrame: t.events.find((e) => e.type === 'gem')?.t ?? null,
  };
}
const ghostAt = (g, step) => {
  const i = Math.min(step, g.n);
  return { i, x: g.t.xy[2 * i], y: g.t.xy[2 * i + 1], flags: g.t.flags[i], room: g.room[i],
    deaths: g.deathEvents.filter((e) => e.t <= i).length, over: step >= g.n };
};

/** Same sprite as the player, translucent, in the network's colour. */
function drawGhostSprite(ctx, g, step, camX, camY) {
  const color = THEME.css.gem;
  for (const e of g.deathEvents) {                 // a short cross where it died
    if (step < e.t || step > e.t + 45) continue;
    const x = roundHalfUp(e.x) - camX + 6, y = roundHalfUp(e.y) - camY + 8;
    ctx.fillStyle = color;
    for (let k = -4; k <= 4; k++) { ctx.fillRect(x + k, y + k, 2, 2); ctx.fillRect(x + k, y - k, 2, 2); }
  }
  const s = ghostAt(g, step);
  if (s.over && g.outcome !== 'won') return;        // out of time: gone
  const [pw, ph] = THEME.shapes.player_size;
  const px = roundHalfUp(s.x) - camX, py = roundHalfUp(s.y) - camY;
  ctx.globalAlpha = 0.4;
  ctx.fillStyle = color;
  ctx.fillRect(px, py, pw, ph);
  ctx.globalAlpha = 0.9;
  strokeRect1(ctx, px, py, pw, ph);
  if (s.flags & FLAG.GEM) {
    ctx.fillStyle = '#fff';
    fillPolygon(ctx, THEME.shapes.small_gem_polygon, px + THEME.shapes.carried_gem_offset[0], py + THEME.shapes.carried_gem_offset[1]);
  }
  ctx.globalAlpha = 1;
  if (px + pw < 0 || py + ph < 0 || px > VIEW_W || py > VIEW_H) return;
  pixelText(ctx, s.over ? `META ${fmtTime(g.frames)}` : 'IA', px + pw / 2, py - 8, color);
}

// -- the map of the chain of rooms -----------------------------------------------
function drawMinimap(canvas, level, you, ai, visited) {
  const rooms = level.source?.metadata?.rooms || [];
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 240;
  const scale = w / level.width;
  const h = Math.max(40, Math.round(level.height * scale));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = THEME.css.void;
  ctx.fillRect(0, 0, w, h);
  const box = ([c, r, bw, bh]) => [c * TILE * scale, r * TILE * scale, bw * TILE * scale, bh * TILE * scale];
  rooms.forEach((room, k) => {
    const [x, y, bw, bh] = box(room.box);
    ctx.fillStyle = visited.has(k + 1) ? THEME.css.platform : THEME.css.background;
    ctx.fillRect(x, y, bw, bh);
    ctx.strokeStyle = THEME.css.platform_top; ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, bw - 1, bh - 1);
    ctx.fillStyle = '#e8e9ef'; ctx.font = '10px system-ui'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(String(k + 1), x + 3, y + 2);
  });
  const dot = (x, y, fill, hollow) => {
    const px = (x + 6) * scale, py = (y + 8) * scale;
    ctx.fillStyle = ctx.strokeStyle = fill; ctx.lineWidth = 2;
    if (hollow) ctx.strokeRect(px - 4, py - 4, 8, 8);
    else ctx.fillRect(px - 3, py - 3, 6, 6);
  };
  if (!(you.flags & FLAG.GEM)) {
    ctx.fillStyle = THEME.css.player_won;
    const gx = (level.gem[0] + 4) * scale, gy = (level.gem[1] + 4) * scale;
    ctx.beginPath(); ctx.moveTo(gx, gy - 4); ctx.lineTo(gx + 4, gy); ctx.lineTo(gx, gy + 4); ctx.lineTo(gx - 4, gy); ctx.fill();
  }
  if (ai) dot(ai.x, ai.y, THEME.css.gem, true);
  dot(you.x, you.y, THEME.css.player, false);
}

// -- page ------------------------------------------------------------------------
export async function renderRace(main) {
  let disposed = false;
  let game = null;               // the live race
  let replay = null;             // result screen's player
  let screenKeys = null;         // keydown handler of the current screen
  const bindings = { ...DEFAULT_KEYS, ...load(KEYS_KEY, {}) };
  const setup = { mode: 'sample', preset: 'mix', model_id: '', seed: '', ...load(SETUP_KEY, {}) };
  let player = load(PLAYER_KEY, '');
  let models;

  const onKey = (e) => { if (screenKeys) screenKeys(e); };
  window.addEventListener('keydown', onKey, true);
  function leaveScreen() {
    screenKeys = null;
    if (replay) { replay.destroy(); replay = null; }
    if (game) { game.dispose(); game = null; }
    delete document.body.dataset.racing;
  }
  const cleanup = () => { disposed = true; leaveScreen(); window.removeEventListener('keydown', onKey, true); };

  try {
    models = await getJSON('/api/race/models');
  } catch (e) {
    main.innerHTML = `<div class="empty error">✘ ${escapeHtml(e.status === 404 ? 'Este servidor no tiene la API de carrera: reinicia el dashboard (python -m dashboard).' : e.message)}</div>`;
    return cleanup;
  }

  // -- start screen --------------------------------------------------------------
  async function menu() {
    leaveScreen();
    models = await getJSON('/api/race/models');
    if (disposed) return;
    if (!models.models.length) {
      main.innerHTML = `<div class="page-head"><h1>Carrera</h1></div>
        <div class="empty">Todavía no hay mapas con fantasma. Genera el pool:
        <code>python -m rl.ghosts --model runs/&lt;run&gt; --model-id &lt;id&gt; --presets rooms_mv_8 --num 50</code></div>`;
      return;
    }
    if (!models.models.some((m) => m.id === setup.model_id)) setup.model_id = models.default;
    main.innerHTML = `<div class="page-head"><h1>Carrera</h1><span class="muted small">tú contra la red, en el mismo mapa</span>
        <span class="spacer"></span><a class="btn" href="#/race/stats">Estadísticas</a></div>
      <div class="grid-cards race-menu">
        <form class="card race-setup" novalidate>
          <h2>Partida</h2>
          <label class="field">jugador<input type="text" name="player" maxlength="32" autocomplete="off" value="${escapeHtml(player)}" placeholder="tu nombre"></label>
          <fieldset><legend class="small">modo</legend>${MODES.map(([id, label, help]) =>
            `<label title="${help}"><input type="radio" name="mode" value="${id}" ${setup.mode === id ? 'checked' : ''}> ${label}</label>`).join('')}</fieldset>
          <p class="muted small" data-r="modehelp"></p>
          <label class="field">preset<select name="preset"></select></label>
          <label class="field">fantasma<select name="model_id">${models.models.map((m) =>
            `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label || m.id)}</option>`).join('')}</select></label>
          <div data-r="pick"></div>
          <div class="race-actions"><button class="btn primary" data-r="go" type="submit">Jugar</button>
            <button class="btn" data-r="skip" type="button" hidden>Saltar mapa</button></div>
          <p class="muted small">El tiempo son frames del motor (60 por segundo). No hay pausa: salir de la ventana abandona la partida. Al morir vuelves a la salida y el reloj sigue.</p>
        </form>
        <div class="card"><h2>Mapas sin jugar</h2><div data-r="pool"></div></div>
        <div class="card"><h2>Controles</h2><div data-r="controls"></div></div>
      </div>`;
    const form = main.querySelector('.race-setup');
    const part = (name) => main.querySelector(`[data-r=${name}]`);
    form.elements.model_id.value = setup.model_id;
    let target = null;             // {preset, seed} to be played
    let sequence = 0;

    function fillPresets() {
      const m = models.models.find((x) => x.id === setup.model_id);
      const have = models.presets.filter((p) => m.ghosts[p]);
      const options = (setup.mode === 'sample' ? [['mix', 'Mezcla (rota entre presets)']] : setup.mode === 'repeat' ? [['mix', 'Todos']] : [])
        .concat(have.map((p) => [p, p]));
      if (!options.some(([v]) => v === setup.preset)) setup.preset = options[0]?.[0] || '';
      form.elements.preset.innerHTML = options.map(([v, label]) => `<option value="${v}">${label}</option>`).join('');
      form.elements.preset.value = setup.preset;
      part('modehelp').textContent = MODES.find(([id]) => id === setup.mode)[2];
    }

    async function pool() {
      const el = part('pool');
      const view = await getJSON(`/api/race/pool?model_id=${encodeURIComponent(setup.model_id)}${player ? `&player=${encodeURIComponent(player)}` : ''}`);
      const rows = Object.entries(view.presets);
      if (!rows.length) { el.innerHTML = '<p class="muted">Este fantasma no tiene mapas verificados.</p>'; return; }
      el.innerHTML = `<table class="data"><thead><tr><th>preset</th><th class="num">sin jugar</th><th class="num">en el pool</th></tr></thead><tbody>${rows.map(([p, v]) =>
        `<tr><td>${p}</td><td class="num">${v.unplayed}</td><td class="num">${v.pool}</td></tr>`).join('')}</tbody></table>
        ${rows.filter(([, v]) => v.low).map(([p]) => `<p><span class="badge warn">quedan pocos en ${p}</span> <button class="btn" type="button" data-more="${p}">Generar 50 más</button></p>`).join('')}`;
      el.querySelectorAll('[data-more]').forEach((b) => { b.onclick = () => morePool(b.dataset.more, view.presets[b.dataset.more]); });
    }

    async function morePool(preset, v) {
      const top = v.top == null ? 0 : v.top - 77000000 + 1;
      const args = { model_id: setup.model_id, presets: preset, start_seed: 77000000, num: Math.min(1000, top + 50), workers: 4 };
      if (!state.jobsEnabled) { toast(`Lanza: python -m rl.ghosts --model-id ${args.model_id} --presets ${preset} --num ${args.num}`, 8000); return; }
      try { const job = await send('POST', '/api/jobs', { kind: 'race-pool', args }); toast(`Job ${job.id} encolado: generando mapas de ${preset}`); }
      catch (e) { toast(e.message); }
    }

    async function pick() {
      const mine = ++sequence;
      const el = part('pick'), go = part('go'), skip = part('skip');
      target = null; go.disabled = true; skip.hidden = true;
      const named = !!player;
      const stale = () => disposed || mine !== sequence;
      try {
        if (!named) { el.innerHTML = '<p class="muted small">Escribe tu nombre para empezar.</p>'; return; }
        if (setup.mode === 'sample') {
          const r = await getJSON(`/api/race/next?player=${encodeURIComponent(player)}&preset=${setup.preset}&model_id=${encodeURIComponent(setup.model_id)}`);
          if (stale()) return;
          target = r.map;
          el.innerHTML = target ? `<p>Siguiente: <b>${target.preset}</b> · semilla ${target.seed}</p>`
            : '<p class="badge warn">No quedan mapas sin jugar aquí.</p>';
          skip.hidden = !target;
        } else if (setup.mode === 'free') {
          const view = await getJSON(`/api/race/pool?model_id=${encodeURIComponent(setup.model_id)}&preset=${setup.preset}&player=${encodeURIComponent(player)}`);
          if (stale()) return;
          const maps = view.maps.filter((m) => m.playable);
          if (!maps.some((m) => String(m.seed) === String(setup.seed))) setup.seed = maps[0]?.seed ?? '';
          el.innerHTML = `<label class="field">semilla<select name="seed">${maps.map((m) =>
            `<option value="${m.seed}">${m.seed}${m.range !== 'pool' ? ` · ${m.range}` : ''}${m.seen ? ' · jugado' : ''}</option>`).join('')}</select></label>
            <button class="btn" type="button" data-r="random">Aleatorio del pool</button>`;
          const sel = el.querySelector('select');
          sel.value = String(setup.seed);
          const choose = () => { setup.seed = Number(sel.value); save(SETUP_KEY, setup); target = sel.value ? { preset: setup.preset, seed: setup.seed } : null; go.disabled = !target; };
          sel.onchange = choose;
          el.querySelector('[data-r=random]').onclick = () => {
            const fresh = maps.filter((m) => !m.seen);
            const from = fresh.length ? fresh : maps;
            if (from.length) { sel.value = String(from[Math.floor(Math.random() * from.length)].seed); choose(); }
          };
          choose();
          return;
        } else {
          const list = await playedMaps();
          if (stale()) return;
          el.innerHTML = list.length ? `<label class="field">mapa<select name="map">${list.map((m, i) =>
            `<option value="${i}">${m.preset} · ${m.seed} · ${m.attempts} intento(s)${m.best != null ? ` · mejor ${fmtTime(m.best)}` : ''}</option>`).join('')}</select></label>`
            : '<p class="muted small">Todavía no has jugado ningún mapa con este fantasma.</p>';
          const sel = el.querySelector('select');
          if (sel) { sel.onchange = () => { target = list[Number(sel.value)]; }; target = list[0]; }
        }
        go.disabled = !target;
      } catch (e) {
        if (!stale()) el.innerHTML = `<p class="error">✘ ${escapeHtml(e.message)}</p>`;
      }
    }

    async function playedMaps() {
      const { races } = await getJSON(`/api/race/races?player=${encodeURIComponent(player)}&model_id=${encodeURIComponent(setup.model_id)}`);
      const view = await getJSON(`/api/race/pool?model_id=${encodeURIComponent(setup.model_id)}`);
      const maps = new Map();
      for (const r of races) {                       // newest last
        if (setup.preset !== 'mix' && r.preset !== setup.preset) continue;
        if (!view.presets[r.preset]) continue;
        const key = `${r.preset}|${r.seed}`;
        const m = maps.get(key) || { preset: r.preset, seed: r.seed, attempts: 0, best: null };
        if (r.result !== 'skipped') m.attempts += 1;
        if (r.result === 'won') m.best = m.best == null ? r.frames : Math.min(m.best, r.frames);
        maps.delete(key); maps.set(key, m);
      }
      return [...maps.values()].reverse();
    }

    const refresh = () => { save(SETUP_KEY, setup); fillPresets(); pool().catch((e) => toast(e.message)); pick(); };
    let typing = null;
    form.elements.player.oninput = () => {
      player = form.elements.player.value.trim().toLowerCase();
      save(PLAYER_KEY, player);
      clearTimeout(typing);
      typing = setTimeout(() => { pool().catch(() => {}); pick(); }, 300);
    };
    form.querySelectorAll('[name=mode]').forEach((r) => { r.onchange = () => { setup.mode = r.value; refresh(); }; });
    form.elements.preset.onchange = () => { setup.preset = form.elements.preset.value; save(SETUP_KEY, setup); pick(); };
    form.elements.model_id.onchange = () => { setup.model_id = form.elements.model_id.value; refresh(); };
    form.onsubmit = (e) => {
      e.preventDefault();
      if (target && player) play({ preset: target.preset, seed: target.seed, mode: setup.mode, model_id: setup.model_id, mix: setup.preset === 'mix' });
    };
    part('skip').onclick = async () => {
      if (!target) return;
      part('skip').disabled = true;
      try { await send('POST', '/api/race/skip', { player, preset: target.preset, seed: target.seed, model_id: setup.model_id }); }
      catch (e) { toast(e.message); }
      part('skip').disabled = false;
      pool().catch(() => {}); pick();
    };
    controls(part('controls'));
    refresh();
  }

  function controls(el) {
    let waiting = null;
    const draw = () => {
      el.innerHTML = `<table class="data"><tbody>${Object.keys(DEFAULT_KEYS).map((a) => `<tr><td>${ACTION_NAMES[a]}</td>
        <td>${bindings[a].map((c) => `<button type="button" class="btn race-key" data-del="${a}:${c}" title="Quitar" aria-label="Quitar ${keyName(c)} de ${ACTION_NAMES[a]}"><kbd>${keyName(c)}</kbd> ×</button>`).join(' ') || '<span class="muted">sin tecla</span>'}</td>
        <td><button type="button" class="btn" data-add="${a}">${waiting === a ? 'pulsa una tecla…' : 'Añadir'}</button></td></tr>`).join('')}</tbody></table>
        <p class="muted small">Dos direcciones opuestas se anulan. <kbd>Esc</kbd> abandona la partida.</p>
        <button type="button" class="btn" data-reset>Restablecer</button>`;
      el.querySelectorAll('[data-del]').forEach((b) => {
        b.onclick = () => { const [a, c] = b.dataset.del.split(':'); bindings[a] = bindings[a].filter((x) => x !== c); save(KEYS_KEY, bindings); draw(); };
      });
      el.querySelectorAll('[data-add]').forEach((b) => { b.onclick = () => { waiting = b.dataset.add; b.blur(); draw(); }; });
      el.querySelector('[data-reset]').onclick = () => { Object.assign(bindings, structuredClone(DEFAULT_KEYS)); save(KEYS_KEY, bindings); waiting = null; draw(); };
    };
    screenKeys = (e) => {
      if (!waiting) return;
      e.preventDefault(); e.stopPropagation();
      if (e.code !== 'Escape') {
        for (const a of Object.keys(bindings)) bindings[a] = bindings[a].filter((c) => c !== e.code);
        bindings[waiting] = [...bindings[waiting], e.code];
        save(KEYS_KEY, bindings);
      }
      waiting = null; draw();
    };
    draw();
  }

  // -- the game --------------------------------------------------------------------
  function play(spec) {
    leaveScreen();
    document.body.dataset.racing = '1';            // the dashboard's shortcuts stay quiet
    document.activeElement?.blur();
    main.innerHTML = `<div class="race-game">
        <div class="race-hud" role="status" aria-live="off">
          <div class="race-clock"><span data-h="time">00:00.00</span><span class="muted small" data-h="frames">0 frames</span></div>
          <div class="race-side you"><b>TÚ</b> <span data-h="you">–</span></div>
          <div class="race-side ai"><b>IA</b> <span data-h="ai">–</span></div>
          <div class="race-split" data-h="split"></div>
          <span class="spacer"></span>
          <span class="muted small" data-h="info"></span>
          <button class="btn" data-h="abort">Abandonar (Esc)</button>
        </div>
        <div class="race-body">
          <div class="race-stage"><canvas width="${VIEW_W}" height="${VIEW_H}" aria-label="Vista del juego"></canvas>
            <div class="race-banner" data-h="banner">Preparando el mapa…</div><div class="race-flash"></div></div>
          <div class="race-side-panel"><canvas class="race-map" aria-label="Mapa de la cadena de salas"></canvas>
            <p class="muted small">■ tú · □ IA · ◆ gema</p></div>
        </div>
      </div>`;
    const h = (name) => main.querySelector(`[data-h=${name}]`);
    const stage = main.querySelector('.race-stage');
    const canvas = stage.querySelector('canvas');
    const ctx = canvas.getContext('2d');
    const map = main.querySelector('.race-map');
    const flash = main.querySelector('.race-flash');

    const held = new Set();
    let seq = 0, level = null, ghost = null, frame = null, ready = null, ended = false, dirty = false;
    let rooms = 0, splits = new Map(), visited = new Set([1]), raf = 0;
    const rtt = [];
    const ws = new WebSocket(`ws://${location.host}/api/race/play`, ['gtg', `token.${TOKEN}`]);
    const sendMsg = (obj) => { if (ws.readyState === 1) ws.send(JSON.stringify(obj)); };
    const percentile = (q) => {
      if (!rtt.length) return null;
      const v = [...rtt].sort((a, b) => a - b);
      return Math.round(v[Math.round(q * (v.length - 1))] * 100) / 100;
    };
    const down = (a) => bindings[a].some((c) => held.has(c));
    let sent = '';
    const sendKeys = (force) => {
      const keys = { left: down('left'), right: down('right'), jump: down('jump') };
      const now = `${+keys.left}${+keys.right}${+keys.jump}`;
      if (!force && now === sent) return;
      sent = now;
      sendMsg({ type: 'keys', seq: ++seq, ...keys, ...(rtt.length ? { rtt: { p50: percentile(0.5), p95: percentile(0.95) } } : {}) });
    };
    const bound = (code) => Object.values(bindings).some((list) => list.includes(code));
    const abort = () => { if (!ended) sendMsg({ type: 'abort' }); };

    screenKeys = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === 'Escape') { e.preventDefault(); e.stopPropagation(); abort(); return; }
      if (!bound(e.code)) return;
      e.preventDefault(); e.stopPropagation();
      if (e.repeat) return;                        // the state of the keys, not the events
      held.add(e.code); sendKeys();
    };
    const up = (e) => { if (held.delete(e.code)) { e.preventDefault(); sendKeys(); } };
    const hidden = () => { if (document.hidden) abort(); };
    window.addEventListener('keyup', up, true);
    window.addEventListener('blur', abort);
    document.addEventListener('visibilitychange', hidden);
    const heartbeat = setInterval(() => sendKeys(true), 50);
    const ping = setInterval(() => sendMsg({ type: 'ping', t: performance.now() }), 500);

    function fit() {
      const w = stage.clientWidth, hgt = stage.clientHeight;
      const s = Math.max(1, Math.floor(Math.min(w / VIEW_W, hgt / VIEW_H)));
      canvas.style.width = `${VIEW_W * s}px`; canvas.style.height = `${VIEW_H * s}px`;
      dirty = true;
    }
    const ro = new ResizeObserver(fit);
    ro.observe(stage);

    function draw() {
      raf = requestAnimationFrame(draw);
      if (!dirty || !level || !frame) return;
      dirty = false;
      const [cx, cy] = frame.cam;
      drawFrame(ctx, level, { x: frame.x, y: frame.y, flags: frame.flags, t: frame.step }, cx, cy, VIEW_W, VIEW_H);
      drawGhostSprite(ctx, ghost, frame.step, cx, cy);
      const ai = ghostAt(ghost, frame.step);
      h('time').textContent = fmtTime(frame.step);
      h('frames').textContent = `${fmtInt(frame.step)} frames`;
      h('you').textContent = `sala ${frame.room}/${rooms} · ${frame.deaths} muerte(s)${frame.flags & FLAG.GEM ? ' · con gema' : ''}`;
      h('ai').textContent = `sala ${ai.room}/${rooms} · ${ai.deaths} muerte(s)${ai.over ? (ghost.outcome === 'won' ? ` · META ${fmtTime(ghost.frames)}` : ' · sin tiempo') : ai.flags & FLAG.GEM ? ' · con gema' : ''}`;
      drawMinimap(map, level, frame, ai.over && ghost.outcome !== 'won' ? null : ai, visited);
    }
    raf = requestAnimationFrame(draw);

    function split(s) {
      splits.set(s.room, s.frame);
      const theirs = ghost.room_frames?.[s.room - 1];
      const el = h('split');
      if (theirs == null) { el.className = 'race-split ahead'; el.textContent = `Sala ${s.room}: la IA no llegó`; return; }
      const d = s.frame - theirs;
      el.className = `race-split ${deltaClass(d)}`;
      el.textContent = `Sala ${s.room}: ${fmtDelta(d)}`;
    }

    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === 'frame') {
        frame = m; dirty = true;
        visited.add(m.room);
        if (m.split) split(m.split);
        if (m.died) { flash.classList.remove('on'); void flash.offsetWidth; flash.classList.add('on'); }
      } else if (m.type === 'pong') {
        rtt.push(performance.now() - m.t);
        if (rtt.length > 400) rtt.shift();
      } else if (m.type === 'ready') {
        ready = m; level = m.level; ghost = ghostModel(m.ghost); frame = m.frame;
        rooms = level.source?.metadata?.rooms?.length || 1;
        h('info').textContent = `${m.preset} · ${m.seed} · intento ${m.attempt}${m.ghost.ood ? ' · IA fuera de su rango (más de 8 salas)' : ''}`;
        fit();
      } else if (m.type === 'countdown') {
        h('banner').textContent = String(m.n);
        if (m.n === 1) setTimeout(() => { const b = h('banner'); if (b && b.textContent === '1') b.hidden = true; }, 950);
        sendKeys(true);
      } else if (m.type === 'end') {
        ended = true;
        result(m, ready, ghost, splits, spec);
      } else if (m.type === 'error') {
        ended = true;
        toast(m.detail, 6000);
        menu();
      }
    };
    ws.onclose = () => {
      if (ended || !game || game.ws !== ws) return;
      ended = true;
      toast('Conexión perdida: la partida queda como abandonada.', 6000);
      menu();
    };
    ws.onopen = () => sendMsg({ type: 'start', ...spec, player, client: { ua: navigator.userAgent.slice(0, 200), keys: JSON.stringify(bindings) } });
    h('abort').onclick = () => { h('abort').blur(); abort(); };

    game = {
      ws,
      dispose() {
        abort();
        ended = true;
        ws.close();
        clearInterval(heartbeat); clearInterval(ping); cancelAnimationFrame(raf); ro.disconnect();
        window.removeEventListener('keyup', up, true);
        window.removeEventListener('blur', abort);
        document.removeEventListener('visibilitychange', hidden);
      },
      rtt: () => ({ n: rtt.length, p50: percentile(0.5), p95: percentile(0.95) }),
    };
  }

  // -- result ----------------------------------------------------------------------
  function result(end, ready, ghost, splits, spec) {
    leaveScreen();
    const shownAt = performance.now();
    const headline = end.result === 'abandoned' ? 'Partida abandonada'
      : { human: '¡Has ganado!', ghost: 'Gana la IA', tie: 'Empate', both_timeout: 'Nadie llegó a tiempo' }[end.head_to_head];
    const rooms = ready.level.source?.metadata?.rooms?.length || 1;
    const rows = [];
    for (let k = 2; k <= rooms; k++) {
      const mine = end.room_frames?.[k - 1], theirs = ghost.room_frames?.[k - 1];
      const d = mine != null && theirs != null ? mine - theirs : null;
      rows.push([`entrar en la sala ${k}`, mine, theirs, d]);
    }
    rows.push(['meta', end.result === 'won' ? end.frames : null, ghost.outcome === 'won' ? ghost.frames : null, end.delta_frames]);
    const cell = (f) => (f == null ? '–' : fmtTime(f));
    main.innerHTML = `<div class="page-head"><h1>${headline}</h1>
        <span class="muted small">${ready.preset} · semilla ${ready.seed} · intento ${end.attempt} · ${end.race_id}</span>
        ${end.verified ? '<span class="badge ok">✔ verificada</span>' : '<span class="badge bad">✘ no verificada (es un bug)</span>'}</div>
      <div class="split">
        <div class="card">
          <div class="rs-tiles">
            <div class="rs-stat"><div class="muted small">tú</div><div class="rs-big">${end.result === 'won' ? fmtTime(end.frames) : RESULT_NAMES[end.result]}</div><div class="muted small">${end.frames != null ? `${fmtInt(end.frames)} frames · ` : ''}${end.deaths} muerte(s)</div></div>
            <div class="rs-stat"><div class="muted small">IA</div><div class="rs-big">${ghost.outcome === 'won' ? fmtTime(ghost.frames) : RESULT_NAMES[ghost.outcome]}</div><div class="muted small">${fmtInt(ghost.frames)} frames · ${ghost.deaths} muerte(s)</div></div>
            <div class="rs-stat"><div class="muted small">diferencia</div><div class="rs-big ${deltaClass(end.delta_frames)}">${fmtDelta(end.delta_frames)}</div><div class="muted small">${end.delta_frames != null ? `${end.delta_frames > 0 ? '+' : ''}${end.delta_frames} frames` : 'solo si llegáis los dos'}</div></div>
          </div>
          <table class="data"><thead><tr><th>parcial</th><th class="num">tú</th><th class="num">IA</th><th class="num">diferencia</th></tr></thead><tbody>${rows.map(([label, mine, theirs, d]) =>
            `<tr><td>${label}</td><td class="num">${cell(mine)}</td><td class="num">${cell(theirs)}</td><td class="num ${deltaClass(d)}">${fmtDelta(d)}</td></tr>`).join('')}</tbody></table>
          <div class="race-actions">
            <button class="btn primary" data-a="next">Siguiente mapa (Enter)</button>
            <button class="btn" data-a="again">Repetir este mapa</button>
            <button class="btn" data-a="replay">Ver repetición</button>
            <button class="btn" data-a="menu">Volver</button>
          </div>
          <p class="muted small">Tú decides cada frame; la red, cada 4. Tú ves la sala entera; la red, un recorte local con los enemigos ahora y un poco después.</p>
        </div>
        <div class="card race-replay" hidden></div>
      </div>`;
    const button = (a) => main.querySelector(`[data-a=${a}]`);

    async function next() {
      try {
        if (spec.mode === 'sample') {
          const r = await getJSON(`/api/race/next?player=${encodeURIComponent(player)}&preset=${spec.mix ? 'mix' : ready.preset}&model_id=${encodeURIComponent(spec.model_id)}`);
          if (r.map) { play({ ...spec, preset: r.map.preset, seed: r.map.seed }); return; }
          toast('No quedan mapas sin jugar.');
        } else if (spec.mode === 'free') {
          const view = await getJSON(`/api/race/pool?model_id=${encodeURIComponent(spec.model_id)}&preset=${ready.preset}&player=${encodeURIComponent(player)}`);
          const fresh = view.maps.filter((m) => m.playable && !m.seen);
          if (fresh.length) { play({ ...spec, preset: ready.preset, seed: fresh[Math.floor(Math.random() * fresh.length)].seed }); return; }
          toast('Ya has jugado todos los mapas de este preset.');
        }
        await menu();
      } catch (e) { toast(e.message); menu(); }
    }
    button('next').onclick = next;
    button('again').onclick = () => play({ ...spec, preset: ready.preset, seed: ready.seed, mode: 'repeat' });
    button('menu').onclick = () => menu();
    button('replay').onclick = () => {
      const box = main.querySelector('.race-replay');
      box.hidden = false;
      if (replay) replay.destroy();
      replay = new ReplayPlayer(box, { loop: true, camera: 'full', ghosts: [`_ghost/${spec.model_id}~${ready.preset}~${ready.seed}`] });
      replay.load(`_race/${end.race_id}`);
    };
    screenKeys = (e) => {
      // a jump still held when the race ends must not press a button
      if (performance.now() - shownAt < 800) { e.preventDefault(); e.stopPropagation(); return; }
      if (e.code === 'Enter' && !e.target.closest('button, a, input, select')) { e.preventDefault(); e.stopPropagation(); next(); }
    };
  }

  await menu();
  return cleanup;
}
