// Motore automatico: tracciamento articolazioni (MediaPipe Pose, gratuito, sul dispositivo)
// + regole di Morgana per esercizio (dalle sue correzioni Canva) + montaggio del video.
window.POSE = (() => {
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task';
let landmarker = null, lastTs = 0; // i tempi passati al rilevatore devono sempre crescere, anche tra un'analisi e l'altra
async function load(onMsg) {
  if (landmarker) return landmarker;
  onMsg && onMsg('Carico il rilevatore delle articolazioni (solo la prima volta)…');
  const vis = await import(MP + '/vision_bundle.mjs');
  const fs = await vis.FilesetResolver.forVisionTasks(MP + '/wasm');
  const opts = d => ({ baseOptions: { modelAssetPath: MODEL, delegate: d }, runningMode: 'VIDEO', numPoses: 1, minPoseDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  try { landmarker = await vis.PoseLandmarker.createFromOptions(fs, opts('GPU')); }
  catch (e) { landmarker = await vis.PoseLandmarker.createFromOptions(fs, opts('CPU')); }
  return landmarker;
}
// rilevamento sul fotogramma esatto già estratto (stessa immagine dello stop → segni perfettamente sopra)
async function detectImage(canvas, t) { if (window.__POSE_MOCK) return window.__POSE_MOCK(t); try { const lmk = await load(); lastTs += 40; const r = lmk.detectForVideo(canvas, Math.round(lastTs)); if (r && r.landmarks && r.landmarks[0]) return r.landmarks[0].map(p => [+p.x.toFixed(4), +p.y.toFixed(4), +(p.visibility ?? 1).toFixed(2), +(p.z || 0).toFixed(3)]); } catch (e) { landmarker = null; } return null; }
// tracking: video element già caricato, seek() fornito dall'app
async function track(video, seek, a, b, onProgress) {
  const fps = 15, out = [];
  const n = Math.max(2, Math.round((b - a) * fps));
  const mock = window.__POSE_MOCK;
  const lmk = mock ? null : await load(onProgress);
  let ts = lastTs + 1000;
  for (let i = 0; i <= n; i++) {
    const t = a + (b - a) * i / n;
    let lm = null;
    if (mock) lm = mock(t);
    else {
      await seek(t);
      let r; try { r = lmk.detectForVideo(video, Math.round(ts)); } catch (e) { landmarker = null; throw new Error('Il rilevatore si è bloccato: riprova'); } ts += 1000 / fps; lastTs = ts;
      if (r && r.landmarks && r.landmarks[0]) lm = r.landmarks[0].map(p => [+p.x.toFixed(4), +p.y.toFixed(4), +(p.visibility ?? 1).toFixed(2), +(p.z || 0).toFixed(3)]);
    }
    if (lm) out.push({ t: +t.toFixed(3), lm });
    onProgress && onProgress(`Seguo le articolazioni… ${Math.round(i / n * 100)}%`);
  }
  return mock ? out : smoothFrames(out);
}

/* ---------- geometria ---------- */
const I = { naso: 0, orecchio: [7, 8], spalla: [11, 12], gomito: [13, 14], polso: [15, 16], anca: [23, 24], ginocchio: [25, 26], caviglia: [27, 28], tallone: [29, 30], punta: [31, 32] };
let AR = 9 / 16;
let REC = null;
const P = (f, name, s) => { const i = Array.isArray(I[name]) ? I[name][s] : I[name]; if (REC) REC.add(i); const p = f.lm[i]; return [p[0] * AR, p[1]]; };
const N = q => [q[0] / AR, q[1]];               // torna a coordinate normalizzate
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const len = v => Math.hypot(v[0], v[1]);
const ang = (a, b, c) => { const u = sub(a, b), v = sub(c, b); const d = (u[0] * v[0] + u[1] * v[1]) / (len(u) * len(v) || 1); return Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI; };
const inclV = (top, bot) => { const v = sub(top, bot); return Math.atan2(Math.abs(v[0]), Math.abs(v[1])) * 180 / Math.PI; }; // dal verticale
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const torso = (f, s) => len(sub(P(f, 'spalla', s), P(f, 'anca', s))) || 0.3;
const vis = (f, s) => [11, 13, 15, 23, 25, 27].map(i => f.lm[i + s][2] - 2 * (f.lm[i + s][3] || 0)).reduce((x, y) => x + y, 0); // lato più visibile e più vicino al telefono

/* ---------- ripetizioni ---------- */
function smooth(a, w = 2) { return a.map((_, i) => { let s = 0, n = 0; for (let j = i - w; j <= i + w; j++) if (a[j] != null) { s += a[j]; n++; } return s / n; }); }
function findReps(frames, sig, keyIs) {
  const s = smooth(frames.map(f => keyIs === 'max' ? sig(f) : -sig(f)));
  const mn = Math.min(...s), mx = Math.max(...s), rg = mx - mn || 1, n = s.length;
  const gap = Math.max(3, Math.round(0.7 * 15));
  const keys = [];
  for (let i = 0; i < n; i++) {
    if (s[i] < mn + 0.6 * rg) continue;
    let isMax = true; for (let j = Math.max(0, i - gap); j <= Math.min(n - 1, i + gap); j++) if (s[j] > s[i]) { isMax = false; break; }
    if (isMax && (!keys.length || i - keys[keys.length - 1] > gap)) keys.push(i);
  }
  if (!keys.length) keys.push(s.indexOf(mx));
  const argmin = (a, b) => { let k = a; for (let i = a; i <= b; i++) if (s[i] < s[k]) k = i; return k; };
  return keys.map((k, r) => ({ start: argmin(r ? keys[r - 1] : 0, k), key: k, end: argmin(k, r < keys.length - 1 ? keys[r + 1] : n - 1) }));
}

/* ---------- regole per esercizio (dalle correzioni Canva di Morgana) ----------
   fase: 'chiave' = punto di lavoro della ripetizione, 'partenza' = inizio, 'escursione' = variazione nella ripetizione
   ogni regola: misura -> valore; ok se min<=valore<=max. "disegna" restituisce segni rossi/verdi e posizione corretta */
const lines = (...pairs) => pairs.map(([a, b]) => [N(a), N(b)]);
const R = {};
R['Affondo bulgaro (split squat bulgaro)'] = {
  vista: 'Laterale', frase: 'Peso su punta e centro del piede',
  ctx: fr => { const yl = fr.reduce((s, f) => s + f.lm[27][1], 0), yr = fr.reduce((s, f) => s + f.lm[28][1], 0); return { s: yl >= yr ? 0 : 1 }; },
  segnale: (f, c) => mid(P(f, 'anca', 0), P(f, 'anca', 1))[1], chiave: 'max',
  regole: [
    { id: 'tibia', nome: 'Inclinazione tibia', err: 'Ginocchio fuori linea', ok: 'Ginocchio in linea con la caviglia', fase: 'chiave', min: 0, max: 10, u: '°',
      misura: (f, c) => inclV(P(f, 'ginocchio', c.s), P(f, 'caviglia', c.s)),
      disegna: (f, c) => { const k = P(f, 'ginocchio', c.s), a = P(f, 'caviglia', c.s), L = len(sub(k, a));
        return { rosso: lines([k, a]), verde: lines([a, [a[0], a[1] - L]]), fix: { ginocchio: N([a[0], a[1] - L]) }, cerchio: N(k) }; } },
    { id: 'prof', nome: 'Profondità (anca rispetto al ginocchio)', err: 'Discesa poco profonda', ok: "Scendi con l'anca sotto il parallelo", fase: 'chiave', min: -90, max: 10, u: '°',
      misura: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return Math.atan2(k[1] - h[1], Math.abs(k[0] - h[0])) * 180 / Math.PI; },
      disegna: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return { rosso: lines([h, k]), verde: lines([[h[0], k[1]], k]), fix: { anca: N([h[0], k[1]]) }, cerchio: N(h) }; } },
    { id: 'busto', nome: 'Stabilità del busto (escursione)', err: 'Busto che oscilla', ok: 'Busto fermo', fase: 'escursione', min: 0, max: 15, u: '°',
      misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'anca', c.s)),
      disegna: (f, c, f0) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), s0 = P(f0, 'spalla', c.s), h0 = P(f0, 'anca', c.s); const d = sub(s0, h0); return { rosso: lines([s, h]), verde: lines([h, [h[0] + d[0], h[1] + d[1]]]), fix: { spalla: N([h[0] + d[0], h[1] + d[1]]) } }; } }],
  visive: [['Peso sul tallone', 'Peso su punta e centro del piede']] };
R['Squat (bilanciere o multipower)'] = {
  vista: 'Laterale', frase: 'Addome contratto, lombare neutra',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }),
  segnale: f => mid(P(f, 'anca', 0), P(f, 'anca', 1))[1], chiave: 'max',
  regole: [
    { id: 'prof', nome: 'Profondità (coscia rispetto al parallelo)', err: 'Discesa poco profonda', ok: 'Scendi fino a cosce parallele o più giù', fase: 'chiave', min: -90, max: 10, u: '°',
      misura: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return Math.atan2(k[1] - h[1], Math.abs(k[0] - h[0])) * 180 / Math.PI; },
      disegna: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return { rosso: lines([h, k]), verde: lines([[h[0], k[1]], k]), fix: { anca: N([h[0], k[1]]) }, cerchio: N(h) }; } },
    { id: 'busto', nome: 'Inclinazione del busto', err: 'Busto che crolla in avanti', ok: 'Petto alto, busto controllato', fase: 'chiave', min: 0, max: 55, u: '°',
      misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'anca', c.s)),
      disegna: (f, c) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), L = len(sub(s, h)), a = 45 * Math.PI / 180, dir = Math.sign(s[0] - h[0]) || 1; const t = [h[0] + dir * L * Math.sin(a), h[1] - L * Math.cos(a)]; return { rosso: lines([s, h]), verde: lines([h, t]), fix: { spalla: N(t) } }; } }],
  visive: [['Gluteo indietro, lombare inarcata', 'Addome contratto, lombare neutra'], ['Talloni che si staccano', 'Spingi con tutto il piede']] };
const altezzaBraccio = (s) => ({ id: 'alt' + s, nome: 'Altezza del braccio rispetto alla spalla', err: 'Braccio oltre la spalla', ok: "Fino all'altezza della spalla", fase: 'chiave', min: -100, max: 12, u: '%',
  misura: (f) => (P(f, 'spalla', s)[1] - P(f, 'polso', s)[1]) / torso(f, s) * 100,
  disegna: (f) => { const sp = P(f, 'spalla', s), w = P(f, 'polso', s); return { rosso: lines([sp, w]), verde: lines([sp, [w[0], sp[1]]]), fix: { polso: N([w[0], sp[1]]), _s: s }, cerchio: N(w) }; } });
const spallaSale = (s) => ({ id: 'trap' + s, nome: 'Elevazione della spalla (distanza orecchio-spalla)', err: 'Spalla che sale', ok: "Spalla bassa, lontana dall'orecchio", fase: 'escursione', min: 0, max: 15, u: '%',
  misura: (f) => len(sub(P(f, 'orecchio', s), P(f, 'spalla', s))) / torso(f, s) * 100,
  disegna: (f, c, f0) => { const e = P(f, 'orecchio', s), sp = P(f, 'spalla', s), d0 = sub(P(f0, 'spalla', s), P(f0, 'orecchio', s)); const t = [e[0] + d0[0], e[1] + d0[1]]; return { rosso: lines([e, sp]), verde: lines([e, t]), fix: { spalla: N(t), _s: s }, cerchio: N(sp) }; } });
const gomitoDisteso = (s) => ({ id: 'gom' + s, nome: 'Estensione del gomito', err: 'Braccio piegato', ok: 'Gomito disteso', fase: 'chiave', min: 150, max: 180, u: '°',
  misura: (f) => ang(P(f, 'spalla', s), P(f, 'gomito', s), P(f, 'polso', s)),
  disegna: (f) => { const sp = P(f, 'spalla', s), g = P(f, 'gomito', s), w = P(f, 'polso', s); const d = sub(g, sp), L = len(sub(w, g)), u = [d[0] / len(d), d[1] / len(d)]; const t = [g[0] + u[0] * L, g[1] + u[1] * L]; return { rosso: lines([sp, g], [g, w]), verde: lines([g, t]), fix: { polso: N(t), _s: s }, cerchio: N(g) }; } });
R['Alzate laterali su panca inclinata'] = {
  vista: 'Laterale', frase: 'Schiena dritta, spalle e bacino in linea',
  ctx: fr => { const w = s => fr.reduce((m, f) => Math.max(m, -f.lm[15 + s][1]), -9); return { s: w(0) >= w(1) ? 0 : 1 }; },
  segnale: (f, c) => f.lm[15 + c.s][1], chiave: 'min', regoleF: c => [gomitoDisteso(c.s), spallaSale(c.s), altezzaBraccio(c.s)],
  visive: [['Schiena curva, spalle e bacino non in linea', 'Schiena dritta, spalle e bacino in linea']] };
R['Alzate laterali'] = {
  vista: 'Posteriore', frase: 'Scapole non troppo vicine',
  ctx: () => ({ s: 0 }), segnale: f => (f.lm[15][1] + f.lm[16][1]) / 2, chiave: 'min',
  regoleF: () => [gomitoDisteso(0), gomitoDisteso(1), altezzaBraccio(0), altezzaBraccio(1), spallaSale(0), spallaSale(1)].map(r => Object.assign(r, { nome: r.nome + (r.id.endsWith('0') ? ' · braccio sinistro' : ' · braccio destro') })),
  visive: [['Scapole troppo vicine', 'Scapole che si allontanano tra loro']] };
R['Panca piana'] = {
  vista: 'Laterale', frase: 'Arco lombare prima di partire',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }), segnale: f => (f.lm[15][1] + f.lm[16][1]) / 2, chiave: 'max', regole: [],
  visive: [['Scapole che si aprono', 'Scapole chiuse, spalle bloccate'], ['Schiena piatta sulla panca', 'Arco lombare prima di partire']] };
R['Hip thrust'] = {
  vista: 'Laterale', frase: 'Mento al petto, scendi meno, addome attivo',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }), segnale: f => mid(P(f, 'anca', 0), P(f, 'anca', 1))[1], chiave: 'min',
  regole: [
    { id: 'ext', nome: "Estensione d'anca in alto (spalla-anca-ginocchio)", err: 'Bacino che non sale', ok: 'Sali di più, in contrazione', fase: 'chiave', min: 165, max: 185, u: '°',
      misura: (f, c) => ang(P(f, 'spalla', c.s), P(f, 'anca', c.s), P(f, 'ginocchio', c.s)),
      disegna: (f, c) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); const r = len(sub(h, s)) / (len(sub(h, s)) + len(sub(k, h))); const t = [s[0] + (k[0] - s[0]) * r, s[1] + (k[1] - s[1]) * r]; return { rosso: lines([s, h], [h, k]), verde: lines([s, k]), fix: { anca: N(t) }, cerchio: N(h) }; } },
    { id: 'giu', nome: "Flessione d'anca in basso", err: 'Scendi troppo: il gluteo perde tensione', ok: 'Scendi meno, addome contratto, niente rimbalzo', fase: 'partenza', min: 100, max: 185, u: '°',
      misura: (f, c) => ang(P(f, 'spalla', c.s), P(f, 'anca', c.s), P(f, 'ginocchio', c.s)),
      disegna: (f, c) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return { rosso: lines([s, h], [h, k]), verde: [], cerchio: N(h) }; } },
    { id: 'gin', nome: 'Angolo del ginocchio in alto', err: 'Piedi troppo vicini o lontani', ok: 'Ginocchia a circa 90° in alto', fase: 'chiave', min: 75, max: 105, u: '°',
      misura: (f, c) => ang(P(f, 'anca', c.s), P(f, 'ginocchio', c.s), P(f, 'caviglia', c.s)),
      disegna: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s), a = P(f, 'caviglia', c.s); const L = len(sub(a, k)); return { rosso: lines([h, k], [k, a]), verde: lines([k, [k[0], k[1] + L]]), fix: { caviglia: N([k[0], k[1] + L]) }, cerchio: N(k) }; } }],
  visive: [['Mento in alto: cervicale in tensione', 'Mento al petto: cervicale scarica']] };
R['RDL (stacco rumeno)'] = {
  vista: 'Laterale', frase: 'Peso sulle punte e scendi meno',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }), segnale: f => mid(P(f, 'spalla', 0), P(f, 'spalla', 1))[1], chiave: 'max',
  regole: [
    { id: 'gin', nome: 'Ginocchia fisse (escursione flessione ginocchio)', err: 'Ginocchia che si piegano troppo', ok: 'Ginocchia leggermente flesse e fisse', fase: 'escursione', min: 0, max: 20, u: '°',
      misura: (f, c) => ang(P(f, 'anca', c.s), P(f, 'ginocchio', c.s), P(f, 'caviglia', c.s)),
      disegna: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s), a = P(f, 'caviglia', c.s); return { rosso: lines([h, k], [k, a]), verde: [], cerchio: N(k) }; } },
    { id: 'troppo', nome: "Discesa oltre l'arretramento del bacino", err: 'Scendi troppo: lavora la lombare', ok: 'Fermati quando il gluteo non va più indietro', fase: 'speciale', num: false, min: 0, max: 10, u: '%',
      calcola: (fr, rep, c) => { const back = i => Math.abs(P(fr[i], 'anca', c.s)[0] - P(fr[i], 'caviglia', c.s)[0]); let mx = 0; for (let i = rep.start; i <= rep.key; i++) mx = Math.max(mx, back(i)); let j = rep.key; for (let i = rep.start; i <= rep.key; i++) if (back(i) >= 0.95 * mx) { j = i; break; } const v = (P(fr[rep.key], 'spalla', c.s)[1] - P(fr[j], 'spalla', c.s)[1]) / torso(fr[rep.key], c.s) * 100; return { v, f0: fr[j] }; },
      disegna: (f, c, f0) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), d = sub(P(f0, 'spalla', c.s), P(f0, 'anca', c.s)); const t = [h[0] + d[0], h[1] + d[1]]; return { rosso: lines([s, h]), verde: lines([h, t]), fix: { spalla: N(t) } }; } },
    { id: 'peso', nome: 'Baricentro: manubri rispetto alla caviglia (stima)', err: 'Peso sul tallone', ok: 'Peso sulle punte, baricentro avanti', fase: 'chiave', min: 0, max: 200, u: '%',
      misura: (f, c) => { const a = P(f, 'caviglia', c.s), t = P(f, 'punta', c.s), w = P(f, 'polso', c.s); const dir = Math.sign(t[0] - a[0]) || 1; return (w[0] - a[0]) * dir / (Math.abs(t[0] - a[0]) || 0.03) * 100; },
      disegna: (f, c) => { const a = P(f, 'caviglia', c.s), w = P(f, 'polso', c.s), t = P(f, 'punta', c.s); return { rosso: lines([w, [w[0], a[1]]]), verde: lines([[(a[0] + t[0]) / 2, w[1]], [(a[0] + t[0]) / 2, a[1]]]), cerchio: N(w) }; } }],
  visive: [] };
// V della lat machine costruita sulla cliente: dal gomito in alto (braccia tese alla sbarra) al gomito in basso (accanto al busto).
// Larga in alto e stretta verso i fianchi: a metà ripetizione il gomito deve restare dentro queste due linee.
function vLat(ft, fb) { fb = fb || ft; const s0 = P(ft, 'spalla', 0), s1 = P(ft, 'spalla', 1), h0 = P(ft, 'anca', 0), h1 = P(ft, 'anca', 1);
  const cx = (s0[0] + s1[0]) / 2, half = Math.abs(s1[0] - s0[0]) / 2 || 0.05, yS = (s0[1] + s1[1]) / 2, yH = (h0[1] + h1[1]) / 2;
  const side = s => { const sg = s ? Math.sign(s1[0] - cx) || 1 : Math.sign(s0[0] - cx) || -1; const a = P(ft, 'gomito', s), b0 = P(fb, 'gomito', s);
    let top = [cx + sg * Math.max(Math.abs(a[0] - cx), half * 1.6), Math.min(a[1], yS - half * 0.3)];
    let bot = [cx + sg * Math.min(Math.max(Math.abs(b0[0] - cx), half * 1.0), half * 1.4), Math.max(b0[1], yS + (yH - yS) * 0.55)];
    if (bot[1] - top[1] < half * 0.8) { top = [cx + sg * half * 1.9, yS - half * 1.2]; bot = [cx + sg * half * 1.2, yS + (yH - yS) * 0.7]; }
    const lim = y => { const k = (y - top[1]) / ((bot[1] - top[1]) || 1); return Math.abs(top[0] - cx) + (Math.abs(bot[0] - cx) - Math.abs(top[0] - cx)) * k; };
    return { sg, top, bot, lim }; };
  const S = [side(0), side(1)];
  return { cx, half, S, lim: (s, y) => S[s].lim(y), lines: lines([S[0].top, S[0].bot], [S[1].top, S[1].bot]) }; }
function vFlare(f, v) { let mx = 0, s0 = 0; [0, 1].forEach(s => { const g = P(f, 'gomito', s), Sd = v.S[s]; const k = (g[1] - Sd.top[1]) / ((Sd.bot[1] - Sd.top[1]) || 1); if (k < 0.15 || k > 0.95) return; const e = (Math.abs(g[0] - v.cx) - Sd.lim(g[1])) / v.half * 100; if (e > mx) { mx = e; s0 = s; } }); return { v: mx, s: s0 }; }
R['Lat machine presa larga'] = {
  vista: 'Posteriore', frase: 'Gomiti ai fianchi, petto alto',
  ctx: () => ({ s: 0 }), segnale: f => (f.lm[15][1] + f.lm[16][1]) / 2, chiave: 'max',
  regole: [
    { id: 'gomiti', nome: 'Gomiti dentro la V (a metà ripetizione)', err: 'Gomiti che si allargano a metà ripetizione', ok: 'Gomiti dentro la V, verso i fianchi', fase: 'speciale', min: 0, max: 15, u: '%', num: false,
      // V dalla posizione alta alla posizione bassa dei gomiti della stessa ripetizione; misura quanto il gomito esce a metà discesa
      calcola: (fr, rep, c) => { const v = vLat(fr[rep.start], fr[rep.key]); let best = 0, bi = Math.round((rep.start + rep.key) / 2);
        for (let i = rep.start; i <= rep.key; i++) { const o = vFlare(fr[i], v); if (o.v > best) { best = o.v; bi = i; } }
        c._vb = c._vb || {}; c._vb[fr[rep.start].t.toFixed(3)] = fr[rep.key]; return { v: best, i: bi, f0: fr[rep.start] }; },
      disegna: (f, c, f0) => { const fb = (c._vb && f0 && c._vb[f0.t.toFixed(3)]) || f; const v = vLat(f0 || f, fb); const s0 = P(f, 'spalla', 0), s1 = P(f, 'spalla', 1), g0 = P(f, 'gomito', 0), g1 = P(f, 'gomito', 1);
        const fix = {}; [[g0, 0], [g1, 1]].forEach(([g, s]) => { const L = v.lim(s, g[1]), d = g[0] - v.cx; if (Math.abs(d) > L) fix['gomito@' + s] = N([v.cx + Math.sign(d) * L * 0.92, g[1]]); });
        const o = vFlare(f, v), far = o.s ? g1 : g0;
        return { rosso: lines([s0, g0], [s1, g1]), verde: v.lines, fix, cerchio: N(far) }; } }],
  visive: [['Petto basso', 'Petto alto']] };
R['Pullover (cavo / manubrio)'] = {
  vista: 'Laterale', frase: 'Gomiti bloccati, disegna un arco',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }), segnale: (f, c) => f.lm[15 + c.s][1], chiave: 'max',
  regole: [
    { id: 'gom', nome: 'Gomiti bloccati (escursione angolo del gomito)', err: 'Gomiti che si piegano', ok: 'Gomiti bloccati: disegna un arco', fase: 'escursione', min: 0, max: 15, u: '°',
      misura: (f, c) => ang(P(f, 'spalla', c.s), P(f, 'gomito', c.s), P(f, 'polso', c.s)),
      disegna: (f, c) => { const s = P(f, 'spalla', c.s), g = P(f, 'gomito', c.s), w = P(f, 'polso', c.s); return { rosso: lines([s, g], [g, w]), verde: [], cerchio: N(g) }; } },
    { id: 'busto', nome: 'Oscillazione del busto (escursione)', err: 'Dondoli col busto', ok: "Poco dondolamento, mira all'ombelico", fase: 'escursione', min: 0, max: 10, u: '°',
      misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'anca', c.s)),
      disegna: (f, c, f0) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), d = sub(P(f0, 'spalla', c.s), P(f0, 'anca', c.s)); return { rosso: lines([s, h]), verde: lines([h, [h[0] + d[0], h[1] + d[1]]]), fix: { spalla: N([h[0] + d[0], h[1] + d[1]]) } }; } }],
  visive: [] };
R['Curl bicipiti (manubri/bilanciere/cavo)'] = {
  vista: 'Laterale', frase: 'Gomiti fermi ai fianchi, cavo verticale',
  ctx: fr => ({ s: vis(fr[0], 0) >= vis(fr[0], 1) ? 0 : 1 }), segnale: (f, c) => ang(P(f, 'spalla', c.s), P(f, 'gomito', c.s), P(f, 'polso', c.s)), chiave: 'min',
  regole: [
    { id: 'gom', nome: 'Stabilità del gomito (escursione omero dal verticale)', err: 'Gomiti che avanzano', ok: 'Gomito fermo davanti allo sterno', fase: 'escursione', min: 0, max: 8, u: '°',
      misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'gomito', c.s)),
      // corretto: gomito bloccato poco davanti allo sterno, sempre nella stessa posizione (non avanti né indietro)
      davanti: 15, disegna: (f, c, f0, r) => { const s = P(f, 'spalla', c.s), g = P(f, 'gomito', c.s), t = elbowFront(f, c, (r && r.davanti) || 15); return { rosso: lines([s, g]), verde: lines([s, t]), fix: { gomito: N(t) }, cerchio: N(g) }; } }],
  visive: [['Cavo in diagonale', 'Cavo più vicino e verticale']] };


/* ---------- regole generiche per tutti gli altri esercizi della libreria ---------- */
const ANG = { elb: ['spalla', 'gomito', 'polso'], kne: ['anca', 'ginocchio', 'caviglia'], hip: ['spalla', 'anca', 'ginocchio'], ank: ['ginocchio', 'caviglia', 'punta'], corpo: ['spalla', 'anca', 'caviglia'] };
const A3 = (f, c, k) => ANG[k].map(n => P(f, n, c.s));
function gAng(o) { const k = o.k; return Object.assign({ u: '°', fase: 'chiave' }, o, {
  misura: (f, c) => ang(...A3(f, c, k)),
  disegna: (f, c) => { const [a, b, d] = A3(f, c, k); const out = { rosso: lines([a, b], [b, d]), verde: [], cerchio: N(b) };
    if ((o.min || 0) >= 140) { const u = sub(b, a), L = len(sub(d, b)), n = len(u) || 1; const t = [b[0] + u[0] / n * L, b[1] + u[1] / n * L]; out.verde = lines([b, t]); out.fix = { [ANG[k][2]]: N(t) }; }
    return out; } }); }
function gEsc(o) { const k = o.k; return Object.assign({ u: '°', fase: 'escursione', min: 0 }, o, {
  misura: (f, c) => ang(...A3(f, c, k)),
  disegna: (f, c, f0) => { const [a, b, d] = A3(f, c, k), [a0, b0, d0] = A3(f0, c, k); return { rosso: lines([a, b], [b, d]), verde: lines([a0, b0], [b0, d0]), cerchio: N(b) }; } }); }
function gBusto(o) { return Object.assign({ id: 'busto', nome: 'Oscillazione del busto (escursione)', u: '°', fase: 'escursione', min: 0, max: 10, err: 'Busto che dondola', ok: 'Busto fermo' }, o, {
  misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'anca', c.s)),
  disegna: (f, c, f0) => { const sp = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), d = sub(P(f0, 'spalla', c.s), P(f0, 'anca', c.s)); const t = [h[0] + d[0], h[1] + d[1]]; return { rosso: lines([sp, h]), verde: lines([h, t]), fix: { spalla: N(t) } }; } }); }
function gOmero(o) { return Object.assign({ id: 'omero', nome: "Stabilità del gomito (escursione dell'omero)", u: '°', fase: 'escursione', min: 0, max: 8, err: 'Gomiti che avanzano', ok: 'Gomiti fermi ai fianchi' }, o, {
  misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'gomito', c.s)),
  disegna: (f, c, f0, r) => { const sp = P(f, 'spalla', c.s), g = P(f, 'gomito', c.s); let t; if (r && r.davanti) t = elbowFront(f, c, r.davanti); else { const d = sub(P(f0, 'gomito', c.s), P(f0, 'spalla', c.s)); t = [sp[0] + d[0], sp[1] + d[1]]; } return { rosso: lines([sp, g]), verde: lines([sp, t]), fix: { gomito: N(t) }, cerchio: N(g) }; } }); }
// posizione ideale del gomito: braccio inclinato di pochi gradi in avanti (davanti allo sterno), lunghezza del braccio della cliente
function elbowFront(f, c, deg) { const sp = P(f, 'spalla', c.s), L = len(sub(P(f, 'gomito', c.s), sp)) || 0.1, dir = facing(f, c.s), a = deg * Math.PI / 180; return [sp[0] + dir * L * Math.sin(a), sp[1] + L * Math.cos(a)]; }
function gProf(o) { return Object.assign({ id: 'prof', nome: 'Profondità (coscia rispetto al parallelo)', u: '°', fase: 'chiave', min: -90, max: 10, err: 'Discesa poco profonda', ok: 'Scendi fino a cosce parallele o più giù' }, o, {
  misura: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return Math.atan2(k[1] - h[1], Math.abs(k[0] - h[0])) * 180 / Math.PI; },
  disegna: (f, c) => { const h = P(f, 'anca', c.s), k = P(f, 'ginocchio', c.s); return { rosso: lines([h, k]), verde: lines([[h[0], k[1]], k]), fix: { anca: N([h[0], k[1]]) }, cerchio: N(h) }; } }); }
function gTibia(o) { return Object.assign({ id: 'tibia', nome: 'Inclinazione tibia', u: '°', fase: 'chiave', min: 0, max: 10, err: 'Ginocchio fuori linea', ok: 'Ginocchio in linea con la caviglia' }, o, {
  misura: (f, c) => inclV(P(f, 'ginocchio', c.s), P(f, 'caviglia', c.s)),
  disegna: (f, c) => { const k = P(f, 'ginocchio', c.s), a = P(f, 'caviglia', c.s), L = len(sub(k, a)); return { rosso: lines([k, a]), verde: lines([a, [a[0], a[1] - L]]), fix: { ginocchio: N([a[0], a[1] - L]) }, cerchio: N(k) }; } }); }
function gLarghi(o) { return Object.assign({ id: 'gomiti', nome: 'Apertura dei gomiti (distanza gomiti / spalle)', u: '%', fase: 'chiave', min: 0, max: 150, err: 'Gomiti larghi', ok: 'Gomiti verso i fianchi' }, o, {
  misura: R['Lat machine presa larga'].regole[0].misura, disegna: R['Lat machine presa larga'].regole[0].disegna }); }
const both = r => [0, 1].map(s => Object.assign({}, r, { id: r.id + s, nome: r.nome + (s ? ' · lato destro' : ' · lato sinistro'),
  misura: (f, c) => r.misura(f, Object.assign({}, c, { s })), disegna: (f, c, f0) => { const o = r.disegna(f, Object.assign({}, c, { s }), f0); if (o.fix) o.fix._s = s; return o; } }));
const ctxVis = fr => { const f = fr[Math.floor(fr.length / 2)]; return { s: vis(f, 0) >= vis(f, 1) ? 0 : 1 }; };
const ctxMove = j => fr => { const rg = s => { const y = fr.map(f => f.lm[j + s][1]); return Math.max(...y) - Math.min(...y); }; return { s: rg(0) >= rg(1) ? 0 : 1 }; };
const ctxFront = fr => { const yl = fr.reduce((a, f) => a + f.lm[27][1], 0), yr = fr.reduce((a, f) => a + f.lm[28][1], 0); return { s: yl >= yr ? 0 : 1 }; };
const ctxHighFoot = fr => { const c = ctxFront(fr); return { s: 1 - c.s }; };
const SG = { hipY: f => (f.lm[23][1] + f.lm[24][1]) / 2, shY: f => (f.lm[11][1] + f.lm[12][1]) / 2, wrY: (f, c) => f.lm[15 + c.s][1], wrY2: f => (f.lm[15][1] + f.lm[16][1]) / 2, heelY: (f, c) => f.lm[29 + c.s][1], ankY: (f, c) => f.lm[27 + c.s][1],
  elb: (f, c) => ang(...A3(f, c, 'elb')), kne: (f, c) => ang(...A3(f, c, 'kne')), hip: (f, c) => ang(...A3(f, c, 'hip')) };
function T(name, vista, ctx, segnale, chiave, regole, visive) { if (!R[name]) R[name] = { vista, ctx, segnale, chiave, regole, visive: visive || [] }; }
const estBasso = o => gAng(Object.assign({ id: 'est', k: 'elb', fase: 'partenza', nome: 'Estensione del gomito in partenza', min: 150, max: 181, err: 'Ripetizioni parziali', ok: 'Scendi fino a braccio quasi disteso' }, o));
// bicipiti
T('Bayesian curl', 'Laterale', ctxMove(15), SG.elb, 'min', [gOmero(), estBasso(), gBusto()]);
T('Curl a martello', 'Laterale', ctxMove(15), SG.elb, 'min', [gOmero({ davanti: 15, ok: 'Gomito fermo davanti allo sterno' }), estBasso(), gBusto()]);
T('Curl su panca inclinata', 'Laterale', ctxMove(15), SG.elb, 'min', [gOmero({ err: 'Gomiti che vanno avanti', ok: 'Gomito fermo, non portarlo in avanti' }), estBasso({ err: "Allungamento non completo", ok: 'Scendi lenta fino a braccia quasi distese' })]);
T('Curl bicipiti con braccio in appoggio', 'Laterale', ctxMove(15), SG.elb, 'min', [estBasso({ err: 'Discesa accorciata', ok: "Scendi lenta fino all'allungamento completo" })]);
R['Curl bicipiti (manubri/bilanciere/cavo)'].regole.push(estBasso(), gBusto());
// core
T('Plank', 'Laterale', ctxVis, SG.hipY, 'max', [gAng({ id: 'linea', k: 'corpo', fase: 'tutto', nome: 'Allineamento spalla-anca-caviglia', min: 165, max: 181, err: 'Bacino fuori linea', ok: 'Corpo in linea dalla testa ai talloni' })]);
['Crunch / sit up', 'Bird dog', 'Dead bug', 'Pallof press', 'Rinforzo e mobilità caviglie', 'Abduttori / adduttori alla macchina', 'Cat cow', 'Squat profondo con rotazioni del tronco', 'Hyperextension', 'Lat singola al cavo alto'].forEach(n => T(n, 'Laterale', ctxVis, SG.hipY, 'max', []));
// gambe
T('Leg curl', 'Laterale', ctxMove(27), SG.kne, 'min', [gAng({ id: 'flex', k: 'kne', nome: 'Flessione del ginocchio', min: 0, max: 80, err: 'Ripetizioni a metà', ok: 'Porta il tallone verso il gluteo' }), gAng({ id: 'est', k: 'kne', fase: 'partenza', nome: 'Estensione del ginocchio in partenza', min: 150, max: 181, err: "Allungamento non completo", ok: 'Ritorna lenta fino a quasi distendere la gamba' })]);
T('Leg extension', 'Laterale', ctxMove(27), SG.kne, 'max', [gAng({ id: 'est', k: 'kne', nome: 'Estensione del ginocchio', min: 160, max: 181, err: 'Ripetizioni a metà corsa', ok: 'Estendi fino a quasi bloccare il ginocchio' })]);
T('Leg press', 'Laterale', ctxVis, SG.kne, 'min', [gAng({ id: 'prof', k: 'kne', nome: 'Flessione del ginocchio in basso', min: 0, max: 100, err: 'Accosciata poco profonda', ok: 'Scendi fino a ginocchia circa 90°' }), gAng({ id: 'blocco', k: 'kne', fase: 'partenza', nome: 'Ginocchio in alto (no blocco)', min: 140, max: 175, err: 'Ginocchia bloccate in alto', ok: 'Spingi senza bloccare le ginocchia' })]);
T('RDL B-stance / monopodalico', 'Laterale', ctxFront, SG.shY, 'max', R['RDL (stacco rumeno)'].regole.slice(0, 2));
T('Good morning', 'Laterale', ctxVis, SG.shY, 'max', [R['RDL (stacco rumeno)'].regole[0]]);
T('Squat assistito (TRX / box squat)', 'Laterale', ctxVis, SG.hipY, 'max', [gProf()]);
T('Sumo squat con manubrio', 'Frontale', ctxVis, SG.hipY, 'max', [gProf({ err: 'Discesa poco profonda', ok: 'Scendi tra le gambe fino al parallelo' })]);
T('Goblet squat (anche con talloni rialzati)', 'Laterale', ctxVis, SG.hipY, 'max', [gProf({ ok: 'Scendi in uno squat profondo' }), gAng({ id: 'busto', k: 'hip', nome: 'Busto alto (angolo spalla-anca-ginocchio)', min: 45, max: 181, err: 'Petto che cade in avanti', ok: 'Busto alto, gomiti dentro le ginocchia' })]);
T('Squat to press', 'Laterale', ctxVis, SG.hipY, 'max', [gProf({ ok: 'Scendi in squat controllato' })]);
['Affondi (avanti / camminata)', 'Affondo posteriore senza peso', 'Split squat'].forEach(n => T(n, 'Laterale', ctxFront, SG.hipY, 'max', [gTibia({ ok: 'Ginocchio davanti sopra la caviglia' }), gProf({ max: 15, err: 'Discesa corta', ok: 'Scendi in verticale fino a quasi sfiorare il pavimento' }), gBusto({ max: 15, err: 'Busto che crolla in avanti', ok: 'Busto alto, core attivo' })]));
T('Step up', 'Laterale', ctxHighFoot, SG.hipY, 'min', [gAng({ id: 'est', k: 'kne', nome: 'Estensione della gamba sul box', min: 165, max: 181, err: 'Non estendi del tutto', ok: 'Estendi completamente anca e ginocchio' }), gBusto({ max: 20, err: 'Busto che si piega per aiutarsi', ok: 'Busto dritto, sali con la gamba sul box' })]);
T('Ponte glutei / glute bridge', 'Laterale', ctxVis, SG.hipY, 'min', [gAng({ id: 'ext', k: 'hip', nome: "Estensione d'anca in alto", min: 165, max: 185, err: 'Bacino che non sale', ok: 'Alza il bacino fino a linea spalle-anche-ginocchia' })]);
T('Kickback glutei (cavo / macchina)', 'Laterale', ctxMove(27), SG.hip, 'max', [gBusto({ err: 'Busto che si muove', ok: 'Busto stabile, addome compatto' })]);
T('Abduzioni alte', 'Frontale', ctxMove(27), SG.ankY, 'min', [gBusto({ err: 'Busto che si inclina per aiutarsi', ok: 'Busto stabile, guida dal gluteo' })]);
T('Kettlebell swing', 'Laterale', ctxVis, SG.wrY2, 'min', [gEsc({ id: 'gin', k: 'kne', nome: 'Flessione del ginocchio (escursione)', max: 35, err: "Squat invece dello scatto d'anca", ok: 'Spinta con le anche, non uno squat' })]);
T('Polpacci (calf raise)', 'Laterale', ctxVis, SG.heelY, 'min', [gEsc({ id: 'rom', k: 'ank', nome: 'Escursione della caviglia', min: 25, max: 181, err: 'Escursione corta', ok: 'Sali in alto e scendi sotto il gradino' })]);
// petto
['Chest press (macchina)', 'Panca inclinata con manubri'].forEach(n => T(n, 'Laterale', ctxVis, SG.elb, 'min', [gAng({ id: 'rom', k: 'elb', nome: 'Flessione del gomito in basso', min: 0, max: 100, err: 'Ripetizioni a metà', ok: "Torna lenta fino all'allungamento del petto" }), gAng({ id: 'est', k: 'elb', fase: 'partenza', nome: 'Estensione del gomito in alto', min: 145, max: 181, err: 'Spinta incompleta', ok: 'Spingi fino quasi a distendere le braccia' })]));
R['Panca piana'].regole.push(gAng({ id: 'rom', k: 'elb', nome: 'Flessione del gomito in basso', min: 0, max: 100, err: 'Discesa corta', ok: 'Scendi controllata fino a sfiorare il petto' }));
T('Croci ai cavi / Pec deck', 'Frontale', ctxVis, SG.wrY2, 'max', [gEsc({ id: 'gom', k: 'elb', nome: 'Gomiti fissi (escursione angolo del gomito)', max: 20, err: 'Gomiti che si piegano: diventa una spinta', ok: 'Gomiti leggermente flessi e fissi' })]);
T('Dips alle parallele', 'Laterale', ctxVis, SG.shY, 'max', [gAng({ id: 'rom', k: 'elb', nome: 'Flessione del gomito in basso', min: 80, max: 105, err: 'Profondità non corretta', ok: 'Scendi fino a gomiti circa a 90°' })]);
// schiena
const estAlto = o => gAng(Object.assign({ id: 'est', k: 'elb', fase: 'partenza', nome: 'Estensione del gomito in alto', min: 150, max: 181, err: 'Ripetizioni a metà corsa', ok: 'Risali fino a braccia distese' }, o));
T('Lat machine presa neutra / triangolo', 'Posteriore', () => ({ s: 0 }), SG.wrY2, 'max', [...both(estAlto())]);
R['Lat machine presa larga'].regole.push(...both(estAlto()));
T('Trazioni (anche assistite)', 'Posteriore', () => ({ s: 0 }), SG.shY, 'min', [...both(estAlto({ ok: 'Scendi controllata fino a braccia distese', err: 'Mezze ripetizioni' }))]);
['Pulley basso (cavo)', 'Rematore con petto in appoggio'].forEach(n => T(n, 'Laterale', ctxVis, SG.elb, 'min', [estAlto({ fase: 'partenza', nome: 'Allungamento in partenza (estensione gomito)', err: 'Ritorno accorciato', ok: 'Ritorno lento con allungamento completo' }), gBusto({ err: 'Busto che dondola avanti e indietro', ok: 'Busto dritto e fermo' })]));
T('Rematore con manubrio', 'Laterale', ctxMove(15), SG.elb, 'min', [estAlto({ nome: 'Allungamento in basso (estensione gomito)', err: 'Escursione corta', ok: 'Scendi lenta fino al completo allungamento' }), gBusto({ err: 'Busto che ruota', ok: 'Schiena neutra e ferma' })]);
// spalle e braccia
T('Shoulder press (lento avanti)', 'Frontale', () => ({ s: 0 }), SG.wrY2, 'min', [...both(gAng({ id: 'top', k: 'elb', nome: 'Estensione del gomito in alto', min: 150, max: 181, err: 'Mezze ripetizioni', ok: 'Spingi fino a quasi distendere le braccia' })), ...both(gAng({ id: 'giu', k: 'elb', fase: 'partenza', nome: 'Flessione del gomito in basso', min: 0, max: 100, err: 'Discesa corta', ok: 'Scendi fino a gomiti circa a 90°' }))]);
T('Face pull', 'Laterale', ctxVis, SG.elb, 'min', [gBusto({ err: 'Busto che si muove', ok: 'Busto dritto, addome compatto' })]);
T('Reverse fly', 'Posteriore', () => ({ s: 0 }), SG.wrY2, 'min', [spallaSale(0), spallaSale(1)].map(r => Object.assign(r, { nome: r.nome + (r.id.endsWith('0') ? ' · sinistra' : ' · destra') })));
T('Push down / French press', 'Laterale', ctxVis, SG.elb, 'max', [gOmero({ err: 'Gomiti che si spostano', ok: 'Gomiti fermi lungo i fianchi' }), gAng({ id: 'est', k: 'elb', nome: 'Estensione del gomito', min: 155, max: 181, err: 'Mezze ripetizioni', ok: 'Distendi i gomiti fino quasi al blocco' })]);


['Affondo bulgaro (split squat bulgaro)', 'Affondi (avanti / camminata)', 'Affondo posteriore senza peso', 'Split squat', 'Step up', 'RDL B-stance / monopodalico'].forEach(n => { if (R[n]) R[n].gambe = true; });
// punti da disegnare: nelle viste laterali solo il lato verso la telecamera
// punti da disegnare: solo quelli utili alle misure dell'esercizio (+ busto), e nelle viste laterali solo il lato verso il telefono
function only(name, frames, vista) { const d = R[name]; if (!d || !frames.length) return null;
  const mid = frames[Math.floor(frames.length / 2)]; let c; try { c = d.ctx(frames); } catch (e) { c = { s: 0 }; }
  const rules = rulesFor(name, c, {}); REC = new Set(); rules.forEach(r => { try { r.fase === 'speciale' ? r.calcola(frames, { start: 0, key: frames.length - 1, end: frames.length - 1 }, c) : r.misura(mid, c); } catch (e) {} }); const used = [...REC]; REC = null;
  let set;
  if (!used.length) set = null;
  else { set = new Set(used.filter(i => i >= 11)); [11, 12, 23, 24].forEach(i => set.add(i));
    if (used.some(i => i >= 25)) { [25, 26, 27, 28].forEach(i => set.add(i)); if (Object.keys(CUE).some(k => CUE[k].includes(name))) [29, 30, 31, 32].forEach(i => set.add(i)); } }
  if ((vista || d.vista) === 'Laterale') { const v = s => frames.reduce((a, f) => a + vis(f, s), 0); const s = v(0) >= v(1) ? 0 : 1;
    const side = new Set([11, 13, 15, 23, 25, 27, 29, 31].map(i => i + s)); if (d.gambe) [23, 25, 27, 29, 31].forEach(i => side.add(i + 1 - s));
    set = set ? new Set([...set].filter(i => side.has(i))) : side; }
  if (!set) return null; const keep = [...set].filter(i => SK.some(([a, b]) => (a === i && set.has(b)) || (b === i && set.has(a)))); return keep; }
// riduce il tremolio dei punti (media mobile pesata sulla visibilità)
function smoothFrames(fr, w = 2) { return fr.map((f, i) => ({ t: f.t, raw: f.lm, lm: f.lm.map((p, j) => { let x = 0, y = 0, n = 0; for (let k = Math.max(0, i - w); k <= Math.min(fr.length - 1, i + w); k++) { const q = fr[k].lm[j]; const wt = (q[2] || 0.1) * (w + 1 - Math.abs(k - i)); x += q[0] * wt; y += q[1] * wt; n += wt; } return [+(x / n).toFixed(4), +(y / n).toFixed(4), p[2], p[3]]; }) })); }


// spostamento del peso sui piedi e orientamento del bacino (frecce verdi), dalle frasi della libreria
const CUE = { punta: ['Affondo bulgaro (split squat bulgaro)', 'RDL (stacco rumeno)', 'RDL B-stance / monopodalico'],
  piede: ['Squat (bilanciere o multipower)', 'Squat assistito (TRX / box squat)', 'Leg press', 'Sumo squat con manubrio', 'Goblet squat (anche con talloni rialzati)', 'Squat to press', 'Step up', 'Kettlebell swing', 'Good morning'],
  tallone: ['Hip thrust', 'Ponte glutei / glute bridge', 'Affondi (avanti / camminata)', 'Affondo posteriore senza peso', 'Split squat'] };
const BAC = { indietro: ['RDL (stacco rumeno)', 'RDL B-stance / monopodalico', 'Good morning', 'Kettlebell swing'], giu: ['Squat (bilanciere o multipower)', 'Squat assistito (TRX / box squat)', 'Goblet squat (anche con talloni rialzati)', 'Sumo squat con manubrio'], su: ['Hip thrust', 'Ponte glutei / glute bridge'] };
function cues(name, f, s) { const out = []; const lm = f.lm; const hl = lm[29 + s], tp = lm[31 + s], hp = lm[23 + s]; if (!hl || !tp) return out;
  const back = Math.sign(hl[0] - tp[0]) || 1, footLen = Math.hypot((tp[0] - hl[0]) * AR, tp[1] - hl[1]) || 0.05, up = footLen * 0.9;
  const tipo = Object.keys(CUE).find(k => CUE[k].includes(name));
  if (tipo === 'punta') { const fx = hl[0] + (tp[0] - hl[0]) * .78, fy = hl[1] + (tp[1] - hl[1]) * .78; out.push([[fx, fy - up * 1.25], [fx, fy - up * .2]]); out.push([[hl[0], hl[1] - up * .3], [tp[0], tp[1] - up * .3]]); }
  if (tipo === 'tallone') out.push([[hl[0], hl[1] - up * 1.1], [hl[0], hl[1] - up * .15]]);
  if (tipo === 'piede') { out.push([[hl[0], hl[1] - up * 1.1], [hl[0], hl[1] - up * .15]]); out.push([[tp[0], tp[1] - up * 1.1], [tp[0], tp[1] - up * .15]]); }
  const b = Object.keys(BAC).find(k => BAC[k].includes(name)); const L = footLen * 1.3;
  if (b && hp) { const d = b === 'indietro' ? [back * L / AR, 0] : b === 'giu' ? [back * L * .7 / AR, L * .7] : [0, -L]; out.push([[hp[0], hp[1]], [hp[0] + d[0], hp[1] + d[1]]]); }
  return out; }
function fixArrows(f, c, fix) { const out = []; if (!fix) return out; const sd = fix._s != null ? fix._s : c.s;
  for (const kk in fix) { if (kk === '_s') continue; const [k, ss] = kk.split('@'); const i = Array.isArray(I[k]) ? I[k][ss != null ? +ss : sd] : I[k]; const a = f.lm[i], b = fix[kk]; if (Math.hypot((b[0] - a[0]) * AR, b[1] - a[1]) > 0.025) out.push([[a[0], a[1]], [a[0] + (b[0] - a[0]) * .85, a[1] + (b[1] - a[1]) * .85]]); }
  return out; }


/* ---------- linee guida del movimento corretto (stop "COME SI FA") ---------- */
const GROUP = {
  lat: ['Lat machine presa larga', 'Lat machine presa neutra / triangolo', 'Trazioni (anche assistite)', 'Lat singola al cavo alto'],
  alzate: ['Alzate laterali', 'Alzate laterali su panca inclinata'], press: ['Shoulder press (lento avanti)'],
  row: ['Pulley basso (cavo)', 'Rematore con manubrio', 'Rematore con petto in appoggio', 'Face pull'],
  curl: ['Curl bicipiti (manubri/bilanciere/cavo)', 'Bayesian curl', 'Curl su panca inclinata', 'Curl bicipiti con braccio in appoggio', 'Curl a martello'],
  push: ['Push down / French press'], pull: ['Pullover (cavo / manubrio)'],
  hinge: ['RDL (stacco rumeno)', 'RDL B-stance / monopodalico', 'Good morning', 'Kettlebell swing'],
  squat: ['Squat (bilanciere o multipower)', 'Squat assistito (TRX / box squat)', 'Goblet squat (anche con talloni rialzati)', 'Sumo squat con manubrio', 'Squat to press'],
  lunge: ['Affondo bulgaro (split squat bulgaro)', 'Affondi (avanti / camminata)', 'Affondo posteriore senza peso', 'Split squat', 'Step up'],
  thrust: ['Hip thrust', 'Ponte glutei / glute bridge'] };
function guides(name, frames, A) {
  const g = Object.keys(GROUP).find(k => GROUP[k].includes(name)); if (!g || !A || !A.reps.length) return [];
  const rep = A.reps[0], fs = frames[rep.start], fk = frames[rep.key], c = A.c, out = [];
  const q = (f, n, s) => { const i = Array.isArray(I[n]) ? I[n][s] : I[n]; const p = f.lm[i]; return [p[0], p[1]]; };
  const W = AR; // x normalizzate -> pixel relativi
  const arc = (a, b, bulge, txt, at) => { const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; const d = [b[0] - a[0], b[1] - a[1]]; const nx = -d[1] / W, ny = d[0] * W; const L = Math.hypot(nx * W, ny) || 1; out.push({ type: 'arco', pts: [a, [m[0] + nx / L * bulge / W, m[1] + ny / L * bulge], b] }); if (txt) out.push({ type: 'testo', pts: [at || m], text: txt }); };
  const arrow = (a, b, txt, at) => { out.push({ type: 'freccia', pts: [a, b] }); if (txt) out.push({ type: 'testo', pts: [at || [(a[0] + b[0]) / 2 + 0.02, (a[1] + b[1]) / 2]], text: txt }); };
  const dline = (a, b) => out.push({ type: 'tratteggio', pts: [a, b] });
  const sides = ((A.vista || A.def.vista) === 'Laterale') ? [c.s] : [0, 1];
  const torso = Math.hypot((q(fs, 'spalla', c.s)[0] - q(fs, 'anca', c.s)[0]) * W, q(fs, 'spalla', c.s)[1] - q(fs, 'anca', c.s)[1]) || 0.25;
  if (g === 'lat') { const v = vLat(fs, fk); const L = v.lines;
    // V: due linee dritte larghe in alto e strette verso i fianchi + frecce che scendono lungo la V (percorso dei gomiti)
    L.forEach(l => out.push({ type: 'tratteggio', pts: [l[0], l[1]], color: 'verde' }));
    L.forEach(l => { const a = l[0], b = l[1]; const p = k => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; const dx = (a[0] < v.cx / W ? 1 : -1) * 0.02; out.push({ type: 'freccia', pts: [[p(0.15)[0] + dx, p(0.15)[1]], [p(0.85)[0] + dx, p(0.85)[1]]], color: 'verde' }); });
    out.push({ type: 'testo', pts: [[v.cx / W - 0.22, Math.max(v.S[0].bot[1], v.S[1].bot[1]) + 0.05]], text: 'i gomiti scendono dentro la V', color: 'verde' });
    out.push({ type: 'testo', pts: [[v.cx / W - 0.22, Math.max(v.S[0].bot[1], v.S[1].bot[1]) + 0.085]], text: 'a metà non si allargano', color: 'verde' });
    const m = [(q(fs, 'spalla', 0)[0] + q(fs, 'spalla', 1)[0]) / 2, (q(fs, 'spalla', 0)[1] + q(fs, 'spalla', 1)[1]) / 2 + torso * .25]; arrow([m[0], m[1] + torso * .2], [m[0], m[1] - torso * .05], 'petto alto', [m[0] + 0.03, m[1] + torso * .05]); }
  if (g === 'alzate') { sides.forEach((s, k) => { const w = q(fs, 'polso', s), sh = q(fs, 'spalla', s), e = q(fs, 'gomito', s); const arm = Math.hypot((w[0] - sh[0]) * W, w[1] - sh[1]); const dir = Math.sign(w[0] - (sides.length > 1 ? (q(fs, 'spalla', 0)[0] + q(fs, 'spalla', 1)[0]) / 2 : q(fs, 'anca', s)[0])) || (s ? -1 : 1); const t = [sh[0] + dir * arm / W, sh[1]]; arc(w, t, 0.05 * (dir > 0 ? 1 : -1), k ? null : 'arco, gomito disteso', [w[0] + dir * 0.02, w[1] - 0.05]); dline([sh[0] - dir * 0.03, sh[1]], [t[0] + dir * 0.02, sh[1]]); });
    out.push({ type: 'testo', pts: [[0.06, q(fs, 'spalla', 0)[1] - 0.03]], text: "fino all'altezza della spalla" }); }
  if (g === 'press') sides.forEach((s, k) => { const w = q(fs, 'polso', s); arrow(w, [w[0], w[1] - torso * .9], k ? null : 'spingi in verticale'); });
  if (g === 'row') { const w = q(fs, 'polso', c.s), sh = q(fs, 'spalla', c.s), e = q(fs, 'gomito', c.s); const dir = Math.sign(sh[0] - w[0]) || 1; arrow(e, [sh[0] + dir * 0.03, e[1] + torso * .15], 'gomiti indietro lungo il busto'); }
  if (g === 'curl') { const w = q(fs, 'polso', c.s), sh = q(fs, 'spalla', c.s), e0 = q(fs, 'gomito', c.s); const Lp = Math.hypot((e0[0] - sh[0]) * W, e0[1] - sh[1]), dr = facing(fs, c.s), a15 = 15 * Math.PI / 180; const e = name === 'Bayesian curl' || name === 'Curl su panca inclinata' ? e0 : [sh[0] + dr * Lp * Math.sin(a15) / W, sh[1] + Lp * Math.cos(a15)]; out.push({ type: 'linea', pts: [sh, e] }); out.push({ type: 'cerchio', pts: [e, [e[0] + 0.035, e[1]]] }); out.push({ type: 'testo', pts: [[e[0] + 0.05, e[1] + 0.01]], text: 'gomito fermo' }); const fw = Math.sign(w[0] - sh[0]) || 1; arc(w, [sh[0] + fw * 0.05, sh[1] + torso * .1], fw * 0.06); }
  if (g === 'push') { const e = q(fs, 'gomito', c.s), w = q(fs, 'polso', c.s); const L = Math.hypot((w[0] - e[0]) * W, w[1] - e[1]); out.push({ type: 'cerchio', pts: [e, [e[0] + 0.035, e[1]]] }); out.push({ type: 'testo', pts: [[e[0] + 0.05, e[1] + 0.01]], text: 'gomito fermo' }); arrow(w, [e[0], e[1] + L], 'distendi fino in fondo', [e[0] + 0.04, e[1] + L * .7]); }
  if (g === 'pull') { const w = q(fs, 'polso', c.s), h = q(fs, 'anca', c.s), sh = q(fs, 'spalla', c.s); const fw = Math.sign(w[0] - h[0]) || 1; arc(w, [h[0] + fw * 0.05, h[1] - torso * .1], fw * 0.07, "braccia tese, mira all'ombelico", [h[0] + fw * 0.06, h[1] - torso * .3]); }
  if (g === 'hinge') { const w = q(fs, 'polso', c.s), h = q(fs, 'anca', c.s), a = q(fs, 'caviglia', c.s), hl = q(fs, 'tallone', c.s), tp = q(fs, 'punta', c.s); const back = Math.sign(hl[0] - tp[0]) || 1;
    arrow([w[0], w[1] + 0.02], [w[0], a[1] - 0.04], 'manubri vicini alle gambe', [w[0] + 0.03, (w[1] + a[1]) / 2]); arrow(h, [h[0] + back * 0.13, h[1]], 'bacino indietro', [h[0] + back * 0.13 - (back > 0 ? 0 : 0.2), h[1] - 0.03]); }
  if (g === 'squat') { const h = q(fs, 'anca', c.s), hk = q(fk, 'anca', c.s), a = q(fs, 'caviglia', c.s), tp = q(fs, 'punta', c.s), sh = q(fs, 'spalla', c.s); const mf = [(a[0] + tp[0]) / 2, a[1]];
    dline([mf[0], a[1]], [mf[0], sh[1] - 0.02]); arrow(h, [hk[0], hk[1]], 'anche indietro e in basso', [Math.min(h[0], hk[0]) - 0.02, (h[1] + hk[1]) / 2 - 0.03]); }
  if (g === 'lunge') { const h = q(fs, 'anca', c.s), hk = q(fk, 'anca', c.s), a = q(fk, 'caviglia', c.s), k = q(fk, 'ginocchio', c.s);
    dline([a[0], a[1]], [a[0], k[1] - 0.04]); out.push({ type: 'testo', pts: [[a[0] + 0.03, k[1]]], text: 'ginocchio sopra la caviglia' });
    arrow(h, [h[0], hk[1]], name === 'Step up' ? 'sali con la gamba sul box' : 'scendi in verticale', [h[0] + 0.03, (h[1] + hk[1]) / 2]); }
  if (g === 'thrust') { const top = frames[rep.key], sh = q(top, 'spalla', c.s), kn = q(top, 'ginocchio', c.s), h0 = q(frames[rep.start], 'anca', c.s), h1 = q(top, 'anca', c.s);
    dline(sh, kn); arrow(h0, [h0[0], Math.min(h1[1], h0[1] - 0.04)], 'bacino su, glutei contratti', [h0[0] + 0.03, h0[1] - 0.02]); }
  return out.map(m => Object.assign({ color: 'verde' }, m)); }


/* ---------- varianti dell'errore sul singolo soggetto (direzione reale dello sbaglio) ---------- */
// verso in cui guarda la persona nella vista laterale: naso rispetto all'orecchio, altrimenti punta rispetto al tallone
function facing(f, s) { const n = f.lm[0], e = f.lm[7 + s]; if (n && e && n[2] > 0.4 && e[2] > 0.4 && Math.abs(n[0] - e[0]) > 0.004) return Math.sign(n[0] - e[0]); const t = f.lm[31 + s], h = f.lm[29 + s]; return (t && h && Math.sign(t[0] - h[0])) || 1; }
const dAv = v => v > 0 ? 'avanti' : 'indietro';
const KW = [[/omero|Stabilità del gomito/, 'gomiti gomito bloccati bloccato fermi fermo fianchi sterno avanzano avanti indietro'], [/Estensione del gomito/, 'disteso distendi allungamento parziali estensione'], [/busto|Busto/, 'busto dondola dondoli slancio oscilla schiena tronco'], [/tibia/i, 'ginocchio ginocchia caviglia avanti tibia'], [/Profondità/, 'scendi profondo profondità parallelo accosciata discesa'], [/gomiti entro|Gomiti entro/, 'gomiti larghi allargano aprono fianchi linee']];
function decorate(name, r) { const kwm = KW.find(([re]) => re.test(r.nome)); if (r.dir) return kwm && !r.kw ? Object.assign({}, r, { kw: kwm[1] }) : r; const o = Object.assign({}, r); if (kwm) o.kw = kwm[1];
  if (/omero|Stabilità del gomito/.test(r.nome)) { o.dir = (f, c, f0) => { const s = c.s; const d = (f.lm[13 + s][0] - f.lm[11 + s][0]) - (f0.lm[13 + s][0] - f0.lm[11 + s][0]); return dAv(d * facing(f, s)); };
    o.errDir = { avanti: 'Gomiti che vanno in avanti', indietro: 'Gomiti che vanno indietro' }; }
  else if (r.id === 'busto' && r.fase === 'escursione') { o.dir = (f, c, f0) => { const s = c.s; const d = (f.lm[11 + s][0] - f.lm[23 + s][0]) - (f0.lm[11 + s][0] - f0.lm[23 + s][0]); return dAv(d * facing(f, s)); };
    o.errDir = { avanti: 'Busto che va in avanti', indietro: 'Busto che va indietro, usi lo slancio' }; }
  else if (r.id === 'tibia') { o.dir = (f, c) => { const s = c.s; return dAv((f.lm[25 + s][0] - f.lm[27 + s][0]) * facing(f, s)); };
    o.errDir = { avanti: 'Ginocchio troppo avanti, oltre la caviglia', indietro: 'Ginocchio dietro la caviglia' }; }
  if (r.id === 'blocco') { o.errLow = 'Spinta incompleta'; o.errHigh = 'Ginocchia bloccate in alto'; }
  if (name === 'Dips alle parallele' && r.id === 'rom') { o.errLow = 'Scendi troppo in profondità'; o.errHigh = 'Discesa corta'; }
  if (name === 'Hip thrust' && r.id === 'gin') { o.errLow = 'Piedi troppo vicini al bacino'; o.errHigh = 'Piedi troppo lontani dal bacino'; }
  return o; }

/* ---------- analisi ---------- */
function rulesFor(name, c, over) {
  const def = R[name]; if (!def) return [];
  const list = def.regoleF ? def.regoleF(c) : def.regole;
  const o = (over && over[name]) || {};
  return list.map(r => decorate(name, Object.assign({}, r, o[r.id] || {}))).filter(r => r.on !== false);
}
function analyze(name, frames, ar, over, vista) {
  AR = ar; const def = R[name]; if (!def || frames.length < 5) return null;
  const c = def.ctx(frames);
  const reps = findReps(frames, f => def.segnale(f, c), def.chiave);
  const rules = rulesFor(name, c, over);
  const SAG = [11, 12, 23, 24, 25, 26, 27, 28];
  const res = rules.map(r => {
    REC = new Set(); try { r.fase === 'speciale' ? r.calcola(frames, reps[0], c) : r.misura(frames[reps[0].key], c); } catch (e) {} const idx = [...REC]; REC = null;
    // gradi mostrati solo se affidabili: angoli di anca/ginocchio/busto/tibia sul piano sagittale (studi: errore medio ~3-5°)
    const num = r.u === '°' && (vista || def.vista) === 'Laterale' && r.num !== false && idx.length && idx.every(i => SAG.includes(i));
    const tol = r.u === '°' ? (r.fase === 'escursione' ? 3 : 5) : 10; // le variazioni nello stesso video hanno meno errore di misura delle posizioni assolute
    const q = i => Math.min(...idx.map(j => frames[i].lm[j][2]));
    const per = reps.map(rep => {
      if (r.fase === 'speciale') { const o = r.calcola(frames, rep, c); return { v: o.v, i: o.i != null ? o.i : rep.key, f0: o.f0 }; }
      if (r.fase === 'escursione') { let mn = 1e9, mx = -1e9, imx = rep.key; for (let i = rep.start; i <= rep.end; i++) { const v = r.misura(frames[i], c); if (v < mn) mn = v; if (v > mx) { mx = v; imx = i; } } const v0 = r.misura(frames[rep.start], c); let iw = rep.start, dw = -1; for (let i = rep.start; i <= rep.end; i++) { const d = Math.abs(r.misura(frames[i], c) - v0); if (d > dw) { dw = d; iw = i; } } return { v: mx - mn, i: iw, f0: frames[rep.start] }; }
      if (r.fase === 'tutto') { const o = v => v < r.min ? r.min - v : v > r.max ? v - r.max : 0; let bi = -1, bv = NaN; for (let i = rep.start; i <= rep.end; i++) { const v = r.misura(frames[i], c); if (!isFinite(v)) continue; if (bi < 0 || o(v) > o(bv)) { bv = v; bi = i; } } return { v: bv, i: bi < 0 ? rep.key : bi, f0: frames[rep.start], nd: bi < 0 }; }
      const i = r.fase === 'partenza' ? rep.start : rep.key; return { v: r.misura(frames[i], c), i, f0: frames[rep.start] };
    });
    per.forEach(p => { p.q = p.nd || !isFinite(p.v) ? 0 : q(p.i); p.side = p.v < r.min ? 'low' : p.v > r.max ? 'high' : null; try { p.dir = r.dir && p.q > 0 ? r.dir(frames[p.i], c, p.f0 || frames[p.i]) : null; } catch (e) { p.dir = null; } });
    const out = v => v < r.min ? r.min - v : v > r.max ? v - r.max : 0;
    const valid = per.map((p, k) => k).filter(k => per[k].q >= 0.5);
    let worst = valid[0] ?? 0, best = valid[0] ?? 0; valid.forEach(k => { if (out(per[k].v) > out(per[worst].v)) worst = k; if (out(per[k].v) < out(per[best].v)) best = k; });
    const ok = valid.length > 0;
    const pw = per[worst] || {}; const errTxt = (pw.dir && r.errDir && r.errDir[pw.dir]) || (pw.side === 'low' && r.errLow) || (pw.side === 'high' && r.errHigh) || r.err;
    return { r, errTxt, dir: pw.dir || pw.side || null, per, worst, best, num: num && ok && per[worst].q >= 0.8, tol, incerta: !ok, fail: ok && out(per[worst].v) > tol, okRep: ok && out(per[best].v) === 0 ? best : null, dev: ok ? out(per[worst].v) : 0 };
  });
  return { c, reps, res, def, vista: vista || def.vista };
}
function fmtV(r, v) { if (r.u === '°') return Math.round(v) + '°'; return Math.round(v) + '%'; }
function rangeTxt(r) { const lo = r.min <= -90 ? null : r.min, hi = r.max >= 180 ? null : r.max; if (lo == null) return 'max ' + hi + r.u; if (hi == null) return 'almeno ' + lo + r.u; return lo + '–' + hi + r.u; }
const SK = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [27, 31], [24, 26], [26, 28], [28, 32]];
function fixedPose(f, c, fix) { const lm = f.lm.map(p => p.slice()); const sd = fix && fix._s != null ? fix._s : c.s; for (const kk in fix || {}) { if (kk === '_s') continue; const [k, ss] = kk.split('@'); const i = Array.isArray(I[k]) ? I[k][ss != null ? +ss : sd] : I[k]; lm[i] = [fix[kk][0], fix[kk][1], 1]; } return lm; }
return { vLines: (a, b) => vLat({ lm: a }, { lm: b || a }).lines, detectImage, guides, cues, fixArrows, only, load, track, analyze, rulesFor, R, fmtV, rangeTxt, SK, fixedPose, setAR: a => { AR = a; } };
})();

/* ---------- sequenze per i confronti animati ---------- */
// spostando un'articolazione si spostano anche quelle "a valle" (es. gomito -> polso), così la sagoma resta coerente
window.POSE_SEQ = (() => {
  const I = { naso: 0, orecchio: [7, 8], spalla: [11, 12], gomito: [13, 14], polso: [15, 16], anca: [23, 24], ginocchio: [25, 26], caviglia: [27, 28], tallone: [29, 30], punta: [31, 32] };
  const CH = { 13: [15, 17, 19, 21], 14: [16, 18, 20, 22], 11: [13, 15, 17, 19, 21, 7, 0], 12: [14, 16, 18, 20, 22, 8, 0], 23: [11, 13, 15, 17, 19, 21, 7, 0, 12, 14, 16, 8], 24: [12, 14, 16, 18, 20, 22, 8, 0, 11, 13, 15, 7], 27: [29, 31], 28: [30, 32], 15: [17, 19, 21], 16: [18, 20, 22] };
  function applyFix(lm, s, fix, w) { const out = lm.map(p => p.slice()); if (!fix) return out; const moved = new Set();
    const ks = Object.keys(fix).filter(k => k !== '_s'); const sd = fix._s != null ? fix._s : s;
    // prima le articolazioni "a monte" (anca, spalla), poi quelle a valle
    const ord = ['anca', 'spalla', 'ginocchio', 'gomito', 'caviglia', 'polso', 'tallone', 'punta', 'orecchio', 'naso'];
    ks.sort((a, b) => ord.indexOf(a.split('@')[0]) - ord.indexOf(b.split('@')[0]));
    for (const kk of ks) { const [k, ss] = kk.split('@'); const i = Array.isArray(I[k]) ? I[k][ss != null ? +ss : sd] : I[k]; if (i == null || !out[i]) continue;
      const dx = (fix[kk][0] - out[i][0]) * w, dy = (fix[kk][1] - out[i][1]) * w; out[i][0] += dx; out[i][1] += dy; moved.add(i);
      (CH[i] || []).forEach(j => { if (out[j] && !moved.has(j)) { out[j][0] += dx; out[j][1] += dy; } }); }
    return out; }
  const resample = (arr, n) => Array.from({ length: n }, (_, i) => arr[Math.min(arr.length - 1, Math.round(i * (arr.length - 1) / Math.max(1, n - 1)))]);
  // restituisce la sequenza della cliente (ripetizione peggiore) e quella corretta: una sua ripetizione buona oppure la sua stessa ripetizione corretta articolazione per articolazione
  function build(frames, A, x, forceFix) { const rep = A.reps[x.worst]; if (!rep) return null; const c = A.c, pw = x.per[x.worst];
    const fr = frames.slice(rep.start, rep.end + 1); if (fr.length < 4) return null; const seqA = fr.map(f => f.lm);
    if (!forceFix && goodRep(x) != null) { const rb = A.reps[x.okRep]; const fb = frames.slice(rb.start, rb.end + 1); return { seqA, seqB: resample(fb.map(f => f.lm), seqA.length), key: rep.key - rep.start, src: 'rep', tA: fr[0].t, tB: fb[0].t }; }
    const f0 = pw.f0 || frames[rep.start]; const kRel = rep.key - rep.start, n = fr.length;
    const wOf = i => { const tri = i <= kRel ? (kRel ? i / kRel : 1) : ((n - 1 - kRel) ? (n - 1 - i) / (n - 1 - kRel) : 1); return x.r.fase === 'chiave' ? tri : x.r.fase === 'partenza' ? 1 - tri : 1; };
    let any = false; const seqB = fr.map((f, i) => { let d; try { d = x.r.disegna(f, c, f0, x.r); } catch (e) { d = null; } if (d && d.fix && Object.keys(d.fix).some(k => k !== '_s')) any = true; return applyFix(f.lm, c.s, d && d.fix, wOf(i)); });
    if (!any) return null; const diff = Math.max(...seqA.map((a, i) => Math.max(...a.map((p, j) => (p[2] > 0.4 ? Math.hypot(p[0] - seqB[i][j][0], p[1] - seqB[i][j][1]) : 0))))); return { seqA, seqB, key: kRel, src: 'fix', diff, tA: fr[0].t, tB: fr[0].t }; }
  // una ripetizione della cliente vale come "corretta" solo se è nel range E chiaramente diversa da quella sbagliata
  function goodRep(x) { if (x.okRep == null || x.okRep === x.worst) return null; const vw = x.per[x.worst].v, vb = x.per[x.okRep].v, tol = x.tol || 5;
    const inside = vb >= x.r.min + (x.r.min > -90 ? tol * 0.5 : 0) && vb <= x.r.max - tol * 0.5; return inside && Math.abs(vw - vb) >= 2 * tol ? x.okRep : null; }
  return { build, applyFix, goodRep };
})();
