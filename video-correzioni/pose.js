// Motore automatico: tracciamento articolazioni (MediaPipe Pose, gratuito, sul dispositivo)
// + regole di Morgana per esercizio (dalle sue correzioni Canva) + montaggio del video.
window.POSE = (() => {
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task';
let landmarker = null;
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
// tracking: video element già caricato, seek() fornito dall'app
async function track(video, seek, a, b, onProgress) {
  const fps = 15, out = [];
  const n = Math.max(2, Math.round((b - a) * fps));
  const mock = window.__POSE_MOCK;
  const lmk = mock ? null : await load(onProgress);
  let ts = 1;
  for (let i = 0; i <= n; i++) {
    const t = a + (b - a) * i / n;
    let lm = null;
    if (mock) lm = mock(t);
    else {
      await seek(t);
      const r = lmk.detectForVideo(video, ts); ts += 1000 / fps;
      if (r && r.landmarks && r.landmarks[0]) lm = r.landmarks[0].map(p => [+p.x.toFixed(4), +p.y.toFixed(4), +(p.visibility ?? 1).toFixed(2)]);
    }
    if (lm) out.push({ t: +t.toFixed(3), lm });
    onProgress && onProgress(`Seguo le articolazioni… ${Math.round(i / n * 100)}%`);
  }
  return out;
}

/* ---------- geometria ---------- */
const I = { naso: 0, orecchio: [7, 8], spalla: [11, 12], gomito: [13, 14], polso: [15, 16], anca: [23, 24], ginocchio: [25, 26], caviglia: [27, 28], tallone: [29, 30], punta: [31, 32] };
let AR = 9 / 16;
const P = (f, name, s) => { const i = Array.isArray(I[name]) ? I[name][s] : I[name]; const p = f.lm[i]; return [p[0] * AR, p[1]]; };
const N = q => [q[0] / AR, q[1]];               // torna a coordinate normalizzate
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const len = v => Math.hypot(v[0], v[1]);
const ang = (a, b, c) => { const u = sub(a, b), v = sub(c, b); const d = (u[0] * v[0] + u[1] * v[1]) / (len(u) * len(v) || 1); return Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI; };
const inclV = (top, bot) => { const v = sub(top, bot); return Math.atan2(Math.abs(v[0]), Math.abs(v[1])) * 180 / Math.PI; }; // dal verticale
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const torso = (f, s) => len(sub(P(f, 'spalla', s), P(f, 'anca', s))) || 0.3;
const vis = (f, s) => [11, 13, 15, 23, 25, 27].map(i => f.lm[i + s][2]).reduce((x, y) => x + y, 0);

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
  disegna: (f) => { const sp = P(f, 'spalla', s), w = P(f, 'polso', s); return { rosso: lines([sp, w]), verde: lines([sp, [w[0], sp[1]]]), fix: { polso: N([w[0], sp[1]]) }, cerchio: N(w) }; } });
const spallaSale = (s) => ({ id: 'trap' + s, nome: 'Elevazione della spalla (distanza orecchio-spalla)', err: 'Spalla che sale', ok: "Spalla bassa, lontana dall'orecchio", fase: 'escursione', min: 0, max: 15, u: '%',
  misura: (f) => len(sub(P(f, 'orecchio', s), P(f, 'spalla', s))) / torso(f, s) * 100,
  disegna: (f, c, f0) => { const e = P(f, 'orecchio', s), sp = P(f, 'spalla', s), d0 = sub(P(f0, 'spalla', s), P(f0, 'orecchio', s)); const t = [e[0] + d0[0], e[1] + d0[1]]; return { rosso: lines([e, sp]), verde: lines([e, t]), fix: { spalla: N(t) }, cerchio: N(sp) }; } });
const gomitoDisteso = (s) => ({ id: 'gom' + s, nome: 'Estensione del gomito', err: 'Braccio piegato', ok: 'Gomito disteso', fase: 'chiave', min: 150, max: 180, u: '°',
  misura: (f) => ang(P(f, 'spalla', s), P(f, 'gomito', s), P(f, 'polso', s)),
  disegna: (f) => { const sp = P(f, 'spalla', s), g = P(f, 'gomito', s), w = P(f, 'polso', s); const d = sub(g, sp), L = len(sub(w, g)), u = [d[0] / len(d), d[1] / len(d)]; const t = [g[0] + u[0] * L, g[1] + u[1] * L]; return { rosso: lines([sp, g], [g, w]), verde: lines([g, t]), fix: { polso: N(t) }, cerchio: N(g) }; } });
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
    { id: 'troppo', nome: "Discesa oltre l'arretramento del bacino", err: 'Scendi troppo: lavora la lombare', ok: 'Fermati quando il gluteo non va più indietro', fase: 'speciale', min: 0, max: 10, u: '%',
      calcola: (fr, rep, c) => { const back = i => Math.abs(P(fr[i], 'anca', c.s)[0] - P(fr[i], 'caviglia', c.s)[0]); let mx = 0; for (let i = rep.start; i <= rep.key; i++) mx = Math.max(mx, back(i)); let j = rep.key; for (let i = rep.start; i <= rep.key; i++) if (back(i) >= 0.95 * mx) { j = i; break; } const v = (P(fr[rep.key], 'spalla', c.s)[1] - P(fr[j], 'spalla', c.s)[1]) / torso(fr[rep.key], c.s) * 100; return { v, f0: fr[j] }; },
      disegna: (f, c, f0) => { const s = P(f, 'spalla', c.s), h = P(f, 'anca', c.s), d = sub(P(f0, 'spalla', c.s), P(f0, 'anca', c.s)); const t = [h[0] + d[0], h[1] + d[1]]; return { rosso: lines([s, h]), verde: lines([h, t]), fix: { spalla: N(t) } }; } },
    { id: 'peso', nome: 'Baricentro: manubri rispetto alla caviglia (stima)', err: 'Peso sul tallone', ok: 'Peso sulle punte, baricentro avanti', fase: 'chiave', min: 0, max: 200, u: '%',
      misura: (f, c) => { const a = P(f, 'caviglia', c.s), t = P(f, 'punta', c.s), w = P(f, 'polso', c.s); const dir = Math.sign(t[0] - a[0]) || 1; return (w[0] - a[0]) * dir / (Math.abs(t[0] - a[0]) || 0.03) * 100; },
      disegna: (f, c) => { const a = P(f, 'caviglia', c.s), w = P(f, 'polso', c.s), t = P(f, 'punta', c.s); return { rosso: lines([w, [w[0], a[1]]]), verde: lines([[(a[0] + t[0]) / 2, w[1]], [(a[0] + t[0]) / 2, a[1]]]), cerchio: N(w) }; } }],
  visive: [] };
R['Lat machine presa larga'] = {
  vista: 'Posteriore', frase: 'Gomiti ai fianchi, petto alto',
  ctx: () => ({ s: 0 }), segnale: f => (f.lm[15][1] + f.lm[16][1]) / 2, chiave: 'max',
  regole: [
    { id: 'gomiti', nome: 'Apertura dei gomiti (distanza gomiti / spalle)', err: 'Gomiti larghi', ok: 'Gomiti verso i fianchi', fase: 'chiave', min: 0, max: 150, u: '%',
      misura: f => len(sub(P(f, 'gomito', 0), P(f, 'gomito', 1))) / len(sub(P(f, 'spalla', 0), P(f, 'spalla', 1))) * 100,
      disegna: f => { const s0 = P(f, 'spalla', 0), s1 = P(f, 'spalla', 1), g0 = P(f, 'gomito', 0), g1 = P(f, 'gomito', 1), h0 = P(f, 'anca', 0), h1 = P(f, 'anca', 1); const t0 = [s0[0] + (h0[0] - s0[0]) * .5, s0[1] + (h0[1] - s0[1]) * .5], t1 = [s1[0] + (h1[0] - s1[0]) * .5, s1[1] + (h1[1] - s1[1]) * .5]; return { rosso: lines([s0, g0], [s1, g1]), verde: lines([g0, t0], [g1, t1]) }; } }],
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
    { id: 'gom', nome: 'Stabilità del gomito (escursione omero dal verticale)', err: 'Gomiti che avanzano', ok: 'Gomiti fermi ai fianchi', fase: 'escursione', min: 0, max: 15, u: '°',
      misura: (f, c) => inclV(P(f, 'spalla', c.s), P(f, 'gomito', c.s)),
      disegna: (f, c) => { const s = P(f, 'spalla', c.s), g = P(f, 'gomito', c.s), L = len(sub(g, s)); return { rosso: lines([s, g]), verde: lines([s, [s[0], s[1] + L]]), fix: { gomito: N([s[0], s[1] + L]) }, cerchio: N(g) }; } }],
  visive: [['Cavo in diagonale', 'Cavo più vicino e verticale']] };

/* ---------- analisi ---------- */
function rulesFor(name, c, over) {
  const def = R[name]; if (!def) return [];
  const list = def.regoleF ? def.regoleF(c) : def.regole;
  const o = (over && over[name]) || {};
  return list.map(r => Object.assign({}, r, o[r.id] || {})).filter(r => r.on !== false);
}
function analyze(name, frames, ar, over) {
  AR = ar; const def = R[name]; if (!def || frames.length < 5) return null;
  const c = def.ctx(frames);
  const reps = findReps(frames, f => def.segnale(f, c), def.chiave);
  const rules = rulesFor(name, c, over);
  const res = rules.map(r => {
    const per = reps.map(rep => {
      if (r.fase === 'speciale') { const o = r.calcola(frames, rep, c); return { v: o.v, i: rep.key, f0: o.f0 }; }
      if (r.fase === 'escursione') { let mn = 1e9, mx = -1e9, imx = rep.key; for (let i = rep.start; i <= rep.end; i++) { const v = r.misura(frames[i], c); if (v < mn) mn = v; if (v > mx) { mx = v; imx = i; } } const v0 = r.misura(frames[rep.start], c); let iw = rep.start, dw = -1; for (let i = rep.start; i <= rep.end; i++) { const d = Math.abs(r.misura(frames[i], c) - v0); if (d > dw) { dw = d; iw = i; } } return { v: mx - mn, i: iw, f0: frames[rep.start] }; }
      const i = r.fase === 'partenza' ? rep.start : rep.key; return { v: r.misura(frames[i], c), i, f0: frames[rep.start] };
    });
    const out = v => v < r.min ? r.min - v : v > r.max ? v - r.max : 0;
    let worst = 0, best = 0; per.forEach((p, k) => { if (out(p.v) > out(per[worst].v)) worst = k; if (out(p.v) < out(per[best].v)) best = k; });
    return { r, per, worst, best, fail: per.length && out(per[worst].v) > 0, okRep: per.length && out(per[best].v) === 0 ? best : null, dev: per.length ? out(per[worst].v) : 0 };
  });
  return { c, reps, res, def };
}
function fmtV(r, v) { if (r.u === '°') return Math.round(v) + '°'; return Math.round(v) + '%'; }
function rangeTxt(r) { const lo = r.min <= -90 ? null : r.min, hi = r.max >= 180 ? null : r.max; if (lo == null) return 'max ' + hi + r.u; if (hi == null) return 'almeno ' + lo + r.u; return lo + '–' + hi + r.u; }
const SK = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [27, 31], [24, 26], [26, 28], [28, 32]];
function fixedPose(f, c, fix) { const lm = f.lm.map(p => p.slice()); for (const k in fix || {}) { const i = Array.isArray(I[k]) ? I[k][c.s] : I[k]; lm[i] = [fix[k][0], fix[k][1], 1]; } return lm; }
return { load, track, analyze, rulesFor, R, fmtV, rangeTxt, SK, fixedPose, setAR: a => { AR = a; } };
})();
