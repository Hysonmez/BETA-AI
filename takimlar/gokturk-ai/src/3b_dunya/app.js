/* ===================================================================
   GEM SWARM 3B — dünya: arazi + prosedürel şehir
   Gerçek DEM / harita değil. Gerçek saha için GeoTIFF (yükseklik) ve
   OSM (bina/yol) verisi beslenir; haberleşme algoritması değişmez.
   =================================================================== */
'use strict';

const W = {};
W.MISSION = 1200;             // görev alanı [m]
W.G = W.MISSION * 5;          // zemin kenarı
W.HN = 257;                   // yükseklik haritası
W.SEG = 320;
W.TEX = 1152;
W.SEED = 1203;
W.LOS_MARGIN = 15;            // görüş hattı arazi emniyet payı [m]
W.CITY = { x: 90, z: -30, r: 820 };
W.DECAL = 2 * (W.CITY.r + 120);   // şehir zemini (yol/kaldırım dokusu) kenarı
W.DTEX = 4096;

/* ---------- yardımcılar ---------- */
W.rng = function (seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
function hash2(i, j, s) {
  let h = (i * 374761393 + j * 668265263 + s * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
W.sstep = sstep; W.lerp = lerp; W.clamp = clamp; W.hash2 = hash2;

function vnoise(u, v, g, s) {
  const x = u * g, y = v * g;
  const i0 = Math.floor(x), j0 = Math.floor(y);
  const fx = x - i0, fy = y - j0;
  const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const m = (k) => ((k % g) + g) % g;
  const a = hash2(m(i0), m(j0), s), b = hash2(m(i0 + 1), m(j0), s);
  const c = hash2(m(i0), m(j0 + 1), s), d = hash2(m(i0 + 1), m(j0 + 1), s);
  return lerp(lerp(a, b, sx), lerp(c, d, sx), sy);
}
W.vnoise = vnoise;

/* ---------- arazi: şehir ovası + tepeler + güneyde dağ ---------- */
W.buildHeight = function () {
  const N = W.HN, G = W.G, s = W.SEED, C = W.CITY;
  const raw = new Float32Array(N * N); let mn = 1e9, mx = -1e9;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const u = (i % (N - 1)) / (N - 1), v = (j % (N - 1)) / (N - 1);
    const base = 0.62 * vnoise(u, v, 4, s) + 0.38 * vnoise(u, v, 7, s + 1);
    let ridge = 0; const amp = [0.45, 0.28, 0.17, 0.10], grids = [4, 7, 13, 24];
    for (let k = 0; k < 4; k++) { const r = 1 - Math.abs(2 * vnoise(u, v, grids[k], s + 10 + k) - 1); ridge += amp[k] * r * r; }
    const h = 0.55 * base + 0.45 * ridge;
    raw[j * N + i] = h; mn = Math.min(mn, h); mx = Math.max(mx, h);
  }
  const hm = new Float32Array(N * N); let hmax = 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const u = i / (N - 1), v = j / (N - 1), x = -G / 2 + u * G, z = -G / 2 + v * G;
    const n = (raw[j * N + i] - mn) / (mx - mn);
    const d = Math.hypot(x - C.x, z - C.z);
    const hills = n * (50 + 280 * sstep(C.r * 0.9, 2600, d));
    const mount = 420 * Math.exp(-((x - (C.x + 250)) ** 2 + (z - (C.z + 2500)) ** 2) / (1250 * 1250));
    const flat = 1 - sstep(C.r * 1.02, C.r * 1.85, d);
    const city = 5 * vnoise(u, v, 40, s + 5);
    const h = lerp(hills + mount * (0.4 + 0.6 * n), city, flat);
    hm[j * N + i] = h; hmax = Math.max(hmax, h);
  }
  W.hm = hm; W.HMAX = hmax; W.y0 = 0; W.y0 = W.H(C.x, C.z);
};
W.H = function (x, z) {
  const N = W.HN;
  let u = (x + W.G / 2) / W.G * (N - 1), v = (z + W.G / 2) / W.G * (N - 1);
  u = clamp(u, 0, N - 1.001); v = clamp(v, 0, N - 1.001);
  const i = Math.floor(u), j = Math.floor(v), fx = u - i, fy = v - j, hm = W.hm;
  const a = hm[j * N + i], b = hm[j * N + i + 1], c = hm[(j + 1) * N + i], d = hm[(j + 1) * N + i + 1];
  return lerp(lerp(a, b, fx), lerp(c, d, fx), fy) - (W.y0 || 0);
};
W.hNorm = (x, z) => (W.H(x, z) + W.y0) / W.HMAX;

/* ===================================================================
   ŞEHİR
   =================================================================== */
W.buildCity = function () {
  const C = W.CITY, r = W.rng(W.SEED + 7); W._rb = W.rng(W.SEED + 3);
  // yol hatları (şehir merkezine göre)
  const mkLines = () => { const a = []; let p = -C.r; while (p <= C.r + 1) { a.push(p); p += 78 + r() * 52; } return a; };
  const xs = mkLines(), zs = mkLines();
  const ctr = (arr) => arr.reduce((b, p, i) => (Math.abs(p) < Math.abs(arr[b]) ? i : b), 0);
  const cx = ctr(xs), cz = ctr(zs);
  const roadsX = xs.map((p, i) => ({ p: C.x + p, w: ((i - cx) % 3 === 0) ? 26 : 13 }));
  const roadsZ = zs.map((p, i) => ({ p: C.z + p, w: ((i - cz) % 3 === 0) ? 26 : 13 }));
  W.roads = { x: roadsX, z: roadsZ };

  const blds = [], trees = [], blocks = [], solar = [], lamps = [];
  W.geo = { walls: {}, roofs: {} };
  const SW = 3;                       // kaldırım
  // bloklar
  for (let i = 0; i < roadsX.length - 1; i++) for (let j = 0; j < roadsZ.length - 1; j++) {
    const X0 = roadsX[i].p + roadsX[i].w / 2, X1 = roadsX[i + 1].p - roadsX[i + 1].w / 2;
    const Z0 = roadsZ[j].p + roadsZ[j].w / 2, Z1 = roadsZ[j + 1].p - roadsZ[j + 1].w / 2;
    const bx = (X0 + X1) / 2, bz = (Z0 + Z1) / 2, d = Math.hypot(bx - C.x, bz - C.z);
    const B = { X0, X1, Z0, Z1, x0: X0 + SW, x1: X1 - SW, z0: Z0 + SW, z1: Z1 - SW, d,
      avenue: { w: roadsX[i].w > 20, e: roadsX[i + 1].w > 20, n: roadsZ[j].w > 20, s: roadsZ[j + 1].w > 20 } };
    if (d > C.r * 0.97) B.zone = r() < 0.35 ? 'house' : 'empty';
    else if (d < 240) B.zone = 'cbd';
    else if (d < 540) B.zone = 'apt';
    else B.zone = 'house';
    blocks.push(B);
  }
  // özel bloklar: cami, parklar, otopark
  const byD = (a, b) => Math.abs(a.d - 330) - Math.abs(b.d - 330);
  const mosque = blocks.filter((b) => b.zone === 'apt' && (b.x1 - b.x0) > 60 && (b.z1 - b.z0) > 60).sort(byD)[0];
  if (mosque) mosque.zone = 'mosque';
  for (const B of blocks) {
    if (B.zone === 'apt' && r() < 0.10) B.zone = 'park';
    else if (B.zone === 'house' && r() < 0.06) B.zone = 'park';
    else if (B.zone === 'cbd' && r() < 0.10) B.zone = 'plaza';
  }
  const pitchB = blocks.filter((b) => b.zone === 'park' && (b.x1 - b.x0) > 80 && (b.z1 - b.z0) > 55)[0];
  if (pitchB) pitchB.pitch = true;
  W.blocks = blocks;

  const yAt = (x0, z0, x1, z1) => Math.min(W.H(x0, z0), W.H(x1, z0), W.H(x0, z1), W.H(x1, z1)) - 0.3;
  const pushB = (x0, y0, z0, x1, y1, z1, kind) => blds.push({ min: [x0, y0, z0], max: [x1, y1, z1], kind });
  const tree = (x, z, s, kind) => trees.push({ x, z, s, kind: kind || 'leaf' });

  for (const B of blocks) {
    const w = B.x1 - B.x0, dd = B.z1 - B.z0;
    if (w < 12 || dd < 12) continue;
    if (B.zone === 'cbd') {
      const n = w > dd ? Math.max(1, Math.round(w / 50)) : 1, m = dd >= w ? Math.max(1, Math.round(dd / 50)) : 1;
      for (let a = 0; a < n; a++) for (let b = 0; b < m; b++) {
        const px0 = B.x0 + a * w / n, px1 = B.x0 + (a + 1) * w / n, pz0 = B.z0 + b * dd / m, pz1 = B.z0 + (b + 1) * dd / m;
        const y = yAt(px0, pz0, px1, pz1);
        const pod = 6 + r() * 3;
        W.box('shop', px0 + 1, y - 2, pz0 + 1, px1 - 1, y + pod, pz1 - 1, 'flat');
        pushB(px0 + 1, y, pz0 + 1, px1 - 1, y + pod, pz1 - 1, 'podyum');
        const h = 30 + (1 - B.d / 240) * 45 * (0.5 + 0.5 * r()) + r() * 12;
        const ins = 4 + r() * 4;
        const st = r() < 0.6 ? 'glass' : 'concrete';
        W.box(st, px0 + ins, y + pod - 0.5, pz0 + ins, px1 - ins, y + pod + h, pz1 - ins, 'flat');
        pushB(px0 + ins, y, pz0 + ins, px1 - ins, y + pod + h, pz1 - ins, 'kule');
      }
      for (let t = B.x0 + 6; t < B.x1 - 4; t += 14) { tree(t, B.Z0 + 1.6, 0.75); tree(t, B.Z1 - 1.6, 0.75); }
    } else if (B.zone === 'apt') {
      // çevre boyunca apartmanlar
      const place = (horizontal, fixed0, depthDir, from, to, avenue) => {
        let p = from;
        while (p < to - 12) {
          const bw = Math.min(16 + r() * 9, to - p), bd = 12 + r() * 5;
          if (bw < 11) break;
          let x0, x1, z0, z1;
          if (horizontal) { x0 = p; x1 = p + bw; z0 = depthDir > 0 ? fixed0 : fixed0 - bd; z1 = depthDir > 0 ? fixed0 + bd : fixed0; }
          else { z0 = p; z1 = p + bw; x0 = depthDir > 0 ? fixed0 : fixed0 - bd; x1 = depthDir > 0 ? fixed0 + bd : fixed0; }
          const y = yAt(x0, z0, x1, z1);
          const floors = 4 + Math.floor(r() * (B.d < 380 ? 7 : 5));
          const style = ['apt1', 'apt2', 'apt3', 'apt4'][Math.floor(r() * 4)];
          let y1 = y;
          if (avenue) { W.box('shop', x0, y - 2, z0, x1, y + 4, z1, null); y1 = y + 4; }
          const top = y1 + floors * 3 + 0.8;
          W.box(style, x0, avenue ? y1 : y - 2, z0, x1, top, z1, 'flat');
          pushB(x0, y, z0, x1, top, z1, 'apartman');
          if (r() < 0.7) solar.push({ x: lerp(x0, x1, 0.25 + r() * 0.5), z: lerp(z0, z1, 0.25 + r() * 0.5), y: top, n: 1 + Math.floor(r() * 3), rot: horizontal ? 0 : 1 });
          p += bw + 5 + r() * 5;
        }
      };
      const dmax = 18;
      place(true, B.z0, +1, B.x0, B.x1, B.avenue.n);
      place(true, B.z1, -1, B.x0, B.x1, B.avenue.s);
      if (dd > 2 * dmax + 14) {
        place(false, B.x0, +1, B.z0 + dmax + 2, B.z1 - dmax - 2, B.avenue.w);
        place(false, B.x1, -1, B.z0 + dmax + 2, B.z1 - dmax - 2, B.avenue.e);
      }
      // iç avlu ağaçları
      const ix0 = B.x0 + dmax + 2, ix1 = B.x1 - dmax - 2, iz0 = B.z0 + dmax + 2, iz1 = B.z1 - dmax - 2;
      if (ix1 > ix0 && iz1 > iz0) for (let k = 0; k < (ix1 - ix0) * (iz1 - iz0) / 160; k++) tree(lerp(ix0, ix1, r()), lerp(iz0, iz1, r()), 0.8 + r() * 0.5);
      for (const side of ['n', 's']) if (B.avenue[side]) for (let t = B.x0 + 5; t < B.x1 - 3; t += 12) tree(t, side === 'n' ? B.Z0 + 1.5 : B.Z1 - 1.5, 0.7);
    } else if (B.zone === 'house') {
      const pw = 17 + r() * 5, pd = 22 + r() * 4;
      const rows = dd > 2 * pd ? [[B.z0, +1], [B.z1, -1]] : [[B.z0, +1]];
      for (const [zf, dir] of rows) {
        for (let p = B.x0; p + pw <= B.x1 + 0.1; p += pw) {
          if (r() < 0.08) { tree(p + pw / 2, zf + dir * pd / 2, 1.0 + r() * 0.4); continue; }
          const hw = 8 + r() * 4, hd = 8 + r() * 3.5, setback = 4 + r() * 2;
          const x0 = p + (pw - hw) / 2 + (r() - 0.5) * 2, x1 = x0 + hw;
          const z0 = dir > 0 ? zf + setback : zf - setback - hd, z1 = z0 + hd;
          const y = yAt(x0, z0, x1, z1);
          const floors = r() < 0.55 ? 2 : 1;
          const top = y + floors * 3.1 + 0.4;
          const st = ['house1', 'house2', 'house3', 'house4'][Math.floor(r() * 4)];
          W.box(st, x0, y - 1, z0, x1, top, z1, null);
          const rh = W.gable(st, x0, top, z0, x1, z1);
          pushB(x0, y, z0, x1, top + rh, z1, 'ev');
          const gz = dir > 0 ? z1 + 3 : z0 - 3;
          if (Math.abs(gz - zf) < pd) for (let k = 0; k < 1 + Math.floor(r() * 3); k++) tree(lerp(p + 2, p + pw - 2, r()), dir > 0 ? lerp(z1 + 2, zf + pd - 2, r()) : lerp(zf - pd + 2, z0 - 2, r()), 0.75 + r() * 0.45);
        }
      }
    } else if (B.zone === 'park') {
      const n = (w * dd) / (B.pitch ? 380 : 150);
      for (let k = 0; k < n; k++) {
        const x = lerp(B.x0 + 3, B.x1 - 3, r()), z = lerp(B.z0 + 3, B.z1 - 3, r());
        if (B.pitch && Math.abs(x - (B.x0 + B.x1) / 2) < 52 && Math.abs(z - (B.z0 + B.z1) / 2) < 36) continue;
        tree(x, z, 0.9 + r() * 0.6);
      }
    } else if (B.zone === 'mosque') {
      B.mq = { x: (B.x0 + B.x1) / 2, z: (B.z0 + B.z1) / 2 };
      const y = W.H(B.mq.x, B.mq.z);
      pushB(B.mq.x - 17, y, B.mq.z - 17, B.mq.x + 17, y + 31, B.mq.z + 17, 'cami');
      for (let t = B.x0 + 4; t < B.x1 - 3; t += 9) { tree(t, B.z0 + 3, 0.7); tree(t, B.z1 - 3, 0.7); }
    } else if (B.zone === 'plaza') {
      for (let k = 0; k < 10; k++) tree(lerp(B.x0 + 4, B.x1 - 4, r()), lerp(B.z0 + 4, B.z1 - 4, r()), 0.8);
    }
  }
  // bulvar orta refüj ağaçları + sokak lambaları
  const ext = [C.x - C.r, C.x + C.r, C.z - C.r, C.z + C.r];
  for (const R of roadsX) if (R.w > 20) for (let z = ext[2]; z < ext[3]; z += 16) {
    if (roadsZ.some((q) => Math.abs(q.p - z) < q.w / 2 + 4)) continue;
    tree(R.p, z, 0.8); if (Math.round(z) % 2 === 0) lamps.push({ x: R.p - R.w / 2 + 0.8, z, rot: 0 }, { x: R.p + R.w / 2 - 0.8, z, rot: Math.PI });
  }
  for (const R of roadsZ) if (R.w > 20) for (let x = ext[0]; x < ext[1]; x += 16) {
    if (roadsX.some((q) => Math.abs(q.p - x) < q.w / 2 + 4)) continue;
    tree(x, R.p, 0.8); if (Math.round(x) % 2 === 0) lamps.push({ x, z: R.p - R.w / 2 + 0.8, rot: -Math.PI / 2 }, { x, z: R.p + R.w / 2 - 0.8, rot: Math.PI / 2 });
  }
  // orman: şehir dışında, tepelerde
  const rf = W.rng(W.SEED + 55);
  for (let k = 0; k < 26000 && trees.length < 12000; k++) {
    const x = C.x + (rf() - 0.5) * 5200, z = C.z + (rf() - 0.5) * 5200;
    const d = Math.hypot(x - C.x, z - C.z);
    if (d < C.r * 1.05) continue;
    const u = (x + W.G / 2) / W.G, v = (z + W.G / 2) / W.G;
    const f = vnoise(u, v, 18, W.SEED + 30) * 0.7 + vnoise(u, v, 60, W.SEED + 31) * 0.3;
    const hn = W.hNorm(x, z);
    if (f < 0.52 || hn > 0.85) continue;
    if (W.fieldW && W.fieldW(x, z) > 0.5) continue;
    trees.push({ x, z, s: 1.0 + rf() * 0.8, kind: hn > 0.35 || rf() < 0.35 ? 'pine' : 'leaf' });
  }
  W.buildings = blds; W.trees = trees; W.solar = solar; W.lamps = lamps;
  W.indexBuildings();
  // karıştırıcı: (-260, 260)'a en yakın bulvar kavşağı
  let best = null;
  for (const a of roadsX) for (const b of roadsZ) { const dd2 = Math.hypot(a.p + 260, b.p - 260); if (!best || dd2 < best.d) best = { x: a.p + a.w / 2 + 6, z: b.p + b.w / 2 + 6, d: dd2 }; }
  W.jammerSpot = best;
};

/* ---------- bina geometrisi (stil başına tek birleşik geometri) ---------- */
W.STY = {
  apt1: { tw: 14.4, th: 12 }, apt2: { tw: 14.4, th: 12 }, apt3: { tw: 14.4, th: 12 }, apt4: { tw: 14.4, th: 12 },
  glass: { tw: 12, th: 15.2 }, concrete: { tw: 12, th: 15.2 }, shop: { tw: 32, th: 4 },
  house1: { tw: 6, th: 3.1 }, house2: { tw: 6, th: 3.1 }, house3: { tw: 6, th: 3.1 }, house4: { tw: 6, th: 3.1 },
  flat: { tw: 12, th: 12 }, tile: { tw: 2.2, th: 2.2 },
};
const bufOf = (grp, st) => (W.geo[grp][st] = W.geo[grp][st] || { p: [], n: [], uv: [] });
function quad(b, A, B, C, D, uv) {
  const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2], vx = C[0] - A[0], vy = C[1] - A[1], vz = C[2] - A[2];
  let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
  for (const [P, t] of [[A, uv[0]], [B, uv[1]], [C, uv[2]], [A, uv[0]], [C, uv[2]], [D, uv[3]]]) { b.p.push(P[0], P[1], P[2]); b.n.push(nx, ny, nz); b.uv.push(t[0], t[1]); }
}
function tri(b, A, B, C, uv) {
  const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2], vx = C[0] - A[0], vy = C[1] - A[1], vz = C[2] - A[2];
  let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1;
  for (const [P, t] of [[A, uv[0]], [B, uv[1]], [C, uv[2]]]) { b.p.push(P[0], P[1], P[2]); b.n.push(nx / l, ny / l, nz / l); b.uv.push(t[0], t[1]); }
}
W.box = function (st, x0, y0, z0, x1, y1, z1, roof) {
  const b = bufOf('walls', st), S = W.STY[st], uo = Math.floor((W._rb ? W._rb() : 0.5) * 4) * 0.25;
  const h = (y1 - y0) / S.th, lx = (x1 - x0) / S.tw, lz = (z1 - z0) / S.tw;
  const v0 = st === 'shop' ? 0 : -((y0 - Math.floor(y0)) / S.th);
  quad(b, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [[uo, v0], [uo + lz, v0], [uo + lz, v0 + h], [uo, v0 + h]]);
  quad(b, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [[uo, v0], [uo + lz, v0], [uo + lz, v0 + h], [uo, v0 + h]]);
  quad(b, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [[uo, v0], [uo + lx, v0], [uo + lx, v0 + h], [uo, v0 + h]]);
  quad(b, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [[uo, v0], [uo + lx, v0], [uo + lx, v0 + h], [uo, v0 + h]]);
  if (roof) {
    const R = bufOf('roofs', roof), T = W.STY[roof];
    quad(R, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [[x0 / T.tw, z1 / T.tw], [x1 / T.tw, z1 / T.tw], [x1 / T.tw, z0 / T.tw], [x0 / T.tw, z0 / T.tw]]);
    // parapet
    const pb = bufOf('walls', 'concrete'), p = 0.9;
    for (const [a, c] of [[[x0, z1], [x1, z1]], [[x1, z0], [x0, z0]], [[x1, z1], [x1, z0]], [[x0, z0], [x0, z1]]])
      quad(pb, [a[0], y1, a[1]], [c[0], y1, c[1]], [c[0], y1 + p, c[1]], [a[0], y1 + p, a[1]], [[0, 0.02], [0.3, 0.02], [0.3, 0.06], [0, 0.06]]);
  }
};
W.gable = function (st, x0, y, z0, x1, z1) {
  const R = bufOf('roofs', 'tile'), b = bufOf('walls', st), o = 0.55;
  const alongX = (x1 - x0) >= (z1 - z0), span = alongX ? z1 - z0 : x1 - x0, rh = span * 0.36, yr = y + rh;
  const sl = Math.hypot(span / 2 + o, rh) / 2.2;
  if (alongX) {
    const zm = (z0 + z1) / 2, L = (x1 - x0 + 2 * o) / 2.2;
    quad(R, [x0 - o, y - 0.3, z1 + o], [x1 + o, y - 0.3, z1 + o], [x1 + o, yr, zm], [x0 - o, yr, zm], [[0, 0], [L, 0], [L, sl], [0, sl]]);
    quad(R, [x1 + o, y - 0.3, z0 - o], [x0 - o, y - 0.3, z0 - o], [x0 - o, yr, zm], [x1 + o, yr, zm], [[0, 0], [L, 0], [L, sl], [0, sl]]);
    tri(b, [x1, y, z1], [x1, y, z0], [x1, yr, zm], [[0, 0.95], [0.5, 0.95], [0.25, 0.99]]);
    tri(b, [x0, y, z0], [x0, y, z1], [x0, yr, zm], [[0, 0.95], [0.5, 0.95], [0.25, 0.99]]);
  } else {
    const xm = (x0 + x1) / 2, L = (z1 - z0 + 2 * o) / 2.2;
    quad(R, [x1 + o, y - 0.3, z1 + o], [x1 + o, y - 0.3, z0 - o], [xm, yr, z0 - o], [xm, yr, z1 + o], [[0, 0], [L, 0], [L, sl], [0, sl]]);
    quad(R, [x0 - o, y - 0.3, z0 - o], [x0 - o, y - 0.3, z1 + o], [xm, yr, z1 + o], [xm, yr, z0 - o], [[0, 0], [L, 0], [L, sl], [0, sl]]);
    tri(b, [x0, y, z1], [x1, y, z1], [xm, yr, z1], [[0, 0.95], [0.5, 0.95], [0.25, 0.99]]);
    tri(b, [x1, y, z0], [x0, y, z0], [xm, yr, z0], [[0, 0.95], [0.5, 0.95], [0.25, 0.99]]);
  }
  return rh;
};
function toGeo(b) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(b.p, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(b.n, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(b.uv, 2));
  g.computeBoundingSphere();
  return g;
}

/* ---------- görüş hattı (bina ızgarası + arazi payı) ---------- */
W.indexBuildings = function () {
  const cell = 50, map = new Map();
  W.buildings.forEach((B, i) => {
    for (let cx = Math.floor(B.min[0] / cell); cx <= Math.floor(B.max[0] / cell); cx++)
      for (let cz = Math.floor(B.min[2] / cell); cz <= Math.floor(B.max[2] / cell); cz++) {
        const k = cx * 100003 + cz; if (!map.has(k)) map.set(k, []); map.get(k).push(i);
      }
  });
  W.bgrid = map; W.bcell = cell; W.bstamp = new Int32Array(W.buildings.length); W.bstampN = 0;
};
function segBox(p, q, b) {
  let t0 = 0, t1 = 1;
  for (let k = 0; k < 3; k++) {
    const d = q[k] - p[k];
    if (Math.abs(d) < 1e-9) { if (p[k] < b.min[k] || p[k] > b.max[k]) return false; continue; }
    let a = (b.min[k] - p[k]) / d, c = (b.max[k] - p[k]) / d;
    if (a > c) { const t = a; a = c; c = t; }
    t0 = Math.max(t0, a); t1 = Math.min(t1, c);
    if (t0 > t1) return false;
  }
  return true;
}
W.los = function (a, b, margin) {
  const m = margin === undefined ? W.LOS_MARGIN : margin;
  const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  const L = Math.hypot(dx, dz), n = Math.max(4, Math.ceil(L / 10));
  let terrain = false;
  for (let k = 1; k < n; k++) {
    const t = k / n, x = a.x + dx * t, z = a.z + dz * t, y = a.y + dy * t;
    const mm = Math.min(m, Math.min(t, 1 - t) * L * 0.25);
    if (y < W.H(x, z) + mm) { terrain = true; break; }
  }
  let bld = 0;
  const P = [a.x, a.y, a.z], Q = [b.x, b.y, b.z], cell = W.bcell, st = ++W.bstampN;
  const ns = Math.max(2, Math.ceil(L / 25));
  for (let k = 0; k <= ns; k++) {
    const t = k / ns, cx = Math.floor((a.x + dx * t) / cell), cz = Math.floor((a.z + dz * t) / cell);
    for (let ox = -1; ox <= 1; ox++) for (let oz = -1; oz <= 1; oz++) {
      const lst = W.bgrid.get((cx + ox) * 100003 + cz + oz); if (!lst) continue;
      for (const i of lst) { if (W.bstamp[i] === st) continue; W.bstamp[i] = st; if (segBox(P, Q, W.buildings[i])) bld++; }
    }
  }
  return { terrain, buildings: bld, clear: !terrain && bld === 0 };
};
/* bir noktanın üstündeki en yüksek çatı (uçuş irtifası için) */
W.roofAt = function (x, z, rad) {
  const cell = W.bcell, cx = Math.floor(x / cell), cz = Math.floor(z / cell); let top = -1e9;
  for (let ox = -1; ox <= 1; ox++) for (let oz = -1; oz <= 1; oz++) {
    const lst = W.bgrid.get((cx + ox) * 100003 + cz + oz); if (!lst) continue;
    for (const i of lst) { const B = W.buildings[i]; if (x > B.min[0] - rad && x < B.max[0] + rad && z > B.min[2] - rad && z < B.max[2] + rad) top = Math.max(top, B.max[1]); }
  }
  return top;
};

/* ===================================================================
   DOKULAR (canvas ile, çevrimdışı)
   =================================================================== */
function cv(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
function texOf(c, rx, ry) {
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
  t.encoding = THREE.sRGBEncoding; if (rx) t.repeat.set(rx, ry); return t;
}
function grain(g, w, h, amt, seed) {
  const id = g.getImageData(0, 0, w, h), d = id.data; let s = seed | 0;
  for (let i = 0; i < d.length; i += 4) { s = (s * 1664525 + 1013904223) | 0; const f = 1 + ((s >>> 8) / 16777216 - 0.5) * amt; d[i] *= f; d[i + 1] *= f; d[i + 2] *= f; }
  g.putImageData(id, 0, 0);
}
const RNG_T = W.rng(4242);
function rcol(base, j) { const c = new THREE.Color(base); c.offsetHSL(0, 0, (RNG_T() - 0.5) * j); return '#' + c.getHexString(); }

function aptTex(wall, frame, glassTint) {
  const c = cv(512, 512), g = c.getContext('2d');
  g.fillStyle = wall; g.fillRect(0, 0, 512, 512);
  for (let f = 0; f < 4; f++) {
    const y = f * 128;
    g.fillStyle = 'rgba(0,0,0,0.06)'; g.fillRect(0, y + 122, 512, 6);              // kat döşemesi izi
    for (let b = 0; b < 4; b++) {
      const x = b * 128, balcony = (b === 1 || b === 2) && f % 1 === 0;
      const wx = x + (balcony ? 18 : 30), ww = balcony ? 92 : 68, wy = y + 28, wh = balcony ? 84 : 62;
      g.fillStyle = frame; g.fillRect(wx - 5, wy - 5, ww + 10, wh + 10);
      const gr = g.createLinearGradient(0, wy, 0, wy + wh);
      gr.addColorStop(0, glassTint[0]); gr.addColorStop(1, glassTint[1]);
      g.fillStyle = gr; g.fillRect(wx, wy, ww, wh);
      if (RNG_T() < 0.55) { g.fillStyle = rcol('#e8e2d4', 0.25); g.globalAlpha = 0.55; g.fillRect(wx + 2, wy + 2, ww * (0.25 + RNG_T() * 0.4), wh - 4); g.globalAlpha = 1; }
      g.fillStyle = frame; g.fillRect(wx + ww / 2 - 2, wy, 4, wh);
      if (balcony) {
        g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(x + 8, y + 108, 112, 6);
        g.fillStyle = rcol(wall, 0.12); g.fillRect(x + 8, y + 86, 112, 22);
        g.strokeStyle = 'rgba(60,60,60,0.55)'; g.lineWidth = 2;
        for (let k = x + 12; k < x + 120; k += 9) { g.beginPath(); g.moveTo(k, y + 86); g.lineTo(k, y + 108); g.stroke(); }
        g.fillStyle = 'rgba(40,40,40,0.7)'; g.fillRect(x + 8, y + 84, 112, 3);
      }
      if (!balcony && RNG_T() < 0.3) { g.fillStyle = '#eceae6'; g.fillRect(wx + ww + 8, wy + 30, 18, 14); }   // klima
    }
  }
  grain(g, 512, 512, 0.10, 7);
  return c;
}
function glassTex() {
  const c = cv(512, 512), g = c.getContext('2d');
  for (let f = 0; f < 4; f++) for (let b = 0; b < 4; b++) {
    const x = b * 128, y = f * 128, t = RNG_T();
    const gr = g.createLinearGradient(x, y, x + 128, y + 128);
    gr.addColorStop(0, `rgb(${70 + t * 25},${100 + t * 30},${125 + t * 30})`); gr.addColorStop(1, `rgb(${40 + t * 20},${62 + t * 20},${82 + t * 25})`);
    g.fillStyle = gr; g.fillRect(x, y, 128, 128);
  }
  g.fillStyle = '#2a3138';
  for (let f = 0; f < 4; f++) g.fillRect(0, f * 128 + 100, 512, 28);
  g.fillStyle = '#9aa3ab';
  for (let b = 0; b <= 4; b++) g.fillRect(b * 128 - 3, 0, 6, 512);
  for (let f = 0; f <= 4; f++) g.fillRect(0, f * 128 + 98, 512, 3);
  return c;
}
function concreteTex() {
  const c = cv(512, 512), g = c.getContext('2d');
  g.fillStyle = '#c9c5bd'; g.fillRect(0, 0, 512, 512);
  for (let f = 0; f < 4; f++) for (let b = 0; b < 8; b++) {
    const x = b * 64, y = f * 128;
    const gr = g.createLinearGradient(0, y + 20, 0, y + 110); gr.addColorStop(0, '#4b5866'); gr.addColorStop(1, '#2d353e');
    g.fillStyle = gr; g.fillRect(x + 10, y + 18, 44, 92);
    g.fillStyle = 'rgba(255,255,255,0.08)'; g.fillRect(x + 10, y + 18, 44, 30);
  }
  g.fillStyle = '#b5b0a7'; for (let b = 0; b < 8; b++) g.fillRect(b * 64, 0, 8, 512);
  grain(g, 512, 512, 0.08, 11);
  return c;
}
function shopTex() {
  const c = cv(1024, 128), g = c.getContext('2d');
  g.fillStyle = '#7d756b'; g.fillRect(0, 0, 1024, 128);
  const signs = ['#b83b2f', '#2f5f9e', '#2f7d4f', '#d4a72c', '#e9e6df', '#6a3f8c', '#c45a1d', '#1f6f74'];
  for (let k = 0; k < 8; k++) {
    const x = k * 128;
    g.fillStyle = signs[Math.floor(RNG_T() * signs.length)]; g.fillRect(x + 6, 6, 116, 26);
    g.fillStyle = 'rgba(255,255,255,0.85)'; for (let t = 0; t < 5; t++) g.fillRect(x + 16 + t * 19, 14, 12, 9);
    const gr = g.createLinearGradient(0, 36, 0, 124); gr.addColorStop(0, '#3a4148'); gr.addColorStop(1, '#5c5246');
    g.fillStyle = gr; g.fillRect(x + 8, 36, 112, 88);
    g.fillStyle = 'rgba(255,214,150,0.25)'; g.fillRect(x + 14, 60, 100, 50);
    g.fillStyle = '#5e574f'; g.fillRect(x + 60, 36, 6, 88);
  }
  return c;
}
function houseTex(wall, shutter) {
  const c = cv(256, 128), g = c.getContext('2d');
  g.fillStyle = wall; g.fillRect(0, 0, 256, 128);
  for (let k = 0; k < 2; k++) {
    const x = 34 + k * 128;
    g.fillStyle = '#f2efe8'; g.fillRect(x - 6, 28, 72, 70);
    g.fillStyle = '#3d4852'; g.fillRect(x, 34, 60, 58);
    g.fillStyle = 'rgba(230,225,210,0.5)'; g.fillRect(x + 2, 36, 20, 54);
    g.fillStyle = '#f2efe8'; g.fillRect(x + 28, 34, 4, 58);
    g.fillStyle = shutter; g.fillRect(x - 24, 30, 16, 66); g.fillRect(x + 68, 30, 16, 66);
  }
  g.fillStyle = 'rgba(0,0,0,0.12)'; g.fillRect(0, 122, 256, 6);
  grain(g, 256, 128, 0.12, 3);
  return c;
}
function roofFlatTex() {
  const c = cv(256, 256), g = c.getContext('2d');
  g.fillStyle = '#8f8c86'; g.fillRect(0, 0, 256, 256);
  g.strokeStyle = 'rgba(0,0,0,0.08)'; for (let k = 0; k < 256; k += 32) { g.beginPath(); g.moveTo(k, 0); g.lineTo(k, 256); g.stroke(); g.beginPath(); g.moveTo(0, k); g.lineTo(256, k); g.stroke(); }
  grain(g, 256, 256, 0.25, 5);
  return c;
}
function roofTileTex() {
  const c = cv(256, 256), g = c.getContext('2d');
  g.fillStyle = '#9c4a32'; g.fillRect(0, 0, 256, 256);
  for (let y = 0; y < 256; y += 16) for (let x = (y / 16) % 2 ? 8 : 0; x < 256; x += 16) {
    const gr = g.createLinearGradient(x, 0, x + 16, 0);
    const b = rcol('#b0573a', 0.12);
    gr.addColorStop(0, '#7b3624'); gr.addColorStop(0.5, b); gr.addColorStop(1, '#7b3624');
    g.fillStyle = gr; g.fillRect(x, y, 16, 15);
  }
  grain(g, 256, 256, 0.12, 9);
  return c;
}

/* ---------- arazi dokusu (uydu + topo) ---------- */
W.fieldW = function (x, z) {
  const C = W.CITY, d = Math.hypot(x - C.x, z - C.z);
  if (d < C.r * 0.95 || d > 2700) return 0;
  return (1 - sstep(0.18, 0.32, W.hNorm(x, z))) * (1 - sstep(2100, 2700, d));
};
W.buildTextures = function () {
  const R = W.TEX, G = W.G, s = W.SEED, mpp = G / R, C = W.CITY;
  const hAt = new Float32Array(R * R), slope = new Float32Array(R * R);
  for (let py = 0; py < R; py++) for (let px = 0; px < R; px++) hAt[py * R + px] = W.hNorm(-G / 2 + (px + 0.5) * mpp, -G / 2 + (py + 0.5) * mpp);
  for (let py = 0; py < R; py++) for (let px = 0; px < R; px++) {
    const l = hAt[py * R + Math.max(0, px - 1)], r = hAt[py * R + Math.min(R - 1, px + 1)];
    const u = hAt[Math.max(0, py - 1) * R + px], d = hAt[Math.min(R - 1, py + 1) * R + px];
    slope[py * R + px] = Math.hypot((r - l), (d - u)) * W.HMAX / (2 * mpp);
  }
  const smp = []; for (let k = 0; k < slope.length; k += 89) smp.push(slope[k]); smp.sort((a, b) => a - b);
  const q = (p) => smp[Math.min(smp.length - 1, Math.floor(p * smp.length))];
  const sLo = q(0.40), sMid = q(0.74), sHi = Math.max(q(0.95), sMid * 1.35);
  W.slopeThr = { sLo, sMid, sHi };
  const sat = cv(R, R), topo = cv(R, R);
  const sctx = sat.getContext('2d'), tctx = topo.getContext('2d');
  const si = sctx.createImageData(R, R), ti = tctx.createImageData(R, R);
  const P = { steppe: [150, 142, 98], dry: [170, 158, 114], meadow: [98, 120, 66], forest: [52, 76, 42], forest2: [64, 90, 50], rock: [130, 122, 110], rockHi: [168, 162, 152], snow: [236, 238, 240] };
  const fields = [[184, 168, 104], [112, 138, 72], [128, 106, 78], [150, 162, 92], [196, 182, 120], [96, 118, 60]];
  const ca = Math.cos(0.42), sa = Math.sin(0.42);
  for (let py = 0; py < R; py++) for (let px = 0; px < R; px++) {
    const k = py * R + px, h = hAt[k], sl = slope[k], u = px / R, v = py / R;
    const x = -G / 2 + (px + 0.5) * mpp, z = -G / 2 + (py + 0.5) * mpp;
    const moist = 0.6 * vnoise(u, v, 9, s + 30) + 0.4 * vnoise(u, v, 23, s + 31), speck = vnoise(u, v, 90, s + 32);
    const wet = sstep(0.30, 0.72, moist) * 0.58 + sstep(0.40, 0.86, speck) * 0.16 + (1 - sstep(0.06, 0.52, h)) * 0.30 - sstep(0.55, 1.00, h) * 0.46;
    let c = P.steppe.map((a, i) => lerp(a, P.dry[i], sstep(0.4, 0.9, speck)));
    c = c.map((a, i) => lerp(a, P.meadow[i], sstep(0.22, 0.48, wet)));
    const fo = sstep(0.42, 0.66, wet) * (1 - 0.6 * sstep(sLo, sMid, sl));
    c = c.map((a, i) => lerp(a, lerp(P.forest[i], P.forest2[i], speck), fo));
    const rock = Math.min(1, sstep(sMid, sHi, sl) + sstep(0.70, 0.95, h) * 0.6);
    c = c.map((a, i) => lerp(a, lerp(P.rock[i], P.rockHi[i], h), rock));
    c = c.map((a, i) => lerp(a, P.snow[i], sstep(0.86, 0.97, h) * (1 - 0.5 * sstep(sMid, sHi, sl))));
    const fw = W.fieldW(x, z) * (1 - sstep(sLo * 0.7, sLo * 1.2, sl));
    if (fw > 0) {
      const xr = x * ca - z * sa, zr = x * sa + z * ca, cxi = Math.floor(xr / 70), czi = Math.floor(zr / 125);
      const fc = fields[Math.floor(hash2(cxi, czi, 77) * fields.length)];
      const edge = Math.min(((xr / 70) % 1 + 1) % 1, ((zr / 125) % 1 + 1) % 1) < 0.035 ? 0.7 : 1;
      c = c.map((a, i) => lerp(a, fc[i] * edge * (0.92 + 0.16 * speck), fw));
    }
    const det = 0.9 + 0.2 * vnoise(u, v, 300, s + 40);
    si.data[k * 4] = Math.min(255, c[0] * det); si.data[k * 4 + 1] = Math.min(255, c[1] * det); si.data[k * 4 + 2] = Math.min(255, c[2] * det); si.data[k * 4 + 3] = 255;
    const hp = [[0, [86, 128, 84]], [0.25, [140, 164, 96]], [0.5, [206, 196, 128]], [0.72, [176, 138, 96]], [1, [236, 232, 226]]];
    let tc = hp[0][1];
    for (let n = 1; n < hp.length; n++) if (h <= hp[n][0]) { const t = (h - hp[n - 1][0]) / (hp[n][0] - hp[n - 1][0]); tc = hp[n - 1][1].map((a2, i) => lerp(a2, hp[n][1][i], t)); break; }
    const hm2 = h * W.HMAX, ci = 20, f = (hm2 / ci) % 1, near = Math.min(f, 1 - f) * ci / (mpp * (sl + 0.15) * 1.1);
    const major = Math.abs(Math.round(hm2 / ci) % 5) === 0, line = near < (major ? 0.9 : 0.55) ? (major ? 0.55 : 0.75) : 1;
    ti.data[k * 4] = tc[0] * line; ti.data[k * 4 + 1] = tc[1] * line; ti.data[k * 4 + 2] = tc[2] * line; ti.data[k * 4 + 3] = 255;
  }
  sctx.putImageData(si, 0, 0); tctx.putImageData(ti, 0, 0);
  W.texSat = texOf(sat); W.texTopo = texOf(topo);
  for (const t of [W.texSat, W.texTopo]) { t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; }
};

/* ---------- şehir zemini: yol, kaldırım, şerit, yaya geçidi, avlu, park ---------- */
W.buildDecal = function () {
  const N = W.DTEX, S = W.DECAL, C = W.CITY, X0 = C.x - S / 2, Z0 = C.z - S / 2, k = N / S;
  const c = cv(N, N), g = c.getContext('2d');
  const px = (x) => (x - X0) * k, pz = (z) => (z - Z0) * k;
  const rect = (x0, z0, x1, z1, col) => { g.fillStyle = col; g.fillRect(px(x0), pz(z0), (x1 - x0) * k, (z1 - z0) * k); };
  // dış alan
  g.fillStyle = '#7f8f5c'; g.fillRect(0, 0, N, N);
  const RX = W.roads.x, RZ = W.roads.z, ex0 = RX[0].p, ex1 = RX[RX.length - 1].p, ez0 = RZ[0].p, ez1 = RZ[RZ.length - 1].p;
  // asfalt
  for (const R of RX) rect(R.p - R.w / 2, ez0, R.p + R.w / 2, ez1, '#45474b');
  for (const R of RZ) rect(ex0, R.p - R.w / 2, ex1, R.p + R.w / 2, '#45474b');
  const rr = W.rng(91);
  for (const B of W.blocks) {
    rect(B.X0, B.Z0, B.X1, B.Z1, '#b9b4aa');                        // kaldırım
    g.fillStyle = '#8d8a84'; g.fillRect(px(B.X0), pz(B.Z0), (B.X1 - B.X0) * k, 0.25 * k); g.fillRect(px(B.X0), pz(B.Z1) - 0.25 * k, (B.X1 - B.X0) * k, 0.25 * k);
    const z = B.zone;
    const col = z === 'cbd' || z === 'plaza' ? '#c9c3b7' : z === 'apt' ? '#a7a58e' : z === 'house' ? '#7e9a58' : z === 'park' ? '#6d9a4e' : z === 'mosque' ? '#dcd5c8' : '#85965f';
    rect(B.x0, B.z0, B.x1, B.z1, col);
    if (z === 'apt') { rect(B.x0 + 19, B.z0 + 19, B.x1 - 19, B.z1 - 19, '#7f9a5a'); }
    if (z === 'plaza' || z === 'cbd') { g.strokeStyle = 'rgba(0,0,0,0.07)'; g.lineWidth = 1; for (let t = B.x0; t < B.x1; t += 4) { g.beginPath(); g.moveTo(px(t), pz(B.z0)); g.lineTo(px(t), pz(B.z1)); g.stroke(); } }
    if (z === 'house') {
      g.strokeStyle = 'rgba(70,60,45,0.35)'; g.lineWidth = 0.5 * k;
      for (let t = B.x0; t < B.x1; t += 19) { g.beginPath(); g.moveTo(px(t), pz(B.z0)); g.lineTo(px(t), pz(B.z1)); g.stroke(); }
    }
    if (z === 'park') {
      g.strokeStyle = '#d6cdb8'; g.lineWidth = 2.6 * k; g.lineCap = 'round';
      g.beginPath(); g.moveTo(px(B.x0), pz(B.z0 + (B.z1 - B.z0) * rr()));
      g.bezierCurveTo(px(lerp(B.x0, B.x1, 0.3)), pz(lerp(B.z0, B.z1, rr())), px(lerp(B.x0, B.x1, 0.7)), pz(lerp(B.z0, B.z1, rr())), px(B.x1), pz(lerp(B.z0, B.z1, rr()))); g.stroke();
      g.beginPath(); g.moveTo(px(lerp(B.x0, B.x1, rr())), pz(B.z0)); g.quadraticCurveTo(px(lerp(B.x0, B.x1, rr())), pz((B.z0 + B.z1) / 2), px(lerp(B.x0, B.x1, rr())), pz(B.z1)); g.stroke();
      if (B.pitch) {
        const mx = (B.x0 + B.x1) / 2, mz = (B.z0 + B.z1) / 2;
        rect(mx - 50, mz - 34, mx + 50, mz + 34, '#4f8a3e');
        for (let t = 0; t < 10; t += 2) rect(mx - 50 + t * 10, mz - 34, mx - 40 + t * 10, mz + 34, '#58944a');
        g.strokeStyle = '#eef2ea'; g.lineWidth = 0.35 * k;
        g.strokeRect(px(mx - 46), pz(mz - 30), 92 * k, 60 * k);
        g.beginPath(); g.moveTo(px(mx), pz(mz - 30)); g.lineTo(px(mx), pz(mz + 30)); g.stroke();
        g.beginPath(); g.arc(px(mx), pz(mz), 9 * k, 0, Math.PI * 2); g.stroke();
        g.strokeRect(px(mx - 46), pz(mz - 16), 15 * k, 32 * k); g.strokeRect(px(mx + 31), pz(mz - 16), 15 * k, 32 * k);
      }
    }
    if (z === 'mosque') { g.strokeStyle = 'rgba(120,110,95,0.5)'; g.lineWidth = 0.3 * k; for (let t = B.x0; t < B.x1; t += 3) { g.beginPath(); g.moveTo(px(t), pz(B.z0)); g.lineTo(px(t), pz(B.z1)); g.stroke(); } }
  }
  // şerit çizgileri + refüj + yaya geçitleri
  const isect = (x, z) => RX.some((a) => Math.abs(a.p - x) < a.w / 2 + 3) && RZ.some((b) => Math.abs(b.p - z) < b.w / 2 + 3);
  g.fillStyle = '#e6e4dc';
  for (const R of RX) {
    if (R.w > 20) rect(R.p - 1.6, ez0, R.p + 1.6, ez1, '#6e8a4c');
    for (let z = ez0; z < ez1; z += 9) {
      if (isect(R.p, z) || isect(R.p, z + 4.5)) continue;
      if (R.w > 20) { rect(R.p - 6.6, z, R.p - 6.4, z + 4.5, '#e6e4dc'); rect(R.p + 6.4, z, R.p + 6.6, z + 4.5, '#e6e4dc'); }
      else rect(R.p - 0.1, z, R.p + 0.1, z + 4.5, '#e6e4dc');
    }
  }
  for (const R of RZ) {
    if (R.w > 20) rect(ex0, R.p - 1.6, ex1, R.p + 1.6, '#6e8a4c');
    for (let x = ex0; x < ex1; x += 9) {
      if (isect(x, R.p) || isect(x + 4.5, R.p)) continue;
      if (R.w > 20) { rect(x, R.p - 6.6, x + 4.5, R.p - 6.4, '#e6e4dc'); rect(x, R.p + 6.4, x + 4.5, R.p + 6.6, '#e6e4dc'); }
      else rect(x, R.p - 0.1, x + 4.5, R.p + 0.1, '#e6e4dc');
    }
  }
  for (const A of RX) for (const B of RZ) {
    rect(A.p - A.w / 2, B.p - B.w / 2, A.p + A.w / 2, B.p + B.w / 2, '#45474b');
    if (Math.hypot(A.p - C.x, B.p - C.z) > 650) continue;
    for (const sgn of [-1, 1]) {
      for (let t = -A.w / 2 + 0.5; t < A.w / 2; t += 1.2) rect(A.p + t, B.p + sgn * (B.w / 2 + 0.6), A.p + t + 0.6, B.p + sgn * (B.w / 2 + 3.4), '#e9e7e0');
      for (let t = -B.w / 2 + 0.5; t < B.w / 2; t += 1.2) rect(A.p + sgn * (A.w / 2 + 0.6), B.p + t, A.p + sgn * (A.w / 2 + 3.4), B.p + t + 0.6, '#e9e7e0');
    }
  }
  // doku tanesi + kenar yumuşatma (alfa)
  const id = g.getImageData(0, 0, N, N), d = id.data; let sd = 99;
  const R2 = N / 2, fade0 = R2 * 0.90;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = (y * N + x) * 4; sd = (sd * 1664525 + 1013904223) | 0;
    const f = 0.93 + ((sd >>> 8) / 16777216) * 0.14;
    d[i] *= f; d[i + 1] *= f; d[i + 2] *= f;
    const rr2 = Math.hypot(x - R2, y - R2);
    d[i + 3] = rr2 < fade0 ? 255 : 255 * (1 - sstep(fade0, R2 * 0.995, rr2));
  }
  g.putImageData(id, 0, 0);
  const t = new THREE.CanvasTexture(c); t.anisotropy = 16; t.encoding = THREE.sRGBEncoding;
  W.decalTex = t;
};

/* ===================================================================
   SAHNE
   =================================================================== */
W.buildScene = function (scene, renderer) {
  // gökyüzü + güneş
  const sky = new THREE.Sky(); sky.scale.setScalar(30000); scene.add(sky);
  const U = sky.material.uniforms;
  U.turbidity.value = 5.5; U.rayleigh.value = 1.4; U.mieCoefficient.value = 0.004; U.mieDirectionalG.value = 0.82;
  const sun = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - 32), THREE.MathUtils.degToRad(262));
  U.sunPosition.value.copy(sun);
  W.sky = sky; W.sunDir = sun.clone();
  const pm = new THREE.PMREMGenerator(renderer);
  const skyScene = new THREE.Scene(); const sky2 = new THREE.Sky(); sky2.scale.setScalar(90);
  Object.assign(sky2.material.uniforms.sunPosition.value, sun); for (const k of ['turbidity', 'rayleigh', 'mieCoefficient', 'mieDirectionalG']) sky2.material.uniforms[k].value = U[k].value;
  skyScene.add(sky2);
  W.envMap = pm.fromScene(skyScene).texture;

  const L = new THREE.DirectionalLight(0xfff0d8, 2.9);
  const C = W.CITY;
  L.position.set(C.x + sun.x * 2500, sun.y * 2500, C.z + sun.z * 2500);
  L.target.position.set(C.x, 0, C.z); scene.add(L.target);
  L.castShadow = true;
  L.shadow.mapSize.set(4096, 4096);
  const sc = L.shadow.camera; sc.left = -1000; sc.right = 1000; sc.top = 1000; sc.bottom = -1000; sc.near = 100; sc.far = 6000; sc.updateProjectionMatrix();
  L.shadow.bias = -0.0004; L.shadow.normalBias = 0.6;
  scene.add(L);
  scene.add(new THREE.HemisphereLight(0xbfd4ea, 0x6b6450, 0.42));
  W.sun = L;

  // arazi
  const g = new THREE.PlaneGeometry(W.G, W.G, W.SEG, W.SEG); g.rotateX(-Math.PI / 2);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) p.setY(i, W.H(p.getX(i), p.getZ(i)));
  g.computeVertexNormals();
  W.groundMat = new THREE.MeshStandardMaterial({ map: W.texSat, roughness: 1, metalness: 0 });
  W.ground = new THREE.Mesh(g, W.groundMat); W.ground.receiveShadow = true; scene.add(W.ground);

  // şehir zemini
  const dg = new THREE.PlaneGeometry(W.DECAL, W.DECAL, 180, 180); dg.rotateX(-Math.PI / 2); dg.translate(C.x, 0, C.z);
  const dp = dg.attributes.position;
  for (let i = 0; i < dp.count; i++) dp.setY(i, W.H(dp.getX(i), dp.getZ(i)) + 0.12);
  dg.computeVertexNormals();
  W.decal = new THREE.Mesh(dg, new THREE.MeshStandardMaterial({ map: W.decalTex, transparent: true, roughness: 0.95, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
  W.decal.receiveShadow = true; W.decal.renderOrder = 1; scene.add(W.decal);

  // binalar
  const M = {
    apt1: texOf(aptTex('#e7dcc5', '#f4f1ea', ['#4c5d6b', '#2f3a44'])), apt2: texOf(aptTex('#dfae90', '#efe9df', ['#55636f', '#323d47'])),
    apt3: texOf(aptTex('#d8d6d0', '#ffffff', ['#4f6f8c', '#2b3e52'])), apt4: texOf(aptTex('#cdb88f', '#eee8da', ['#56605f', '#333b3b'])),
    glass: texOf(glassTex()), concrete: texOf(concreteTex()), shop: texOf(shopTex()),
    house1: texOf(houseTex('#efebe2', '#6b4a32')), house2: texOf(houseTex('#e9d9b0', '#3f6b4a')), house3: texOf(houseTex('#e6c9b8', '#6b4a32')), house4: texOf(houseTex('#d9dccd', '#3e5670')),
    flat: texOf(roofFlatTex()), tile: texOf(roofTileTex()),
  };
  W.bldGroup = new THREE.Group();
  for (const grp of ['walls', 'roofs']) for (const st in W.geo[grp]) {
    const mat = st === 'glass'
      ? new THREE.MeshStandardMaterial({ map: M.glass, roughness: 0.18, metalness: 0.65, envMap: W.envMap, envMapIntensity: 1.1 })
      : new THREE.MeshStandardMaterial({ map: M[st], roughness: st === 'concrete' ? 0.8 : 0.9, metalness: 0 });
    const mesh = new THREE.Mesh(toGeo(W.geo[grp][st]), mat);
    mesh.castShadow = true; mesh.receiveShadow = true; W.bldGroup.add(mesh);
  }
  scene.add(W.bldGroup);
  W.buildMosque(scene);
  W.buildTrees(scene);
  W.buildProps(scene);
};

W.buildMosque = function (scene) {
  const B = W.blocks.find((b) => b.zone === 'mosque'); if (!B) return;
  const x = B.mq.x, z = B.mq.z, y = W.H(x, z);
  const stone = new THREE.MeshStandardMaterial({ color: 0xe6e0d3, roughness: 0.8 }), lead = new THREE.MeshStandardMaterial({ color: 0x7c8690, roughness: 0.45, metalness: 0.4, envMap: W.envMap });
  const G = new THREE.Group();
  const add = (geo, mat, px, py, pz) => { const m = new THREE.Mesh(geo, mat); m.position.set(px, py, pz); m.castShadow = m.receiveShadow = true; G.add(m); return m; };
  add(new THREE.BoxGeometry(34, 13, 34), stone, x, y + 6.5, z);
  add(new THREE.CylinderGeometry(12.5, 12.5, 3.5, 32), stone, x, y + 14.7, z);
  add(new THREE.SphereGeometry(13, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2), lead, x, y + 16.4, z);
  add(new THREE.CylinderGeometry(0.4, 0.6, 4, 8), lead, x, y + 31, z);
  for (const [ox, oz] of [[-12, -12], [12, -12], [-12, 12], [12, 12]]) add(new THREE.SphereGeometry(4, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2), lead, x + ox, y + 13, z + oz);
  add(new THREE.BoxGeometry(34, 7, 16), stone, x, y + 3.5, z - 26);   // son cemaat yeri
  for (const ox of [-19, 19]) {
    add(new THREE.CylinderGeometry(1.6, 1.9, 50, 12), stone, x + ox, y + 25, z - 19);
    add(new THREE.TorusGeometry(2.4, 0.5, 6, 16), stone, x + ox, y + 36, z - 19).rotation.x = Math.PI / 2;
    add(new THREE.TorusGeometry(2.4, 0.5, 6, 16), stone, x + ox, y + 44, z - 19).rotation.x = Math.PI / 2;
    add(new THREE.ConeGeometry(1.9, 8, 12), lead, x + ox, y + 54, z - 19);
  }
  scene.add(G);
};

W.buildTrees = function (scene) {
  const T = W.trees, r = W.rng(321), dummy = new THREE.Object3D();
  const leaf = T.filter((t) => t.kind === 'leaf'), pine = T.filter((t) => t.kind === 'pine');
  const trunkM = new THREE.MeshStandardMaterial({ color: 0x5b4636, roughness: 1 });
  const leafM = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, flatShading: true });
  const mk = (geo, mat, n) => { const m = new THREE.InstancedMesh(geo, mat, n); m.castShadow = true; m.receiveShadow = true; scene.add(m); return m; };
  const trunkG = new THREE.CylinderGeometry(0.22, 0.32, 1, 5); trunkG.translate(0, 0.5, 0);
  const crownG = new THREE.IcosahedronGeometry(1, 1);
  const coneG = new THREE.ConeGeometry(1, 1, 7); coneG.translate(0, 0.5, 0);
  const tr = mk(trunkG, trunkM, T.length), cr = mk(crownG, leafM, leaf.length), cn = mk(coneG, leafM, pine.length);
  const col = new THREE.Color();
  let ti = 0, li = 0, pi = 0;
  for (const t of T) {
    const y = W.H(t.x, t.z), s = t.s;
    const th = (t.kind === 'pine' ? 2.5 : 2.6) * s, cr0 = (t.kind === 'pine' ? 2.6 : 3.2) * s;
    dummy.position.set(t.x, y - 0.2, t.z); dummy.rotation.set(0, r() * 6.28, 0); dummy.scale.set(s, th, s); dummy.updateMatrix(); tr.setMatrixAt(ti++, dummy.matrix);
    if (t.kind === 'pine') {
      dummy.position.set(t.x, y + th * 0.6, t.z); dummy.scale.set(cr0, cr0 * 3.6, cr0); dummy.updateMatrix(); cn.setMatrixAt(pi, dummy.matrix);
      col.setHSL(0.30 + r() * 0.04, 0.38, 0.17 + r() * 0.06); cn.setColorAt(pi++, col);
    } else {
      dummy.position.set(t.x, y + th + cr0 * 0.55, t.z); dummy.scale.set(cr0, cr0 * (0.9 + r() * 0.3), cr0); dummy.updateMatrix(); cr.setMatrixAt(li, dummy.matrix);
      col.setHSL(0.22 + r() * 0.08, 0.38 + r() * 0.15, 0.22 + r() * 0.1); cr.setColorAt(li++, col);
    }
  }
  for (const m of [tr, cr, cn]) { m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true; }
};

W.buildProps = function (scene) {
  const dummy = new THREE.Object3D();
  // çatı güneş enerjisi panelleri + su depoları
  const S = W.solar, n = S.reduce((a, s) => a + s.n, 0);
  const panel = new THREE.InstancedMesh(new THREE.BoxGeometry(2, 0.08, 1.2), new THREE.MeshStandardMaterial({ color: 0x24334a, roughness: 0.3, metalness: 0.5, envMap: W.envMap }), n);
  const tank = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.45, 0.45, 1.8, 10), new THREE.MeshStandardMaterial({ color: 0xe8e6e0, roughness: 0.6 }), n);
  let k = 0;
  for (const s of S) for (let j = 0; j < s.n; j++) {
    const ox = s.rot ? 0 : j * 2.4, oz = s.rot ? j * 2.4 : 0;
    dummy.position.set(s.x + ox, s.y + 1.1, s.z + oz); dummy.rotation.set(-0.6, s.rot ? Math.PI / 2 : 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); panel.setMatrixAt(k, dummy.matrix);
    dummy.position.set(s.x + ox, s.y + 1.7, s.z + oz - 0.9); dummy.rotation.set(0, 0, Math.PI / 2); dummy.updateMatrix(); tank.setMatrixAt(k++, dummy.matrix);
  }
  panel.castShadow = tank.castShadow = true; scene.add(panel, tank);
  // sokak lambaları
  const Lm = W.lamps, mat = new THREE.MeshStandardMaterial({ color: 0x3b3f44, roughness: 0.6, metalness: 0.4 });
  const pg = new THREE.CylinderGeometry(0.12, 0.16, 9, 6); pg.translate(0, 4.5, 0);
  const ag = new THREE.BoxGeometry(2.4, 0.15, 0.3); ag.translate(1.1, 8.9, 0);
  const pole = new THREE.InstancedMesh(pg, mat, Lm.length), arm = new THREE.InstancedMesh(ag, mat, Lm.length);
  Lm.forEach((l, i) => { dummy.position.set(l.x, W.H(l.x, l.z), l.z); dummy.rotation.set(0, l.rot, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); pole.setMatrixAt(i, dummy.matrix); arm.setMatrixAt(i, dummy.matrix); });
  scene.add(pole, arm);
};
/* ===================================================================
   GEM SWARM 3B — drone modelleri (markasız, genel tipler; gerçek ölçü, ileri = +z)
   =================================================================== */
'use strict';

const DR = {};
DR.mats = function (acc, env, dark) {
  const e = env || null;
  return {
    carbon: new THREE.MeshStandardMaterial({ color: dark ? 0x241818 : 0x16181b, roughness: 0.5, metalness: 0.2, envMap: e, envMapIntensity: 0.35 }),
    shell: new THREE.MeshStandardMaterial({ color: dark ? 0x3a3434 : 0xe9ecef, roughness: 0.3, metalness: 0.1, envMap: e, envMapIntensity: 0.8 }),
    grey: new THREE.MeshStandardMaterial({ color: dark ? 0x4a3c3a : 0x8f979f, roughness: 0.45, metalness: 0.2, envMap: e }),
    metal: new THREE.MeshStandardMaterial({ color: 0x8b939c, roughness: 0.25, metalness: 0.9, envMap: e }),
    acc: new THREE.MeshStandardMaterial({ color: acc, emissive: acc, emissiveIntensity: 0.5, roughness: 0.4 }),
    blade: new THREE.MeshStandardMaterial({ color: 0x15171a, roughness: 0.5, side: THREE.DoubleSide }),
    glass: new THREE.MeshStandardMaterial({ color: 0x0a0a0a, roughness: 0.05, metalness: 0.8, envMap: e }),
  };
};
function bladeGeo(L, w) {
  const sh = new THREE.Shape();
  sh.moveTo(0, -w * 0.4); sh.quadraticCurveTo(L * 0.4, -w, L, -w * 0.4); sh.quadraticCurveTo(L * 1.05, 0, L, w * 0.4); sh.quadraticCurveTo(L * 0.45, w, 0, w * 0.4); sh.closePath();
  const g = new THREE.ShapeGeometry(sh); g.rotateX(-Math.PI / 2); return g;
}
const BLUR_T = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 8, 64, 64, 64);
  gr.addColorStop(0, 'rgba(30,30,30,0)'); gr.addColorStop(0.6, 'rgba(40,40,40,0.32)'); gr.addColorStop(0.95, 'rgba(60,60,60,0.45)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c);
})();
function mk(G, geo, mat, x, y, z) { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; G.add(m); return m; }
/* pervane: hub grubu (döner) + bulanıklık diski; nb kanat */
function rotor(G, M, x, y, z, R, nb, dir, props, vertical) {
  const hub = new THREE.Group(); hub.position.set(x, y, z); G.add(hub);
  const bg = bladeGeo(R, R * 0.14);
  for (let i = 0; i < nb; i++) { const b = new THREE.Mesh(bg, M.blade); b.rotation.y = i * 2 * Math.PI / nb; hub.add(b); }
  hub.add(new THREE.Mesh(new THREE.CylinderGeometry(R * 0.07, R * 0.07, R * 0.08, 10), M.metal));
  const disc = new THREE.Mesh(new THREE.CircleGeometry(R * 1.05, 32), new THREE.MeshBasicMaterial({ map: BLUR_T, transparent: true, depthWrite: false, opacity: 0.5, side: THREE.DoubleSide }));
  disc.rotation.x = -Math.PI / 2; hub.add(disc);
  if (vertical) hub.rotation.x = Math.PI / 2;
  props.push({ hub, dir, vertical: !!vertical });
  return hub;
}
function arm(G, M, x0, z0, x1, z1, y, r0, r1) {
  const dx = x1 - x0, dz = z1 - z0, L = Math.hypot(dx, dz);
  const a = mk(G, new THREE.CylinderGeometry(r1, r0, L, 10), M.carbon, (x0 + x1) / 2, y, (z0 + z1) / 2);
  a.rotation.order = 'YZX'; a.rotation.z = Math.PI / 2; a.rotation.y = Math.atan2(-dz, dx);
  return a;
}
function navLights(G, l, r, rear, rad) {
  const s = (c, p) => { const m = new THREE.Mesh(new THREE.SphereGeometry(rad || 0.022, 8, 6), new THREE.MeshBasicMaterial({ color: c, toneMapped: false })); m.position.copy(p); G.add(m); return m; };
  s(0xff2a2a, l); s(0x2aff6a, r);
  return s(0xffffff, rear);
}

/* 1 · Endüstriyel quadcopter (~1.6 m) */
DR.quad = function (acc, env, dark) {
  const G = new THREE.Group(), M = DR.mats(acc, env, dark), props = [];
  const b = mk(G, new THREE.SphereGeometry(0.27, 28, 16), M.carbon, 0, 0, 0); b.scale.set(1, 0.36, 1.45);
  const t = mk(G, new THREE.SphereGeometry(0.24, 28, 16, 0, Math.PI * 2, 0, Math.PI / 2), M.shell, 0, 0.03, 0.02); t.scale.set(0.95, 0.42, 1.35);
  mk(G, new THREE.BoxGeometry(0.03, 0.012, 0.5), M.acc, 0, 0.135, 0.02);
  mk(G, new THREE.BoxGeometry(0.18, 0.06, 0.26), M.carbon, 0, 0.12, -0.16);
  mk(G, new THREE.CylinderGeometry(0.008, 0.008, 0.12, 6), M.carbon, 0, 0.2, -0.05);
  mk(G, new THREE.CylinderGeometry(0.045, 0.045, 0.018, 18), M.shell, 0, 0.265, -0.05);
  for (const [sx, sz] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) {
    const mx = 0.47 * sx, mz = 0.47 * sz;
    arm(G, M, 0, 0, mx, mz, 0.01, 0.032, 0.02);
    mk(G, new THREE.CylinderGeometry(0.058, 0.064, 0.075, 18), M.metal, mx, 0.045, mz);
    mk(G, new THREE.TorusGeometry(0.062, 0.009, 6, 20), M.acc, mx, 0.02, mz).rotation.x = Math.PI / 2;
    rotor(G, M, mx, 0.09, mz, 0.27, 2, sx * sz, props);
  }
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) { const l = mk(G, new THREE.CylinderGeometry(0.01, 0.012, 0.2, 6), M.carbon, sx * 0.15, -0.14, sz * 0.13); l.rotation.z = sx * 0.25; }
    mk(G, new THREE.CylinderGeometry(0.013, 0.013, 0.56, 8), M.carbon, sx * 0.175, -0.235, 0).rotation.x = Math.PI / 2;
  }
  mk(G, new THREE.SphereGeometry(0.06, 16, 12), M.carbon, 0, -0.08, 0.3);
  mk(G, new THREE.CylinderGeometry(0.028, 0.028, 0.04, 14), M.glass, 0, -0.08, 0.355).rotation.x = Math.PI / 2;
  const strobe = navLights(G, new THREE.Vector3(0.47, 0, 0.47), new THREE.Vector3(-0.47, 0, 0.47), new THREE.Vector3(0, 0.02, -0.4));
  G.userData = { props, strobe, span: 1.6, name: 'Endüstriyel quadcopter' };
  return G;
};

/* 2 · Hexacopter (~2.0 m) */
DR.hexa = function (acc, env, dark) {
  const G = new THREE.Group(), M = DR.mats(acc, env, dark), props = [];
  mk(G, new THREE.CylinderGeometry(0.3, 0.32, 0.1, 6), M.carbon, 0, 0, 0);
  const d = mk(G, new THREE.SphereGeometry(0.26, 28, 14, 0, Math.PI * 2, 0, Math.PI / 2), M.shell, 0, 0.04, 0); d.scale.set(1, 0.5, 1);
  mk(G, new THREE.TorusGeometry(0.255, 0.012, 6, 36), M.acc, 0, 0.045, 0).rotation.x = Math.PI / 2;
  mk(G, new THREE.BoxGeometry(0.22, 0.07, 0.3), M.carbon, 0, 0.17, -0.02);
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3 + Math.PI / 6, mx = Math.cos(a) * 0.82, mz = Math.sin(a) * 0.82;
    arm(G, M, Math.cos(a) * 0.25, Math.sin(a) * 0.25, mx, mz, 0.0, 0.03, 0.022);
    mk(G, new THREE.CylinderGeometry(0.065, 0.07, 0.085, 18), M.metal, mx, 0.04, mz);
    mk(G, new THREE.TorusGeometry(0.068, 0.009, 6, 20), M.acc, mx, 0.012, mz).rotation.x = Math.PI / 2;
    rotor(G, M, mx, 0.09, mz, 0.3, 2, i % 2 ? 1 : -1, props);
  }
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) { const l = mk(G, new THREE.CylinderGeometry(0.012, 0.014, 0.34, 6), M.carbon, sx * 0.2, -0.2, sz * 0.16); l.rotation.z = sx * 0.3; }
    mk(G, new THREE.CylinderGeometry(0.015, 0.015, 0.7, 8), M.carbon, sx * 0.25, -0.36, 0).rotation.x = Math.PI / 2;
  }
  mk(G, new THREE.BoxGeometry(0.1, 0.12, 0.08), M.carbon, 0, -0.1, 0.18);
  mk(G, new THREE.SphereGeometry(0.075, 16, 12), M.grey, 0, -0.2, 0.18);
  mk(G, new THREE.CylinderGeometry(0.035, 0.035, 0.05, 14), M.glass, 0, -0.2, 0.25).rotation.x = Math.PI / 2;
  const strobe = navLights(G, new THREE.Vector3(0.41, 0, 0.71), new THREE.Vector3(-0.41, 0, 0.71), new THREE.Vector3(0, 0.02, -0.35));
  G.userData = { props, strobe, span: 2.0, name: 'Hexacopter' };
  return G;
};

/* 3 · Sabit kanatlı VTOL (quadplane, kanat açıklığı ~2.8 m) */
DR.vtol = function (acc, env, dark) {
  const G = new THREE.Group(), M = DR.mats(acc, env, dark), props = [];
  // gövde (lathe)
  const pts = []; const L = 1.7;
  for (let i = 0; i <= 24; i++) { const t = i / 24; const r = 0.13 * Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.15)), 0.6) * (t > 0.85 ? (1 - (t - 0.85) / 0.15 * 0.6) : 1); pts.push(new THREE.Vector2(Math.max(0.012, r), (t - 0.5) * L)); }
  const fus = mk(G, new THREE.LatheGeometry(pts, 24), M.shell, 0, 0, 0); fus.rotation.x = -Math.PI / 2;
  mk(G, new THREE.BoxGeometry(0.02, 0.01, 1.2), M.acc, 0, 0.13, 0.05);
  // kanat (hafif dihedral)
  for (const s of [-1, 1]) {
    const w = mk(G, new THREE.BoxGeometry(1.4, 0.035, 0.3), M.shell, s * 0.72, 0.1, 0.05); w.rotation.z = s * 0.05;
    mk(G, new THREE.BoxGeometry(0.12, 0.036, 0.3), M.acc, s * 1.38, 0.135, 0.05);
  }
  // kirişler + 4 kaldırma rotoru
  for (const s of [-1, 1]) {
    const bx = s * 0.55;
    const bm = mk(G, new THREE.CylinderGeometry(0.03, 0.03, 1.7, 10), M.carbon, bx, 0.09, -0.05); bm.rotation.x = Math.PI / 2;
    for (const z of [0.7, -0.7]) { mk(G, new THREE.CylinderGeometry(0.055, 0.06, 0.07, 16), M.metal, bx, 0.14, z); rotor(G, M, bx, 0.19, z, 0.27, 2, s * (z > 0 ? 1 : -1), props); }
    mk(G, new THREE.BoxGeometry(0.02, 0.24, 0.22), M.shell, bx, 0.2, -0.85);           // dikey kuyruk
  }
  mk(G, new THREE.BoxGeometry(1.16, 0.02, 0.18), M.shell, 0, 0.31, -0.88);            // yatay stabilize
  // itici pervane (arka)
  rotor(G, M, 0, 0.0, -0.9, 0.2, 2, 1, props, true);
  // gimbal
  mk(G, new THREE.SphereGeometry(0.07, 16, 12), M.grey, 0, -0.12, 0.45);
  mk(G, new THREE.CylinderGeometry(0.03, 0.03, 0.04, 14), M.glass, 0, -0.12, 0.51).rotation.x = Math.PI / 2;
  const strobe = navLights(G, new THREE.Vector3(1.42, 0.14, 0.05), new THREE.Vector3(-1.42, 0.14, 0.05), new THREE.Vector3(0, 0.4, -0.9));
  G.userData = { props, strobe, span: 2.8, name: 'Sabit kanatlı VTOL' };
  return G;
};

/* 4 · Küçük FPV quadcopter (~0.3 m) */
DR.fpv = function (acc, env, dark) {
  const G = new THREE.Group(), M = DR.mats(acc, env, true), props = [];
  mk(G, new THREE.BoxGeometry(0.06, 0.012, 0.16), M.carbon, 0, 0, 0);
  for (const [sx, sz] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) {
    const mx = 0.11 * sx, mz = 0.1 * sz;
    const a = mk(G, new THREE.BoxGeometry(0.16, 0.008, 0.024), M.carbon, mx / 2, 0, mz / 2); a.rotation.y = Math.atan2(-mz, mx);
    mk(G, new THREE.CylinderGeometry(0.015, 0.016, 0.022, 14), M.metal, mx, 0.013, mz);
    rotor(G, M, mx, 0.03, mz, 0.065, 3, sx * sz, props);
  }
  mk(G, new THREE.BoxGeometry(0.035, 0.03, 0.07), M.acc, 0, 0.022, -0.01);            // batarya
  mk(G, new THREE.BoxGeometry(0.03, 0.028, 0.03), M.carbon, 0, 0.018, 0.06).rotation.x = -0.4;
  mk(G, new THREE.CylinderGeometry(0.008, 0.008, 0.01, 10), M.glass, 0, 0.022, 0.078).rotation.x = Math.PI / 2 - 0.4;
  mk(G, new THREE.CylinderGeometry(0.0025, 0.0025, 0.06, 5), M.carbon, 0, 0.04, -0.08).rotation.x = -0.6;
  const strobe = navLights(G, new THREE.Vector3(0.11, -0.01, 0.1), new THREE.Vector3(-0.11, -0.01, 0.1), new THREE.Vector3(0, 0.01, -0.09), 0.006);
  G.userData = { props, strobe, span: 0.3, name: 'Küçük FPV quadcopter' };
  return G;
};

/* 5 · Küçük sabit kanatlı keşif İHA'sı (~1.4 m) */
DR.plane = function (acc, env, dark) {
  const G = new THREE.Group(), M = DR.mats(acc, env, true), props = [];
  const pts = []; const L = 1.0;
  for (let i = 0; i <= 20; i++) { const t = i / 20; pts.push(new THREE.Vector2(Math.max(0.01, 0.065 * Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.25 + 0.05)), 0.5) * (1 - t * 0.55)), (0.5 - t) * L)); }
  const f = mk(G, new THREE.LatheGeometry(pts, 18), M.grey, 0, 0, 0); f.rotation.x = Math.PI / 2;
  for (const s of [-1, 1]) { const w = mk(G, new THREE.BoxGeometry(0.68, 0.02, 0.17), M.grey, s * 0.36, 0.05, 0.08); w.rotation.z = s * 0.08; mk(G, new THREE.BoxGeometry(0.08, 0.021, 0.17), M.acc, s * 0.68, 0.075, 0.08); }
  mk(G, new THREE.BoxGeometry(0.42, 0.015, 0.11), M.grey, 0, 0.02, -0.44);
  mk(G, new THREE.BoxGeometry(0.015, 0.14, 0.12), M.grey, 0, 0.09, -0.44);
  rotor(G, M, 0, 0, 0.52, 0.12, 2, 1, props, true);
  const strobe = navLights(G, new THREE.Vector3(0.72, 0.08, 0.08), new THREE.Vector3(-0.72, 0.08, 0.08), new THREE.Vector3(0, 0.16, -0.48), 0.014);
  G.userData = { props, strobe, span: 1.4, name: 'Sabit kanatlı keşif İHA' };
  return G;
};
/* ===================================================================
   GEM SWARM 3B — uçuş + haberleşme motoru
   Python simülasyonunun (comms_sim) tarayıcıdaki karşılığı:
   konuma bağlı RF + görüş hattı, geçici optik model, alıcı öznitelikleri,
   RF sağlık sınıflandırması, kanal seçimi durum makinesi, paket olayları.
   =================================================================== */
'use strict';

const E = {};
E.P = {
  dt: 0.1,                         // telemetri periyodu (10 Hz)
  decision: 0.5,                   // karar periyodu
  speed: 15,                       // lider hızı [m/s]
  agl: 110,                        // uçuş irtifası (yerden) [m]; kuleler <= ~95 m
  rf: { pt: 10, n: 3.0, noise: -118, snr50: 5, slope: 1.0, shadow: 3, rho: 0.95,
        terrainLoss: 22, bldLoss: 12, base: 0.035, jit: 0.010, extra: 0.25, ref: 10, crc: 0.2 },
  opt: { s10: 35, m: 20, luxRef: 5000, snr50: 6, slope: 1.2, point: 2, base: 0.005, jit: 0.002, beacon: 0.2 },
  jam: { pj: 30, n: 2.5 },
  // RF sağlığı: Python'daki eşik yöntemi (doğrulamada seçilen eşikler); RF modeli O1 içindir
  thr: { aoiDeg: 0.2, lossDeg: 0.15, p95Deg: 0.3, aoiUnu: 0.5, lossShortUnu: 0.6, latShortUnu: 0.5, guard: 0.6 },
  sel: { optMinPdr: 0.8, optWin: 2.0, degN: 3, retRfN: 8, safeIn: 2, safeOut: 3 },   // GÜVENLİ'den çıkış: 3 karar (1,5 s)
  msg: { timeout: 1.0, proc: 0.002, retry: 0.5, maxTry: 3 },
  // F2 zoom kamerası: 24° yatay görüş, 640×360; drone en az minPx piksel görünüyorsa tespit edilebilir
  cam: { halfFov: 12 * Math.PI / 180, pitch: -12 * Math.PI / 180, range: 450, px: 640, minPx: 6, coneLen: 300 },
  span: { X5: 0.45, team: 1.6 },
  intr: { a: 18 },                 // yabancı FPV'nin F2 önünde izleme mesafesi [m] (~38 px; YOLO yakalaması ~%65/kare)
  // güvenli iniş: GÜVENLİ'ye düşen takipçi önce bekler, sonra binasız zemine yanaşıp alçalır
  land: { hold: 3, vh: 6, vz: 4, flareH: 8, vzFlare: 1.0, foot: 0.25, rise: 8, clear: 10, sep: 15, sample: 0.5,
          climb: 6, joinT: 6, autoOk: 1.5, leaderR: 110 },   // kalkış: dikey 6 m/s, sonra 6 s'de formasyona; bağlantı 1,5 s sağlam kalınca otomatik kalkış; iniş noktası lidere ≤110 m (optik menzil)
};
E.TEAM = ['L', 'F1', 'F2', 'F3'];
E.FOLLOWERS = ['F1', 'F2', 'F3'];
E.OFFS = { L: [0, 0], F1: [-40, -40], F2: [-40, 40], F3: [-80, 0] };   // [ileri, sağ] m

E.reset = function () {
  E.t = 0; E.rand = W.rng(W.SEED + 99);
  E.uav = {};
  for (const id of E.TEAM) E.uav[id] = { id, pos: new THREE.Vector3(), vel: new THREE.Vector3(), heading: 0,
    y: null, agl: E.P.agl, battery: 100 - E.rand() * 6, safe: false, motor: 1 };
  E.intruder = null;
  E.jammer = { x: W.jammerSpot.x, z: W.jammerSpot.z, active: false, until: 0 };
  E.lux = 8000; E.glare = null;
  E.drift = null; E.low = null;
  E.links = {};
  for (const f of E.FOLLOWERS) E.links[f] = {
    id: f, seq: 0, bseq: 0, shadow: 0, rfBuf: [], bBuf: [], state: 'RF', reason: '',
    c: { deg: 0, h: 0, o: 0, safe: 0, nu: 0 }, health: 0, feat: {}, rfSnr: 0, optSnr: 0, rfPer: 0, optPer: 0,
    optPdr: 1, optUsable: true, los: { clear: true }, losOpt: { clear: true }, lastTlm: null,
    n: { sent: 0, ok: 0, fail: 0 }, nextBeacon: 0, history: [] };
  E.pending = [];                  // gelecekteki varışlar/zaman aşımları
  E.events = [];                   // paket olay kaydı (dashboard)
  E.evIndex = new Map();
  E.alerts = [];
  E.log = []; E.logN = 0;          // durum geçişleri (logN: toplam kayıt sayısı, bildirimler için)
  E.tl = 0; E.leaderHold = false;  // lider görev zamanı (beklerken durur)
  E.land = {}; E.landLog = [];     // süren inişler + iniş kaydı
  if (E.autoKalkis === undefined) E.autoKalkis = true;
  E.nextTick = 0; E.nextDecision = 5.0;
  E.alertSeq = 0;
  E.detect = { status: 'kadrajda İHA yok', targets: [] };
  E.updateFlight(0);
  for (const id of E.TEAM) E.uav[id].y = null;
  E.updateFlight(0);
};

const gauss = () => { let u = 0, v = 0; while (!u) u = E.rand(); v = E.rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const perOf = (snr, s50, sl) => 1 / (1 + Math.exp(Math.max(-50, Math.min(50, sl * (snr - s50)))));
const expo = (m) => -Math.log(1 - E.rand()) * m;
const db10 = (x) => 10 * Math.log10(x);

/* ---------- uçuş ---------- */
E.leaderAt = function (t) {
  const a = 430, b = 300, cx = 90, cz = -30, w = E.P.speed / ((a + b) / 2);
  const th = w * t;
  return { x: cx + a * Math.cos(th), z: cz + b * Math.sin(th), hx: -a * Math.sin(th), hz: b * Math.cos(th) };
};
E.updateFlight = function (dt) {
  if (dt > 0 && !E.leaderHold) E.tl += dt;
  const L = E.leaderAt(E.tl), hl = Math.atan2(L.hz, L.hx);
  const fx = Math.cos(hl), fz = Math.sin(hl), rx = -fz, rz = fx;
  for (const id of E.TEAM) {
    const u = E.uav[id], o = E.OFFS[id];
    let x = L.x + fx * o[0] + rx * o[1], z = L.z + fz * o[0] + rz * o[1];
    if (id === 'F3' && E.drift) {
      const d = E.drift, s = E.t - d.t0;
      const out = Math.min(Math.max(s, 0), d.tout), back = Math.min(Math.max(s - d.tout - d.hold, 0), d.tout);
      const dist = d.v * (out - back);
      x += d.dx * dist; z += d.dz * dist;
      if (s > 2 * d.tout + d.hold) E.drift = null;
    }
    let agl = E.P.agl, lowMode = false;
    if (id === 'F1' && E.low) {
      // 1) seyir irtifasında sokağın üstüne git, 2) dikey in, bekle, 3) dikey çık, 4) formasyona dön
      const s = E.t - E.low.t0, D = E.low.dur, sm = (q) => { q = W.clamp(q, 0, 1); return q * q * (3 - 2 * q); };
      const hmix = Math.min(sm(s / 12), sm((D - s) / 12)), vmix = Math.min(sm((s - 12) / 8), sm((D - 12 - s) / 8));
      x = W.lerp(x, E.low.x, hmix); z = W.lerp(z, E.low.z, hmix); agl = W.lerp(E.P.agl, 10, vmix); lowMode = vmix > 0.01;
      if (s > D) E.low = null;
    }
    const ground = Math.max(W.H(x, z), W.H(x + fx * 60, z + fz * 60));
    let yT = ground + agl;
    if (!lowMode) yT = Math.max(yT, W.roofAt(x, z, 20) + 30);
    const y = u.y === null ? yT : u.y + (yT - u.y) * Math.min(1, dt * (lowMode ? 2.0 : 0.9));
    let np = new THREE.Vector3(x, Math.max(y, W.H(x, z) + 4), z), hd = hl;
    if (E.land && E.land[id]) { const S = E.land[id]; np = E.landStep(id, np, dt); if (S.phase !== 'kalkis') hd = S.heading; }
    if (dt > 0) u.vel.copy(np).sub(u.pos).divideScalar(dt);
    u.pos.copy(np); u.y = np.y; u.heading = hd;
    u.battery = Math.max(0, u.battery - dt * 0.035);
  }
  if (E.intruder) {
    const I = E.intruder, np = E.intruderRel(E.t - I.t0);
    if (dt > 0) I.vel.copy(np).sub(I.pos).divideScalar(dt);
    I.pos.copy(np);
    I.pos.y = Math.max(I.pos.y, W.H(I.pos.x, I.pos.z) + 30, W.roofAt(I.pos.x, I.pos.z, 10) + 15);
    if (E.t > I.until) E.intruder = null;
  }
  if (E.jammer.active && E.t > E.jammer.until) E.jammer.active = false;
  if (E.glare && E.t > E.glare.until) E.glare = null;
};
// F2'ye göre konum: önde a m, sağda b m, aşağıda c m (kamera 12° aşağı bakar)
E.intruderRel = function (s) {
  const U = E.uav.F2, h = U.heading, fx = Math.cos(h), fz = Math.sin(h), rx = -fz, rz = fx;
  const sm = (q) => { q = W.clamp(q, 0, 1); return q * q * (3 - 2 * q); };
  let a, b, c;
  const A = E.P.intr.a, K = Math.tan(-E.P.cam.pitch);
  const wa = (t) => A + 0.08 * A * Math.sin(t * 0.9), wb = (t) => 0.08 * A * Math.sin(t * 0.6), wc = (t) => A * K + 0.03 * A * Math.sin(t * 1.3);
  if (s < 14) { const q = sm(s / 14); a = W.lerp(260, wa(14), q); b = W.lerp(30, wb(14), q); c = W.lerp(40, wc(14), q); }
  else if (s < 28) { a = wa(s); b = wb(s); c = wc(s); }
  else { const q = sm((s - 28) / 12); a = W.lerp(wa(28), 70, q); b = W.lerp(wb(28), -160, q); c = W.lerp(wc(28), 20, q); }
  return new THREE.Vector3(U.pos.x + fx * a + rx * b, U.pos.y - c, U.pos.z + fz * a + rz * b);
};
E.luxNow = () => (E.glare ? E.glare.lux : E.lux);

/* ---------- kanal (gerçek) ---------- */
E.channel = function (f) {
  const k = E.links[f], L = E.uav.L.pos, P = E.P.rf;
  // iniş/kalkış boyunca bağlantı, İHA'nın bulunduğu noktanın üstündeki uçuş irtifasında değerlendirilir.
  // Böylece GÜVENLİ'den çıkış yalnızca haberleşmeye (karıştırıcı, fotodiyot, mesafe) bağlıdır; alçalırken ya da
  // yerdeyken çevredeki binaların görüşü kesmesi İHA'yı GÜVENLİ'de kilitlemez.
  const LS = E.land && E.land[f], u0 = E.uav[f].pos;
  const F = LS && !(LS.phase === 'kalkis' && LS.sub === 'katil') ? E.cruiseAt(u0.x, u0.z) : u0;
  const d = Math.max(1, F.distanceTo(L));
  const los = W.los(F, L, 0);
  k.shadow = P.rho * k.shadow + Math.sqrt(1 - P.rho * P.rho) * gauss() * P.shadow;
  const extra = (los.terrain ? P.terrainLoss : 0) + Math.min(3, los.buildings) * P.bldLoss;
  const pr = P.pt - (25.2 + 10 * P.n * Math.log10(d)) - extra + k.shadow;
  let noiseLin = Math.pow(10, P.noise / 10);
  if (E.jammer.active) {
    const dj = Math.max(5, Math.hypot(L.x - E.jammer.x, L.z - E.jammer.z));
    noiseLin += Math.pow(10, (E.P.jam.pj - (25.2 + 10 * E.P.jam.n * Math.log10(dj))) / 10);
  }
  k.rfSnr = pr - db10(noiseLin);
  k.rfPer = perOf(k.rfSnr, P.snr50, P.slope);
  k.rfLat = P.base + P.extra / (1 + Math.exp((k.rfSnr - P.ref) / 2));
  k.los = los;
  // optik: arazi emniyet paylı görüş hattı şart
  const O = E.P.opt, lo = W.los(F, L);
  k.losOpt = lo;
  const ang = Math.abs(gauss() * O.point) * Math.PI / 180;
  k.optSnr = lo.clear ? O.s10 - 20 * Math.log10(d / 10) + O.m * 10 * Math.log10(Math.cos(ang)) - db10(1 + E.luxNow() / O.luxRef) : -40;
  k.optPer = perOf(k.optSnr, O.snr50, O.slope);
  k.dist = d;
};

/* ---------- paket olayları ---------- */
function newEvent(o) {
  const ev = Object.assign({ tSent: null, channel: null, tRecv: null, tVer: null, status: 'beklemede' }, o);
  E.events.push(ev); E.evIndex.set(ev.key, ev);
  if (E.events.length > 4000) { const r = E.events.splice(0, 1000); for (const x of r) E.evIndex.delete(x.key); }
  return ev;
}
function draw(per, lat, jit) {
  const arrive = E.rand() >= per, crcFail = arrive && E.rand() < E.P.rf.crc * per;
  return { arrive, crcFail, lat: lat + expo(jit) };
}
function schedule(ev, d, t0, onValid) {
  if (d.arrive) E.pending.push({ at: t0 + d.lat, ev, d, onValid });
  else E.pending.push({ at: t0 + E.P.msg.timeout, ev, d, lost: true });
  if (E.onPacket) E.onPacket(ev, d);
}

E.tick = function () {
  const t = E.t;
  for (const f of E.FOLLOWERS) {
    const k = E.links[f];
    E.channel(f);
    // RF izleme akışı = RF üzerindeki telemetri
    const seq = k.seq++;
    const rf = draw(k.rfPer, k.rfLat, E.P.rf.jit);
    const rfRx = (pkt) => { if (!rf.crcFail) k.rfBuf.push({ rx: t + rf.lat, seq, lat: rf.lat, tx: t }); };
    if (rf.arrive) E.pending.push({ at: t + rf.lat, cb: rfRx });
    // optik beacon (5 Hz)
    if (t >= k.nextBeacon - 1e-9) {
      // sabit 5 Hz takvim: tick zamanındaki titreşim işaretleri kaydırıp oranı ~%78'e düşürmesin
      k.nextBeacon = (k.nextBeacon + E.P.opt.beacon < t) ? t + E.P.opt.beacon : k.nextBeacon + E.P.opt.beacon;
      const b = draw(k.optPer, E.P.opt.base, E.P.opt.jit);
      if (b.arrive && !b.crcFail) E.pending.push({ at: t + b.lat, cb: () => k.bBuf.push(t + b.lat) });
    }
    // görev telemetrisi: seçilen kanaldan
    const ch = k.state === 'OPTIK' ? 'OPTIK' : 'RF';
    const d = ch === 'OPTIK' ? draw(k.optPer, E.P.opt.base, E.P.opt.jit) : rf;
    const ev = newEvent({ key: `${f}-TLM-${String(seq).padStart(6, '0')}`, src: f, type: 'telemetri',
      tCreated: t, tSent: t + 0.001, channel: ch, linkState: k.state, attempt: 1 });
    k.n.sent++;
    schedule(ev, d, t + 0.001);
    k.lastTlm = ev;
  }
  // tespit (kamera modeli yerine geometrik yer tutucu)
  E.cameraCheck();
};

E.resolvePending = function () {
  const now = E.t;
  const keep = [];
  for (const p of E.pending) {
    if (p.at > now) { keep.push(p); continue; }
    if (p.cb) { p.cb(); continue; }
    const ev = p.ev;
    if (p.lost) { ev.status = 'ulasmadi'; }
    else if (p.d.crcFail) { ev.tRecv = p.at; ev.status = 'crc_hatasi'; }
    else if (p.d.lat > E.P.msg.timeout) { ev.tRecv = p.at; ev.status = 'gec_ulasti'; }
    else { ev.tRecv = p.at; ev.tVer = p.at + E.P.msg.proc; ev.status = 'dogrulandi'; }
    if (ev.type === 'telemetri') { const k = E.links[ev.src]; if (ev.status === 'dogrulandi') k.n.ok++; else k.n.fail++; }
    if (ev.onDone) ev.onDone(ev);
    if (E.onResolved) E.onResolved(ev);
  }
  E.pending = keep;
};

/* ---------- alıcı öznitelikleri + karar ---------- */
E.features = function (k, t) {
  k.rfBuf = k.rfBuf.filter((p) => p.rx > t - 5 && p.rx <= t + 1e-9 || p.rx > t);
  const win = k.rfBuf.filter((p) => p.rx <= t && p.rx > t - 5);
  const sh = win.filter((p) => p.rx > t - 1);
  if (win.length) k.maxTx = Math.max(k.maxTx || -1e9, ...win.map((p) => p.tx));
  const aoi = k.maxTx === undefined ? t : t - k.maxTx;
  const lats = win.map((p) => p.lat).sort((a, b) => a - b);
  const p95 = lats.length ? lats[Math.min(lats.length - 1, Math.floor(0.95 * (lats.length - 1) + 0.5))] : 2.0;
  const latShort = sh.length ? sh.reduce((a, p) => a + p.lat, 0) / sh.length : 2.0;
  return { aoi: Math.min(30, aoi), lossW: Math.max(0, 1 - win.length / 50), lossShort: Math.max(0, 1 - sh.length / 10), p95, latShort };
};
/* RF bağlantı modelinin 9 özniteliği — modeller/rf_baglanti/features.py ile birebir aynı tanım
   (5 s pencere, 1 s kısa pencere, 0,1 s paket periyodu, boşlukta gecikme 2 s, jitter 0,5 s, yaş sınırı 30 s) */
E.RF9 = ['aoi_s', 'since_last_rx_s', 'loss_rate_w', 'loss_rate_short', 'lat_mean_w_s', 'lat_p95_w_s', 'lat_mean_short_s', 'jitter_w_s', 'max_seq_gap_w'];
E.rfFeat9 = function (k, t) {
  const W5 = 5, WS = 1, T = 0.1, LF = 2.0, JF = 0.5, CL = 30, T0 = 0;
  const win = k.rfBuf.filter((p) => p.rx > t - W5 && p.rx <= t).sort((a, b) => a.rx - b.rx);
  const sh = win.filter((p) => p.rx > t - WS);
  for (const p of win) {
    if (k.mx9 === undefined || p.tx > k.mx9) k.mx9 = p.tx;
    if (k.lr9 === undefined || p.rx > k.lr9) k.lr9 = p.rx;
  }
  const ref = t - T0, aoi = k.mx9 === undefined ? ref : t - k.mx9, since = k.lr9 === undefined ? ref : t - k.lr9;
  const loss = (n, span) => { const el = Math.max(Math.min(span, t - T0), T); return [W.clamp(1 - n / (el / T), 0, 1), el / T]; };
  const [lw, expW] = loss(win.length, W5), [ls] = loss(sh.length, WS);
  const lat = win.map((p) => p.lat), latS = sh.map((p) => p.lat);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const p95 = (a) => { const b = a.slice().sort((x, y) => x - y), i = (b.length - 1) * 0.95, lo = Math.floor(i), hi = Math.ceil(i); return b[lo] + (b[hi] - b[lo]) * (i - lo); };
  let jit = JF;
  if (lat.length >= 2) { let q = 0; for (let i = 1; i < lat.length; i++) q += Math.abs(lat[i] - lat[i - 1]); jit = q / (lat.length - 1); }
  let gap = expW;
  if (win.length >= 2) {
    const sq = [...new Set(win.map((p) => p.seq))].sort((a, b) => a - b);
    if (sq.length >= 2) { let m = 0; for (let i = 1; i < sq.length; i++) m = Math.max(m, sq[i] - sq[i - 1]); gap = m - 1; }
  }
  return [Math.min(aoi, CL), Math.min(since, CL), lw, ls, lat.length ? mean(lat) : LF, lat.length ? p95(lat) : LF, latS.length ? mean(latS) : LF, jit, gap];
};
E.classify = function (f) {
  const T = E.P.thr;
  let h = 0;
  if (f.aoi > T.aoiDeg || f.lossW > T.lossDeg || f.p95 > T.p95Deg) h = 1;
  if (f.aoi > T.aoiUnu || f.lossShort > T.lossShortUnu || f.latShort > T.latShortUnu) h = 2;
  if (f.lossShort >= T.guard - 1e-9) h = 2;          // kayıp koruması (Python düzeltmesiyle aynı)
  return h;
};

E.decide = function () {
  const t = E.t, S = E.P.sel;
  for (const f of E.FOLLOWERS) {
    const k = E.links[f];
    k.feat = E.features(k, t);
    k.x9 = E.rfFeat9(k, t);
    // RF sağlığı: Gemstone'daki RF modeli (rfmodel.js) yanıt veriyorsa onun kararı, yoksa eşik kuralı
    let rf = E.classify(k.feat); k.rfKaynak = 'esik';
    const mk = E.rfModel ? E.rfModel(f) : null;
    if (mk !== null && mk !== undefined) {
      rf = mk; k.rfKaynak = 'model';
      if (k.x9[3] >= E.P.thr.guard - 1e-9) rf = 2;          // kayıp koruması model dışında, durum makinesinde
    }
    k.health = rf;
    k.bBuf = k.bBuf.filter((x) => x > t - S.optWin);
    k.optPdr = Math.min(1, k.bBuf.filter((x) => x <= t).length / (S.optWin / E.P.opt.beacon));
    const ou = k.optPdr >= S.optMinPdr;
    k.optUsable = ou;
    const c = k.c;
    c.deg = rf >= 1 ? c.deg + 1 : 0; c.h = rf === 0 ? c.h + 1 : 0; c.o = ou ? c.o + 1 : 0;
    c.safe = rf === 2 && !ou ? c.safe + 1 : 0; c.nu = rf !== 2 ? c.nu + 1 : 0;
    const st = k.state; let nw = st, why = '';
    if (st === 'RF') {
      if (ou && (rf === 2 || (rf === 1 && c.deg >= S.degN))) { nw = 'OPTIK'; why = 'RF yetersiz, optik uygun'; }
      else if (c.safe >= S.safeIn) { nw = 'GUVENLI'; why = 'RF kullanılamaz, optik yok'; }
    } else if (st === 'OPTIK') {
      if (c.h >= S.retRfN) { nw = 'RF'; why = 'RF yeniden sağlıklı'; }
      else if (!ou && rf !== 2) { nw = 'RF'; why = 'optik kayboldu, RF kullanılabilir'; }
      else if (c.safe >= S.safeIn) { nw = 'GUVENLI'; why = 'RF kullanılamaz, optik yok'; }
    } else {
      if (c.o >= S.safeOut && c.h < S.safeOut) { nw = 'OPTIK'; why = 'optik geri geldi'; }
      else if (c.nu >= S.safeOut) { nw = 'RF'; why = 'RF geri geldi'; }
    }
    if (nw !== st) {
      k.c = { deg: 0, h: 0, o: 0, safe: 0, nu: 0 };
      k.state = nw; k.reason = why;
      E.note(f, st, nw, why);
    }
    E.uav[f].safe = k.state === 'GUVENLI';
    // güvenli iniş: GÜVENLİ'de iniş başlar; yere değmeden bağlantı dönerse iptal edilip formasyona çıkılır
    const LS = E.land[f];
    if (k.state === 'GUVENLI' && !LS) E.startLanding(f);
    else if (k.state !== 'GUVENLI' && LS && (LS.phase === 'bekle' || LS.phase === 'yanas' || LS.phase === 'inis')) E.abortLanding(f, k.state);
    k.history.push({ t, state: k.state, health: rf, pdr: k.optPdr, aoi: k.feat.aoi });
    if (k.history.length > 240) k.history.shift();
  }
};

E.note = function (f, from, to, why) {
  E.log.unshift({ t: E.t, f, from, to, why }); E.logN++;
  if (E.log.length > 60) E.log.pop();
};

/* ---------- güvenli iniş ---------- */
// binasız, düz ve diğer iniş noktalarından uzak en yakın yer (sarmal arama)
E.cruiseAt = function (x, z) {
  return new THREE.Vector3(x, Math.max(W.H(x, z) + E.P.agl, W.roofAt(x, z, 20) + 30), z);
};
E.findLandSpot = function (x0, z0, f) {
  const P = E.P.land, lim = W.G / 2 - 60, L = E.uav.L.pos;
  const taken = Object.values(E.land).filter((S) => S.f !== f && S.phase !== 'kalkis').map((S) => S.spot);
  let yakin = true;      // önce liderin optik menzilinde (≤ leaderR) ara; bulunmazsa menzil şartı kalkar
  const ok = (x, z) => {
    if (Math.abs(x) > lim || Math.abs(z) > lim) return false;
    if (yakin && Math.hypot(x - L.x, z - L.z) > P.leaderR) return false;
    if (W.roofAt(x, z, P.clear) > -1e8) return false;
    const h = W.H(x, z);
    if (Math.abs(W.H(x + 6, z) - h) > 2.5 || Math.abs(W.H(x, z + 6) - h) > 2.5) return false;
    return !taken.some((q) => Math.hypot(q.x - x, q.z - z) < P.sep);
  };
  for (const y of [true, false]) {
    yakin = y;
    for (let r = 0; r <= 400; r += 8) {
      const n = Math.max(1, Math.round(2 * Math.PI * r / 8));
      for (let i = 0; i < n; i++) {
        const a = i / n * 2 * Math.PI, x = x0 + r * Math.cos(a), z = z0 + r * Math.sin(a);
        if (ok(x, z)) return { x, z };
      }
    }
  }
  return { x: x0, z: z0 };
};
E.nearestBld = function (x, z) {
  for (let r = 1; r <= 80; r += 1) if (W.roofAt(x, z, r) > -1e8) return r;
  return null;
};
E.startLanding = function (f) {
  const u = E.uav[f], spot = E.findLandSpot(u.pos.x, u.pos.z, f), g = W.H(u.pos.x, u.pos.z);
  const S = { f, n: E.landLog.filter((q) => q.f === f).length + 1, phase: 'bekle', t0: E.t, tSafe: E.t, tDesc: null, tTouch: null, tAbort: null,
    p: u.pos.clone(), heading: u.heading, spot, move: Math.hypot(spot.x - u.pos.x, spot.z - u.pos.z),
    startAgl: u.pos.y - g, vTouch: null, nearest: E.nearestBld(spot.x, spot.z), samples: [{ t: E.t, agl: u.pos.y - g }], nextS: E.t + E.P.land.sample };
  E.land[f] = S; E.landLog.push(S);
  E.note(f, 'GUVENLI', 'BEKLE', 'iki kanal da yok, iniş için bekliyor');
};
E.abortLanding = function (f, st) {
  const S = E.land[f]; if (!S) return;
  S.tAbort = E.t; S.abortWhy = st === 'OPTIK' ? 'optik geri geldi' : 'RF geri geldi';
  E.startClimb(S, f);
  E.note(f, 'INIS', 'KALKIS', `iniş iptal: ${S.abortWhy}`);
};
// yerdeki takipçiler: bağlantısı olanlar kalkar
E.takeoff = function () {
  let n = 0;
  for (const f of E.FOLLOWERS) {
    const S = E.land[f];
    if (!S || S.phase !== 'yerde' || E.links[f].state === 'GUVENLI') continue;
    E.startClimb(S, f); n++;
    E.note(f, 'YERDE', 'KALKIS', 'operatör kalkış verdi');
  }
  return n;
};
// kalkış: önce olduğu yerde dikey tırmanış (binalara çarpmaz), sonra formasyondaki yerine yatay katılım
E.startClimb = function (S, f) {
  const u = E.uav[f];
  S.phase = 'kalkis'; S.sub = 'tirman'; S.t0 = E.t; S.p = u.pos.clone(); u.motor = 1; S.tKalk = E.t; S.okSince = null;
};
E.landStep = function (id, form, dt) {
  const S = E.land[id], P = E.P.land, u = E.uav[id], t = E.t, p = S.p;
  const gy = W.H(p.x, p.z);
  if (S.phase !== 'kalkis' && S.phase !== 'yerde' && t >= S.nextS) { S.samples.push({ t, agl: Math.max(0, p.y - gy - P.foot) }); S.nextS = t + P.sample; }
  if (S.phase === 'bekle') {
    if (t - S.t0 >= P.hold) {
      S.phase = S.move > 1 ? 'yanas' : 'inis'; S.t0 = t;
      if (S.phase === 'inis') S.tDesc = t;
      E.note(id, 'BEKLE', 'INIS', S.move > 1 ? `boş zemine yanaşıyor (${S.move.toFixed(0)} m)` : 'alçalmaya başladı');
    }
  } else if (S.phase === 'yanas') {
    const dx = S.spot.x - p.x, dz = S.spot.z - p.z, d = Math.hypot(dx, dz), st = P.vh * dt;
    if (d <= st) { p.x = S.spot.x; p.z = S.spot.z; S.phase = 'inis'; S.t0 = t; S.tDesc = t; }
    else { p.x += dx / d * st; p.z += dz / d * st; }
    p.y = Math.max(p.y, W.roofAt(p.x, p.z, 15) + 20);
  } else if (S.phase === 'inis') {
    const g2 = W.H(p.x, p.z), agl = p.y - g2 - P.foot, v = agl > P.flareH ? P.vz : P.vzFlare;
    p.y -= v * dt;
    if (p.y - g2 - P.foot <= 0) {
      p.y = g2 + P.foot; S.phase = 'yerde'; S.tTouch = t; S.vTouch = v; u.motor = 0;
      S.samples.push({ t, agl: 0 });
      E.note(id, 'INIS', 'YERDE', `yere indi · ${v.toFixed(1)} m/s · en yakın bina ${S.nearest === null ? '> 80' : S.nearest} m`);
    }
  } else if (S.phase === 'yerde') {
    // bağlantı belirli süre sağlam kalırsa kendiliğinden kalk (ayar: E.autoKalkis)
    const ok = E.links[id].state !== 'GUVENLI';
    S.okSince = ok ? (S.okSince === null || S.okSince === undefined ? t : S.okSince) : null;
    if (E.autoKalkis && ok && t - S.okSince >= P.autoOk) {
      E.startClimb(S, id);
      E.note(id, 'YERDE', 'KALKIS', 'bağlantı geri geldi, otomatik kalkış');
    }
  } else if (S.phase === 'kalkis') {
    if (S.sub === 'tirman') {
      const top = Math.max(form.y, W.roofAt(p.x, p.z, 25) + 20);
      p.y = Math.min(top, p.y + P.climb * dt);
      if (p.y >= top - 0.01) { S.sub = 'katil'; S.t0 = t; S.from = p.clone(); }
      return p.clone();
    }
    const q = W.clamp((t - S.t0) / P.joinT, 0, 1), sm = q * q * (3 - 2 * q);
    const r = S.from.clone().lerp(form, sm);
    r.y = Math.max(r.y, W.roofAt(r.x, r.z, 20) + 20);
    if (q >= 1) { delete E.land[id]; u.motor = 1; }
    return r;
  }
  return p.clone();
};
E.updateHold = function () {
  const ph = E.FOLLOWERS.map((f) => (E.land[f] ? E.land[f].phase : null));
  const hold = ph.some((x) => x === 'bekle' || x === 'yanas' || x === 'inis' || x === 'kalkis') || ph.every((x) => x === 'yerde');
  if (hold !== E.leaderHold) {
    E.leaderHold = hold;
    E.note('L', hold ? 'RF' : 'BEKLE', hold ? 'BEKLE' : 'RF', hold ? 'takipçi iniyor, lider konumunda bekliyor' : 'lider göreve devam ediyor');
  }
};

/* ---------- kamera tespiti + ekip üyeliği ---------- */
E.cameraCheck = function () {
  const C = E.P.cam, U = E.uav.F2;
  if (E.land.F2 && E.land.F2.phase === 'yerde') { E.detect.targets = []; E.detect.status = 'F2 yerde — kamera beklemede'; return; }
  const fwd = new THREE.Vector3(Math.cos(U.heading) * Math.cos(C.pitch), Math.sin(C.pitch), Math.sin(U.heading) * Math.cos(C.pitch));
  const cand = [];
  if (E.intruder) cand.push({ id: E.intruder.id, pos: E.intruder.pos });
  for (const id of E.TEAM) if (id !== 'F2') cand.push({ id, pos: E.uav[id].pos });
  const seen = [];
  let small = null;
  for (const c of cand) {
    const v = c.pos.clone().sub(U.pos), d = v.length();
    if (d > C.range || d < 1) continue;
    const ang = v.angleTo(fwd);
    if (ang > C.halfFov) continue;
    if (!W.los(U.pos, c.pos, 0).clear) continue;
    const span = c.id === 'X5' ? E.P.span.X5 : E.P.span.team;
    const px = span * (C.px / 2) / (Math.tan(C.halfFov) * d);          // görüntüdeki yaklaşık boyut
    if (px < C.minPx) { if (!small || px > small.px) small = { id: c.id, px, d }; continue; }
    seen.push({ id: c.id, d, px, dir: v.normalize() });
  }
  E.detect.targets = seen;
  if (E.extDetect) return;          // tespit ve uyarı Gemstone'daki YOLO'dan geliyor (yolo.js)
  if (!seen.length) { E.detect.status = small ? `kadrajda ama çok küçük (${small.px.toFixed(1)} px, ${small.d.toFixed(0)} m)` : 'kadrajda İHA yok'; return; }
  for (const s of seen) {
    const close = seen.some((o) => o !== s && o.dir.angleTo(s.dir) < 4 * Math.PI / 180);
    if (close) { E.detect.status = 'eşleşme belirsiz — uyarı üretilmez'; continue; }
    if (E.TEAM.includes(s.id)) { E.detect.status = `ekip İHA'sı (${s.id}) — uyarı yok`; continue; }
    E.detect.status = `ekip dışı İHA (${s.id}) eşleşti`;
    if (E.intruder && !E.intruder.alerted) { E.intruder.alerted = true; E.sendAlert('kamera'); }
  }
};

E.sendAlert = function (source) {
  const id = `F2-ALERT-${String(++E.alertSeq).padStart(4, '0')}`;
  const A = { id, source, tCreated: E.t, attempts: [], done: false, status: 'beklemede' };
  E.alerts.unshift(A);
  const attempt = (n) => {
    const k = E.links.F2, ch = k.state === 'OPTIK' ? 'OPTIK' : 'RF';
    const per = ch === 'OPTIK' ? k.optPer : k.rfPer, lat = ch === 'OPTIK' ? E.P.opt.base : k.rfLat;
    const jit = ch === 'OPTIK' ? E.P.opt.jit : E.P.rf.jit;
    const ev = newEvent({ key: `${id}#${n}`, pid: id, src: 'F2', type: 'uyari_ekip_disi_iha', tCreated: A.tCreated,
      tSent: E.t + 0.001, channel: ch, linkState: k.state, attempt: n });
    ev.onDone = (e) => {
      A.attempts.push(e);
      if (e.status === 'dogrulandi') { A.done = true; A.status = 'dogrulandi'; A.tVer = e.tVer; A.channel = e.channel; }
      else if (n < E.P.msg.maxTry) E.pending.push({ at: Math.max(E.t, e.tSent + E.P.msg.retry - 0.001), cb: () => attempt(n + 1) });
      else { A.status = 'dogrulanamadi'; }
    };
    schedule(ev, draw(per, lat, jit), E.t + 0.001);
  };
  attempt(1);
  return A;
};

/* Saklanma noktası: lider rotasının çoğundan arazi sırtıyla ayrılan, menzil içindeki alçak nokta */
E.findHide = function () {
  // Aday noktalar: sokak/bulvar kavşakları (binanın içine inmesin). Puan: lider rotası boyunca
  // görüş hattını kesen bina sayısı (RF'te bina başına -12 dB) + arazi engeli.
  const path = [];
  for (let k = 0; k < 24; k++) { const p = E.leaderAt(k * 2 * Math.PI / 24 / (E.P.speed / 365)); path.push(new THREE.Vector3(p.x, W.H(p.x, p.z) + E.P.agl, p.z)); }
  let best = null;
  for (const a of W.roads.x) for (const b of W.roads.z) {
    const x = a.p, z = b.p;
    if (Math.hypot(x - W.CITY.x, z - W.CITY.z) > 560) continue;
    const P = new THREE.Vector3(x, W.H(x, z) + 10, z);
    let sc = 0;
    for (const q of path) { const l = W.los(P, q); sc += (l.terrain ? 3 : 0) + Math.min(3, l.buildings); }
    if (!best || sc > best.sc) best = { sc, x, z };
  }
  return best;
};

/* ---------- senaryolar ---------- */
E.scn = {
  jam(sec = 25) { E.jammer.active = true; E.jammer.until = E.t + sec; },
  glare(sec = 18, lux = 220000) { E.glare = { lux, until: E.t + sec }; },
  jamGlare() { E.scn.jam(25); E.scn.glare(18); },
  drift() {
    const F = E.uav.F3.pos, c = new THREE.Vector2(F.x - 90, F.z + 30).normalize();
    E.drift = { t0: E.t, tout: 45, hold: 8, v: 45, dx: c.x, dz: c.y };
  },
  // F1 alçalarak liderle arasına sırt/bina giren yöne kayar (görüş hattı kesilmesi)
  low(sec = 60) {
    if (!E.hide) E.hide = E.findHide();
    E.low = { t0: E.t, dur: sec, x: E.hide.x, z: E.hide.z };
  },
  // yabancı FPV önden yaklaşır, F2'nin ~18 m önünde 14 s sürüyü izler, sonra sola kaçar
  intruder() {
    E.intruder = { id: 'X5', pos: E.intruderRel(0), vel: new THREE.Vector3(), t0: E.t, until: E.t + 42, alerted: false };
  },
  sample() { E.sendAlert('örnek paket'); },
};

/* ---------- ana adım ---------- */
E.step = function (dtReal) {
  let rem = dtReal;
  while (rem > 1e-6) {
    const h = Math.min(rem, 0.05);
    E.t += h; rem -= h;
    E.updateFlight(h);
    while (E.t >= E.nextTick) { E.tick(); E.nextTick += E.P.dt; }
    E.resolvePending();
    while (E.t >= E.nextDecision) { E.decide(); E.updateHold(); if (E.onDecide) E.onDecide(); E.nextDecision += E.P.decision; }
  }
};
/* ===================================================================
   GEM SWARM 3B — arayüz: render, drone modeli, kamera, cam paneller
   =================================================================== */
'use strict';

const UI = {};
const CSSV = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const ACC = { L: '#f59e0b', F: '#22d3ee', X: '#fb7185' };
const C3 = { RF: '#22d3ee', OPTIK: '#a78bfa', GUVENLI: '#fb7185', ok: '#34d399', warn: '#fbbf24',
  BEKLE: '#fbbf24', INIS: '#fb7185', YERDE: '#34d399', KALKIS: '#22d3ee' };
const STATE_TR = { RF: 'RF', OPTIK: 'OPTİK', GUVENLI: 'GÜVENLİ', BEKLE: 'BEKLİYOR', INIS: 'İNİŞ', YERDE: 'YERDE', KALKIS: 'KALKIŞ' };
const PHASE_TR = { bekle: 'askıda bekliyor', yanas: 'boş zemine yanaşıyor', inis: 'alçalıyor', yerde: 'yere indi', kalkis: 'kalkıyor' };
const HEALTH_TR = ['sağlıklı', 'bozulmuş', 'kullanılamaz'];
const STATUS_TR = { dogrulandi: 'doğrulandı', beklemede: 'beklemede', ulasmadi: 'ulaşmadı', crc_hatasi: 'CRC hatası', gec_ulasti: 'geç ulaştı' };
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (x, n = 2) => { if (x === null || x === undefined || !isFinite(x)) return '—'; const s = x.toFixed(n); return /^-0(\.0+)?$/.test(s) ? s.slice(1) : s; };
const ICON = {
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  eye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.5"/></svg>',
  eyeoff: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12z"/><path d="M4 20 20 4"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="m5 12 5 5 9-10"/></svg>',
  warn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17v.5"/></svg>',
  play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l13-7.5z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>',
};

/* ---------- doku yardımcıları ---------- */
function radialTex(inner, outer) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, inner); gr.addColorStop(0.35, outer); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
const GLOW = radialTex('rgba(255,255,255,1)', 'rgba(255,255,255,0.25)');
const BLUR = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 10, 64, 64, 64);
  gr.addColorStop(0, 'rgba(30,30,30,0)'); gr.addColorStop(0.6, 'rgba(40,40,40,0.35)'); gr.addColorStop(0.95, 'rgba(60,60,60,0.5)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c);
})();
function rr(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

/* ---------- etiket: ID + batarya (tek sprite) ---------- */
function labelSprite(id, acc) {
  const c = document.createElement('canvas'); c.width = 320; c.height = 88;
  const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; t.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true, toneMapped: false }));
  s.scale.set(1.75, 0.48, 1); s.renderOrder = 20; s.userData = { hud: true, canvas: c, id, acc };
  drawLabel(s, null);
  return s;
}
function drawLabel(s, bat, state) {
  const { canvas: c, id, acc } = s.userData, g = c.getContext('2d');
  g.clearRect(0, 0, 320, 88);
  rr(g, 4, 8, 312, 72, 36); g.fillStyle = 'rgba(10,13,18,0.78)'; g.fill();
  g.lineWidth = 3; g.strokeStyle = state ? state : 'rgba(255,255,255,0.18)'; g.stroke();
  g.beginPath(); g.arc(44, 44, 13, 0, Math.PI * 2); g.fillStyle = acc; g.fill();
  g.font = '700 34px Sora, system-ui, sans-serif'; g.fillStyle = '#f4f6f8'; g.textBaseline = 'middle'; g.fillText(id, 70, 46);
  if (bat !== null && bat !== undefined) {
    const x = 186, w = 84; rr(g, x, 32, w, 24, 6); g.strokeStyle = 'rgba(255,255,255,0.55)'; g.lineWidth = 2.5; g.stroke();
    g.fillStyle = 'rgba(255,255,255,0.55)'; g.fillRect(x + w + 2, 39, 5, 10);
    rr(g, x + 4, 36, (w - 8) * bat / 100, 16, 4); g.fillStyle = bat > 35 ? '#34d399' : bat > 20 ? '#fbbf24' : '#fb7185'; g.fill();
    g.font = '600 18px "JetBrains Mono", monospace'; g.fillStyle = '#0c0f14'; g.textAlign = 'center'; g.fillText(Math.round(bat), x + w / 2, 45); g.textAlign = 'left';
  }
  s.material.map.needsUpdate = true;
}

/* ---------- gerçekçi quadcopter (gerçek ölçü ~1.6 m, ileri = +z) ---------- */
/* drone = gerçek ölçülü gövde (drones.js) + ölçekten bağımsız HUD (parıltı, etiket, seçim) */
function makeDrone(id, role) {
  const acc = role === 'lider' ? ACC.L : role === 'x' ? ACC.X : ACC.F;
  const G = new THREE.Group(); G.rotation.order = 'YXZ';
  const body = role === 'x' ? DR.fpv(acc, W.envMap, true) : DR.quad(acc, W.envMap, false);
  const bs = role === 'x' ? 1.5 : 1;                       // X5: ~0,45 m uzun menzil FPV
  body.scale.setScalar(bs); G.add(body);
  const strobe = body.userData.strobe;
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: acc, transparent: true, opacity: 0.3, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  halo.scale.set(1.9, 1.9, 1); halo.userData.hud = true; G.add(halo);
  const flash = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  flash.position.copy(strobe.position).multiplyScalar(bs); flash.scale.set(0.6 * Math.max(bs * 0.3, 1), 0.6 * Math.max(bs * 0.3, 1), 1); G.add(flash);
  const label = labelSprite(id, acc); label.position.y = 1.05; G.add(label);
  flash.userData.hud = label.userData.hud = true;          // etiket ve ışık efekti kamera karesine (YOLO girdisine) girmesin
  const sel = new THREE.Mesh(new THREE.TorusGeometry(1.15, 0.03, 6, 48), new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, transparent: true, opacity: 0.9 }));
  sel.rotation.x = Math.PI / 2; sel.visible = false; sel.userData.hud = true; G.add(sel);
  G.userData = { id, acc, props: body.userData.props, halo, flash, label, sel, roll: 0, lastH: null, phase: Math.random() * 6, span: body.userData.span * bs };
  return G;
}
/* yere iniş çizgisi + yer halkası (irtifa algısı için) */
function makeAnchor(acc) {
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: acc, transparent: true, opacity: 0.45, toneMapped: false }));
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.75, 1, 48), new THREE.MeshBasicMaterial({ color: acc, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }));
  ring.rotation.x = -Math.PI / 2;
  const dot = new THREE.Mesh(new THREE.CircleGeometry(0.25, 24), new THREE.MeshBasicMaterial({ color: acc, transparent: true, opacity: 0.35, depthWrite: false, toneMapped: false }));
  dot.rotation.x = -Math.PI / 2;
  line.userData.hud = ring.userData.hud = dot.userData.hud = true;
  return { line, ring, dot };
}

/* ---------- araçlar ---------- */
UI.buildCars = function () {
  const RX = W.roads.x, RZ = W.roads.z, r = W.rng(5150), lanes = [];
  const z0 = RZ[0].p, z1 = RZ[RZ.length - 1].p, x0 = RX[0].p, x1 = RX[RX.length - 1].p;
  for (const R of RX) { const o = R.w > 20 ? 4.6 : 3.2; lanes.push({ ax: 'z', c: R.p + o, dir: 1, a: z0, b: z1, av: R.w > 20 }, { ax: 'z', c: R.p - o, dir: -1, a: z0, b: z1, av: R.w > 20 }); }
  for (const R of RZ) { const o = R.w > 20 ? 4.6 : 3.2; lanes.push({ ax: 'x', c: R.p - o, dir: 1, a: x0, b: x1, av: R.w > 20 }, { ax: 'x', c: R.p + o, dir: -1, a: x0, b: x1, av: R.w > 20 }); }
  const n = 320;
  const bodyG = new THREE.BoxGeometry(1.8, 0.75, 4.3); bodyG.translate(0, 0.62, 0);
  const cabG = new THREE.BoxGeometry(1.62, 0.62, 2.3); cabG.translate(0, 1.3, -0.25);
  const body = new THREE.InstancedMesh(bodyG, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.5, envMap: W.envMap }), n);
  const cab = new THREE.InstancedMesh(cabG, new THREE.MeshStandardMaterial({ color: 0x1d2530, roughness: 0.15, metalness: 0.6, envMap: W.envMap }), n);
  const cols = [0xf2f2f0, 0xf2f2f0, 0xbfc3c7, 0x2a2c30, 0x9aa1a8, 0xa52a24, 0x1f3f78, 0x5b6b5a, 0xd9c7a3, 0xe7b416];
  const c = new THREE.Color(); UI.cars = [];
  for (let i = 0; i < n; i++) {
    const L = lanes[Math.floor(r() * lanes.length)];
    UI.cars.push({ L, s: L.a + r() * (L.b - L.a), v: (L.av ? 11 : 7) + r() * 4 });
    c.setHex(cols[Math.floor(r() * cols.length)]); body.setColorAt(i, c);
  }
  body.castShadow = true; body.instanceColor.needsUpdate = true;
  UI.scene.add(body, cab); UI.carBody = body; UI.carCab = cab; UI.carDummy = new THREE.Object3D();
  UI.updateCars(0);
};
UI.updateCars = function (dt) {
  const D = UI.carDummy;
  UI.cars.forEach((k, i) => {
    const L = k.L; k.s += L.dir * k.v * dt;
    if (k.s > L.b) k.s = L.a; if (k.s < L.a) k.s = L.b;
    const x = L.ax === 'x' ? k.s : L.c, z = L.ax === 'z' ? k.s : L.c;
    D.position.set(x, W.H(x, z) + 0.12, z);
    D.rotation.set(0, L.ax === 'z' ? (L.dir > 0 ? 0 : Math.PI) : (L.dir > 0 ? Math.PI / 2 : -Math.PI / 2), 0);
    D.updateMatrix(); UI.carBody.setMatrixAt(i, D.matrix); UI.carCab.setMatrixAt(i, D.matrix);
  });
  UI.carBody.instanceMatrix.needsUpdate = true; UI.carCab.instanceMatrix.needsUpdate = true;
};

/* ---------- kalın çizgi (Line2) ---------- */
function fatLine(color, width, opacity, depthTest, cap) {
  const g = new THREE.LineGeometry(); g.setPositions(new Float32Array(3 * ((cap || 1) + 1)));
  const m = new THREE.LineMaterial({ color: new THREE.Color(color).getHex(), linewidth: width, transparent: true, opacity, depthTest: depthTest !== false, toneMapped: false });
  const l = new THREE.Line2(g, m); l.frustumCulled = false; l.userData.hud = true; l.renderOrder = 8;
  UI.fatMats.push(m);
  return l;
}

/* tamponu yeniden ayırmadan noktaları güncelle */
function setPts(line, pts) {
  const d = line.geometry.attributes.instanceStart.data, a = d.array, n = Math.min(pts.length - 1, a.length / 6);
  for (let i = 0; i < n; i++) { const p = pts[i], q = pts[i + 1], o = i * 6; a[o] = p.x; a[o + 1] = p.y; a[o + 2] = p.z; a[o + 3] = q.x; a[o + 4] = q.y; a[o + 5] = q.z; }
  d.needsUpdate = true; line.geometry.instanceCount = Math.max(0, n);
}

/* ---------- kurulum ---------- */
UI.init = function () {
  const host = $('#view');
  UI.renderer = new THREE.WebGLRenderer({ antialias: true });
  UI.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  UI.renderer.outputEncoding = THREE.sRGBEncoding;
  UI.renderer.toneMapping = THREE.ACESFilmicToneMapping; UI.renderer.toneMappingExposure = 0.68;
  UI.renderer.shadowMap.enabled = true; UI.renderer.shadowMap.type = THREE.PCFSoftShadowMap; UI.renderer.shadowMap.autoUpdate = false;
  host.appendChild(UI.renderer.domElement);
  UI.scene = new THREE.Scene(); UI.scene.fog = new THREE.FogExp2(0xc2ccd6, 0.00040);
  UI.camera = new THREE.PerspectiveCamera(50, 1, 1, 40000);
  UI.controls = new THREE.OrbitControls(UI.camera, UI.renderer.domElement);
  UI.controls.minDistance = 8; UI.controls.maxDistance = 4000; UI.controls.maxPolarAngle = 1.45;
  UI.controls.enableDamping = true; UI.controls.dampingFactor = 0.08;
  UI.fatMats = [];

  W.buildScene(UI.scene, UI.renderer);
  UI.buildCars();
  UI.shadowFrames = 12;

  const L = E.uav.L.pos, dist = 430, el = 0.47, az = 0.9;
  UI.controls.target.set(L.x, L.y - 25, L.z);
  UI.camera.position.set(L.x - dist * Math.cos(el) * Math.sin(az), L.y - 25 + dist * Math.sin(el), L.z + dist * Math.cos(el) * Math.cos(az));
  UI.controls.update(); UI.follow = true;

  UI.mesh = {}; UI.anchor = {};
  for (const id of E.TEAM.concat(['X5'])) {
    const role = id === 'L' ? 'lider' : id === 'X5' ? 'x' : 'takipçi';
    const m = makeDrone(id === 'X5' ? 'X5 ?' : id, role); UI.scene.add(m); UI.mesh[id] = m;
    const a = makeAnchor(m.userData.acc); UI.scene.add(a.line, a.ring, a.dot); UI.anchor[id] = a;
  }
  // güvenli iniş noktası işaretleri (zeminde halka + artı)
  UI.pads = {};
  for (const f of E.FOLLOWERS) {
    const g = new THREE.Group(); g.userData.hud = true;
    const mat = new THREE.MeshBasicMaterial({ color: C3.GUVENLI, transparent: true, opacity: 0.85, depthWrite: false, side: THREE.DoubleSide, toneMapped: false });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.82, 1, 48), mat); ring.rotation.x = -Math.PI / 2;
    const bar1 = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.14), mat); bar1.rotation.x = -Math.PI / 2;
    const bar2 = bar1.clone(); bar2.rotation.z = Math.PI / 2;
    const fill = new THREE.Mesh(new THREE.CircleGeometry(0.82, 40), new THREE.MeshBasicMaterial({ color: C3.GUVENLI, transparent: true, opacity: 0.16, depthWrite: false, toneMapped: false }));
    fill.rotation.x = -Math.PI / 2;
    g.add(fill, ring, bar1, bar2); g.visible = false; g.userData.mat = mat; g.userData.fill = fill.material;
    UI.scene.add(g); UI.pads[f] = g;
  }
  UI.link = {}; UI.losLines = {};
  for (const f of E.FOLLOWERS) {
    const glow = fatLine(C3.RF, 10, 0.22, false), core = fatLine(C3.RF, 3, 0.95, false);
    UI.scene.add(glow, core); UI.link[f] = { glow, core };
    const l = fatLine('#ffffff', 1.5, 0.6, true); l.visible = false; UI.scene.add(l); UI.losLines[f] = l;
  }
  UI.trail = {};
  for (const id of E.TEAM.concat(['X5'])) { const l = fatLine(UI.mesh[id].userData.acc, 2, 0.5, true, 200); l.visible = false; UI.scene.add(l); UI.trail[id] = { l, pts: [] }; }
  // F2 kamera konisi
  const C = E.P.cam;
  const cg = new THREE.ConeGeometry(C.coneLen * Math.tan(C.halfFov), C.coneLen, 32, 1, true); cg.translate(0, -C.coneLen / 2, 0);
  UI.cone = new THREE.Group(); UI.cone.userData.hud = true;
  UI.cone.add(new THREE.Mesh(cg, new THREE.MeshBasicMaterial({ color: C3.warn, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false, toneMapped: false })));
  UI.cone.add(new THREE.LineSegments(new THREE.EdgesGeometry(cg, 30), new THREE.LineBasicMaterial({ color: C3.warn, transparent: true, opacity: 0.35, toneMapped: false })));
  UI.scene.add(UI.cone);
  // karıştırıcı
  UI.jam = new THREE.Group();
  const van = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.4, 5.2), new THREE.MeshStandardMaterial({ color: 0x56594c, roughness: 0.7 })); van.position.y = 1.3; van.castShadow = true;
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.12, 9, 8), new THREE.MeshStandardMaterial({ color: 0x2c2c2c })); mast.position.set(0, 7, -1.5);
  const dish = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 0.2, 16), new THREE.MeshStandardMaterial({ color: 0xd0d0d0 })); dish.position.set(0, 11.5, -1.5); dish.rotation.z = 1.2;
  UI.jamDome = new THREE.Mesh(new THREE.SphereGeometry(650, 48, 16, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.MeshBasicMaterial({ color: C3.GUVENLI, transparent: true, opacity: 0.07, depthWrite: false, toneMapped: false }));
  UI.jamRing = new THREE.Mesh(new THREE.RingGeometry(0.97, 1, 96), new THREE.MeshBasicMaterial({ color: C3.GUVENLI, transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false, toneMapped: false }));
  UI.jamRing.rotation.x = -Math.PI / 2; UI.jamRing.position.y = 3; UI.jamDome.userData.hud = UI.jamRing.userData.hud = true;
  UI.jam.add(van, mast, dish, UI.jamDome, UI.jamRing);
  UI.jam.position.set(E.jammer.x, W.H(E.jammer.x, E.jammer.z), E.jammer.z); UI.scene.add(UI.jam);
  // paket ışıkları
  UI.dots = [];
  for (let i = 0; i < 180; i++) {
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: C3.RF, transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false }));
    s.visible = false; s.renderOrder = 9; s.userData.hud = true; UI.scene.add(s); UI.dots.push({ m: s, busy: false });
  }
  E.onPacket = UI.spawnDot;
  // F2 kamera (resim içinde resim: önce köşeye çizilir, 2B tuvale kopyalanır)
  UI.pipCam = new THREE.PerspectiveCamera(40, 1.65, 0.5, 9000);
  UI.pipCanvas = document.createElement('canvas'); UI.pipCanvas.style.cssText = 'display:block;width:100%;height:100%';
  $('#pip').prepend(UI.pipCanvas); UI.pip = true;

  UI.bind();
  UI.resize(); window.addEventListener('resize', UI.resize);
  UI.selected = null; UI.open = new Set(); UI.toastSeen = 0; UI.frame = 0;
  UI.last = performance.now(); UI.speed = 1; UI.paused = false; UI.tUI = 0; UI.tTrail = 0; UI.tLabel = 0;
  requestAnimationFrame(UI.loop);
};

UI.spawnDot = function (ev, d) {
  const slot = UI.dots.find((x) => !x.busy); if (!slot) return;
  if (ev.type === 'telemetri' && (ev.key.slice(-1) % 2)) return;
  slot.busy = true; slot.m.visible = true;
  slot.src = ev.src; slot.t0 = E.t; slot.dur = 0.5; slot.lost = !d.arrive || d.crcFail; slot.alert = ev.type !== 'telemetri';
  slot.m.material.color.set(slot.alert ? C3.warn : ev.channel === 'OPTIK' ? C3.OPTIK : C3.RF); slot.m.material.opacity = 1;
};

UI.resize = function () {
  const host = $('#view'), w = host.clientWidth, h = host.clientHeight;
  UI.renderer.setSize(w, h); UI.camera.aspect = w / h; UI.camera.updateProjectionMatrix();
  UI.vw = w; UI.vh = h;
  for (const m of UI.fatMats) m.resolution.set(w, h);
  const pr = $('#pip').getBoundingClientRect(), dpr = UI.renderer.getPixelRatio();
  UI.pipCanvas.width = Math.round(pr.width * dpr); UI.pipCanvas.height = Math.round(pr.height * dpr);
  UI.pipW = Math.round(pr.width); UI.pipH = Math.round(pr.height);
  UI.placeLinks();
  const lanes = $('#lanes'), lr = lanes.getBoundingClientRect(); lanes.width = lr.width * dpr; lanes.height = lr.height * dpr;
};
UI.placeLinks = function () {
  const pw = $('#pipwrap'), lk = $('#links');
  if (window.innerWidth <= 900) { lk.style.top = ''; return; }
  lk.style.top = (UI.pip ? pw.getBoundingClientRect().bottom + 8 : 14) + 'px';
};

UI.bind = function () {
  const on = (sel, fn) => $(sel).addEventListener('click', fn);
  on('#b-jam', () => E.scn.jam());
  on('#b-jamglare', () => E.scn.jamGlare());
  on('#b-drift', () => E.scn.drift());
  on('#b-low', () => E.scn.low());
  on('#b-intr', () => E.scn.intruder());
  on('#b-sample', () => E.scn.sample());
  on('#b-reset', () => { E.reset(); for (const k in UI.trail) UI.trail[k].pts = []; UI.toastSeen = 0; $('#toasts').innerHTML = ''; });
  on('#b-pause', () => { UI.paused = !UI.paused; $('#b-pause').innerHTML = UI.paused ? ICON.play : ICON.pause; });
  for (const b of document.querySelectorAll('[data-speed]')) b.addEventListener('click', () => {
    UI.speed = +b.dataset.speed; for (const o of document.querySelectorAll('[data-speed]')) o.setAttribute('aria-pressed', o === b);
  });
  on('#b-map', () => {
    const topo = W.groundMat.map === W.texSat;
    W.groundMat.map = topo ? W.texTopo : W.texSat; W.groundMat.needsUpdate = true; W.decal.visible = !topo;
    $('#b-map').setAttribute('aria-pressed', topo);
  });
  on('#b-theme', () => { const r = document.documentElement; r.dataset.theme = r.dataset.theme === 'dark' ? 'light' : 'dark'; });
  on('#b-follow', () => { UI.follow = !UI.follow; $('#b-follow').setAttribute('aria-pressed', UI.follow); });
  on('#b-pip', () => { UI.pip = !UI.pip; $('#pipwrap').hidden = !UI.pip; $('#b-pip').setAttribute('aria-pressed', UI.pip); UI.placeLinks(); });
  on('#b-info', () => $('#info').classList.toggle('open'));
  on('#b-log', () => { $('#drawer').classList.toggle('open'); UI.renderTable(); UI.renderLand(); });
  on('#b-takeoff', () => { E.takeoff(); UI.renderPanels(); });
  $('#landAuto').addEventListener('change', (e) => { E.autoKalkis = e.target.checked; });
  on('#b-landcsv', () => UI.landCsv());
  on('#b-landx', () => { UI.landHidden = E.landLog.length; UI.renderLand(); });
  $('#lux').addEventListener('input', (e) => { E.lux = +e.target.value; });
  $('#jamToggle').addEventListener('change', (e) => { E.jammer.active = e.target.checked; E.jammer.until = e.target.checked ? 1e9 : 0; });
  $('#losToggle').addEventListener('change', (e) => { UI.showLos = e.target.checked; });
  $('#links').addEventListener('click', (e) => {
    const t = e.target.closest('.tile'); if (!t) return;
    const f = t.dataset.f; if (UI.open.has(f)) UI.open.delete(f); else UI.open.add(f);
    UI.select(f); UI.renderPanels();
  });
  UI.renderer.domElement.addEventListener('click', (e) => {
    const r = UI.renderer.domElement.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null;
    for (const id of E.TEAM) {
      const p = UI.mesh[id].position.clone().project(UI.camera);
      const d = Math.hypot((p.x + 1) / 2 * r.width - mx, (1 - p.y) / 2 * r.height - my);
      if (d < 40 && (!best || d < best.d)) best = { id, d };
    }
    UI.select(best ? best.id : null);
  });
};
UI.select = function (id) { UI.selected = id; for (const k of E.TEAM) UI.mesh[k].userData.sel.visible = k === id; };

/* ---------- döngü ---------- */
UI.loop = function (now) {
  const dtR = Math.min(0.1, (now - UI.last) / 1000); UI.last = now; UI.frame++;
  const prevL = E.uav.L.pos.clone();
  if (!UI.paused) { E.step(dtR * UI.speed); UI.updateCars(dtR * UI.speed); }
  if (UI.follow) {
    const d = E.uav.L.pos.clone().sub(prevL);
    if (d.length() < 50) { UI.controls.target.add(d); UI.camera.position.add(d); }
    const want = E.uav.L.pos.clone().add(new THREE.Vector3(0, -25, 0)), off = want.sub(UI.controls.target).multiplyScalar(Math.min(1, dtR * 1.5));
    UI.controls.target.add(off); UI.camera.position.add(off);
  }
  UI.update(dtR, now / 1000);
  UI.controls.update();
  const r = UI.renderer;
  if (UI.shadowFrames > 0) { UI.shadowFrames--; r.shadowMap.needsUpdate = true; }
  if (UI.pip && UI.pipW > 0) UI.renderPip();
  r.setScissorTest(false); r.setViewport(0, 0, UI.vw, UI.vh);
  r.render(UI.scene, UI.camera);
  if (UI.frame % 2 === 0) UI.drawLanes();
  requestAnimationFrame(UI.loop);
};

UI.uavScale = (pos) => W.clamp(UI.camera.position.distanceTo(pos) * 0.05, 1, 45);

UI.renderPip = function () {
  const U = E.uav.F2, C = E.P.cam, w = UI.pipW, h = UI.pipH, cam = UI.pipCam, r = UI.renderer;
  if (E.land.F2 && E.land.F2.phase === 'yerde') {             // yerdeyken kamera beklemede
    const g = UI.pipCanvas.getContext('2d'), W2 = UI.pipCanvas.width, H2 = UI.pipCanvas.height;
    g.fillStyle = '#0d1117'; g.fillRect(0, 0, W2, H2);
    g.fillStyle = 'rgba(244,246,248,.55)'; g.font = `600 ${Math.round(H2 / 11)}px system-ui,sans-serif`; g.textAlign = 'center';
    g.fillText('F2 yerde · kamera beklemede', W2 / 2, H2 / 2);
    $('#pipboxes').innerHTML = ''; return;
  }
  const fwd = new THREE.Vector3(Math.cos(U.heading) * Math.cos(C.pitch), Math.sin(C.pitch), Math.sin(U.heading) * Math.cos(C.pitch));
  cam.aspect = w / h; cam.fov = 2 * Math.atan(Math.tan(C.halfFov) / cam.aspect) * 180 / Math.PI; cam.updateProjectionMatrix();
  cam.position.copy(U.pos).add(new THREE.Vector3(0, -0.5, 0)); cam.position.y = Math.max(cam.position.y, W.H(U.pos.x, U.pos.z) + 2);
  cam.lookAt(cam.position.clone().add(fwd));
  const hidden = [];
  UI.scene.traverse((o) => { if (o.userData.hud && o.visible) { o.visible = false; hidden.push(o); } });
  const sc = {}; for (const k in UI.mesh) { sc[k] = UI.mesh[k].scale.x; UI.mesh[k].scale.setScalar(1); }   // kamera görüntüsünde gerçek boyut
  UI.mesh.F2.visible = false;
  r.setScissorTest(true); r.setScissor(0, 0, w, h); r.setViewport(0, 0, w, h);
  r.render(UI.scene, cam);
  const dpr = r.getPixelRatio(), src = r.domElement, g = UI.pipCanvas.getContext('2d');
  g.drawImage(src, 0, src.height - h * dpr, w * dpr, h * dpr, 0, 0, UI.pipCanvas.width, UI.pipCanvas.height);
  for (const o of hidden) o.visible = true; for (const k in UI.mesh) UI.mesh[k].scale.setScalar(sc[k]);
  UI.mesh.F2.visible = true; UI.mesh.X5.visible = !!E.intruder;
  const vh = 2 * Math.tan(cam.fov * Math.PI / 360);
  $('#pipboxes').innerHTML = E.detect.targets.map((t) => {
    const P = (t.id === 'X5' && E.intruder ? E.intruder.pos : E.uav[t.id].pos).clone().project(cam);
    if (P.z > 1) return '';
    const sz = Math.max(16, t.px * w / E.P.cam.px * 1.8), cx = (P.x + 1) / 2 * w, cy = (1 - P.y) / 2 * h;
    const team = E.TEAM.includes(t.id), c = team ? C3.ok : C3.GUVENLI;
    return `<i style="left:${cx - sz / 2}px;top:${cy - sz / 2}px;width:${sz}px;height:${sz}px;border-color:${c};color:${c}"><b style="background:${c}">${esc(t.id)} · ${team ? 'ekip' : 'ekip dışı'} · ${t.d.toFixed(0)} m · ${t.px.toFixed(0)} px</b></i>`;
  }).join('');
};

UI.update = function (dtR, tw) {
  const t = E.t;
  const put = (id, pos, heading, safe, motor = 1) => {
    const m = UI.mesh[id], u = m.userData, s = UI.uavScale(pos);
    m.position.copy(pos); m.scale.setScalar(s);
    m.position.y = Math.max(pos.y, W.H(pos.x, pos.z) + 0.3 * s);       // büyütülmüş model yere gömülmesin
    if (u.lastH !== null && dtR > 0) { let dh = heading - u.lastH; dh = Math.atan2(Math.sin(dh), Math.cos(dh)); u.roll += (W.clamp(dh / Math.max(dtR, 1e-3) * 0.9, -0.35, 0.35) - u.roll) * Math.min(1, dtR * 3); }
    u.lastH = heading;
    m.rotation.set(0.11, Math.PI / 2 - heading, u.roll);
    u.spin = (u.spin === undefined ? 1 : u.spin) + (motor - (u.spin === undefined ? 1 : u.spin)) * Math.min(1, dtR * 1.5);
    for (const p of u.props) p.hub.rotation.y += p.dir * dtR * 70 * u.spin;
    const ph = (tw + u.phase) % 1.1; u.flash.material.opacity = ph < 0.07 ? 1 : 0;
    u.halo.material.opacity = 0.2 + 0.08 * Math.sin(tw * 3 + u.phase);
    u.halo.material.color.set(safe ? C3.GUVENLI : u.acc);
    const A = UI.anchor[id], gy = W.H(pos.x, pos.z) + 0.6;
    A.line.geometry.setFromPoints([pos, new THREE.Vector3(pos.x, gy, pos.z)]);
    A.ring.position.set(pos.x, gy, pos.z); A.ring.scale.setScalar(s * 0.9); A.dot.position.set(pos.x, gy + 0.05, pos.z); A.dot.scale.setScalar(s * 0.9);
  };
  for (const id of E.TEAM) put(id, E.uav[id].pos, E.uav[id].heading, E.uav[id].safe, E.uav[id].motor);
  for (const f of E.FOLLOWERS) {
    const S = E.land[f], P = UI.pads[f];
    P.visible = !!S && S.phase !== 'kalkis';
    if (!P.visible) continue;
    const gy = W.H(S.spot.x, S.spot.z) + 0.35, sc = UI.uavScale(new THREE.Vector3(S.spot.x, gy, S.spot.z)) * 2.2;
    P.position.set(S.spot.x, gy, S.spot.z); P.scale.setScalar(sc);
    const c = S.phase === 'yerde' ? C3.YERDE : C3.GUVENLI;
    P.userData.mat.color.set(c); P.userData.fill.color.set(c);
    P.userData.mat.opacity = S.phase === 'yerde' ? 0.9 : 0.55 + 0.35 * Math.sin(tw * 6);
  }
  const X = UI.mesh.X5, XA = UI.anchor.X5, vis = !!E.intruder;
  X.visible = XA.line.visible = XA.ring.visible = XA.dot.visible = vis;
  if (vis) { put('X5', E.intruder.pos, Math.atan2(E.intruder.vel.z, E.intruder.vel.x), false); X.userData.sel.visible = E.detect.targets.some((s) => s.id === 'X5'); X.userData.sel.material.color.set(C3.warn); }
  // bağlar
  for (const f of E.FOLLOWERS) {
    const k = E.links[f], L = UI.link[f], a = E.uav[f].pos, b = E.uav.L.pos, col = C3[k.state];
    for (const l of [L.glow, L.core]) { setPts(l, [a, b]); l.material.color.set(col); }
    const pulse = k.state === 'GUVENLI' ? 0.35 + 0.35 * (0.5 + 0.5 * Math.sin(tw * 8)) : 0.95;
    L.core.material.opacity = pulse; L.glow.material.opacity = k.state === 'GUVENLI' ? 0.1 : 0.22;
    const ll = UI.losLines[f]; ll.visible = !!UI.showLos && !k.losOpt.clear;
    if (ll.visible) setPts(ll, [a, b]);
  }
  // paketler
  const ds = UI.uavScale(E.uav.L.pos);
  for (const s of UI.dots) if (s.busy) {
    const p = Math.min(1, (E.t - s.t0) / s.dur), a = E.uav[s.src].pos, b = E.uav.L.pos;
    s.m.position.lerpVectors(a, b, s.lost ? Math.min(p, 0.55) : p);
    s.m.scale.setScalar(ds * (s.alert ? 1.4 : 0.7));
    if (s.lost && p > 0.55) { s.m.material.color.set(C3.GUVENLI); s.m.material.opacity = Math.max(0, 1 - (p - 0.55) / 0.45); }
    if (p >= 1 || E.t < s.t0) { s.busy = false; s.m.visible = false; }
  }
  const U = E.uav.F2, C = E.P.cam;
  const fwd = new THREE.Vector3(Math.cos(U.heading) * Math.cos(C.pitch), Math.sin(C.pitch), Math.sin(U.heading) * Math.cos(C.pitch));
  UI.cone.position.copy(U.pos); UI.cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), fwd);
  UI.jamDome.visible = UI.jamRing.visible = E.jammer.active;
  if (E.jammer.active) { const s = 40 + ((t * 220) % 600); UI.jamRing.scale.set(s, s, 1); UI.jamRing.material.opacity = 0.6 * (1 - s / 640); }
  // izler
  UI.tTrail += dtR;
  if (UI.tTrail > 0.25) {
    UI.tTrail = 0;
    const pts = Object.fromEntries(E.TEAM.map((id) => [id, E.uav[id].pos])); if (E.intruder) pts.X5 = E.intruder.pos;
    for (const id in UI.trail) {
      const T = UI.trail[id];
      if (pts[id]) { T.pts.push(pts[id].clone()); if (T.pts.length > 200) T.pts.shift(); } else if (id === 'X5') T.pts = [];
      T.l.visible = T.pts.length > 1;
      if (T.l.visible) setPts(T.l, T.pts);
    }
  }
  UI.tLabel += dtR;
  if (UI.tLabel > 1) { UI.tLabel = 0; for (const id of E.TEAM) drawLabel(UI.mesh[id].userData.label, E.uav[id].battery, id !== 'L' ? C3[E.links[id].state] : null); }
  UI.tUI += dtR;
  if (UI.tUI > 0.25) { UI.tUI = 0; UI.renderPanels(); }
  UI.scaleBar();
};

UI.scaleBar = function () {
  const d = UI.camera.position.distanceTo(UI.controls.target);
  const mpp = 2 * d * Math.tan(UI.camera.fov * Math.PI / 360) / (UI.vh || 1);
  const want = 100 * mpp, nice = [5, 10, 20, 50, 100, 200, 250, 500, 1000, 2000].find((x) => x >= want * 0.7) || 2000;
  $('#scale i').style.width = `${nice / mpp}px`; $('#scale b').textContent = `${nice} m`;
};

/* ---------- paket akışı şeritleri ---------- */
UI.drawLanes = function () {
  const cv = $('#lanes'), g = cv.getContext('2d'), dpr = UI.renderer.getPixelRatio();
  const W0 = cv.width / dpr, H0 = cv.height / dpr; if (!W0) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W0, H0);
  const span = 12, t1 = E.t, t0 = t1 - span, lx = 34, rw = W0 - lx - 6, rowH = (H0 - 14) / 3;
  const X = (t) => lx + (t - t0) / span * rw;
  const ink = CSSV('--mute'), faint = CSSV('--faint');
  g.font = '600 11px Sora, sans-serif'; g.textBaseline = 'middle';
  E.FOLLOWERS.forEach((f, i) => {
    const y = i * rowH, k = E.links[f];
    g.fillStyle = ink; g.fillText(f, 2, y + rowH / 2);
    for (let j = 0; j < k.history.length; j++) {
      const h = k.history[j], h1 = k.history[j + 1]; if (h.t < t0 - 0.5) continue;
      const xa = Math.max(lx, X(h.t)), xb = X(h1 ? h1.t : t1); if (xb <= xa) continue;
      g.fillStyle = C3[h.state]; g.globalAlpha = 0.14; g.fillRect(xa, y + 3, xb - xa, rowH - 6); g.globalAlpha = 1;
    }
  });
  const ev = E.events; let i = ev.length - 1;
  for (; i >= 0 && ev[i].tCreated > t0 - 1; i--) {
    const e = ev[i], row = E.FOLLOWERS.indexOf(e.src); if (row < 0 || e.tCreated < t0) continue;
    const x = X(e.tCreated), y = row * rowH;
    if (e.type !== 'telemetri') {
      g.fillStyle = C3.warn; g.beginPath(); g.moveTo(x, y + 2); g.lineTo(x + 6, y + rowH / 2); g.lineTo(x, y + rowH - 2); g.lineTo(x - 6, y + rowH / 2); g.closePath(); g.fill(); continue;
    }
    const ok = e.status === 'dogrulandi', pend = e.status === 'beklemede';
    g.fillStyle = pend ? faint : ok ? (e.channel === 'OPTIK' ? C3.OPTIK : C3.RF) : C3.GUVENLI;
    const hh = ok || pend ? rowH * 0.46 : rowH * 0.78;
    g.fillRect(x - 1.2, y + (rowH - hh) / 2, 2.4, hh);
  }
  g.fillStyle = faint; g.font = '10px "JetBrains Mono", monospace'; g.textBaseline = 'alphabetic';
  g.fillText('−12 s', lx, H0 - 1); g.textAlign = 'right'; g.fillText('şimdi', W0 - 6, H0 - 1); g.textAlign = 'left';
};

/* ---------- paneller ---------- */
UI.renderPanels = function () {
  $('#time').textContent = `T+ ${E.t.toFixed(1)} s`;
  $('#luxv').textContent = `${Math.round(E.luxNow()).toLocaleString('tr-TR')} lx`;
  const ll = $('#luxl'); ll.textContent = E.glare ? 'Parlama' : 'Ortam ışığı'; ll.title = E.glare ? 'Güneş parlaması' : ''; ll.style.color = E.glare ? 'var(--warn)' : '';
  $('#jamToggle').checked = E.jammer.active;
  // bağlantı kartları
  $('#links').innerHTML = E.FOLLOWERS.map((f) => {
    const k = E.links[f], F = k.feat || {}, n = k.n, sc = C3[k.state];
    const rfV = W.clamp((k.rfSnr + 5) / 45, 0, 1), rfC = ['var(--ok)', 'var(--warn)', 'var(--safe)'][k.health];
    const opV = W.clamp(k.optPdr, 0, 1), opC = k.optUsable ? 'var(--opt)' : 'var(--safe)';
    const los = k.losOpt.clear ? `${ICON.eye}temiz` : `${ICON.eyeoff}${k.losOpt.terrain ? 'arazi' : 'bina ×' + k.losOpt.buildings}`;
    const ver = n.sent ? (100 * n.ok / n.sent).toFixed(0) : '—';
    const strip = k.history.slice(-90).map((h) => `<i style="background:${C3[h.state]}"></i>`).join('');
    return `<div class="tile glass${UI.open.has(f) ? ' open' : ''}" data-f="${f}" style="--sc:${sc}">
      <div class="th"><b>${f}</b><span class="to">→ lider · ${fmt(k.dist, 0)} m</span><span class="pill">${E.land[f] && E.land[f].phase === 'yerde' ? 'İNDİ' : STATE_TR[k.state]}</span></div>
      ${UI.landLine(f)}
      <div class="meters">
        <div class="mt"><span><b class="lvl">RF${k.rfKaynak === 'model' ? '<i class="lvb rfb" title="RF sağlığına Gemstone\'daki model karar veriyor">MODEL</i>' : ''}</b><em class="num">${fmt(k.rfSnr, 0)} dB</em></span><div class="bar"><i style="--v:${rfV};--c:${rfC}"></i></div></div>
        <div class="mt"><span><b class="lvl">Optik${k.live ? '<i class="lvb">CANLI</i>' : ''}</b><em class="num">${fmt(k.optPdr * 100, 0)}%</em></span><div class="bar"><i style="--v:${opV};--c:${opC}"></i></div></div>
      </div>
      <div class="tf"><span title="Son paket yaşı">${ICON.clock}<b class="num">${fmt(F.aoi)} s</b></span><span title="Optik görüş hattı">${los}</span><span title="Doğrulanan telemetri">${ICON.check}<b class="num">${ver}%</b></span></div>
      <div class="strip">${strip}</div>
      <dl class="more num"><dt>RF sağlığı</dt><dd>${HEALTH_TR[k.health]} · ${k.rfKaynak === 'model' ? 'model (Gemstone)' : 'eşik kuralı'}</dd><dt>Kayıp (1 s)</dt><dd>${fmt((F.lossShort || 0) * 100, 0)} %</dd>
        <dt>Optik SNR</dt><dd>${k.losOpt.clear ? fmt(k.optSnr, 1) + ' dB' : '—'}</dd><dt>Doğrulanan</dt><dd>${n.ok} / ${n.sent}</dd>
        <dt>Son geçiş</dt><dd>${k.reason ? esc(k.reason) : '—'}</dd></dl></div>`;
  }).join('');
  // tespit
  const det = $('#detect'); det.textContent = E.detect.status;
  det.style.setProperty('--dc', E.detect.status.includes('ekip dışı') ? C3.GUVENLI : E.detect.targets.length ? C3.ok : 'var(--faint)');
  // uyarı zinciri
  const A = E.alerts[0], box = $('#alert');
  if (A && (A.status === 'beklemede' || E.t - A.tCreated < 14)) {
    const evs = E.events.filter((e) => e.pid === A.id), last = evs[evs.length - 1];
    const sent = !!last, ok = A.status === 'dogrulandi', bad = A.status === 'dogrulanamadi';
    const ch = last ? last.channel : null;
    box.innerHTML = `<div class="ah"><span class="ic">${ICON.warn}</span><div><b>Ekip dışı İHA görüldü</b><small class="num">${esc(A.id)} · kaynak: ${esc(A.source)}</small></div></div>
      <div class="chain">
        <div class="st3 on"><b>1 · Üretildi</b><span class="num">T+ ${A.tCreated.toFixed(2)} s</span></div>
        <div class="st3 ${sent ? 'on' : ''}"><b>2 · Gönderildi</b><span>${ch ? `<span class="ch" style="--c:${C3[ch]}">${STATE_TR[ch]}</span> · deneme ${last.attempt}` : '…'}</span></div>
        <div class="st3 ${ok || bad ? 'on' : ''} ${ok ? 'ok' : bad ? 'bad' : ''}"><b>3 · ${bad ? 'Doğrulanamadı' : 'Doğrulandı'}</b><span class="num">${ok ? '+' + ((A.tVer - A.tCreated) * 1000).toFixed(0) + ' ms' : bad ? '3 deneme' : 'bekleniyor'}</span></div>
      </div>`;
    box.classList.add('show');
  } else box.classList.remove('show');
  // geçiş bildirimleri
  if (E.logN < UI.toastSeen) UI.toastSeen = 0;
  const fresh = E.logN - UI.toastSeen;
  for (let j = Math.min(fresh, 3) - 1; j >= 0; j--) {
    const l = E.log[j], el = document.createElement('div');
    el.className = 'toast glass'; el.style.setProperty('--c', C3[l.to]);
    el.innerHTML = `<i></i><b>${l.f} → ${STATE_TR[l.to]}</b><em>${esc(l.why)}</em>`;
    $('#toasts').prepend(el); setTimeout(() => el.remove(), 5000);
    while ($('#toasts').children.length > 4) $('#toasts').lastChild.remove();
  }
  UI.toastSeen = E.logN;
  UI.renderLand();
  if ($('#drawer').classList.contains('open')) UI.renderTable();
};
/* ---------- güvenli iniş: kart satırı + kayıt paneli ---------- */
UI.landLine = function (f) {
  const S = E.land[f]; if (!S) return '';
  const u = E.uav[f], agl = Math.max(0, u.pos.y - W.H(u.pos.x, u.pos.z) - E.P.land.foot);
  const ek = S.phase === 'bekle' ? ` ${Math.max(0, E.P.land.hold - (E.t - S.t0)).toFixed(1)} s` : S.phase === 'yerde' ? ` · T+ ${S.tTouch.toFixed(1)} s` : ` · ${agl.toFixed(0)} m`;
  return `<div class="lnd ${S.phase}"><i></i><span>Güvenli iniş: ${PHASE_TR[S.phase]}${ek}</span></div>`;
};
UI.spark = function (S, w, h) {
  const xs = S.samples; if (xs.length < 2) return `<svg class="spk" viewBox="0 0 ${w} ${h}"></svg>`;
  const t0 = xs[0].t, t1 = Math.max(xs[xs.length - 1].t, t0 + 1), a0 = Math.max(S.startAgl, 1);
  const pts = xs.map((q) => `${((q.t - t0) / (t1 - t0) * (w - 2) + 1).toFixed(1)},${(h - 2 - q.agl / a0 * (h - 4)).toFixed(1)}`).join(' ');
  const c = S.tAbort ? 'var(--rf)' : S.tTouch ? 'var(--ok)' : 'var(--safe)';
  return `<svg class="spk" viewBox="0 0 ${w} ${h}" aria-label="irtifa"><line x1="1" y1="${h - 2}" x2="${w - 1}" y2="${h - 2}" stroke="var(--stroke)"/><polyline points="${pts}" fill="none" stroke="${c}" stroke-width="1.6" stroke-linejoin="round"/></svg>`;
};
UI.renderLand = function () {
  const box = $('#land'); if (!box) return;
  const son = {}; for (const S of E.landLog) son[S.f] = S;
  const rows = E.FOLLOWERS.filter((f) => son[f]).map((f) => son[f]);
  box.hidden = !rows.length || $('#drawer').classList.contains('open') || (UI.landHidden || 0) >= E.landLog.length;
  document.body.classList.toggle('landrep', !box.hidden);
  if (box.hidden) return;
  const durum = (S) => S.tAbort ? `<span class="ls ab">iptal · ${esc(S.abortWhy)}</span>`
    : S.tTouch && S.tKalk ? `<span class="ls ok">✓ indi</span> <span class="ls ab">→ kalktı T+ ${S.tKalk.toFixed(1)}</span>`
    : S.tTouch ? '<span class="ls ok">✓ yerde</span>' : `<span class="ls go">${PHASE_TR[S.phase] || ''}</span>`;
  box.querySelector('tbody').innerHTML = rows.map((S) => `<tr><td><b>${S.f}</b>${S.n > 1 ? `<small>#${S.n}</small>` : ''}</td><td>${durum(S)}</td>
    <td class="n">${S.tSafe.toFixed(1)}</td><td class="n">${S.tTouch ? S.tTouch.toFixed(1) : '—'}</td>
    <td class="n">${S.tTouch ? (S.tTouch - S.tSafe).toFixed(1) + ' s' : '—'}</td><td class="n">${S.startAgl.toFixed(0)} m</td>
    <td class="n">${S.vTouch ? S.vTouch.toFixed(1) + ' m/s' : '—'}</td><td class="n">${S.nearest === null ? '> 80' : S.nearest} m</td><td>${UI.spark(S, 96, 24)}</td></tr>`).join('');
  const can = E.FOLLOWERS.some((f) => E.land[f] && E.land[f].phase === 'yerde' && E.links[f].state !== 'GUVENLI');
  const yerde = E.FOLLOWERS.some((f) => E.land[f] && E.land[f].phase === 'yerde');
  const b = $('#b-takeoff'); b.disabled = !can; b.hidden = !yerde;
  b.title = can ? 'Bağlantısı dönen yerdeki takipçiler kalkıp formasyona katılır' : 'Kalkış için RF ya da optik bağlantı gerekli';
  $('#landNote').textContent = E.leaderHold ? 'Lider, takipçiler için konumunda bekliyor.' : '';
};
UI.landCsv = function () {
  const L = ['takipci,deneme,durum,guvenli_T_s,inis_basladi_T_s,yere_temas_T_s,iptal_T_s,kalkis_T_s,baslangic_irtifa_m,temas_hizi_m_s,en_yakin_bina_m,nokta_x,nokta_z'];
  for (const S of E.landLog) L.push([S.f, S.n, S.tAbort ? 'iptal' : S.tTouch ? 'yerde' : S.phase, S.tSafe.toFixed(2), S.tDesc ? S.tDesc.toFixed(2) : '',
    S.tTouch ? S.tTouch.toFixed(2) : '', S.tAbort ? S.tAbort.toFixed(2) : '', S.tKalk && S.tTouch ? S.tKalk.toFixed(2) : '', S.startAgl.toFixed(1), S.vTouch ? S.vTouch.toFixed(2) : '',
    S.nearest === null ? '' : S.nearest, S.spot.x.toFixed(1), S.spot.z.toFixed(1)].join(','));
  L.push('', 'takipci,deneme,T_s,irtifa_m');
  for (const S of E.landLog) for (const q of S.samples) L.push([S.f, S.n, q.t.toFixed(2), q.agl.toFixed(2)].join(','));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff' + L.join('\n')], { type: 'text/csv;charset=utf-8' }));
  a.download = `guvenli_inis_kaydi_T${E.t.toFixed(0)}.csv`; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
};
UI.renderTable = function () {
  const rows = E.events.slice(-14).reverse();
  $('#tbody').innerHTML = rows.map((e) => `<tr><td>${esc(e.pid || e.key)}${e.attempt > 1 ? ` #${e.attempt}` : ''}</td><td>${e.type === 'telemetri' ? 'telemetri' : 'uyarı'}</td>
    <td><span class="ch" style="--c:${C3[e.channel]}">${STATE_TR[e.channel]}</span></td>
    <td class="n">${fmt(e.tCreated)}</td><td class="n">${fmt(e.tSent, 3)}</td><td class="n">${fmt(e.tVer, 3)}</td><td><span class="s ${e.status}">${STATUS_TR[e.status]}</span></td></tr>`).join('');
};

/* ---------- başlat ---------- */
window.addEventListener('DOMContentLoaded', () => {
  const st = $('#boot');
  const steps = [
    ['Arazi', () => W.buildHeight()], ['Şehir planı', () => W.buildCity()], ['Arazi dokusu', () => W.buildTextures()],
    ['Yollar ve kaldırımlar', () => W.buildDecal()], ['Sahne, gölgeler ve sürü', () => { E.reset(); UI.init(); }],
  ];
  let i = 0;
  const run = () => {
    if (i >= steps.length) { st.classList.add('out'); setTimeout(() => st.remove(), 500); return; }
    $('#bootmsg').textContent = `${steps[i][0]}…`;
    setTimeout(() => { try { steps[i][1](); i++; run(); } catch (err) { $('#bootmsg').textContent = 'Hata: ' + err.message; console.error(err); } }, 30);
  };
  run();
});
/* =====================================================================
   canli.js — Gemstone'dan canlı optik kanal durumu
   Gemstone'da:  sudo python3 optik_canli.py --port ftdi --baud 115200 --http 8080
   Bu sayfa her 0,4 s'de  http://<gemstone-ip>:8080/durum  adresini okur.
   Dünya Gemstone'dan açılırsa (http://<gemstone-ip>:8080) kendiliğinden bağlanır.
   Model sonucu, seçilen takipçilerin optik kanalına uygulanır (canlıyken optiği yalnızca fotodiyot belirler):
     SAĞLIKLI ya da ZAYIF → optik var (tüm işaretler ulaşır), KOPUK ya da veri yok → optik yok. Rastgelelik yok:
     üç takipçi aynı anda ve yalnızca fotodiyota göre davranır.
   Gemstone'a ulaşılamazsa simülasyon kendi optik modeline döner.
   ===================================================================== */
const CANLI = {
  on: false, host: '', ok: false, last: 0, durum: null, p: {}, girdi: {}, zaman: '',
  hedef: 'ALL', hata: '', busy: false, prev: null, timer: null, fail: 0, hist: [], sonZaman: null, etkin: null,
};
const LV_TR = { HEALTHY: 'SAĞLIKLI', DEGRADED: 'ZAYIF', FAILED: 'KOPUK', 'VERI YOK': 'VERİ YOK', BEKLENIYOR: 'BEKLENİYOR' };
const LV_C = { HEALTHY: 'var(--ok)', DEGRADED: 'var(--warn)', FAILED: 'var(--safe)', 'VERI YOK': 'var(--safe)', BEKLENIYOR: 'var(--faint)' };
// Sürüye uygulanan optik: SAĞLIKLI ve ZAYIF "optik var" (ZAYIF'ta model SAĞLIKLI'yla %50-50 gidip geliyor,
// bu düzenekte ikisini ayıramıyor), KOPUK ve VERİ YOK "optik yok". KOPUK kararı fotodiyot kapanınca %90+ güvenle net.
const LV_PDR = { HEALTHY: 1, DEGRADED: 1, FAILED: 0, 'VERI YOK': 0 };   // belirlenimci: fotodiyot sinyal alıyorsa tüm işaretler ulaşır

CANLI.url = function () {
  let h = CANLI.host.trim().replace(/\/+$/, '');
  if (!/^https?:\/\//i.test(h)) h = 'http://' + h;
  if (!/:\d+$/.test(h.replace(/^https?:\/\//i, ''))) h += ':8080';
  return h + '/durum';
};
// art arda 3 okuma başarısızsa ya da 10 s yanıt yoksa bağlantı kopmuş sayılır (yavaş bilgisayarda tek gecikme kesmez)
CANLI.taze = () => CANLI.on && CANLI.ok && performance.now() - CANLI.last < 10000;
// bu takipçinin optik kanalına uygulanacak ulaşma oranı; null = simülasyon kendi modelini kullanır
// Sürüye uygulanan durum: KOPUK, son 3 raporun en az 2'si KOPUK ise uygulanır (tek saniyelik kesilme sürüyü
// düşürmez). KOPUK olmayan ilk rapor (SAĞLIKLI ya da ZAYIF) optiği hemen geri getirir. "VERI YOK" hemen uygulanır.
CANLI.filtre = function (h, d) {
  if (d === 'VERI YOK' || d === 'BEKLENIYOR') return d;
  if (d !== 'FAILED') return d;
  return h.slice(-3).filter((x) => x === 'FAILED' || x === 'VERI YOK').length >= 2 ? 'FAILED' : 'HEALTHY';
};
CANLI.optikVar = () => LV_PDR[CANLI.etkin] > 0.5;
CANLI.pdr = function (f) {
  if (!CANLI.taze()) return null;
  if (CANLI.hedef !== 'ALL' && CANLI.hedef !== f) return null;
  const q = LV_PDR[CANLI.etkin];
  return q === undefined ? null : q;
};

// motor kancası: E.tick her takipçi için E.channel'ı çağırır. Canlı bağlantı varken optik kanalı YALNIZCA
// fotodiyot belirler (tek fiziksel bağlantı, tüm takipçilere aynı); simülasyonun görüş hattı/menzil hesabı
// devre dışı kalır. Böylece fotodiyot "optik var" derken hiçbir takipçi kendi kendine kopmaz.
(function () {
  const ilk = E.channel;
  E.channel = function (f) {
    ilk(f);
    const k = E.links[f], q = CANLI.pdr(f);
    k.live = q !== null;
    if (k.live) k.optPer = 1 - q;
  };
})();

CANLI.oku = async function () {
  if (!CANLI.on || CANLI.busy) return;
  CANLI.busy = true;
  const ac = new AbortController(), to = setTimeout(() => ac.abort(), 4000);
  try {
    const r = await fetch(CANLI.url(), { signal: ac.signal, cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const j = await r.json();
    CANLI.ok = true; CANLI.last = performance.now(); CANLI.hata = ''; CANLI.fail = 0;
    CANLI.durum = j.durum; CANLI.p = j.olasiliklar || {}; CANLI.girdi = j.girdi || {}; CANLI.zaman = j.zaman || '';
    CANLI.ham = j.ham || null; CANLI.rxDenetim = j.rx_denetim || ''; CANLI.rx2 = j.rx_2s === undefined ? null : j.rx_2s;
    if (j.zaman !== CANLI.sonZaman) {             // yeni saniyelik rapor
      CANLI.sonZaman = j.zaman; CANLI.hist.push(j.durum);
      if (CANLI.hist.length > 3) CANLI.hist.shift();
    }
    CANLI.etkin = CANLI.filtre(CANLI.hist, CANLI.durum);
    // bildirim yalnızca sürüye uygulanan durum değişince (optik var ↔ optik yok)
    const var_ = LV_PDR[CANLI.etkin] === undefined ? null : CANLI.optikVar();
    if (var_ !== null && CANLI.prev !== null && var_ !== CANLI.prev) CANLI.toast();
    if (var_ !== null) CANLI.prev = var_;
  } catch (e) {
    CANLI.hata = e.name === 'AbortError' ? 'yanıt yok' : 'ulaşılamıyor';
    if (++CANLI.fail >= 3) CANLI.ok = false;
  } finally {
    clearTimeout(to); CANLI.busy = false; CANLI.ciz();
  }
};

CANLI.toast = function () {
  const box = document.querySelector('#toasts'); if (!box) return;
  const el = document.createElement('div');
  const v = CANLI.optikVar();
  el.className = 'toast glass'; el.style.setProperty('--c', v ? 'var(--ok)' : 'var(--safe)');
  el.innerHTML = `<i></i><b>Gemstone optik → ${v ? 'VAR' : 'YOK'}</b><em>${v ? 'fotodiyot sinyal alıyor' : 'son 3 raporun 2\'si KOPUK'}</em>`;
  box.prepend(el); setTimeout(() => el.remove(), 5000);
  while (box.children.length > 4) box.lastChild.remove();
};

CANLI.baglan = function (host) {
  CANLI.host = host; CANLI.on = !!host.trim(); CANLI.ok = false; CANLI.prev = null; CANLI.hata = ''; CANLI.fail = 0;
  CANLI.hist = []; CANLI.sonZaman = null; CANLI.etkin = null;
  try { localStorage.setItem('gemswarm.canli', CANLI.on ? host : ''); } catch (e) { /* depolama yoksa önemli değil */ }
  clearInterval(CANLI.timer);
  if (CANLI.on) { CANLI.timer = setInterval(CANLI.oku, 400); CANLI.oku(); }
  CANLI.ciz();
};
CANLI.kes = function () {
  CANLI.on = false; CANLI.ok = false; clearInterval(CANLI.timer);
  try { localStorage.setItem('gemswarm.canli', ''); } catch (e) { /* */ }
  CANLI.ciz();
};

CANLI.ciz = function () {
  const st = document.querySelector('#lvStat'), box = document.querySelector('#lvCard'), btn = document.querySelector('#lvBtn');
  if (!st) return;
  btn.textContent = CANLI.on ? 'Kes' : 'Bağlan';
  document.querySelector('#lvHost').disabled = CANLI.on;
  let renk = 'var(--faint)', yazi = 'bağlı değil';
  if (CANLI.on && CANLI.taze() && !CANLI.hata) { renk = 'var(--ok)'; yazi = `bağlı · ${CANLI.zaman}`; }
  else if (CANLI.on && CANLI.taze()) { renk = 'var(--warn)'; yazi = 'yanıt gecikiyor…'; }
  else if (CANLI.on && CANLI.hata) { renk = 'var(--safe)'; yazi = `Gemstone ${CANLI.hata}`; }
  else if (CANLI.on) { renk = 'var(--warn)'; yazi = 'bağlanıyor…'; }
  st.style.setProperty('--c', renk); st.querySelector('span').textContent = yazi;
  const acik = CANLI.on && CANLI.taze();
  document.body.classList.toggle('canli', acik);
  if (!acik) { box.hidden = true; return; }
  box.hidden = false;
  const d = CANLI.durum, p = CANLI.p;
  box.style.setProperty('--c', LV_C[d] || 'var(--faint)');
  box.querySelector('.lvd').textContent = LV_TR[d] || d;
  const bar = (k, ad, c) => `<div class="lvp"><span>${ad}</span><i style="--v:${p[k] || 0};--c:${c}"></i><em class="num">${Math.round((p[k] || 0) * 100)}%</em></div>`;
  box.querySelector('.lvps').innerHTML = p.HEALTHY === undefined ? '<div class="lvp"><span>STM32\'den veri gelmiyor</span></div>'
    : bar('HEALTHY', 'Sağlıklı', 'var(--ok)') + bar('DEGRADED', 'Zayıf', 'var(--warn)') + bar('FAILED', 'Kopuk', 'var(--safe)');
  const lux = CANLI.girdi.ambient_lux;
  const uyg = CANLI.etkin && LV_PDR[CANLI.etkin] !== undefined ? ` · sürüye: ${CANLI.optikVar() ? 'optik var' : 'optik yok'}` : '';
  // satır 1: ortam ışığı + alıcının çözdüğü paket sayısı; satır 2: paket sayacı modeli düzelttiyse nedeni, yoksa sürüye uygulanan
  const l1 = [lux === undefined ? null : `ortam ${Math.round(lux)} lx`, CANLI.rx2 === null ? null : `paket +${CANLI.rx2}/2 s`].filter(Boolean).join(' · ');
  const l2 = CANLI.rxDenetim ? `model ${LV_TR[CANLI.ham] || CANLI.ham} · ${CANLI.rxDenetim}` : uyg.replace(/^ · /, '');
  box.querySelector('.lvx').textContent = [l1, l2].filter(Boolean).join('\n');
  box.querySelector('.lvx').title = 'Optik model her saniye karar verir; alıcının paket sayacı (rx) çapraz denetler: paket gelmiyorsa KOPUK, paket akıyorsa optik var. Sürüye KOPUK, son 3 raporun 2\'sinde görülürse uygulanır.';
};

window.addEventListener('DOMContentLoaded', () => {
  const inp = document.querySelector('#lvHost'), btn = document.querySelector('#lvBtn'), sel = document.querySelector('#lvHedef');
  if (!inp) return;
  if (location.protocol === 'https:') document.querySelector('#lvNot').hidden = false;
  btn.addEventListener('click', () => (CANLI.on ? CANLI.kes() : CANLI.baglan(inp.value)));
  inp.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !CANLI.on) CANLI.baglan(inp.value); });
  sel.addEventListener('change', () => { CANLI.hedef = sel.value; CANLI.ciz(); });
  let kayitli = new URLSearchParams(location.search).get('canli') || '';
  if (!kayitli) { try { kayitli = localStorage.getItem('gemswarm.canli') || ''; } catch (e) { /* */ } }
  if (kayitli) { inp.value = kayitli; CANLI.baglan(kayitli); }
  else if (location.protocol === 'http:') {
    // dünya Gemstone'un kendisinden açıldıysa (optik_canli.py --http) aynı adrese kendiliğinden bağlan
    fetch('/durum', { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null))
      .then((j) => { if (j && 'durum' in j && !CANLI.on) { inp.value = location.host; CANLI.baglan(location.host); } })
      .catch(() => {});
  }
  setInterval(CANLI.ciz, 1000);
});
/* =====================================================================
   yolo.js — F2 kamerasında İHA tespiti Gemstone'da (YOLOv8n, ONNX)
   Canlı bağlantı açıkken F2 kamerasının 640×360 karesi JPEG olarak
   http://<gemstone-ip>:8080/tespit adresine gider; iha_yolov8n.onnx Gemstone'un
   işlemcisinde çalışır, kutular geri döner. Kutular ekip üyelerinin (telemetriden
   bilinen) görüntüdeki yerleriyle eşleştirilir; eşleşmeyen İHA art arda iki karede
   görülürse "Ekip dışı İHA görüldü" uyarısı YOLO sonucuyla üretilir.
   Bağlantı yoksa simülasyonun geometrik tespiti kullanılır.
   ===================================================================== */
const YOLO = {
  on: true, busy: false, want: false, last: 0, err: '', res: null, sent: 0, ok: 0,
  persist: 0, lastAlert: -1e9, cihaz: '', W: 640, H: 360, conf: 0.2, gecmis: [],
};
YOLO.canvas = document.createElement('canvas'); YOLO.canvas.width = YOLO.W; YOLO.canvas.height = YOLO.H;
YOLO.cam = new THREE.PerspectiveCamera(40, YOLO.W / YOLO.H, 0.5, 9000);
YOLO.aktif = () => YOLO.on && typeof CANLI !== 'undefined' && CANLI.taze();
YOLO.url = () => CANLI.url().replace(/\/durum$/, '/tespit') + '?conf=' + YOLO.conf;   // 0,2: modelin doğrulamada seçilen eşiği

// F2 kamerasını 640×360 olarak çiz, karede ekip üyelerinin nerede olması gerektiğini kaydet
YOLO.grab = function () {
  const U = E.uav.F2, C = E.P.cam, r = UI.renderer, cam = YOLO.cam, dpr = r.getPixelRatio();
  const fwd = new THREE.Vector3(Math.cos(U.heading) * Math.cos(C.pitch), Math.sin(C.pitch), Math.sin(U.heading) * Math.cos(C.pitch));
  cam.fov = 2 * Math.atan(Math.tan(C.halfFov) / cam.aspect) * 180 / Math.PI; cam.updateProjectionMatrix();
  cam.position.copy(U.pos).add(new THREE.Vector3(0, -0.5, 0)); cam.position.y = Math.max(cam.position.y, W.H(U.pos.x, U.pos.z) + 2);
  cam.lookAt(cam.position.clone().add(fwd)); cam.updateMatrixWorld();
  const hidden = [];
  UI.scene.traverse((o) => { if (o.userData.hud && o.visible) { o.visible = false; hidden.push(o); } });
  const sc = {}; for (const k in UI.mesh) { sc[k] = UI.mesh[k].scale.x; UI.mesh[k].scale.setScalar(1); }
  UI.mesh.F2.visible = false;
  const w = YOLO.W / dpr, h = YOLO.H / dpr;
  r.setScissorTest(true); r.setScissor(0, 0, w, h); r.setViewport(0, 0, w, h);
  r.render(UI.scene, cam);
  const src = r.domElement;
  YOLO.canvas.getContext('2d').drawImage(src, 0, src.height - YOLO.H, YOLO.W, YOLO.H, 0, 0, YOLO.W, YOLO.H);
  for (const o of hidden) o.visible = true; for (const k in UI.mesh) UI.mesh[k].scale.setScalar(sc[k]);
  UI.mesh.F2.visible = true; UI.mesh.X5.visible = !!E.intruder;
  r.setScissorTest(false);
  // sürü yalnızca kendi üyelerinin konumunu bilir (telemetri); yabancının yerini bilmez
  const ekip = [];
  for (const id of E.TEAM) {
    if (id === 'F2') continue;
    const p = E.uav[id].pos.clone().project(cam);
    if (p.z > 1 || Math.abs(p.x) > 1.1 || Math.abs(p.y) > 1.1) continue;
    ekip.push({ id, u: (p.x + 1) / 2 * YOLO.W, v: (1 - p.y) / 2 * YOLO.H, d: E.uav[id].pos.distanceTo(U.pos) });
  }
  return ekip;
};

YOLO.gonder = function (ekip) {
  YOLO.busy = true; YOLO.sent++;
  const t0 = performance.now(), tSim = E.t;
  YOLO.canvas.toBlob(async (blob) => {
    const ac = new AbortController(), to = setTimeout(() => ac.abort(), 8000);
    try {
      const r = await fetch(YOLO.url(), { method: 'POST', body: blob, headers: { 'Content-Type': 'image/jpeg' }, signal: ac.signal });
      if (r.status === 404 || r.status === 501) throw new Error('eski');
      const j = await r.json();
      if (!r.ok) throw new Error(j.hata || ('HTTP ' + r.status));
      YOLO.ok++; YOLO.err = ''; YOLO.cihaz = j.cihaz || '';
      YOLO.isle(j, ekip, performance.now() - t0, tSim);
    } catch (e) {
      YOLO.err = e.message === 'eski' || e.name === 'TypeError' ? "Gemstone'daki optik_canli.py eski olabilir" : e.name === 'AbortError' ? 'yanıt gelmedi' : e.message;
      YOLO.res = null; YOLO.last = performance.now() + 2000;      // hata olunca 2 s bekle
    } finally {
      clearTimeout(to); YOLO.busy = false;
    }
  }, 'image/jpeg', 0.92);
};

// YOLO kutularını ekip üyeleriyle eşleştir; eşleşmeyen = ekip dışı aday
YOLO.isle = function (j, ekip, rtt, tSim) {
  const kalan = ekip.slice(), kutular = [];
  for (const k of j.kutular) {
    const [x0, y0, x1, y1, s] = k, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, bw = x1 - x0, bh = y1 - y0;
    let en = null;
    for (const m of kalan) {
      const d = Math.hypot(m.u - cx, m.v - cy);
      if (d < Math.max(14, 1.5 * Math.max(bw, bh)) && (!en || d < en.d)) en = { m, d };
    }
    if (en) kalan.splice(kalan.indexOf(en.m), 1);
    kutular.push({ x0, y0, x1, y1, s, ekip: en ? en.m.id : null });
  }
  // ekip dışı aday: son 3 karenin en az 2'sinde aynı yerde (150 px) görülmeli ve bunlardan biri en az 0,4 güvenli olmalı.
  // Sanal dünyada ölçüldü: doğru tespitlerin çoğu 0,4 üstü, yanlış kutuların çoğu 0,3 altı.
  const aday = kutular.filter((b) => !b.ekip);
  for (const b of aday) {
    const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    const es = YOLO.gecmis.map((kare) => kare.filter((q) => Math.hypot(q.x - cx, q.y - cy) < 150)).filter((l) => l.length);
    const enIyi = Math.max(b.s, ...es.flat().map((q) => q.s));
    b.dogru = es.length >= 1 && enIyi >= 0.4;
  }
  YOLO.gecmis.push(aday.map((b) => ({ x: (b.x0 + b.x1) / 2, y: (b.y0 + b.y1) / 2, s: b.s })));
  if (YOLO.gecmis.length > 2) YOLO.gecmis.shift();          // şimdiki kareyle birlikte son 3 kare
  if (YOLO.res && YOLO.res.kutular.length) YOLO.resPrev = YOLO.res;
  YOLO.res = { kutular, ms: j.ms, rtt, kare: j.kare, t: performance.now() };
  YOLO.last = performance.now();
  const yabanci = aday.filter((b) => b.dogru);
  YOLO.persist = yabanci.length ? YOLO.persist + 1 : 0;
  const ekipler = kutular.filter((b) => b.ekip).map((b) => b.ekip);
  E.detect.status = yabanci.length
    ? `YOLO: ekip dışı İHA (%${Math.round(yabanci[0].s * 100)})${ekipler.length ? ' · ekip: ' + ekipler.join(', ') : ''}`
    : aday.length ? 'YOLO: aday İHA — bir kare daha bekleniyor'
    : ekipler.length ? `YOLO: ekip İHA'sı (${ekipler.join(', ')}) — uyarı yok` : 'YOLO: kadrajda İHA yok';
  // art arda iki karede aynı yerde görülen yabancı → uyarı (tek karelik yanlış alarmı süzer); 20 s içinde tekrar yok
  if (YOLO.persist >= 1 && E.t - YOLO.lastAlert > 20) {
    YOLO.lastAlert = E.t;
    if (E.intruder) E.intruder.alerted = true;
    E.sendAlert('YOLO · Gemstone');
  }
};

YOLO.ciz = function () {
  const tag = document.querySelector('#yoloTag'), box = document.querySelector('#pipboxes');
  if (!tag) return;
  const a = YOLO.aktif();
  E.extDetect = a && !YOLO.err;
  if (!a) { tag.className = 'ytag sim'; tag.textContent = 'tespit: simülasyon'; return; }
  if (YOLO.err) { tag.className = 'ytag err'; tag.textContent = 'YOLO: ' + YOLO.err; return; }
  if (!YOLO.res) { tag.className = 'ytag'; tag.textContent = 'YOLO · Gemstone · ilk kare…'; return; }
  tag.className = 'ytag on';
  const [ad, isl] = (YOLO.cihaz || 'Gemstone').split(' · ');
  tag.textContent = `YOLO · ${ad}${isl ? ' ' + isl.replace(' CPU', '') : ''} · ${Math.round(YOLO.res.ms)} ms`;
  tag.title = `iha_yolov8n.onnx · ${YOLO.cihaz} · kare ${YOLO.res.kare} · gidiş-dönüş ${Math.round(YOLO.res.rtt)} ms`;
  if (E.land.F2 && E.land.F2.phase === 'yerde') return;
  const pw = UI.pipW, ph = UI.pipH, fx = pw / YOLO.W, fy = ph / YOLO.H, now = performance.now();
  // son karede kutu yoksa bir önceki sonucun kutusu 2,5 s soluk kalır (1 kare/s'de titremesin)
  let R = YOLO.res, soluk = false;
  if (!R.kutular.length && YOLO.resPrev && now - YOLO.resPrev.t < 2500) { R = YOLO.resPrev; soluk = true; }
  box.innerHTML = now - R.t > 4000 ? '' : R.kutular.map((b) => {
    const c = b.ekip ? C3.ok : b.dogru ? C3.GUVENLI : C3.warn, pad = 4;
    const x = b.x0 * fx - pad, y = b.y0 * fy - pad, w = Math.max(14, (b.x1 - b.x0) * fx + 2 * pad), h = Math.max(14, (b.y1 - b.y0) * fy + 2 * pad);
    return `<i style="left:${x}px;top:${y}px;width:${w}px;height:${h}px;border-color:${c};color:${c};opacity:${soluk ? 0.45 : 1}"><b style="background:${c};color:#0c0f14">İHA %${Math.round(b.s * 100)} · ${b.ekip ? 'ekip ' + b.ekip : b.dogru ? 'EKİP DIŞI' : 'aday'}</b></i>`;
  }).join('');
};

// çizim döngüsüne kanca: kamera kutusu çizildikten sonra YOLO kutularını koy, sırası gelince kare yakala
(function () {
  const ilk = UI.renderPip;
  UI.renderPip = function () {
    ilk();
    if (YOLO.aktif() && !YOLO.busy && performance.now() - YOLO.last > 250 && !(E.land.F2 && E.land.F2.phase === 'yerde')) YOLO.gonder(YOLO.grab());
    if (E.extDetect) YOLO.ciz();
  };
})();

window.addEventListener('DOMContentLoaded', () => {
  const sw = document.querySelector('#yoloToggle');
  if (sw) sw.addEventListener('change', () => { YOLO.on = sw.checked; YOLO.res = null; YOLO.err = ''; YOLO.ciz(); });
  setInterval(YOLO.ciz, 500);
});
/* =====================================================================
   rfmodel.js — RF bağlantı sağlığı Gemstone'daki modelde (modeller/rf_baglanti/model.onnx)
   Her karar anında (0,5 s) üç takipçinin 9 RF özniteliği (E.rfFeat9, features.py ile birebir)
   http://<gemstone-ip>:8080/rf adresine gider; model sağlıklı / bozulmuş / kullanılamaz döndürür.
   Kanal seçimi bu kararı bir sonraki karar anında kullanır (yanıt ~10–30 ms, karar aralığı 500 ms).
   Gemstone yanıt vermezse simülasyonun eşik kuralına dönülür.
   ===================================================================== */
const RFM = { on: true, busy: false, sonuc: {}, err: '', ms: null, karar: 0, cihaz: '', retry: 0 };
RFM.aktif = () => RFM.on && typeof CANLI !== 'undefined' && CANLI.taze();
RFM.url = () => CANLI.url().replace(/\/durum$/, '/rf');

E.rfModel = function (f) {
  if (!RFM.aktif() || RFM.err) return null;
  const s = RFM.sonuc[f];
  return s && performance.now() - s.t < 2500 ? s.label : null;
};

E.onDecide = function () {
  if (!RFM.aktif() || RFM.busy || performance.now() < RFM.retry) return;
  const ids = E.FOLLOWERS.filter((f) => E.links[f].x9);
  if (!ids.length) return;
  RFM.busy = true;
  const govde = JSON.stringify({ id: ids, x: ids.map((f) => E.links[f].x9.map((v) => +v.toFixed(6))) });
  const ac = new AbortController(), to = setTimeout(() => ac.abort(), 3000);
  fetch(RFM.url(), { method: 'POST', body: govde, headers: { 'Content-Type': 'application/json' }, signal: ac.signal })
    .then(async (r) => {
      if (r.status === 404 || r.status === 501) throw new Error('eski');
      const j = await r.json();
      if (!r.ok) throw new Error(j.hata || 'HTTP ' + r.status);
      const now = performance.now();
      ids.forEach((f, i) => { RFM.sonuc[f] = { label: j.label[i], p: j.p[i], t: now }; });
      RFM.ms = j.ms; RFM.karar = j.karar; RFM.cihaz = j.cihaz || ''; RFM.err = '';
    })
    .catch((e) => {
      RFM.err = e.message === 'eski' || e.name === 'TypeError' ? "Gemstone'daki optik_canli.py eski olabilir" : e.name === 'AbortError' ? 'yanıt gelmedi' : e.message;
      RFM.retry = performance.now() + 3000;
    })
    .finally(() => { clearTimeout(to); RFM.busy = false; });
};

// sol paneldeki "Gemstone'da çalışan modeller" listesi
RFM.liste = function () {
  const box = document.querySelector('#lvModels'); if (!box) return;
  const bagli = typeof CANLI !== 'undefined' && CANLI.on && CANLI.taze();
  box.hidden = !bagli;
  if (!bagli) return;
  const set = (m, durum, yazi) => {
    const el = box.querySelector(`[data-m="${m}"]`); if (!el) return;
    el.className = 'lvmi ' + durum; el.querySelector('em').textContent = yazi;
  };
  const vy = CANLI.durum === 'VERI YOK';
  set('opt', vy ? 'err' : 'ok', vy ? 'STM32 verisi yok' : (LV_TR[CANLI.durum] || '').toLocaleLowerCase('tr-TR'));
  const rfTaze = Object.values(RFM.sonuc).some((s) => performance.now() - s.t < 2500);
  set('rf', !RFM.on ? 'off' : RFM.err ? 'err' : rfTaze ? 'ok' : 'off', !RFM.on ? 'kapalı' : RFM.err ? RFM.err : rfTaze ? `${RFM.ms} ms` : 'bekleniyor');
  const yOk = typeof YOLO !== 'undefined' && YOLO.res && !YOLO.err;
  set('yolo', typeof YOLO === 'undefined' || !YOLO.on ? 'off' : YOLO.err ? 'err' : yOk ? 'ok' : 'off',
    typeof YOLO === 'undefined' || !YOLO.on ? 'kapalı' : YOLO.err ? YOLO.err : yOk ? `${Math.round(YOLO.res.ms)} ms/kare` : 'ilk kare…');
};

window.addEventListener('DOMContentLoaded', () => {
  const sw = document.querySelector('#rfToggle');
  if (sw) sw.addEventListener('change', () => { RFM.on = sw.checked; RFM.sonuc = {}; RFM.err = ''; RFM.liste(); });
  setInterval(RFM.liste, 500);
});
