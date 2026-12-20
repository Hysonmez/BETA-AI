/* GEM SWARM — tespit veri üreticisi (sayfaya sonradan eklenir; yayındaki demoyu değiştirmez) */
window.GEN = (function () {
  const G = {};
  G.init = function () {
    UI.paused = true; UI.loop = function () {};                 // demo döngüsünü durdur
    UI.scene.traverse((o) => { if (o.userData && o.userData.hud) o.visible = false; });
    for (const k in UI.mesh) UI.mesh[k].visible = false;
    for (const k in UI.anchor) { UI.anchor[k].line.visible = UI.anchor[k].ring.visible = UI.anchor[k].dot.visible = false; }
    UI.cone.visible = false; UI.jam.visible = true;
    const C = E.P.cam;
    G.W = 640; G.H = 360; G.halfH = C.halfFov; G.halfV = Math.atan(Math.tan(C.halfFov) / (G.W / G.H));
    G.cam = new THREE.PerspectiveCamera(2 * G.halfV * 180 / Math.PI, G.W / G.H, 0.3, 9000);
    G.cv = document.createElement('canvas'); G.cv.width = G.W; G.cv.height = G.H; G.ctx = G.cv.getContext('2d');
    G.fpv = DR.fpv('#fb7185', W.envMap, true); G.fpv.scale.setScalar(1.5);
    G.quad = DR.quad('#22d3ee', W.envMap, false);
    G.quad2 = DR.quad('#f59e0b', W.envMap, false);
    for (const o of [G.fpv, G.quad, G.quad2]) { o.rotation.order = 'YXZ'; o.visible = false; UI.scene.add(o); }
    UI.renderer.setPixelRatio(1); UI.renderer.setSize(1000, 600, false);
    UI.renderer.shadowMap.needsUpdate = true;
    return { halfH: G.halfH, halfV: G.halfV };
  };
  function place(obj, rnd, dmin, dmax, camPos, fwd, right, up, minPx, spanPx) {
    for (let k = 0; k < 10; k++) {
      const d = dmin + (dmax - dmin) * rnd();
      const ax = (rnd() * 2 - 1) * 0.92 * G.halfH, ay = (rnd() * 2 - 1) * 0.92 * G.halfV;
      const dir = fwd.clone().addScaledVector(right, Math.tan(ax)).addScaledVector(up, Math.tan(ay)).normalize();
      const p = camPos.clone().addScaledVector(dir, d);
      if (p.y < W.H(p.x, p.z) + 3 || p.y < W.roofAt(p.x, p.z, 2) + 2) continue;
      if (!W.los(camPos, p, 0).clear) continue;
      obj.position.copy(p); obj.rotation.set((rnd() - 0.5) * 0.5, rnd() * 6.283, (rnd() - 0.5) * 0.5);
      for (const pr of obj.userData.props) pr.hub.rotation.y = rnd() * 6.283;
      obj.visible = true; obj.updateMatrixWorld(true);
      return d;
    }
    obj.visible = false; return null;
  }
  function bbox(obj) {
    // gövde noktalarından sıkı kutu (pervane bulanıklık diskleri hariç)
    const pts = [], v = new THREE.Vector3();
    obj.traverse((m) => {
      if (!m.isMesh || (m.material && m.material.transparent)) return;
      const pa = m.geometry.attributes.position, step = Math.max(1, Math.floor(pa.count / 400));
      for (let i = 0; i < pa.count; i += step) pts.push(v.fromBufferAttribute(pa, i).applyMatrix4(m.matrixWorld).clone());
    });
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, behind = false;
    for (const p of pts) { const q = p.project(G.cam); if (q.z > 1) behind = true; const u = (q.x + 1) / 2 * G.W, v = (1 - q.y) / 2 * G.H; x0 = Math.min(x0, u); x1 = Math.max(x1, u); y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
    if (behind) return null;
    const cx0 = Math.max(0, x0), cy0 = Math.max(0, y0), cx1 = Math.min(G.W, x1), cy1 = Math.min(G.H, y1);
    if (cx1 - cx0 < 1 || cy1 - cy0 < 1) return null;
    const inside = ((cx1 - cx0) * (cy1 - cy0)) / ((x1 - x0) * (y1 - y0));
    return { x0: cx0, y0: cy0, x1: cx1, y1: cy1, w: cx1 - cx0, h: cy1 - cy0, inside };
  }
  /* region: koşu merkezi (x,z); seed: kare tohumu */
  G.frame = function (rx, rz, seed) {
    const rnd = W.rng(seed);
    // kamera pozu
    let x, z, y;
    for (let k = 0; k < 20; k++) {
      const a = rnd() * 6.283, r = Math.sqrt(rnd()) * 260; x = rx + Math.cos(a) * r; z = rz + Math.sin(a) * r;
      y = Math.max(W.H(x, z) + 60 + rnd() * 80, W.roofAt(x, z, 25) + 25);
      break;
    }
    const heading = rnd() * 6.283, pitch = (rnd() < 0.18 ? (-3 + rnd() * 9) : -(4 + rnd() * 18)) * Math.PI / 180;   // %18 ufuk/gökyüzü
    const fwd = new THREE.Vector3(Math.cos(heading) * Math.cos(pitch), Math.sin(pitch), Math.sin(heading) * Math.cos(pitch));
    const camPos = new THREE.Vector3(x, y, z);
    G.cam.position.copy(camPos); G.cam.lookAt(camPos.clone().add(fwd)); G.cam.updateMatrixWorld(true);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(G.cam.quaternion), up = new THREE.Vector3(0, 1, 0).applyQuaternion(G.cam.quaternion);
    // hedefler
    const objs = [];
    G.fpv.visible = G.quad.visible = G.quad2.visible = false;
    if (rnd() < 0.6) { const u = rnd(); const [a, b] = u < 0.5 ? [12, 65] : u < 0.85 ? [65, 115] : [115, 160]; if (place(G.fpv, rnd, a, b, camPos, fwd, right, up) !== null) objs.push(['fpv', G.fpv]); }
    if (rnd() < 0.35) { const q = rnd() < 0.5 ? G.quad : G.quad2; if (place(q, rnd, 30, 380, camPos, fwd, right, up) !== null) objs.push(['quad', q]); }
    const labels = [];
    for (const [kind, o] of objs) {
      const bb = bbox(o);
      if (!bb || Math.max(bb.w, bb.h) < 4 || bb.inside < 0.5) { o.visible = false; continue; }   // görünmeyecek kadar küçük: kareden çıkar
      labels.push({ kind, cx: (bb.x0 + bb.x1) / 2 / G.W, cy: (bb.y0 + bb.y1) / 2 / G.H, w: bb.w / G.W, h: bb.h / G.H, px: Math.max(bb.w, bb.h), d: o.position.distanceTo(camPos) });
    }
    // ışık/pozlama çeşitliliği + araçlar
    UI.renderer.toneMappingExposure = 0.68 * (0.82 + rnd() * 0.36);
    UI.updateCars(rnd() * 40);
    const r = UI.renderer, src = r.domElement;
    r.setScissorTest(true); r.setScissor(0, 0, G.W, G.H); r.setViewport(0, 0, G.W, G.H);
    r.render(UI.scene, G.cam);
    G.ctx.drawImage(src, 0, src.height - G.H, G.W, G.H, 0, 0, G.W, G.H);
    return { img: G.cv.toDataURL('image/jpeg', 0.92), labels, cam: [x, y, z, heading, pitch] };
  };
  return G;
})();
