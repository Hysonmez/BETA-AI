import collections
import csv
import io
import json
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import cv2

from tracker import compute_sector, get_risk_tier, resolve_class_name


DASHBOARD_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ErgeneCore · AM67A FOD Mission Control</title>
<style>
:root{
  --bg:#060a11;
  --panel:#0d1422;
  --panel2:#111b2e;
  --border:#1e2d47;
  --text:#e6edf7;
  --muted:#8fa3bf;
  --blue:#38bdf8;
  --cyan:#22d3ee;
  --green:#22c55e;
  --amber:#f59e0b;
  --red:#ef4444;
}
*{box-sizing:border-box;}
body{margin:0;padding:12px 16px 24px;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);}
.topbar{max-width:1480px;margin:0 auto 12px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px 14px;}
.brand{display:flex;align-items:center;gap:10px;}
.brand-dot{width:10px;height:10px;border-radius:50%;background:var(--cyan);box-shadow:0 0 10px var(--cyan);}
.brand h1{margin:0;font-size:16px;letter-spacing:0.4px;font-weight:700;}
.brand small{display:block;font-size:11px;color:var(--muted);}
.top-badges{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}
.pill{font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;letter-spacing:0.4px;border:1px solid var(--border);background:var(--panel2);color:var(--muted);}
.pill-ok{background:rgba(22,163,74,.18);border-color:rgba(34,197,94,.45);color:#86efac;}
.pill-err{background:rgba(220,38,38,.2);border-color:rgba(239,68,68,.5);color:#fca5a5;}
.pill-rec{background:rgba(220,38,38,.25);border-color:var(--red);color:#fecaca;animation:pulse 1s infinite;}
@keyframes pulse{0%,100%{opacity:1;}50%{opacity:.45;}}
.btn{cursor:pointer;border:1px solid var(--border);background:var(--panel2);color:var(--text);padding:7px 11px;border-radius:8px;font-size:12px;font-weight:600;display:inline-flex;align-items:center;gap:6px;transition:all .15s;}
.btn:hover{border-color:var(--blue);background:#16233a;}
.btn:active{transform:scale(.98);}
.btn-primary{background:rgba(56,189,248,.16);border-color:rgba(56,189,248,.5);color:#bae6fd;}
.btn-primary:hover{background:rgba(56,189,248,.26);}
.btn-danger{background:rgba(239,68,68,.18);border-color:rgba(239,68,68,.55);color:#fecaca;}
.btn-danger:hover{background:rgba(239,68,68,.3);}
.btn-success{background:rgba(34,197,94,.16);border-color:rgba(34,197,94,.5);color:#bbf7d0;}
.btn-sm{padding:5px 9px;font-size:11px;}
.wrap{max-width:1480px;margin:0 auto;display:grid;grid-template-columns:1.68fr 1fr;gap:14px;align-items:start;}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:13px;margin-bottom:14px;}
.video-wrap{position:relative;border-radius:10px;overflow:hidden;background:#000;border:1px solid #192438;}
.video-wrap img{width:100%;display:block;min-height:240px;object-fit:contain;}
.rec-badge{position:absolute;top:10px;left:10px;background:rgba(185,28,28,.9);color:#fff;font-size:11px;font-weight:700;padding:4px 9px;border-radius:6px;display:none;align-items:center;gap:6px;font-variant-numeric:tabular-nums;}
.rec-badge.on{display:inline-flex;}
.rec-dot{width:8px;height:8px;border-radius:50%;background:#fff;animation:pulse .9s infinite;}
.cal-overlay{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);background:rgba(15,23,42,.92);border:1px solid var(--cyan);color:#cffafe;padding:7px 14px;border-radius:999px;font-size:12px;font-weight:700;display:none;}
.cal-overlay.on{display:block;}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:11px;padding-top:11px;border-top:1px solid var(--border);}
.ctrl-group{display:inline-flex;align-items:center;gap:7px;background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:5px 10px;font-size:12px;color:var(--muted);}
.ctrl-group input[type=range]{width:92px;accent-color:var(--blue);}
.ctrl-group b{color:var(--text);font-variant-numeric:tabular-nums;min-width:34px;text-align:right;}
.switch{display:inline-flex;align-items:center;gap:6px;cursor:pointer;user-select:none;}
.switch input{accent-color:var(--cyan);width:14px;height:14px;cursor:pointer;}
.banner{padding:13px 16px;border-radius:10px;font-weight:800;font-size:16px;letter-spacing:0.5px;margin-bottom:12px;text-align:center;border:1px solid transparent;}
.CLEAR{background:rgba(22,163,74,.18);border-color:rgba(34,197,94,.45);color:#bbf7d0;}
.CAUTION_HIGH{background:rgba(217,119,6,.22);border-color:rgba(245,158,11,.55);color:#fde68a;}
.CLOSED_CRITICAL{background:rgba(220,38,38,.26);border-color:rgba(239,68,68,.7);color:#fecaca;box-shadow:0 0 18px rgba(239,68,68,.22);}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:12px;}
.stat{background:var(--panel2);border:1px solid var(--border);padding:8px 8px;border-radius:9px;text-align:center;}
.stat span{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:0.4px;display:block;}
.stat b{display:block;font-size:15px;color:var(--blue);margin-top:3px;font-variant-numeric:tabular-nums;}
.stat small{display:block;font-size:10px;color:var(--muted);margin-top:2px;font-variant-numeric:tabular-nums;}
h3{margin:10px 0 8px;font-size:12px;color:#93c5fd;text-transform:uppercase;letter-spacing:0.6px;display:flex;align-items:center;justify-content:space-between;gap:8px;}
.sector-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:12px;padding:8px;border-radius:9px;background:#080d17;border:1px dashed #23324d;}
.sector-cell{background:var(--panel2);border:1px solid var(--border);border-radius:7px;padding:9px 4px;text-align:center;font-size:11px;color:var(--muted);transition:all .15s;}
.sector-cell.s-CRITICAL{background:rgba(185,28,28,.45);border-color:#f87171;color:#fee2e2;font-weight:700;}
.sector-cell.s-HIGH{background:rgba(180,83,9,.45);border-color:#fb923c;color:#ffedd5;font-weight:700;}
.sector-cell.s-MODERATE{background:rgba(161,98,7,.42);border-color:#facc15;color:#fef9c3;font-weight:700;}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums;}
th,td{padding:6px 6px;border-bottom:1px solid #1a253a;text-align:left;}
th{font-size:11px;color:var(--muted);font-weight:600;}
.empty-row{color:var(--muted);text-align:center;font-style:italic;padding:14px 6px;}
.badge{display:inline-block;padding:2px 6px;border-radius:5px;font-size:10px;font-weight:700;}
.b-CRITICAL{background:rgba(239,68,68,.2);color:#fca5a5;border:1px solid rgba(239,68,68,.45);}
.b-HIGH{background:rgba(249,115,22,.2);color:#fdba74;border:1px solid rgba(249,115,22,.45);}
.b-MODERATE{background:rgba(234,179,8,.18);color:#fde047;border:1px solid rgba(234,179,8,.4);}
.b-INFO{background:rgba(56,189,248,.18);color:#7dd3fc;border:1px solid rgba(56,189,248,.4);}
.shake-WARN{color:#f87171!important;}
.tabs{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;flex-wrap:wrap;}
.tab-btns{display:flex;gap:6px;}
.tab-btn{cursor:pointer;background:var(--panel2);border:1px solid var(--border);color:var(--muted);padding:5px 10px;border-radius:7px;font-size:12px;font-weight:600;}
.tab-btn.active{background:rgba(56,189,248,.18);border-color:var(--blue);color:#e0f2fe;}
.snap-btn{cursor:pointer;color:var(--blue);background:none;border:none;padding:0;font-size:12px;font-weight:600;text-decoration:underline;}
.toast{position:fixed;bottom:18px;right:18px;background:#0f172a;border:1px solid var(--cyan);color:#e0f2fe;padding:9px 14px;border-radius:9px;font-size:12px;font-weight:600;display:none;z-index:99;box-shadow:0 8px 24px rgba(0,0,0,.45);}
.modal{position:fixed;inset:0;background:rgba(2,6,14,.84);display:none;align-items:center;justify-content:center;padding:18px;z-index:100;}
.modal.open{display:flex;}
.modal-box{background:var(--panel);border:1px solid var(--border);border-radius:12px;max-width:960px;width:100%;padding:12px;}
.modal-hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;font-size:13px;font-weight:700;}
.modal-box img{width:100%;max-height:74vh;object-fit:contain;border-radius:8px;background:#000;}
@media(max-width:1024px){.wrap{grid-template-columns:1fr;}.stats{grid-template-columns:repeat(2,1fr);}}
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <div class="brand-dot"></div>
    <div>
      <h1>ErgeneCore · AM67A FOD Mission Control</h1>
      <small>T3 Gemstone O1 · Dual C7x+MMA 4 TOPS · YOLOX-s-lite INT8</small>
    </div>
  </div>
  <div class="top-badges">
    <span id="res-pill" class="pill">Kamera: -</span>
    <span id="bg-pill" class="pill">BG: Pasif</span>
    <span id="conn" class="pill pill-ok">CANLI</span>
    <button id="btn-audio" class="btn btn-sm" onclick="toggleAudio()">Sesli Alarm: Kapali</button>
    <button class="btn btn-sm" onclick="toggleFs()">Tam Ekran</button>
  </div>
</div>

<div class="wrap">
  <div>
    <div class="card">
      <div class="video-wrap" id="video-box">
        <img id="stream" src="/stream.mjpg" alt="Canli FOD Akisi" onerror="setTimeout(()=>{this.src='/stream.mjpg?t='+Date.now()},800)">
        <div id="rec-badge" class="rec-badge"><span class="rec-dot"></span><span id="rec-timer">REC 00:00</span></div>
        <div id="cal-overlay" class="cal-overlay">BOS PIST OGRENILIYOR...</div>
      </div>
      <div class="controls">
        <button class="btn btn-primary" onclick="calibrateBg()">Bos Pisti Ogren (2sn)</button>
        <button class="btn" onclick="clearBg()">Kalibrasyonu Sifirla</button>
        <button class="btn btn-success" onclick="takeSnapshot()">Anlik Fotograf</button>
        <button id="btn-rec" class="btn btn-danger" onclick="toggleRecord()">Video Kaydet</button>
        <div class="ctrl-group">
          <span>Esik</span>
          <input id="conf-slider" type="range" min="0.10" max="0.80" step="0.05" value="0.30" oninput="onConfInput(this.value)">
          <b id="conf-val">0.30</b>
        </div>
        <label class="ctrl-group switch" title="Kalibrasyon sonrasi AI esigi altindaki yeni cisimleri UnknownFOD olarak yakala">
          <input id="hybrid-chk" type="checkbox" checked onchange="setHybrid(this.checked)">
          <span>Hibrit FOD</span>
        </label>
      </div>
    </div>

    <div class="card">
      <div class="tabs">
        <div class="tab-btns">
          <button id="tab-ev" class="tab-btn active" onclick="showTab('ev')">Olay & Kanit Gecmisi</button>
          <button id="tab-vid" class="tab-btn" onclick="showTab('vid')">Kayitli Videolar (<span id="vid-cnt">0</span>)</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <a class="btn btn-sm" href="/api/export.csv" download>CSV Indir</a>
          <a class="btn btn-sm" href="/api/export.json" download>JSON Indir</a>
          <button class="btn btn-sm" onclick="clearEvents()">Gecmisi Temizle</button>
        </div>
      </div>
      <div id="pane-ev">
        <table>
          <thead><tr><th>Saat</th><th>ID</th><th>Sinif</th><th>Bolge</th><th>Risk</th><th>Guven</th><th>Sure</th><th>Kanit</th></tr></thead>
          <tbody id="events"></tbody>
        </table>
      </div>
      <div id="pane-vid" style="display:none;">
        <table>
          <thead><tr><th>Dosya</th><th>Tarih</th><th>Boyut</th><th>Islem</th></tr></thead>
          <tbody id="videos"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div>
    <div class="card">
      <div id="banner" class="banner CLEAR">PIST TEMIZ (CLEAR)</div>
      <div class="stats">
        <div class="stat"><span>Akis Hizi</span><b id="fps">0.0 FPS</b><small id="cap">NPU Kap: -</small></div>
        <div class="stat"><span>C7x DSP</span><b id="c7x">-</b><small id="cores">-</small></div>
        <div class="stat"><span>Gecikme</span><b id="lat">0.0 ms</b><small id="zoom">-</small></div>
        <div class="stat"><span>Kart IMU</span><b id="imu">Pasif</b><small id="imu_d">-</small></div>
        <div class="stat"><span>BG Filtre</span><b id="bg_stat">Pasif</b><small id="bg_sup">Bastirilan: 0</small></div>
        <div class="stat"><span>Kayit</span><b id="rec_stat">Hazir</b><small id="rec_sub">0 kare</small></div>
      </div>

      <h3><span>3x3 Pist Bolge Haritasi</span><span style="font-size:10px;color:var(--muted);">KUZEY / UZAK USTTE</span></h3>
      <div class="sector-grid" id="sectors">
        <div class="sector-cell" id="sec-A1">A1 · SOL-UZAK</div>
        <div class="sector-cell" id="sec-A2">A2 · ORTA-UZAK</div>
        <div class="sector-cell" id="sec-A3">A3 · SAG-UZAK</div>
        <div class="sector-cell" id="sec-B1">B1 · SOL-ORTA</div>
        <div class="sector-cell" id="sec-B2">B2 · ORTA-ORTA</div>
        <div class="sector-cell" id="sec-B3">B3 · SAG-ORTA</div>
        <div class="sector-cell" id="sec-C1">C1 · SOL-YAKIN</div>
        <div class="sector-cell" id="sec-C2">C2 · ORTA-YAKIN</div>
        <div class="sector-cell" id="sec-C3">C3 · SAG-YAKIN</div>
      </div>

      <h3><span>Aktif Tespitler</span><span id="active-cnt" style="font-size:11px;color:var(--muted);">0 nesne</span></h3>
      <table>
        <thead><tr><th>ID</th><th>Sinif</th><th>Bolge</th><th>Risk</th><th>Durum</th><th>Guven</th><th>Sure</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
  </div>
</div>

<div id="modal" class="modal" onclick="if(event.target===this)closeModal()">
  <div class="modal-box">
    <div class="modal-hdr">
      <span id="modal-title">Kanit Fotografi</span>
      <div style="display:flex;gap:8px;">
        <a id="modal-dl" class="btn btn-sm btn-primary" href="#" download>Indir</a>
        <button class="btn btn-sm" onclick="closeModal()">Kapat</button>
      </div>
    </div>
    <img id="modal-img" src="" alt="Kanit">
  </div>
</div>
<div id="toast" class="toast"></div>

<script>
const labels = {
  CLEAR: "PIST TEMIZ (CLEAR)",
  CAUTION_HIGH: "DIKKAT · YUKSEK RISKLI FOD",
  CLOSED_CRITICAL: "ALARM · PIST KAPALI (KRITIK FOD)"
};
const secNames = {
  A1:"SOL-UZAK", A2:"ORTA-UZAK", A3:"SAG-UZAK",
  B1:"SOL-ORTA", B2:"ORTA-ORTA", B3:"SAG-ORTA",
  C1:"SOL-YAKIN", C2:"ORTA-YAKIN", C3:"SAG-YAKIN"
};
const tierSet = new Set(["CRITICAL","HIGH","MODERATE","INFO"]);
const escMap = {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => escMap[c] || c);

let streamDown = false;
let lastFrame = -1;
let isRecording = false;
let audioOn = false;
let audioCtx = null;
let lastBeepTs = 0;
let confTimer = null;
let confDirtyUntil = 0;
let toastTimer = null;

function toast(msg){
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = "none"; }, 2600);
}

function toggleAudio(){
  audioOn = !audioOn;
  document.getElementById("btn-audio").textContent = "Sesli Alarm: " + (audioOn ? "Acik" : "Kapali");
  if(audioOn && !audioCtx){
    try{ audioCtx = new (window.AudioContext || window.webkitAudioContext)(); }catch(_){}
  }
}

function playBeep(freq){
  if(!audioOn || !audioCtx) return;
  const now = Date.now();
  if(now - lastBeepTs < 1500) return;
  lastBeepTs = now;
  try{
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.type = "sine";
    o.frequency.value = freq;
    g.gain.value = 0.08;
    o.connect(g);
    g.connect(audioCtx.destination);
    o.start();
    o.stop(audioCtx.currentTime + 0.16);
  }catch(_){}
}

function toggleFs(){
  const el = document.getElementById("video-box");
  if(!document.fullscreenElement){ el.requestFullscreen?.(); } else { document.exitFullscreen?.(); }
}

function showTab(tab){
  document.getElementById("pane-ev").style.display = tab === "ev" ? "" : "none";
  document.getElementById("pane-vid").style.display = tab === "vid" ? "" : "none";
  document.getElementById("tab-ev").className = "tab-btn" + (tab === "ev" ? " active" : "");
  document.getElementById("tab-vid").className = "tab-btn" + (tab === "vid" ? " active" : "");
  if(tab === "vid") refreshVideos();
}

function openModal(url, title){
  document.getElementById("modal-img").src = url + "?t=" + Date.now();
  document.getElementById("modal-title").textContent = title || "Kanit Fotografi";
  document.getElementById("modal-dl").href = url;
  document.getElementById("modal").classList.add("open");
}
function closeModal(){ document.getElementById("modal").classList.remove("open"); }

async function postJson(url, body){
  const r = await fetch(url, {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify(body || {})
  });
  return r.json();
}

async function calibrateBg(){
  try{
    await postJson("/api/control", {action:"calibrate_bg", duration:2.0});
    toast("Bos pist ogreniliyor (2 saniye sabit tutun)...");
  }catch(_){ toast("Kalibrasyon komutu gonderilemedi"); }
}

async function clearBg(){
  try{
    await postJson("/api/control", {action:"clear_bg"});
    toast("Arka plan kalibrasyonu sifirlandi");
  }catch(_){ toast("Islem basarisiz"); }
}

async function takeSnapshot(){
  try{
    const res = await postJson("/api/snapshot", {});
    if(res && res.ok){
      toast("Anlik fotograf kaydedildi!");
    }else{
      toast("Fotograf alinamadi: " + (res.error || "hata"));
    }
  }catch(_){ toast("Fotograf istegi basarisiz"); }
}

async function toggleRecord(){
  try{
    const url = isRecording ? "/api/record/stop" : "/api/record/start";
    const res = await postJson(url, {});
    if(res && res.ok){
      toast(isRecording ? ("Video kaydedildi: " + (res.file || "")) : "Video kaydi basladi!");
      refreshVideos();
    }else{
      toast("Kayit hatasi: " + (res.error || "bilinmeyen"));
    }
  }catch(_){ toast("Kayit komutu basarisiz"); }
}

function onConfInput(val){
  document.getElementById("conf-val").textContent = Number(val).toFixed(2);
  confDirtyUntil = Date.now() + 1200;
  clearTimeout(confTimer);
  confTimer = setTimeout(() => {
    postJson("/api/control", {action:"set_conf", value:Number(val)}).catch(()=>{});
  }, 150);
}

async function setHybrid(enabled){
  try{
    await postJson("/api/control", {action:"set_hybrid", enabled:!!enabled});
    toast("Hibrit FOD dedektoru: " + (enabled ? "ACIK" : "KAPALI"));
  }catch(_){}
}

async function clearEvents(){
  try{
    await postJson("/api/control", {action:"clear_events"});
    toast("Olay gecmisi temizlendi");
  }catch(_){}
}

async function refreshVideos(){
  try{
    const r = await fetch("/api/videos");
    if(!r.ok) return;
    const list = await r.json();
    document.getElementById("vid-cnt").textContent = String(list.length);
    document.getElementById("videos").innerHTML = list.length ? list.map(v => {
      const safeUrl = typeof v.url === "string" && v.url.startsWith("/videos/") ? esc(v.url) : "#";
      return "<tr><td>" + esc(v.name) + "</td><td>" + esc(v.mtime_str) + "</td><td>" + Number(v.size_mb || 0).toFixed(2) + " MB</td><td><a class='btn btn-sm btn-primary' href='" + safeUrl + "' download>Indir</a></td></tr>";
    }).join("") : "<tr><td colspan='4' class='empty-row'>Henuz video kaydi yok</td></tr>";
  }catch(_){}
}

function fmtDur(sec){
  const s = Math.max(0, Math.floor(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return mm + ":" + ss;
}

async function poll(){
  const connEl = document.getElementById("conn");
  try{
    const r = await fetch("/api/status");
    if(!r.ok) throw new Error("http");
    const d = await r.json();
    connEl.textContent = "CANLI";
    connEl.className = "pill pill-ok";

    const curFrame = d.frame_idx || 0;
    if(streamDown || (lastFrame >= 0 && curFrame < lastFrame)){
      document.getElementById("stream").src = "/stream.mjpg?t=" + Date.now();
      streamDown = false;
    }
    lastFrame = curFrame;

    if(d.camera_res){
      document.getElementById("res-pill").textContent = "Kamera: " + d.camera_res;
    }

    const stKey = ["CLEAR","CAUTION_HIGH","CLOSED_CRITICAL"].includes(d.runway_status) ? d.runway_status : "CLEAR";
    const b = document.getElementById("banner");
    b.className = "banner " + stKey;
    b.textContent = labels[stKey] || stKey;
    if(stKey === "CLOSED_CRITICAL") playBeep(880);
    else if(stKey === "CAUTION_HIGH") playBeep(520);

    document.getElementById("fps").textContent = (d.fps || 0).toFixed(1) + " FPS";
    document.getElementById("cap").textContent = "NPU Kap: " + (d.npu_fps_cap || 0).toFixed(0) + " FPS";
    document.getElementById("lat").textContent = (d.latency_ms || 0).toFixed(1) + " ms";
    document.getElementById("c7x").textContent = d.c7x_ms > 0 ? d.c7x_ms.toFixed(2) + " ms" : "-";
    document.getElementById("cores").textContent = (d.active_cores || 0) > 0 ? (d.active_cores + "x C7x+MMA") : (d.provider || "CPU");
    document.getElementById("zoom").textContent = d.zoom_mode || (d.dual_zoom ? "Zoom Aktif" : "Tam Kare");

    const imu = d.imu || {};
    const imuEl = document.getElementById("imu");
    if(imu.available){
      imuEl.textContent = imu.shaking ? "SARSINTI!" : "SABIT";
      imuEl.className = imu.shaking ? "shake-WARN" : "";
      document.getElementById("imu_d").textContent = (imu.gyro_dps || 0).toFixed(1) + " deg/s";
    }else{
      imuEl.textContent = "Pasif";
      imuEl.className = "";
      document.getElementById("imu_d").textContent = "SPI yok";
    }

    const bg = d.bg || {};
    const bgPill = document.getElementById("bg-pill");
    const calOv = document.getElementById("cal-overlay");
    if(bg.calibrating){
      bgPill.textContent = "BG: Ogreniyor " + (bg.remaining_sec || 0).toFixed(1) + "s";
      bgPill.className = "pill pill-rec";
      calOv.textContent = "BOS PIST OGRENILIYOR (" + (bg.remaining_sec || 0).toFixed(1) + "s) - Pisti bos tutun";
      calOv.classList.add("on");
      document.getElementById("bg_stat").textContent = "Kalibrasyon";
    }else if(bg.has_reference){
      bgPill.textContent = "BG: REF AKTIF";
      bgPill.className = "pill pill-ok";
      calOv.classList.remove("on");
      document.getElementById("bg_stat").textContent = "REF AKTIF";
    }else{
      bgPill.textContent = "BG: Pasif";
      bgPill.className = "pill";
      calOv.classList.remove("on");
      document.getElementById("bg_stat").textContent = "Pasif";
    }
    document.getElementById("bg_sup").textContent = "Bastirilan: " + (bg.suppressed_total || 0);

    const rec = d.recording || {};
    isRecording = !!rec.recording;
    document.getElementById("rec-badge").classList.toggle("on", isRecording);
    document.getElementById("rec-timer").textContent = "REC " + fmtDur(rec.duration_sec);
    document.getElementById("btn-rec").textContent = isRecording ? "Kaydi Durdur" : "Video Kaydet";
    document.getElementById("rec_stat").textContent = isRecording ? ("REC " + fmtDur(rec.duration_sec)) : "Hazir";
    document.getElementById("rec_sub").textContent = isRecording ? ((rec.frames || 0) + " kare") : ((rec.video_count || 0) + " video");
    document.getElementById("vid-cnt").textContent = String(rec.video_count || 0);

    if(typeof d.conf_th === "number" && Date.now() > confDirtyUntil){
      document.getElementById("conf-slider").value = d.conf_th.toFixed(2);
      document.getElementById("conf-val").textContent = d.conf_th.toFixed(2);
    }
    if(typeof d.hybrid_enabled === "boolean"){
      document.getElementById("hybrid-chk").checked = d.hybrid_enabled;
    }

    const secMap = d.active_sectors || {};
    for(const code in secNames){
      const el = document.getElementById("sec-" + code);
      if(!el) continue;
      const tier = tierSet.has(secMap[code]) ? secMap[code] : "";
      el.className = "sector-cell" + (tier ? (" s-" + tier) : "");
      el.textContent = code + " · " + secNames[code] + (tier ? (" [" + tier + "]") : "");
    }

    const fodRows = d.confirmed_fod || [];
    document.getElementById("active-cnt").textContent = fodRows.length + " nesne";
    document.getElementById("rows").innerHTML = fodRows.length ? fodRows.map(x => {
      const rt = tierSet.has(x.risk_tier) ? x.risk_tier : "MODERATE";
      return "<tr><td>#" + esc(x.track_id) + "</td><td><b>" + esc(x.class_name) + "</b></td><td>" + esc(x.sector_code || x.sector || "-") + "</td><td><span class='badge b-" + rt + "'>" + rt + "</span></td><td>" + esc(x.state) + "</td><td>" + Number(x.score || 0).toFixed(2) + "</td><td>" + Number(x.dwell_sec || 0).toFixed(1) + "s</td></tr>";
    }).join("") : "<tr><td colspan='7' class='empty-row'>Aktif FOD yok</td></tr>";

    const evRows = (d.recent_events || []).slice(0, 20);
    document.getElementById("events").innerHTML = evRows.length ? evRows.map(e => {
      const rt = tierSet.has(e.risk_tier) ? e.risk_tier : "MODERATE";
      const snapOk = typeof e.snapshot_url === "string" && e.snapshot_url.startsWith("/snapshots/");
      const snapTitle = esc((e.class_name || "FOD") + " · " + (e.time_str || ""));
      const snapCell = snapOk ? ("<button class='snap-btn' onclick=\"openModal('" + esc(e.snapshot_url) + "','" + snapTitle + "')\">Kanit</button>") : "-";
      return "<tr><td>" + esc(e.time_str) + "</td><td>#" + esc(e.track_id) + "</td><td>" + esc(e.class_name) + "</td><td>" + esc(e.sector_code || e.sector) + "</td><td><span class='badge b-" + rt + "'>" + rt + "</span></td><td>" + Number(e.score || 0).toFixed(2) + "</td><td>" + Number(e.dwell_sec || 0).toFixed(1) + "s</td><td>" + snapCell + "</td></tr>";
    }).join("") : "<tr><td colspan='8' class='empty-row'>Henuz kayitli olay yok</td></tr>";
  }catch(e){
    streamDown = true;
    connEl.textContent = "BAGLANTI KESILDI";
    connEl.className = "pill pill-err";
  }
}
setInterval(poll, 350);
poll();
refreshVideos();
</script>
</body>
</html>
"""


class AsyncSnapshotWriter:
    def __init__(self, snapshot_dir, max_snapshots, rec_lock):
        self._dir = Path(snapshot_dir)
        self._max_snapshots = max(1, int(max_snapshots))
        self._rec_lock = rec_lock
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        self._queue = queue.Queue(maxsize=8)
        self._stopped = False
        try:
            existing = sorted(self._dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        except OSError:
            existing = []
        self._saved_files = collections.deque(existing)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, fpath, frame_copy, rec, snapshot_url):
        if self._stopped:
            return False
        try:
            self._queue.put_nowait((fpath, frame_copy, rec, snapshot_url))
            return True
        except queue.Full:
            return False

    def _loop(self):
        while not self._stopped:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            fpath, frm, rec, snapshot_url = item
            try:
                ok_save = cv2.imwrite(str(fpath), frm, self._params)
                if ok_save:
                    if rec is not None:
                        with self._rec_lock:
                            rec["snapshot_url"] = snapshot_url
                    self._saved_files.append(fpath)
                    while len(self._saved_files) > self._max_snapshots:
                        oldest = self._saved_files.popleft()
                        try:
                            oldest.unlink(missing_ok=True)
                        except OSError:
                            pass
            except (OSError, cv2.error):
                pass

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.5)


class AsyncVideoRecorder:
    """Thread-safe non-blocking MP4 recorder for live Web Radar sessions."""

    def __init__(self, video_dir, max_videos=15):
        self.video_dir = Path(video_dir) if video_dir else None
        self.max_videos = max(1, int(max_videos))
        self._lock = threading.Lock()
        self._queue = queue.Queue(maxsize=24)
        self._recording = False
        self._writer = None
        self._cur_file = None
        self._start_ts = 0.0
        self._frames = 0
        self._fps = 18.0
        self._stopped = False
        if self.video_dir is not None:
            try:
                self.video_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.video_dir = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def start(self, fps=18.0):
        if self.video_dir is None:
            return False, "Video dizini yazilabilir degil"
        with self._lock:
            if self._recording:
                return True, self._cur_file
            fname = f"fod_rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self._cur_file = fname
            self._fps = max(5.0, min(30.0, float(fps or 18.0)))
            self._start_ts = time.monotonic()
            self._frames = 0
            self._recording = True
            return True, fname

    def stop_recording(self):
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            fname = self._cur_file
        try:
            self._queue.put_nowait(("__CLOSE__", None))
        except queue.Full:
            pass
        return fname

    def submit(self, frame):
        if not self._recording or self._stopped or frame is None:
            return
        try:
            self._queue.put_nowait(("FRAME", frame.copy()))
        except queue.Full:
            pass

    def _close_writer(self):
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
            self._prune_old()

    def _prune_old(self):
        if self.video_dir is None:
            return
        try:
            files = sorted(self.video_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            while len(files) > self.max_videos:
                oldest = files.pop(0)
                oldest.unlink(missing_ok=True)
        except OSError:
            pass

    def _loop(self):
        while not self._stopped:
            try:
                kind, payload = self._queue.get(timeout=0.2)
            except queue.Empty:
                if not self._recording and self._writer is not None:
                    self._close_writer()
                continue
            if kind == "__EXIT__":
                break
            if kind == "__CLOSE__":
                self._close_writer()
                continue
            if kind == "FRAME" and payload is not None:
                if not self._recording:
                    continue
                if self._writer is None and self.video_dir is not None and self._cur_file:
                    fh, fw = payload.shape[:2]
                    fpath = self.video_dir / self._cur_file
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    self._writer = cv2.VideoWriter(str(fpath), fourcc, self._fps, (fw, fh))
                if self._writer is not None and self._writer.isOpened():
                    self._writer.write(payload)
                    with self._lock:
                        self._frames += 1
        self._close_writer()

    def list_videos(self):
        if self.video_dir is None or not self.video_dir.exists():
            return []
        items = []
        try:
            files = sorted(self.video_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            for p in files:
                st = p.stat()
                items.append(
                    {
                        "name": p.name,
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                        "mtime_str": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                        "url": f"/videos/{p.name}",
                    }
                )
        except OSError:
            pass
        return items

    def status(self):
        with self._lock:
            rec = self._recording
            dur = (time.monotonic() - self._start_ts) if rec else 0.0
            return {
                "recording": rec,
                "file": self._cur_file if rec else None,
                "duration_sec": round(dur, 1),
                "frames": int(self._frames),
                "video_count": len(self.list_videos()),
            }

    def close(self):
        if self._stopped:
            return
        self._recording = False
        self._stopped = True
        try:
            self._queue.put_nowait(("__EXIT__", None))
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)


class IncidentManager:
    def __init__(self, snapshot_dir="/tmp/ergene-fod-snapshots", max_events=60, max_snapshots=40):
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.max_events = int(max_events)
        self.max_snapshots = int(max_snapshots)
        self.max_tracks = max(200, self.max_events * 4)
        self.events = collections.deque(maxlen=self.max_events)
        self.by_track = collections.OrderedDict()
        self.next_event_id = 1
        self._rec_lock = threading.Lock()
        self._snap_writer = None
        if self.snapshot_dir is not None:
            try:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                self._snap_writer = AsyncSnapshotWriter(self.snapshot_dir, self.max_snapshots, self._rec_lock)
            except OSError:
                self.snapshot_dir = None

    def update(self, confirmed_tracks, classes, frame_wh, frame, imu_shaking=False):
        active_sectors = {}
        telemetry_list = []
        tier_rank = {"CRITICAL": 3, "HIGH": 2, "MODERATE": 1}

        for trk in confirmed_tracks:
            tid = int(trk["track_id"])
            cname = resolve_class_name(classes, trk["class_id"])
            tier = get_risk_tier(cname)
            sec_code, sec_label, _ = compute_sector(trk["box"], frame_wh)
            prev_tier = active_sectors.get(sec_code)
            if prev_tier is None or tier_rank[tier] > tier_rank[prev_tier]:
                active_sectors[sec_code] = tier

            with self._rec_lock:
                rec = self.by_track.get(tid)
                if rec is None:
                    rec = {
                        "event_id": self.next_event_id,
                        "track_id": tid,
                        "time_str": time.strftime("%H:%M:%S"),
                        "class_name": cname,
                        "risk_tier": tier,
                        "sector": f"{sec_code} ({sec_label})",
                        "sector_code": sec_code,
                        "score": round(float(trk["score"]), 3),
                        "dwell_sec": float(trk["dwell_sec"]),
                        "state": trk["state"],
                        "snapshot_url": None,
                    }
                    self.next_event_id += 1
                    self.by_track[tid] = rec
                    while len(self.by_track) > self.max_tracks:
                        self.by_track.popitem(last=False)
                    self.events.appendleft(rec)
                else:
                    rec["class_name"] = cname
                    rec["risk_tier"] = tier
                    rec["sector"] = f"{sec_code} ({sec_label})"
                    rec["sector_code"] = sec_code
                    rec["score"] = round(float(trk["score"]), 3)
                    rec["dwell_sec"] = float(trk["dwell_sec"])
                    rec["state"] = trk["state"]
                    self.by_track.move_to_end(tid)

            # Save automatic evidence snapshot for all confirmed FOD tiers (not just CRITICAL/HIGH)
            if (
                self._snap_writer is not None
                and not imu_shaking
                and not trk.get("snapshot_saved")
            ):
                fname = f"fod_id{tid}_{int(time.time())}.jpg"
                fpath = self.snapshot_dir / fname
                if self._snap_writer.submit(fpath, frame.copy(), rec, f"/snapshots/{fname}"):
                    trk["snapshot_saved"] = True

            telemetry_list.append(
                {
                    "track_id": tid,
                    "class_name": cname,
                    "risk_tier": tier,
                    "sector": f"{sec_code} ({sec_label})",
                    "sector_code": sec_code,
                    "state": trk["state"],
                    "score": round(float(trk["score"]), 3),
                    "dwell_sec": float(trk["dwell_sec"]),
                }
            )

        return telemetry_list, active_sectors

    def capture_manual_snapshot(self, frame):
        if self._snap_writer is None or frame is None:
            return None
        fname = f"manual_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        fpath = self.snapshot_dir / fname
        snap_url = f"/snapshots/{fname}"
        with self._rec_lock:
            rec = {
                "event_id": self.next_event_id,
                "track_id": 0,
                "time_str": time.strftime("%H:%M:%S"),
                "class_name": "ManuelKayit",
                "risk_tier": "INFO",
                "sector": "TUM PIST",
                "sector_code": "ALL",
                "score": 1.0,
                "dwell_sec": 0.0,
                "state": "SNAPSHOT",
                "snapshot_url": None,
            }
            self.next_event_id += 1
            self.events.appendleft(rec)
        if self._snap_writer.submit(fpath, frame.copy(), rec, snap_url):
            return snap_url
        return None

    def clear_events(self):
        with self._rec_lock:
            self.events.clear()
            self.by_track.clear()

    def export_csv(self):
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["event_id", "time", "track_id", "class_name", "risk_tier", "sector", "score", "dwell_sec", "state", "snapshot_url"])
        for e in self.snapshot_events():
            writer.writerow([
                e.get("event_id", ""),
                e.get("time_str", ""),
                e.get("track_id", ""),
                e.get("class_name", ""),
                e.get("risk_tier", ""),
                e.get("sector", ""),
                e.get("score", ""),
                e.get("dwell_sec", ""),
                e.get("state", ""),
                e.get("snapshot_url", "") or "",
            ])
        return buf.getvalue().encode("utf-8-sig")

    def snapshot_events(self):
        with self._rec_lock:
            return [dict(e) for e in self.events]

    def stop(self):
        if self._snap_writer is not None:
            self._snap_writer.stop()


class AsyncJpegEncoder:
    def __init__(self, web_state, quality=76, max_stream_width=864):
        self._state = web_state
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        self._max_w = int(max_stream_width)
        self._cond = threading.Condition()
        self._pending_frame = None
        self._pending_idx = -1
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame, frame_idx):
        with self._cond:
            self._pending_frame = frame
            self._pending_idx = frame_idx
            self._cond.notify()

    def _loop(self):
        last_encoded = -1
        while not self._stopped:
            with self._cond:
                while not self._stopped and self._pending_idx == last_encoded:
                    self._cond.wait(timeout=0.2)
                if self._stopped:
                    break
                frm = self._pending_frame
                idx = self._pending_idx
                self._pending_frame = None
            if frm is None:
                continue
            last_encoded = idx
            fh, fw = frm.shape[:2]
            if self._max_w > 0 and fw > self._max_w:
                nh = max(1, int(round(fh * (self._max_w / float(fw)))))
                enc_src = cv2.resize(frm, (self._max_w, nh), interpolation=cv2.INTER_LINEAR)
            else:
                enc_src = frm
            ok_jpg, jpg_buf = cv2.imencode(".jpg", enc_src, self._params)
            if ok_jpg:
                jpg_bytes = jpg_buf.tobytes()
                with self._state["cond"]:
                    self._state["jpeg"] = jpg_bytes
                    self._state["jpeg_idx"] = idx
                    self._state["cond"].notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._pending_frame = None
            self._cond.notify_all()
        self._thread.join(timeout=1.0)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False


def start_web_server(port, state):
    _sock_errors = (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError)

    class RadarHandler(BaseHTTPRequestHandler):
        timeout = 3.0

        def log_message(self, format, *args):
            return

        def _send_bytes(self, code, content_type, body, cache_control=None, extra_headers=None):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except _sock_errors:
                pass

        def _read_json_body(self):
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 65536:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_POST(self):
            req_path = self.path.split("?", 1)[0]
            handler = state.get("control_handler")
            body = self._read_json_body()
            if handler is None:
                self._send_bytes(501, "application/json", b'{"ok":false,"error":"control_handler_yok"}')
                return
            try:
                if req_path == "/api/control":
                    res = handler(body.get("action", ""), body)
                elif req_path == "/api/snapshot":
                    res = handler("snapshot", body)
                elif req_path == "/api/record/start":
                    res = handler("record_start", body)
                elif req_path == "/api/record/stop":
                    res = handler("record_stop", body)
                else:
                    self._send_bytes(404, "application/json", b'{"ok":false,"error":"not_found"}')
                    return
                payload = json.dumps(res if isinstance(res, dict) else {"ok": True}, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
            except Exception as exc:
                err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self._send_bytes(500, "application/json; charset=utf-8", err, cache_control="no-store")

        def do_GET(self):
            req_path = self.path.split("?", 1)[0]
            if req_path == "/" or req_path == "/index.html":
                self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if req_path == "/api/status":
                with state["lock"]:
                    payload = json.dumps(state["status"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/events":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/export.json":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False, indent=2).encode("utf-8")
                self._send_bytes(
                    200,
                    "application/json; charset=utf-8",
                    payload,
                    cache_control="no-store",
                    extra_headers={"Content-Disposition": 'attachment; filename="ergene_fod_events.json"'},
                )
                return

            if req_path == "/api/export.csv":
                exporter = state.get("csv_exporter")
                payload = exporter() if callable(exporter) else b""
                self._send_bytes(
                    200,
                    "text/csv; charset=utf-8",
                    payload,
                    cache_control="no-store",
                    extra_headers={"Content-Disposition": 'attachment; filename="ergene_fod_events.csv"'},
                )
                return

            if req_path == "/api/videos":
                lister = state.get("video_lister")
                vids = lister() if callable(lister) else []
                payload = json.dumps(vids, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path.startswith("/snapshots/"):
                fname = req_path[len("/snapshots/"):]
                snap_dir = state.get("snapshot_dir")
                if snap_dir and fname == Path(fname).name and fname.endswith(".jpg"):
                    fpath = Path(snap_dir) / fname
                    if fpath.is_file():
                        data = fpath.read_bytes()
                        self._send_bytes(200, "image/jpeg", data, cache_control="no-store")
                        return
                try:
                    self.send_response(404)
                    self.end_headers()
                except _sock_errors:
                    pass
                return

            if req_path.startswith("/videos/"):
                fname = req_path[len("/videos/"):]
                vid_dir = state.get("video_dir")
                if vid_dir and fname == Path(fname).name and fname.endswith(".mp4"):
                    fpath = Path(vid_dir) / fname
                    if fpath.is_file():
                        data = fpath.read_bytes()
                        self._send_bytes(
                            200,
                            "video/mp4",
                            data,
                            cache_control="no-store",
                            extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                        )
                        return
                try:
                    self.send_response(404)
                    self.end_headers()
                except _sock_errors:
                    pass
                return

            if req_path == "/stream.mjpg":
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                except _sock_errors:
                    return
                with state["cond"]:
                    state["stream_clients"] += 1
                try:
                    last_idx = -1
                    while state["running"]:
                        with state["cond"]:
                            while state["running"] and state["jpeg_idx"] == last_idx:
                                state["cond"].wait(timeout=0.3)
                            if not state["running"]:
                                break
                            jpg = state["jpeg"]
                            cur_idx = state["jpeg_idx"]
                        if jpg is not None and cur_idx != last_idx:
                            last_idx = cur_idx
                            header = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                except _sock_errors:
                    return
                finally:
                    with state["cond"]:
                        state["stream_clients"] = max(0, state["stream_clients"] - 1)
                return

            try:
                self.send_response(404)
                self.end_headers()
            except _sock_errors:
                pass

    server = ThreadedHTTPServer(("0.0.0.0", int(port)), RadarHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Canli FOD Web Radar aktif: http://0.0.0.0:{actual_port}")
    return server, actual_port
