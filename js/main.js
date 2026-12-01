/* =====================================================
   TrafficIQ v3.0 – Full-Stack Client
   Connects to FastAPI + ML + HDFS MapReduce + Graph Routing
   with seamless Offline Demo fallback if opened via file://
   ===================================================== */
'use strict';

// Auto-detect API base URL (works on localhost:8000 or fallback to 127.0.0.1:8000)
const API_BASE = window.location.protocol.startsWith('http')
  ? `${window.location.origin}/api`
  : 'http://127.0.0.1:8000/api';

// ===================== STATE =====================
const State = {
  backendOnline: false,
  theme: 'light',
  currentModel: 'rf',
  modelMetrics: {
    rf: { name: 'Random Forest (180 Trees)', accuracy: 92.4, f1_score: 92.3 },
    xgb: { name: 'XGBoost Classifier', accuracy: 93.8, f1_score: 93.8 },
    lstm: { name: 'Temporal Neural / Time-Series', accuracy: 90.2, f1_score: 90.1 },
  },
  sensorData: {},
  chartInstances: {},
  map: null,
  mapLayers: { segments: [], routeLines: [], markers: [], heatCircles: [] },
  activeMapLayer: 'congestion',
  computedRoutes: [],
  selectedRouteIdx: 0,
  totalRecords: 0,
  alertCount: 0,
};

// ===================== UTILITY =====================
const getRandom = (min, max, dec = 0) => {
  const v = Math.random() * (max - min) + min;
  return dec ? parseFloat(v.toFixed(dec)) : Math.round(v);
};
const lerp = (a, b, t) => a + (b - a) * t;
const fmtTime = d => d.toTimeString().slice(0, 8);
const $ = id => document.getElementById(id);

function animCount(el, target, dur = 1400, suffix = '') {
  if (!el) return;
  const start = performance.now();
  const raf = now => {
    const p = Math.min((now - start) / dur, 1);
    const ease = p < 0.5 ? 2 * p * p : -1 + (4 - 2 * p) * p;
    el.textContent = Math.round(lerp(0, target, ease)).toLocaleString() + suffix;
    if (p < 1) requestAnimationFrame(raf);
  };
  requestAnimationFrame(raf);
}

async function apiFetch(endpoint, options = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 6000);
  try {
    const res = await fetch(`${API_BASE}${endpoint}`, { ...options, signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    clearTimeout(timer);
    throw err;
  }
}

function setConnectionStatus(online) {
  State.backendOnline = online;
  const pill = $('connPill');
  const txt = $('connText');
  if (!pill || !txt) return;
  if (online) {
    pill.classList.remove('offline');
    txt.textContent = 'FastAPI + ML Live';
  } else {
    pill.classList.add('offline');
    txt.textContent = 'Offline Demo';
  }
}

// ===================== LOADER =====================
function runLoader(doneCb) {
  const bar = $('loaderBar'), status = $('loaderStatus'), screen = $('loaderScreen');
  const steps = [
    [20, 'Checking FastAPI & ML backend…'],
    [55, 'Loading trained XGBoost & Random Forest models…'],
    [85, 'Initializing Bangalore road graph & HDFS partitions…'],
    [100, 'Ready!'],
  ];
  let i = 0;
  const run = () => {
    if (i >= steps.length) {
      setTimeout(() => {
        screen?.classList.add('hidden');
        doneCb?.();
      }, 280);
      return;
    }
    const [pct, msg] = steps[i++];
    if (bar) bar.style.width = pct + '%';
    if (status) status.textContent = msg;
    setTimeout(run, 240);
  };
  run();
}

// ===================== TOAST =====================
function showToast(msg, type = 'success', dur = 3500) {
  const c = $('toastContainer');
  if (!c) return;
  const icons = {
    success: 'fa-check-circle',
    warning: 'fa-exclamation-circle',
    danger: 'fa-times-circle',
    info: 'fa-info-circle',
  };
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.innerHTML = `<i class="fas ${icons[type] || icons.info} toast-icon"></i><span>${msg}</span>`;
  c.appendChild(t);
  requestAnimationFrame(() => t.classList.add('show'));
  setTimeout(() => {
    t.classList.remove('show');
    setTimeout(() => t.remove(), 450);
  }, dur);
}

// ===================== THEME =====================
function toggleTheme() {
  State.theme = State.theme === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', State.theme);
  const btn = $('themeToggle');
  if (btn) btn.innerHTML = State.theme === 'dark' ? '<i class="fas fa-sun"></i>' : '<i class="fas fa-moon"></i>';
  showToast(State.theme === 'dark' ? 'Dark mode enabled' : 'Light mode enabled', 'info');
}

// ===================== HERO & CITY CANVASES =====================
function initHeroCanvas() {
  const canvas = $('heroCanvas');
  if (!canvas) return;
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  const ctx = canvas.getContext('2d');

  const particles = Array.from({ length: 55 }, () => ({
    x: Math.random() * canvas.width,
    y: Math.random() * canvas.height,
    r: Math.random() * 2 + 0.6,
    vx: (Math.random() - 0.5) * 0.35,
    vy: (Math.random() - 0.5) * 0.35,
    alpha: Math.random() * 0.45 + 0.12,
  }));

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles.forEach(p => {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = canvas.width;
      if (p.x > canvas.width) p.x = 0;
      if (p.y < 0) p.y = canvas.height;
      if (p.y > canvas.height) p.y = 0;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(96,165,250,${p.alpha})`;
      ctx.fill();
    });
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 105) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(96,165,250,${0.08 * (1 - dist / 105)})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }
    requestAnimationFrame(draw);
  }
  draw();
  window.addEventListener('resize', () => {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  });
}

function initCityCanvas() {
  const canvas = $('cityCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  const roads = [
    { x1: 0, y1: 150, x2: W, y2: 150, label: 'NH-48', density: 0.35, key: 'nh48' },
    { x1: 210, y1: 0, x2: 210, y2: H, label: 'ORR', density: 0.85, key: 'orr' },
    { x1: 0, y1: 240, x2: W, y2: 240, label: 'MG Road', density: 0.62, key: 'mg' },
    { x1: 110, y1: 0, x2: 110, y2: H, label: 'NH-44', density: 0.3, key: null },
  ];

  const cars = [];
  roads.forEach(r => {
    const isH = r.y1 === r.y2;
    for (let i = 0; i < 6; i++) {
      const dir = i % 2 === 0 ? 1 : -1;
      cars.push({
        x: isH ? Math.random() * W : r.x1 + 2,
        y: isH ? r.y1 - 4 : Math.random() * H,
        dir, road: r, isH,
        speed: getRandom(1, 3) * (1 - r.density * 0.55),
        color: `hsl(${getRandom(195, 255)},75%,65%)`,
      });
    }
  });

  const getColor = d => d < 0.4 ? '#22c55e' : d < 0.7 ? '#f59e0b' : '#ef4444';
  let frame = 0;

  function draw() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0a0f1e';
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = 'rgba(255,255,255,0.03)';
    for (let x = 0; x < W; x += 30) {
      for (let y = 0; y < H; y += 30) {
        ctx.beginPath(); ctx.arc(x, y, 1, 0, Math.PI * 2); ctx.fill();
      }
    }

    roads.forEach(r => {
      if (r.key && State.sensorData[r.key]) {
        r.density = State.sensorData[r.key].density / 100;
      }
      ctx.shadowBlur = 14; ctx.shadowColor = getColor(r.density);
      ctx.strokeStyle = getColor(r.density);
      ctx.lineWidth = 8;
      ctx.beginPath(); ctx.moveTo(r.x1, r.y1); ctx.lineTo(r.x2, r.y2); ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = 'rgba(255,255,255,0.45)';
      ctx.font = '10px Inter';
      ctx.fillText(r.label, (r.x1 + r.x2) / 2 + 6, (r.y1 + r.y2) / 2 - 8);
    });

    cars.forEach(car => {
      car.speed = Math.max(0.45, 2.4 * (1 - car.road.density * 0.65));
      if (car.isH) {
        car.x += car.speed * car.dir;
        if (car.x > W + 20) car.x = -20;
        if (car.x < -20) car.x = W + 20;
        ctx.fillStyle = car.color;
        ctx.fillRect(car.x, car.y, 13, 6);
      } else {
        car.y += car.speed * car.dir;
        if (car.y > H + 20) car.y = -20;
        if (car.y < -20) car.y = H + 20;
        ctx.fillStyle = car.color;
        ctx.fillRect(car.x, car.y, 6, 13);
      }
    });

    roads.forEach((r1, i) => roads.forEach((r2, j) => {
      if (i >= j) return;
      const r1H = r1.y1 === r1.y2;
      if (r1H === (r2.y1 === r2.y2)) return;
      const ix = r1H ? r2.x1 : r1.x1;
      const iy = r1H ? r1.y1 : r2.y1;
      const p = (Math.sin(frame * 0.04 + i + j) + 1) / 2;
      ctx.beginPath();
      ctx.arc(ix, iy, 6 + p * 6, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(96,165,250,${0.25 + p * 0.3})`;
      ctx.fill();
    }));

    frame++;
    requestAnimationFrame(draw);
  }
  draw();
}

// ===================== SPARKLINES =====================
function initSparkline(canvasId, color) {
  const canvas = $(canvasId);
  if (!canvas) return null;
  return new Chart(canvas, {
    type: 'line',
    data: {
      labels: Array(15).fill(''),
      datasets: [{ data: Array(15).fill(null), borderColor: color, borderWidth: 1.8, pointRadius: 0, tension: 0.4, fill: false }],
    },
    options: { responsive: false, animation: false, plugins: { legend: { display: false } }, scales: { x: { display: false }, y: { display: false } } },
  });
}

function initKPISparklines() {
  State.chartInstances.kpiSpark1 = initSparkline('spark-kpi1', '#3b82f6');
  State.chartInstances.kpiSpark2 = initSparkline('spark-kpi2', '#22c55e');
  State.chartInstances.kpiSpark3 = initSparkline('spark-kpi3', '#f59e0b');
  State.chartInstances.kpiSpark4 = initSparkline('spark-kpi4', '#ef4444');
  State.chartInstances.sNH48 = initSparkline('spark-nh48', '#3b82f6');
  State.chartInstances.sMG = initSparkline('spark-mg', '#a855f7');
  State.chartInstances.sORR = initSparkline('spark-orr', '#ef4444');
}

function pushSparkData(chart, val, max = 15) {
  if (!chart) return;
  chart.data.datasets[0].data.push(val);
  if (chart.data.datasets[0].data.length > max) chart.data.datasets[0].data.shift();
  chart.update('none');
}

// ===================== MODULE 1: LIVE SENSORS & HDFS =====================
const getCongLabel = d => d < 40 ? 'low' : d < 70 ? 'medium' : 'high';
const getCongColor = d => d < 40 ? '#22c55e' : d < 70 ? '#f59e0b' : '#ef4444';

function applySensorData(sensors, hdfs = null, segments = null) {
  const now = new Date();
  const timeStr = fmtTime(now);

  ['nh48', 'mg', 'orr'].forEach(road => {
    const d = sensors[road];
    if (!d) return;
    const count = d.count;
    const speed = d.speed;
    const density = d.density;
    const level = getCongLabel(density);
    const color = getCongColor(density);

    State.sensorData[road] = { count, speed, density, weather: d.weather || 'clear', time: timeStr };

    if ($(`${road}-count`)) $(`${road}-count`).textContent = Number(count).toLocaleString();
    if ($(`${road}-speed`)) $(`${road}-speed`).textContent = speed;
    if ($(`${road}-density`)) $(`${road}-density`).textContent = density;
    if ($(`fill-${road}`)) {
      $(`fill-${road}`).style.width = `${density}%`;
      $(`fill-${road}`).style.background = color;
    }
    if ($(`label-${road}`)) {
      $(`label-${road}`).textContent = level.toUpperCase();
      $(`label-${road}`).className = `cong-label ${level}`;
    }
    if ($(`time-${road}`)) $(`time-${road}`).textContent = timeStr;

    const pill = $(`city-${road}`);
    if (pill) {
      const cls = { low: 'green', medium: 'orange', high: 'red' }[level];
      const lbl = { low: 'LOW', medium: 'MED', high: 'HIGH' }[level];
      pill.className = `road-pill ${cls}`;
      pill.textContent = `${road === 'nh48' ? 'NH-48' : road === 'mg' ? 'MG Road' : 'ORR'} ● ${lbl}`;
    }

    const sparkMap = { nh48: 'sNH48', mg: 'sMG', orr: 'sORR' };
    pushSparkData(State.chartInstances[sparkMap[road]], density);
  });

  // Update weather from nh48 or mg reading
  const wSrc = sensors.nh48 || sensors.mg || sensors.orr;
  if (wSrc) {
    const wCond = (wSrc.weather || 'clear').toLowerCase();
    const wMeta = {
      clear: { icon: 'fa-sun', color: '#f59e0b', vis: 'Excellent', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' },
      cloudy: { icon: 'fa-cloud', color: '#94a3b8', vis: 'Good', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' },
      rain: { icon: 'fa-cloud-rain', color: '#3b82f6', vis: 'Moderate', impact: 'MEDIUM', bg: '#fef3c7', tc: '#d97706' },
      fog: { icon: 'fa-smog', color: '#94a3b8', vis: 'Poor', impact: 'HIGH', bg: '#fef2f2', tc: '#dc2626' },
    }[wCond] || { icon: 'fa-sun', color: '#f59e0b', vis: 'Good', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' };

    if ($('weather-icon')) {
      $('weather-icon').className = `fas ${wMeta.icon}`;
      $('weather-icon').style.color = wMeta.color;
    }
    if ($('weather-temp')) $('weather-temp').textContent = `${Math.round(wSrc.temperature || 28)}°C`;
    if ($('weather-humid')) $('weather-humid').textContent = wSrc.humidity || 62;
    if ($('weather-wind')) $('weather-wind').textContent = Math.round(wSrc.wind_speed || 12);
    if ($('weather-vis')) $('weather-vis').textContent = wMeta.vis;
    if ($('weather-cond')) $('weather-cond').textContent = wCond.charAt(0).toUpperCase() + wCond.slice(1);
    if ($('weather-impact')) {
      $('weather-impact').textContent = wMeta.impact;
      $('weather-impact').style.background = wMeta.bg;
      $('weather-impact').style.color = wMeta.tc;
    }
  }

  // Update HDFS stats
  if (hdfs) {
    State.totalRecords = hdfs.db_records;
    if ($('stor-records')) $('stor-records').textContent = hdfs.db_records.toLocaleString();
    if ($('stor-hdfs-recs')) $('stor-hdfs-recs').textContent = hdfs.hdfs_records.toLocaleString();
    if ($('stor-size')) $('stor-size').textContent = `${hdfs.total_size_kb} KB`;
    if ($('stor-parts')) $('stor-parts').textContent = hdfs.partition_count;

    const pList = $('hdfsPartitionList');
    if (pList && hdfs.partitions?.length) {
      pList.innerHTML = hdfs.partitions.slice(0, 6).map(p =>
        `<div class="hp-chip" title="Modified: ${p.modified}">${p.path} (${p.size_kb} KB · ${p.records} lines)</div>`
      ).join('');
    }
  } else {
    State.totalRecords += 3;
    if ($('stor-records')) $('stor-records').textContent = State.totalRecords.toLocaleString();
  }

  appendTerminalLog(now, sensors);
  updateRealtimeChart();
  if (segments) updateMapSegments(segments);
}

function appendTerminalLog(now, sensors) {
  const log = $('dataLog');
  if (!log) return;
  const timeStr = fmtTime(now);
  const keys = Object.keys(sensors).filter(k => sensors[k]);
  if (!keys.length) return;
  const k = keys[Math.floor(Math.random() * keys.length)];
  const d = sensors[k];

  const line = document.createElement('div');
  line.className = 'log-line';
  line.innerHTML = `<span class="lt">${timeStr}</span><span class="lr">${d.road_name || k.toUpperCase()}</span><span class="ld">count=${d.count}, speed=${d.speed}km/h, density=${d.density}%, weather=${d.weather || 'clear'}</span><span class="ls ok">✓ Persisted</span>`;
  log.insertBefore(line, log.firstChild);
  if (log.children.length > 14) log.removeChild(log.lastChild);
}

async function fetchLiveData() {
  try {
    const data = await apiFetch('/live-data');
    setConnectionStatus(true);
    applySensorData(data.sensors, data.hdfs, data.segments);
  } catch {
    setConnectionStatus(false);
    // Offline simulation fallback
    const fallback = {
      nh48: { road_name: 'NH-48 Highway', count: getRandom(800, 1550), speed: getRandom(52, 88), density: getRandom(18, 52), weather: 'clear', temperature: 28, humidity: 58, wind_speed: 11 },
      mg: { road_name: 'MG Road', count: getRandom(1200, 2250), speed: getRandom(22, 50), density: getRandom(52, 78), weather: 'cloudy', temperature: 26, humidity: 64, wind_speed: 14 },
      orr: { road_name: 'Outer Ring Road', count: getRandom(1850, 2850), speed: getRandom(9, 32), density: getRandom(70, 96), weather: 'clear', temperature: 27, humidity: 61, wind_speed: 9 },
    };
    applySensorData(fallback);
  }
}

async function simulateIngest() {
  if (State.backendOnline) {
    try {
      const res = await apiFetch('/ingest', { method: 'POST' });
      applySensorData(res.sensors, res.hdfs);
      showToast('Ingested 3 live sensor readings to Cloud DB & HDFS!', 'success');
      return;
    } catch { /* fallback below */ }
  }
  await fetchLiveData();
  showToast('Simulated sensor ingest complete', 'info');
}

async function uploadCSV(input) {
  const file = input.files?.[0];
  if (!file) return;
  if (!State.backendOnline) {
    showToast('Start FastAPI backend (start_platform.bat) to upload CSV datasets', 'warning');
    input.value = '';
    return;
  }
  const fd = new FormData();
  fd.append('file', file);
  showToast(`Uploading ${file.name} to HDFS & running MapReduce…`, 'info');
  try {
    const res = await fetch(`${API_BASE}/upload-csv`, { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');
    showToast(`Imported ${data.records_imported} rows from ${data.filename}!`, 'success');
    await fetchLiveData();
    if (data.mapreduce_job) renderMapReduceResult(data.mapreduce_job);
    await fetchMapReduceJobs();
  } catch (e) {
    showToast(e.message || 'CSV upload failed', 'danger');
  } finally {
    input.value = '';
  }
}

function exportData() {
  if (State.backendOnline) {
    window.open(`${API_BASE}/export-csv`, '_blank');
    showToast('Downloading Cloud DB CSV export…', 'success');
    return;
  }
  const rows = [['Road', 'Vehicle Count', 'Speed km/h', 'Density %', 'Timestamp']];
  Object.entries(State.sensorData).forEach(([k, d]) => {
    rows.push([k.toUpperCase(), d.count, d.speed, d.density, d.time]);
  });
  const blob = new Blob([rows.map(r => r.join(',')).join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `traffic_export_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  showToast('CSV exported!', 'success');
}

// ===================== MODULE 2: REAL ML PREDICTION =====================
async function loadModelMetrics() {
  try {
    const data = await apiFetch('/models/metrics');
    if (data.models) State.modelMetrics = data.models;
    if ($('datasetBadge')) $('datasetBadge').textContent = `Trained on ${data.dataset_rows?.toLocaleString() || '6,000'} Records (${data.test_rows || 1200} Test Split)`;
    if ($('stat-accuracy')) {
      const bestAcc = Math.round(Math.max(...Object.values(State.modelMetrics).map(m => m.accuracy)));
      animCount($('stat-accuracy'), bestAcc, 1400, '%');
    }
    updateModelCharts(data);
    updateModelBadgeDisplay();
  } catch {
    updateModelBadgeDisplay();
  }
}

function updateModelBadgeDisplay() {
  const m = State.modelMetrics[State.currentModel] || { accuracy: 92.4, f1_score: 92.3 };
  const badges = {
    rf: ['purple', 'Ensemble'],
    xgb: ['orange', 'Boosting'],
    lstm: ['blue', 'Neural Net'],
  };
  const [cls, label] = badges[State.currentModel];
  if ($('modelInfo')) {
    $('modelInfo').innerHTML = `<div class="mi-badge ${cls}">${label}</div><span>Test Accuracy: <b id="modelAccDisplay">${m.accuracy}%</b></span><span>F1 Score: <b id="modelF1Display">${m.f1_score}%</b></span>`;
  }
}

function selectModel(btn, model) {
  document.querySelectorAll('.mtab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  State.currentModel = model;
  updateModelBadgeDisplay();
  runPrediction(true);
}

function updatePrediction() {
  ['vehicles', 'speed', 'density'].forEach(p => {
    const el = $(`inp-${p}`), valEl = $(`inp-${p}-val`);
    if (el && valEl) valEl.textContent = el.value;
  });
}

function renderPredictionResult(res) {
  const level = res.congestion_level;
  const score = res.congestion_score;
  const color = level === 'LOW' ? '#22c55e' : level === 'MEDIUM' ? '#f59e0b' : '#ef4444';

  if ($('predLevel')) { $('predLevel').textContent = level; $('predLevel').style.color = color; }
  if ($('gaugePercent')) $('gaugePercent').textContent = `${score}%`;
  if ($('predConf')) $('predConf').textContent = `${res.confidence}%`;
  if ($('confBar')) { $('confBar').style.width = `${score}%`; $('confBar').style.background = color; }

  const probs = res.probabilities || { LOW: 20, MEDIUM: 60, HIGH: 20 };
  if ($('probLowBar')) $('probLowBar').style.width = `${probs.LOW}%`;
  if ($('probLowPct')) $('probLowPct').textContent = `${probs.LOW}%`;
  if ($('probMedBar')) $('probMedBar').style.width = `${probs.MEDIUM}%`;
  if ($('probMedPct')) $('probMedPct').textContent = `${probs.MEDIUM}%`;
  if ($('probHighBar')) $('probHighBar').style.width = `${probs.HIGH}%`;
  if ($('probHighPct')) $('probHighPct').textContent = `${probs.HIGH}%`;

  if ($('predVolume')) $('predVolume').textContent = `${Number(res.expected_volume).toLocaleString()} veh/hr`;
  if ($('predAccuracy')) $('predAccuracy').textContent = `${res.model_accuracy}%`;
  if ($('predDelay')) $('predDelay').textContent = `~${res.estimated_delay_min} min`;

  if (res.hourly_forecast && State.chartInstances.forecast) {
    State.chartInstances.forecast.data.datasets[0].data = res.hourly_forecast;
    State.chartInstances.forecast.update('none');
  }
}

async function runPrediction(silent = false) {
  const btn = document.querySelector('[onclick="runPrediction()"]');
  if (btn && !silent) {
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running ML Model…';
    btn.disabled = true;
  }

  const payload = {
    vehicle_count: parseInt($('inp-vehicles')?.value || 1500),
    avg_speed: parseFloat($('inp-speed')?.value || 50),
    road_density: parseFloat($('inp-density')?.value || 50),
    time_of_day: $('inp-time')?.value || 'midday',
    weather: $('inp-weather')?.value || 'clear',
    prev_congestion: $('inp-prev')?.value || 'medium',
    model: State.currentModel,
  };

  try {
    const res = await apiFetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderPredictionResult(res);
    if (!silent) showToast(`ML Prediction (${res.model_used.toUpperCase()}): ${res.congestion_level} (${res.confidence}% conf)`, res.congestion_level === 'HIGH' ? 'danger' : res.congestion_level === 'MEDIUM' ? 'warning' : 'success');
  } catch {
    // Offline heuristic fallback
    const score = Math.min(98, Math.max(8, Math.round(
      (payload.vehicle_count / 3000) * 35 + ((120 - payload.avg_speed) / 115) * 30 + (payload.road_density / 100) * 25
    )));
    const level = score < 40 ? 'LOW' : score < 70 ? 'MEDIUM' : 'HIGH';
    renderPredictionResult({
      congestion_level: level,
      congestion_score: score,
      confidence: 88.5,
      probabilities: level === 'LOW' ? { LOW: 78, MEDIUM: 18, HIGH: 4 } : level === 'MEDIUM' ? { LOW: 15, MEDIUM: 70, HIGH: 15 } : { LOW: 4, MEDIUM: 18, HIGH: 78 },
      expected_volume: Math.round(payload.vehicle_count * 1.1),
      model_accuracy: State.modelMetrics[State.currentModel]?.accuracy || 91.5,
      estimated_delay_min: Math.round(score * 0.45),
    });
  } finally {
    if (btn && !silent) {
      btn.innerHTML = '<i class="fas fa-magic"></i> Run AI Prediction';
      btn.disabled = false;
    }
  }
}

// ===================== CHARTS =====================
const CD = {
  plugins: { legend: { labels: { font: { family: 'Inter', size: 11 }, boxWidth: 10, usePointStyle: true } } },
  scales: {
    x: { grid: { color: 'rgba(0,0,0,0.04)' }, ticks: { font: { family: 'Inter', size: 10 }, color: '#94a3b8' } },
    y: { grid: { color: 'rgba(0,0,0,0.04)' }, ticks: { font: { family: 'Inter', size: 10 }, color: '#94a3b8' } },
  },
};

function initCharts() {
  initForecastChart();
  initFeatureChart();
  initCongPieChart();
  initModelChart();
  initRealtimeChart();
  initSpeedChart();
  initKPISparklines();
}

function initForecastChart() {
  const ctx = $('forecastChart'); if (!ctx) return;
  const hours = Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2, '0')}:00`);
  const base = [18, 13, 10, 8, 14, 28, 68, 82, 76, 61, 55, 52, 55, 60, 65, 72, 86, 91, 82, 66, 48, 38, 27, 20];
  State.chartInstances.forecast = new Chart(ctx, {
    type: 'line',
    data: {
      labels: hours,
      datasets: [{ label: 'Predicted Congestion %', data: base, borderColor: '#7c3aed', backgroundColor: 'rgba(124,58,237,0.12)', fill: true, tension: 0.4, pointRadius: 2 }],
    },
    options: { ...CD, responsive: true },
  });
}

function initFeatureChart() {
  const ctx = $('featureChart'); if (!ctx) return;
  State.chartInstances.feature = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Road Density', 'Avg Speed', 'Vehicle Count', 'Prior State', 'Weather', 'Hour'],
      datasets: [{ label: 'Importance %', data: [36.2, 28.5, 19.8, 7.1, 4.9, 3.5], backgroundColor: 'rgba(124,58,237,0.8)', borderRadius: 5 }],
    },
    options: { ...CD, responsive: true, indexAxis: 'y' },
  });
}

function initCongPieChart() {
  const ctx = $('congPieChart'); if (!ctx) return;
  State.chartInstances.pie = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['LOW', 'MEDIUM', 'HIGH'],
      datasets: [{ data: [35, 42, 23], backgroundColor: ['#22c55e', '#f59e0b', '#ef4444'], borderWidth: 0, hoverOffset: 6 }],
    },
    options: { responsive: true, cutout: '65%', plugins: { legend: { position: 'bottom', labels: { font: { size: 11 } } } } },
  });
}

function initModelChart() {
  const ctx = $('modelChart'); if (!ctx) return;
  State.chartInstances.model = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Random Forest', 'XGBoost', 'Temporal NN'],
      datasets: [{ label: 'Test Accuracy %', data: [92.4, 93.8, 90.2], backgroundColor: ['#3b82f6', '#8b5cf6', '#10b981'], borderRadius: 6 }],
    },
    options: { ...CD, responsive: true, indexAxis: 'y', scales: { x: { min: 80, max: 100, ...CD.scales.x }, y: { grid: { display: false }, ticks: CD.scales.y.ticks } } },
  });
}

function updateModelCharts(metrics) {
  if (metrics.feature_importance && State.chartInstances.feature) {
    const entries = Object.entries(metrics.feature_importance);
    State.chartInstances.feature.data.labels = entries.map(e => e[0]);
    State.chartInstances.feature.data.datasets[0].data = entries.map(e => e[1]);
    State.chartInstances.feature.update('none');
  }
  if (metrics.models && State.chartInstances.model) {
    const m = metrics.models;
    State.chartInstances.model.data.datasets[0].data = [m.rf?.accuracy || 92, m.xgb?.accuracy || 93, m.lstm?.accuracy || 90];
    State.chartInstances.model.update('none');
  }
}

function initRealtimeChart() {
  const ctx = $('realtimeChart'); if (!ctx) return;
  State.chartInstances.realtime = new Chart(ctx, {
    type: 'line',
    data: {
      labels: Array(25).fill(''),
      datasets: [
        { label: 'NH-48', data: Array(25).fill(null), borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.08)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
        { label: 'MG Road', data: Array(25).fill(null), borderColor: '#a855f7', backgroundColor: 'rgba(168,85,247,0.08)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
        { label: 'ORR', data: Array(25).fill(null), borderColor: '#ef4444', backgroundColor: 'rgba(239,68,68,0.08)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
      ],
    },
    options: { ...CD, responsive: true, animation: false },
  });
}

function updateRealtimeChart() {
  const c = State.chartInstances.realtime;
  const d = State.sensorData;
  if (c) {
    c.data.datasets[0].data.push(d.nh48?.count || null);
    c.data.datasets[1].data.push(d.mg?.count || null);
    c.data.datasets[2].data.push(d.orr?.count || null);
    if (c.data.datasets[0].data.length > 25) c.data.datasets.forEach(ds => ds.data.shift());
    c.update('none');
  }
  if (d.nh48 && d.mg && d.orr) {
    const total = d.nh48.count + d.mg.count + d.orr.count;
    const avgSpd = Math.round((d.nh48.speed + d.mg.speed + d.orr.speed) / 3);
    const avgDen = Math.round((d.nh48.density + d.mg.density + d.orr.density) / 3);
    if ($('kpi-total')) $('kpi-total').textContent = total.toLocaleString();
    if ($('kpi-speed')) $('kpi-speed').textContent = `${avgSpd} km/h`;
    if ($('kpi-cong')) $('kpi-cong').textContent = `${avgDen}%`;
    if ($('stat-vehicles')) $('stat-vehicles').textContent = (45000 + total).toLocaleString();

    pushSparkData(State.chartInstances.kpiSpark1, total / 100);
    pushSparkData(State.chartInstances.kpiSpark2, avgSpd);
    pushSparkData(State.chartInstances.kpiSpark3, avgDen);
  }
}

function initSpeedChart() {
  const ctx = $('speedChart'); if (!ctx) return;
  State.chartInstances.speed = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: ['NH-48', 'MG Road', 'ORR', 'Bellary Rd', 'Hosur Rd', 'Old Madras Rd'],
      datasets: [{ label: 'Avg Speed (km/h)', data: [70, 36, 20, 58, 44, 38], borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.15)', pointBackgroundColor: '#3b82f6' }],
    },
    options: { responsive: true, scales: { r: { min: 0, max: 100, ticks: { display: false } } } },
  });
}

// ===================== MODULE 3: MAP & MULTI-HOP ROUTING =====================
const LOCS = {
  airport: [13.1979, 77.7063], yelahanka: [13.1007, 77.5963], hebbal: [13.0358, 77.5970],
  mekhri: [13.0126, 77.5835], majestic: [12.9772, 77.5713], city_center: [12.9719, 77.6085],
  indiranagar: [12.9784, 77.6408], kr_puram: [13.0012, 77.6950], whitefield: [12.9698, 77.7500],
  marathahalli: [12.9591, 77.6974], koramangala: [12.9352, 77.6245], hsr: [12.9116, 77.6446],
  silk_board: [12.9177, 77.6238], jayanagar: [12.9299, 77.5826], electronic_city: [12.8458, 77.6705],
};

const LEVEL_COLORS = { low: '#22c55e', medium: '#f59e0b', high: '#ef4444' };

function initMap() {
  const mapEl = $('trafficMap');
  if (!mapEl || State.map) return;

  State.map = L.map('trafficMap', { zoomControl: true }).setView([12.985, 77.635], 11);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap',
    maxZoom: 18,
  }).addTo(State.map);

  Object.entries(LOCS).forEach(([key, coords]) => {
    const m = L.circleMarker(coords, { radius: 6, color: '#fff', weight: 2, fillColor: '#2563eb', fillOpacity: 0.95 }).addTo(State.map);
    m.bindTooltip(key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()), { direction: 'top' });
    State.mapLayers.markers.push(m);
  });

  // Heat circles
  [[12.9719, 77.6085, 0.7], [12.9177, 77.6238, 0.95], [12.9591, 77.6974, 0.85], [13.0358, 77.597, 0.35]].forEach(([lat, lng, w]) => {
    const c = L.circle([lat, lng], {
      radius: 1400 + w * 1800,
      color: 'transparent',
      fillColor: w > 0.75 ? '#ef4444' : w > 0.5 ? '#f59e0b' : '#22c55e',
      fillOpacity: 0.22,
    });
    State.mapLayers.heatCircles.push(c);
  });
}

function updateMapSegments(segments) {
  if (!State.map || !segments) return;
  State.mapLayers.segments.forEach(l => State.map.removeLayer(l));
  State.mapLayers.segments = [];

  segments.forEach(seg => {
    const line = L.polyline(seg.coords, {
      color: LEVEL_COLORS[seg.level] || '#3b82f6',
      weight: seg.level === 'high' ? 6 : 4,
      opacity: 0.75,
    });
    line.bindPopup(`<b>${seg.name}</b><br>Density: ${seg.density}% (<b style="color:${LEVEL_COLORS[seg.level]}">${seg.level.toUpperCase()}</b>)`);
    if (State.activeMapLayer === 'congestion') line.addTo(State.map);
    State.mapLayers.segments.push(line);
  });
}

function toggleLayer(btn, layer) {
  document.querySelectorAll('.map-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  State.activeMapLayer = layer;
  if (!State.map) return;

  if (layer === 'heatmap') {
    State.mapLayers.segments.forEach(l => State.map.removeLayer(l));
    State.mapLayers.heatCircles.forEach(c => c.addTo(State.map));
  } else {
    State.mapLayers.heatCircles.forEach(c => { try { State.map.removeLayer(c); } catch {} });
    State.mapLayers.segments.forEach(l => l.addTo(State.map));
  }
}

function drawComputedRoute(idx) {
  if (!State.map || !State.computedRoutes.length) return;
  State.mapLayers.routeLines.forEach(l => State.map.removeLayer(l));
  State.mapLayers.routeLines = [];

  // Draw non-selected subtly, selected boldly
  State.computedRoutes.forEach((rt, i) => {
    if (!rt.coordinates?.length) return;
    const isSel = i === idx;
    const poly = L.polyline(rt.coordinates, {
      color: isSel ? '#2563eb' : '#94a3b8',
      weight: isSel ? 6 : 3,
      opacity: isSel ? 0.95 : 0.45,
      dashArray: isSel ? null : '6,6',
    }).addTo(State.map);
    State.mapLayers.routeLines.push(poly);
    if (isSel) State.map.fitBounds(poly.getBounds(), { padding: [50, 50] });
  });
}

function selectRoute(card, idx = 0) {
  document.querySelectorAll('.route-card').forEach(c => c.classList.remove('selected'));
  card.classList.add('selected');
  State.selectedRouteIdx = idx;
  drawComputedRoute(idx);
}

function swapLocations() {
  const from = $('routeFrom'), to = $('routeTo');
  if (!from || !to) return;
  const fVal = from.value, tVal = to.value;
  if ([...from.options].some(o => o.value === tVal) && [...to.options].some(o => o.value === fVal)) {
    from.value = tVal;
    to.value = fVal;
    findRoute(true);
  } else {
    showToast('Select valid origin/destination pair', 'info');
  }
}

async function findRoute(silent = false) {
  const source = $('routeFrom')?.value || 'airport';
  const target = $('routeTo')?.value || 'city_center';
  const algorithm = $('routeAlgo')?.value || 'dijkstra';
  const btn = document.querySelector('[onclick="findRoute()"]');
  if (btn && !silent) {
    btn.innerHTML = `<i class="fas fa-spinner fa-spin"></i> Running ${algorithm === 'astar' ? 'A*' : "Dijkstra's"}…`;
    btn.disabled = true;
  }

  try {
    const data = await apiFetch('/route', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source, target, algorithm }),
    });
    renderRouteCards(data);
    if (!silent) showToast(`Computed ${data.routes.length} routes via ${algorithm.toUpperCase()} — saves ${data.time_saved_min} min!`, 'success');
  } catch {
    // Offline fallback multi-point route
    const fc = LOCS[source] || LOCS.airport;
    const tc = LOCS[target] || LOCS.city_center;
    const mid = [(fc[0] + tc[0]) / 2 + 0.015, (fc[1] + tc[1]) / 2 - 0.01];
    renderRouteCards({
      algorithm,
      time_saved_min: 18,
      fuel_saved_liters: 1.1,
      routes: [
        { roads: ['NH-44 Airport Expy', 'Bellary Rd'], node_names: [source, 'Hebbal', target], coordinates: [fc, mid, tc], distance_km: 24.5, duration_min: 31, congestion: 'low' },
        { roads: ['Outer Ring Rd', 'MG Road'], node_names: [source, 'KR Puram', target], coordinates: [fc, tc], distance_km: 28.2, duration_min: 49, congestion: 'medium' },
      ],
    });
  } finally {
    if (btn && !silent) {
      btn.innerHTML = '<i class="fas fa-route"></i> Compute Optimal Routes';
      btn.disabled = false;
    }
  }
}

function renderRouteCards(data) {
  const routes = data.routes || [];
  State.computedRoutes = routes;
  const maxDur = Math.max(...routes.map(r => r.duration_min), 1);

  for (let i = 0; i < 3; i++) {
    const idx = i + 1;
    const rt = routes[i];
    const card = document.querySelectorAll('.route-card')[i];
    if (!rt) {
      if (card) card.style.display = 'none';
      continue;
    }
    if (card) card.style.display = 'block';

    const prefix = i === 0 ? `${data.algorithm === 'astar' ? 'A*' : 'Dijkstra'}: ` : '';
    if ($(`rt${idx}-name`)) $(`rt${idx}-name`).textContent = prefix + (rt.roads?.slice(0, 3).join(' → ') || 'Direct Route');
    if ($(`rt${idx}-path`)) $(`rt${idx}-path`).textContent = rt.node_names?.join(' → ') || '';
    if ($(`rt${idx}-dist`)) $(`rt${idx}-dist`).textContent = `${rt.distance_km} km`;
    if ($(`rt${idx}-time`)) $(`rt${idx}-time`).textContent = `${rt.duration_min} min`;
    if ($(`rt${idx}-eta`)) $(`rt${idx}-eta`).textContent = `ETA: ${rt.duration_min} min`;

    const congEl = $(`rt${idx}-cong`);
    if (congEl) {
      const cls = rt.congestion === 'low' ? 'pill-green' : rt.congestion === 'medium' ? 'pill-orange' : 'pill-red';
      congEl.className = cls;
      congEl.textContent = `● ${rt.congestion.charAt(0).toUpperCase() + rt.congestion.slice(1)}`;
    }
    const barEl = $(`rt${idx}-bar`);
    if (barEl) {
      barEl.style.width = `${Math.round((rt.duration_min / maxDur) * 95)}%`;
      barEl.className = `rcb-fill ${rt.congestion === 'low' ? 'green-fill' : rt.congestion === 'medium' ? 'orange-fill' : 'red-fill'}`;
    }
  }

  if ($('time-saved')) $('time-saved').textContent = `${data.time_saved_min} min`;
  if ($('fuel-saved')) $('fuel-saved').textContent = `${data.fuel_saved_liters}L`;
  drawComputedRoute(0);
}

// ===================== ALERTS =====================
async function fetchAlerts() {
  try {
    const data = await apiFetch('/alerts');
    renderAlerts(data.alerts || []);
  } catch {
    renderAlerts([
      { id: 1, level: 'high', title: 'Heavy Congestion — ORR Silk Board Junction', message: 'Vehicles backed up 3.2 km. Delay ~42 min.', timestamp: 'Just now' },
      { id: 2, level: 'medium', title: 'Moderate Slowdown — MG Road', message: 'Signal optimization active.', timestamp: '5 min ago' },
      { id: 3, level: 'low', title: 'NH-48 — Smooth Flow', message: 'Avg speed 68 km/h.', timestamp: '10 min ago' },
    ]);
  }
}

function renderAlerts(alerts) {
  const list = $('alertsList');
  if (!list) return;
  State.alertCount = alerts.length;
  if ($('alertCount')) $('alertCount').textContent = `${alerts.length} Active`;
  if ($('kpi-alerts')) $('kpi-alerts').textContent = alerts.length;
  if ($('stat-alerts')) $('stat-alerts').textContent = (1840 + alerts.length).toLocaleString();

  list.innerHTML = alerts.map(a => {
    const icon = a.level === 'high' ? 'fa-exclamation-triangle' : a.level === 'medium' ? 'fa-exclamation-circle' : 'fa-info-circle';
    const timeLabel = a.timestamp?.includes('T') ? a.timestamp.slice(11, 19) : (a.timestamp || 'Recent');
    return `
      <div class="alert-item ${a.level}-alert" data-id="${a.id}">
        <div class="ai-icon"><i class="fas ${icon}"></i></div>
        <div class="ai-body"><b>${a.title}</b><p>${a.message}</p></div>
        <div class="ai-right"><span class="ai-time">${timeLabel}</span><button class="dismiss-btn" onclick="dismissAlert(this, ${a.id})"><i class="fas fa-times"></i></button></div>
      </div>`;
  }).join('');
}

async function dismissAlert(btn, id) {
  const item = btn.closest('.alert-item');
  if (item) item.remove();
  if (State.backendOnline && id) {
    try { await apiFetch(`/alerts/${id}`, { method: 'DELETE' }); } catch {}
  }
  const remaining = $('alertsList')?.children.length || 0;
  if ($('alertCount')) $('alertCount').textContent = `${remaining} Active`;
}

async function clearAlerts() {
  if ($('alertsList')) $('alertsList').innerHTML = '';
  if ($('alertCount')) $('alertCount').textContent = '0 Active';
  if (State.backendOnline) {
    try { await apiFetch('/alerts/clear', { method: 'POST' }); } catch {}
  }
  showToast('All alerts cleared', 'info');
}

// ===================== HADOOP MAPREDUCE =====================
async function triggerMapReduce() {
  const btn = $('runMrBtn');
  if (!State.backendOnline) {
    showToast('Start FastAPI backend to execute Python MapReduce over HDFS partitions', 'warning');
    return;
  }
  if (btn) { btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running MapReduce…'; btn.disabled = true; }
  try {
    const res = await apiFetch('/mapreduce/run', { method: 'POST' });
    renderMapReduceResult(res);
    await fetchMapReduceJobs();
    showToast(`MapReduce ${res.job_id} processed ${res.records_processed} HDFS records in ${res.duration_ms} ms!`, 'success');
  } catch (e) {
    showToast('MapReduce execution failed', 'danger');
  } finally {
    if (btn) { btn.innerHTML = '<i class="fas fa-play"></i> Run MapReduce Job'; btn.disabled = false; }
  }
}

function renderMapReduceResult(job) {
  if ($('mrOutMeta')) {
    $('mrOutMeta').textContent = `${job.job_id} · ${job.records_processed} HDFS records · ${job.duration_ms} ms → ${job.output_path || '/aggregated/'}`;
  }
  const grid = $('mrOutputGrid');
  if (!grid || !job.results?.length) return;
  grid.innerHTML = job.results.map(r => `
    <div class="mro-card">
      <h5>${r.road_name || r.road_id}</h5>
      <div class="mro-row"><span>Records Mapped</span><b>${r.records}</b></div>
      <div class="mro-row"><span>Avg Vehicles/hr</span><b>${r.avg_vehicle_count}</b></div>
      <div class="mro-row"><span>Avg Speed</span><b>${r.avg_speed_kmh} km/h</b></div>
      <div class="mro-row"><span>Avg / Peak Density</span><b>${r.avg_density_pct}% / ${r.peak_density_pct}%</b></div>
      <div class="mro-row"><span>Peak Hour</span><b>${r.peak_hour}</b></div>
    </div>
  `).join('');
}

async function fetchMapReduceJobs() {
  try {
    const data = await apiFetch('/mapreduce/jobs');
    const jobs = data.jobs || [];
    const tbl = $('mrJobsTable');
    if (!tbl || !jobs.length) return;
    tbl.innerHTML = `<div class="jt-head"><span>Job ID</span><span>Task</span><span>Records / Time</span><span>Status</span><span>Node</span></div>` +
      jobs.map(j => `
        <div class="jt-row">
          <span class="jid">${j.job_id}</span>
          <span>${j.task_name}</span>
          <div class="jp"><span>${j.records_processed} rec · ${j.duration_ms}ms</span></div>
          <span class="js done">${j.status}</span>
          <span class="jnode">${j.node}</span>
        </div>`).join('');
    if (jobs[0]?.results?.length) renderMapReduceResult(jobs[0]);
  } catch { /* offline */ }
}

async function fetchAnalytics() {
  try {
    const data = await apiFetch('/analytics');
    const dist = data.congestion_distribution;
    if (dist && State.chartInstances.pie) {
      State.chartInstances.pie.data.datasets[0].data = [dist.LOW || 0, dist.MEDIUM || 0, dist.HIGH || 0];
      State.chartInstances.pie.update('none');
    }
    const spd = data.road_avg_speeds;
    if (spd && State.chartInstances.speed) {
      State.chartInstances.speed.data.datasets[0].data = [
        spd.nh48 || 70, spd.mg || 36, spd.orr || 20, 58, 44, 38,
      ];
      State.chartInstances.speed.update('none');
    }
  } catch { /* offline */ }
}

// ===================== NAVIGATION & ANIMATIONS =====================
function initScrollSpy() {
  const links = document.querySelectorAll('.nav-links a');
  window.addEventListener('scroll', () => {
    let cur = '';
    document.querySelectorAll('section[id]').forEach(s => { if (window.scrollY >= s.offsetTop - 110) cur = s.id; });
    links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + cur));
  }, { passive: true });
}

function initHamburger() {
  const btn = $('hamburger'), links = $('navLinks');
  if (btn && links) btn.addEventListener('click', () => links.classList.toggle('open'));
}

function initFadeAnimations() {
  const obs = new IntersectionObserver(entries => {
    entries.forEach((e, i) => {
      if (e.isIntersecting) setTimeout(() => e.target.classList.add('visible'), i * 40);
    });
  }, { threshold: 0.06 });

  document.querySelectorAll('.sensor-card,.kpi-card,.tech-card,.arch-step,.route-card,.mod-card,.skpi').forEach(el => {
    el.classList.add('fade-up');
    obs.observe(el);
  });
}

// ===================== INIT =====================
document.addEventListener('DOMContentLoaded', () => {
  runLoader(async () => {
    initHeroCanvas();
    initCityCanvas();
    initCharts();
    initMap();
    initScrollSpy();
    initHamburger();
    initFadeAnimations();

    await fetchLiveData();
    await loadModelMetrics();
    await fetchAlerts();
    await fetchMapReduceJobs();
    await fetchAnalytics();
    await runPrediction(true);
    await findRoute(true);

    setInterval(fetchLiveData, 5000);
    setInterval(fetchAlerts, 15000);
    setInterval(fetchAnalytics, 15000);

    showToast(
      State.backendOnline
        ? 'Connected to FastAPI + ML + HDFS MapReduce backend!'
        : 'Running in Offline Demo mode — run start_platform.bat for live ML & MapReduce',
      State.backendOnline ? 'success' : 'warning',
      4500
    );
  });
});
