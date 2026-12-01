/* =====================================================
   TrafficIQ v3.5 – Production Full-Stack Client
   Open-Meteo Weather · 6-Corridor Telemetry · DB Explorer
   ML Confusion Matrix & Audit Log · OSRM Street Routing
   ===================================================== */
'use strict';

const API_BASE = window.location.protocol.startsWith('http')
  ? `${window.location.origin}/api`
  : 'http://127.0.0.1:8000/api';

const ROAD_KEYS = ['nh48', 'nh44', 'mg', 'omr', 'hosur', 'orr'];

const State = {
  backendOnline: false,
  theme: 'light',
  currentModel: 'rf',
  modelMetrics: {},
  sensorData: {},
  timeseriesInitialized: false,
  chartInstances: {},
  map: null,
  mapLayers: { segments: [], routeLines: [], markers: [], heatCircles: [] },
  activeMapLayer: 'congestion',
  computedRoutes: [],
  selectedRouteIdx: 0,
};

const $ = id => document.getElementById(id);
const lerp = (a, b, t) => a + (b - a) * t;
const fmtTime = d => d.toTimeString().slice(0, 8);
const getCongLabel = d => (d < 40 ? 'low' : d < 70 ? 'medium' : 'high');
const getCongColor = d => (d < 40 ? '#22c55e' : d < 70 ? '#f59e0b' : '#ef4444');

async function apiFetch(endpoint, options = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  try {
    const res = await fetch(`${API_BASE}${endpoint}`, { ...options, signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      throw new Error(`HTTP ${res.status}${txt ? ': ' + txt.slice(0, 80) : ''}`);
    }
    return await res.json();
  } catch (err) {
    clearTimeout(timer);
    throw err;
  }
}

function setConnectionStatus(online) {
  State.backendOnline = online;
  const pill = $('connPill'), txt = $('connText'), banner = $('offlineBanner');
  if (pill && txt) {
    if (online) {
      pill.classList.remove('offline');
      txt.textContent = 'FastAPI + ML Live';
      if (banner) banner.style.display = 'none';
    } else {
      pill.classList.add('offline');
      txt.textContent = 'Offline Fallback';
      if (banner) banner.style.display = 'flex';
    }
  }
}

function runLoader(doneCb) {
  const bar = $('loaderBar'), status = $('loaderStatus'), screen = $('loaderScreen');
  const steps = [
    [25, 'Connecting to FastAPI & SQLite Cloud DB…'],
    [60, 'Loading Open-Meteo weather & ML evaluation metrics…'],
    [90, 'Initializing 15-junction road graph & OSRM…'],
    [100, 'Ready!'],
  ];
  let i = 0;
  const step = () => {
    if (i >= steps.length) {
      setTimeout(() => { screen?.classList.add('hidden'); doneCb?.(); }, 220);
      return;
    }
    const [pct, msg] = steps[i++];
    if (bar) bar.style.width = `${pct}%`;
    if (status) status.textContent = msg;
    setTimeout(step, 200);
  };
  step();
}

function showToast(msg, type = 'success', dur = 3500) {
  const c = $('toastContainer');
  if (!c) return;
  const icons = { success: 'fa-check-circle', warning: 'fa-exclamation-circle', danger: 'fa-times-circle', info: 'fa-info-circle' };
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.innerHTML = `<i class="fas ${icons[type] || icons.info} toast-icon"></i><span>${msg}</span>`;
  c.appendChild(t);
  requestAnimationFrame(() => t.classList.add('show'));
  setTimeout(() => {
    t.classList.remove('show');
    setTimeout(() => t.remove(), 400);
  }, dur);
}

function toggleTheme() {
  State.theme = State.theme === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', State.theme);
  const btn = $('themeToggle');
  if (btn) btn.innerHTML = State.theme === 'dark' ? '<i class="fas fa-sun"></i>' : '<i class="fas fa-moon"></i>';
}

// ===================== CANVASES =====================
function initHeroCanvas() {
  const canvas = $('heroCanvas');
  if (!canvas) return;
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  const ctx = canvas.getContext('2d');
  const pts = Array.from({ length: 50 }, () => ({
    x: Math.random() * canvas.width, y: Math.random() * canvas.height,
    r: Math.random() * 2 + 0.6, vx: (Math.random() - 0.5) * 0.3, vy: (Math.random() - 0.5) * 0.3,
    a: Math.random() * 0.4 + 0.1,
  }));
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    pts.forEach(p => {
      p.x = (p.x + p.vx + canvas.width) % canvas.width;
      p.y = (p.y + p.vy + canvas.height) % canvas.height;
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(96,165,250,${p.a})`; ctx.fill();
    });
    requestAnimationFrame(draw);
  }
  draw();
}

function initCityCanvas() {
  const canvas = $('cityCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const roads = [
    { x1: 0, y1: 145, x2: W, y2: 145, label: 'NH-48', density: 0.35, key: 'nh48' },
    { x1: 210, y1: 0, x2: 210, y2: H, label: 'ORR', density: 0.82, key: 'orr' },
    { x1: 0, y1: 235, x2: W, y2: 235, label: 'MG Road', density: 0.58, key: 'mg' },
    { x1: 110, y1: 0, x2: 110, y2: H, label: 'NH-44', density: 0.38, key: 'nh44' },
  ];
  const cars = [];
  roads.forEach(r => {
    const isH = r.y1 === r.y2;
    for (let i = 0; i < 6; i++) {
      cars.push({
        x: isH ? Math.random() * W : r.x1 + 2,
        y: isH ? r.y1 - 4 : Math.random() * H,
        dir: i % 2 === 0 ? 1 : -1, road: r, isH,
        color: `hsl(${200 + i * 10},75%,65%)`,
      });
    }
  });
  const getColor = d => (d < 0.4 ? '#22c55e' : d < 0.7 ? '#f59e0b' : '#ef4444');
  function draw() {
    ctx.fillStyle = '#0a0f1e';
    ctx.fillRect(0, 0, W, H);
    roads.forEach(r => {
      if (State.sensorData[r.key]) r.density = State.sensorData[r.key].density / 100;
      ctx.shadowBlur = 12; ctx.shadowColor = getColor(r.density);
      ctx.strokeStyle = getColor(r.density); ctx.lineWidth = 8;
      ctx.beginPath(); ctx.moveTo(r.x1, r.y1); ctx.lineTo(r.x2, r.y2); ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.fillStyle = 'rgba(255,255,255,0.5)'; ctx.font = '10px Inter';
      ctx.fillText(r.label, (r.x1 + r.x2) / 2 + 6, (r.y1 + r.y2) / 2 - 8);
    });
    cars.forEach(car => {
      const spd = Math.max(0.4, 2.3 * (1 - car.road.density * 0.65));
      if (car.isH) {
        car.x = (car.x + spd * car.dir + W + 40) % (W + 40) - 20;
        ctx.fillStyle = car.color; ctx.fillRect(car.x, car.y, 12, 6);
      } else {
        car.y = (car.y + spd * car.dir + H + 40) % (H + 40) - 20;
        ctx.fillStyle = car.color; ctx.fillRect(car.x, car.y, 6, 12);
      }
    });
    requestAnimationFrame(draw);
  }
  draw();
}

// ===================== SPARKLINES & CHARTS =====================
function initSparkline(canvasId, color) {
  const canvas = $(canvasId);
  if (!canvas) return null;
  return new Chart(canvas, {
    type: 'line',
    data: { labels: Array(18).fill(''), datasets: [{ data: [], borderColor: color, borderWidth: 1.8, pointRadius: 0, tension: 0.35, fill: false }] },
    options: { responsive: false, animation: false, plugins: { legend: { display: false } }, scales: { x: { display: false }, y: { display: false } } },
  });
}

function pushSparkData(chart, val, max = 18) {
  if (!chart) return;
  chart.data.datasets[0].data.push(val);
  if (chart.data.datasets[0].data.length > max) chart.data.datasets[0].data.shift();
  chart.update('none');
}

const CD = {
  plugins: { legend: { labels: { font: { family: 'Inter', size: 11 }, boxWidth: 10, usePointStyle: true } } },
  scales: {
    x: { grid: { color: 'rgba(0,0,0,0.04)' }, ticks: { font: { family: 'Inter', size: 10 }, color: '#94a3b8' } },
    y: { grid: { color: 'rgba(0,0,0,0.04)' }, ticks: { font: { family: 'Inter', size: 10 }, color: '#94a3b8' } },
  },
};

function initCharts() {
  State.chartInstances.forecast = new Chart($('forecastChart'), {
    type: 'line',
    data: {
      labels: Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2, '0')}:00`),
      datasets: [{ label: 'Predicted Congestion %', data: Array(24).fill(45), borderColor: '#7c3aed', backgroundColor: 'rgba(124,58,237,0.12)', fill: true, tension: 0.4, pointRadius: 2 }],
    },
    options: { ...CD, responsive: true },
  });

  State.chartInstances.feature = new Chart($('featureChart'), {
    type: 'bar',
    data: { labels: ['Road Density', 'Avg Speed', 'Vehicle Count'], datasets: [{ label: 'Importance %', data: [60, 15, 10], backgroundColor: 'rgba(124,58,237,0.82)', borderRadius: 5 }] },
    options: { ...CD, responsive: true, indexAxis: 'y', plugins: { legend: { display: false } } },
  });

  State.chartInstances.pie = new Chart($('congPieChart'), {
    type: 'doughnut',
    data: { labels: ['LOW', 'MEDIUM', 'HIGH'], datasets: [{ data: [30, 45, 25], backgroundColor: ['#22c55e', '#f59e0b', '#ef4444'], borderWidth: 0 }] },
    options: { responsive: true, cutout: '64%', plugins: { legend: { position: 'bottom' } } },
  });

  State.chartInstances.model = new Chart($('modelChart'), {
    type: 'bar',
    data: { labels: ['Random Forest', 'XGBoost', 'Temporal NN'], datasets: [{ label: 'Test Accuracy %', data: [91.6, 91.9, 91.9], backgroundColor: ['#3b82f6', '#8b5cf6', '#10b981'], borderRadius: 6 }] },
    options: { ...CD, responsive: true, indexAxis: 'y', scales: { x: { min: 80, max: 100, ...CD.scales.x }, y: { grid: { display: false } } } },
  });

  State.chartInstances.realtime = new Chart($('realtimeChart'), {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label: 'NH-48', data: [], borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.08)', fill: true, tension: 0.35, pointRadius: 1.5, borderWidth: 2 },
        { label: 'MG Road', data: [], borderColor: '#a855f7', backgroundColor: 'rgba(168,85,247,0.08)', fill: true, tension: 0.35, pointRadius: 1.5, borderWidth: 2 },
        { label: 'ORR', data: [], borderColor: '#ef4444', backgroundColor: 'rgba(239,68,68,0.08)', fill: true, tension: 0.35, pointRadius: 1.5, borderWidth: 2 },
      ],
    },
    options: { ...CD, responsive: true, animation: false },
  });

  State.chartInstances.speed = new Chart($('speedChart'), {
    type: 'radar',
    data: {
      labels: ['NH-48', 'NH-44', 'MG Road', 'Old Madras', 'Hosur Rd', 'ORR'],
      datasets: [{ label: 'Avg Speed (km/h)', data: [55, 52, 32, 36, 30, 18], borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.16)', pointBackgroundColor: '#3b82f6' }],
    },
    options: { responsive: true, scales: { r: { min: 0, max: 90, ticks: { display: false } } } },
  });

  State.chartInstances.kpiSpark1 = initSparkline('spark-kpi1', '#3b82f6');
  State.chartInstances.kpiSpark2 = initSparkline('spark-kpi2', '#22c55e');
  State.chartInstances.kpiSpark3 = initSparkline('spark-kpi3', '#f59e0b');
  State.chartInstances.kpiSpark4 = initSparkline('spark-kpi4', '#ef4444');
  ROAD_KEYS.forEach(k => {
    State.chartInstances[`s_${k}`] = initSparkline(`spark-${k}`, k === 'orr' ? '#ef4444' : k === 'mg' || k === 'hosur' ? '#f59e0b' : '#3b82f6');
  });
}

// ===================== MODULE 1: LIVE TELEMETRY & DB EXPLORER =====================
function applySensorData(sensors, weather = null, hdfs = null, timeseries = null, segments = null) {
  const timeStr = fmtTime(new Date());

  // Seed sparklines & realtime chart from real DB timeseries once on first load
  if (timeseries && !State.timeseriesInitialized) {
    State.timeseriesInitialized = true;
    ROAD_KEYS.forEach(k => {
      const sc = State.chartInstances[`s_${k}`];
      const series = timeseries[k] || [];
      if (sc && series.length) {
        sc.data.datasets[0].data = series.slice(-18).map(p => p.density);
        sc.update('none');
      }
    });
    const rt = State.chartInstances.realtime;
    if (rt && (timeseries.nh48 || timeseries.orr)) {
      const base = timeseries.nh48 || timeseries.orr;
      rt.data.labels = base.map(p => p.ts);
      rt.data.datasets[0].data = (timeseries.nh48 || []).map(p => p.count);
      rt.data.datasets[1].data = (timeseries.mg || []).map(p => p.count);
      rt.data.datasets[2].data = (timeseries.orr || []).map(p => p.count);
      rt.update('none');
    }
  }

  let totalFlow = 0, speedSum = 0, densSum = 0, activeRoads = 0;

  ROAD_KEYS.forEach(road => {
    const d = sensors[road];
    if (!d) return;
    activeRoads++;
    totalFlow += Number(d.count);
    speedSum += Number(d.speed);
    densSum += Number(d.density);

    const level = getCongLabel(d.density);
    const color = getCongColor(d.density);
    State.sensorData[road] = { ...d, time: timeStr };

    if ($(`${road}-count`)) $(`${road}-count`).textContent = Number(d.count).toLocaleString();
    if ($(`${road}-speed`)) $(`${road}-speed`).textContent = d.speed;
    if ($(`${road}-density`)) $(`${road}-density`).textContent = d.density;
    if ($(`fill-${road}`)) { $(`fill-${road}`).style.width = `${d.density}%`; $(`fill-${road}`).style.background = color; }
    if ($(`label-${road}`)) { $(`label-${road}`).textContent = level.toUpperCase(); $(`label-${road}`).className = `cong-label ${level}`; }
    if ($(`time-${road}`)) $(`time-${road}`).textContent = timeStr;

    const pill = $(`city-${road}`);
    if (pill) {
      const cls = { low: 'green', medium: 'orange', high: 'red' }[level];
      pill.className = `road-pill ${cls}`;
      pill.textContent = `${road === 'nh48' ? 'NH-48' : road === 'mg' ? 'MG Road' : 'ORR'} ● ${level.toUpperCase()}`;
    }
    pushSparkData(State.chartInstances[`s_${road}`], d.density);
  });

  if (activeRoads > 0) {
    const avgSpd = Math.round(speedSum / activeRoads);
    const avgDen = Math.round(densSum / activeRoads);
    if ($('kpi-total')) $('kpi-total').textContent = totalFlow.toLocaleString();
    if ($('kpi-speed')) $('kpi-speed').textContent = `${avgSpd} km/h`;
    if ($('kpi-cong')) $('kpi-cong').textContent = `${avgDen}%`;
    if ($('stat-vehicles')) $('stat-vehicles').textContent = `${totalFlow.toLocaleString()} /hr`;

    pushSparkData(State.chartInstances.kpiSpark1, totalFlow / 100);
    pushSparkData(State.chartInstances.kpiSpark2, avgSpd);
    pushSparkData(State.chartInstances.kpiSpark3, avgDen);
  }

  // Append tick to realtime chart
  const rt = State.chartInstances.realtime;
  if (rt && sensors.nh48 && sensors.mg && sensors.orr) {
    rt.data.labels.push(timeStr);
    rt.data.datasets[0].data.push(sensors.nh48.count);
    rt.data.datasets[1].data.push(sensors.mg.count);
    rt.data.datasets[2].data.push(sensors.orr.count);
    if (rt.data.labels.length > 25) {
      rt.data.labels.shift();
      rt.data.datasets.forEach(ds => ds.data.shift());
    }
    rt.update('none');
  }

  // Real Open-Meteo Weather
  const wSrc = weather || sensors.nh48;
  if (wSrc) {
    const cond = (wSrc.condition || wSrc.weather || 'Clear').toLowerCase();
    const meta = {
      clear: { icon: 'fa-sun', color: '#f59e0b', vis: 'Excellent', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' },
      cloudy: { icon: 'fa-cloud', color: '#94a3b8', vis: 'Good', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' },
      rain: { icon: 'fa-cloud-rain', color: '#3b82f6', vis: 'Moderate', impact: 'MEDIUM', bg: '#fef3c7', tc: '#d97706' },
      fog: { icon: 'fa-smog', color: '#94a3b8', vis: 'Poor', impact: 'HIGH', bg: '#fef2f2', tc: '#dc2626' },
      storm: { icon: 'fa-bolt', color: '#ef4444', vis: 'Poor', impact: 'HIGH', bg: '#fef2f2', tc: '#dc2626' },
    }[cond] || { icon: 'fa-sun', color: '#f59e0b', vis: 'Good', impact: 'LOW', bg: '#dcfce7', tc: '#16a34a' };

    if ($('weather-icon')) { $('weather-icon').className = `fas ${meta.icon}`; $('weather-icon').style.color = meta.color; }
    if ($('weather-temp')) $('weather-temp').textContent = `${wSrc.temperature ?? 23}°C`;
    if ($('weather-humid')) $('weather-humid').textContent = wSrc.humidity ?? 68;
    if ($('weather-wind')) $('weather-wind').textContent = wSrc.wind_speed ?? 11;
    if ($('weather-vis')) $('weather-vis').textContent = meta.vis;
    if ($('weather-cond')) $('weather-cond').textContent = cond.charAt(0).toUpperCase() + cond.slice(1);
    if ($('weather-impact')) {
      $('weather-impact').textContent = meta.impact;
      $('weather-impact').style.background = meta.bg;
      $('weather-impact').style.color = meta.tc;
    }
    if (wSrc.source && $('weatherSourceBadge')) {
      $('weatherSourceBadge').textContent = `● ${wSrc.source.includes('Open-Meteo') ? 'OPEN-METEO LIVE' : 'CACHED'}`;
    }
  }

  // HDFS Stats & Partitions
  if (hdfs) {
    if ($('stor-records')) $('stor-records').textContent = hdfs.db_records.toLocaleString();
    if ($('stat-alerts')) $('stat-alerts').textContent = hdfs.db_records.toLocaleString();
    if ($('stor-hdfs-recs')) $('stor-hdfs-recs').textContent = hdfs.hdfs_records.toLocaleString();
    if ($('stor-size')) $('stor-size').textContent = `${hdfs.total_size_kb} KB`;
    if ($('stor-parts')) $('stor-parts').textContent = hdfs.partition_count;

    const pList = $('hdfsPartitionList');
    if (pList && hdfs.partitions?.length) {
      pList.innerHTML = hdfs.partitions.slice(0, 6).map(p =>
        `<button class="hp-chip" onclick="inspectHdfsPartition('${p.path}', this)" title="Click to preview raw JSONL">${p.path} (${p.size_kb} KB · ${p.records} lines)</button>`
      ).join('');
    }
  }

  if (segments) updateMapSegments(segments);
}

async function inspectHdfsPartition(path, btn) {
  document.querySelectorAll('.hp-chip').forEach(c => c.classList.remove('active'));
  btn?.classList.add('active');
  const pre = $('hdfsPreview');
  if (!pre) return;
  try {
    const data = await apiFetch(`/hdfs/preview?path=${encodeURIComponent(path)}`);
    pre.style.display = 'block';
    pre.textContent = `// ${data.path} (showing last ${data.lines.length} of ${data.total_lines} lines)\n` + data.lines.join('\n');
  } catch {
    showToast('Unable to preview HDFS file offline', 'warning');
  }
}

async function fetchDbRecords() {
  const road = $('dbFilterRoad')?.value || 'all';
  const cong = $('dbFilterCong')?.value || 'all';
  const body = $('dbRecordsBody');
  if (!body) return;
  try {
    const data = await apiFetch(`/records?limit=20&road_id=${road}&congestion=${cong}`);
    const rows = data.records || [];
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--text-muted)">No matching records in Cloud DB</td></tr>';
      return;
    }
    body.innerHTML = rows.map(r => {
      const cls = r.congestion_level === 'LOW' ? 'pill-green' : r.congestion_level === 'MEDIUM' ? 'pill-orange' : 'pill-red';
      const ts = r.timestamp ? r.timestamp.replace('T', ' ').slice(0, 19) : '--';
      return `<tr>
        <td>#${r.id}</td>
        <td style="font-family:'JetBrains Mono',monospace;font-size:0.72rem">${ts}</td>
        <td><b>${r.road_name}</b></td>
        <td>${r.vehicle_count.toLocaleString()}</td>
        <td>${r.avg_speed} km/h</td>
        <td>${r.road_density}%</td>
        <td style="text-transform:capitalize">${r.weather}</td>
        <td><span class="${cls}">${r.congestion_level}</span></td>
      </tr>`;
    }).join('');
  } catch {
    body.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--text-muted)">Start FastAPI backend to browse persisted SQLite Cloud DB rows</td></tr>';
  }
}

async function fetchLiveData() {
  try {
    const data = await apiFetch('/live-data');
    setConnectionStatus(true);
    applySensorData(data.sensors, data.weather, data.hdfs, data.timeseries, data.segments);
    if (data.cloud) renderCloudStatus(data.cloud);
  } catch {
    setConnectionStatus(false);
    // Smooth deterministic offline fallback
    const fallback = {
      nh48: { road_name: 'NH-48 Tumkur Rd', count: 940, speed: 56, density: 33, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
      nh44: { road_name: 'NH-44 Bellary Rd', count: 1080, speed: 52, density: 37, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
      mg: { road_name: 'MG Road', count: 1580, speed: 29, density: 58, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
      omr: { road_name: 'Old Madras Rd', count: 1460, speed: 34, density: 52, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
      hosur: { road_name: 'Hosur Elevated Rd', count: 1790, speed: 28, density: 64, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
      orr: { road_name: 'Outer Ring Road', count: 2340, speed: 16, density: 82, weather: 'clear', temperature: 22, humidity: 74, wind_speed: 11 },
    };
    applySensorData(fallback);
  }
}

async function simulateIngest() {
  try {
    const res = await apiFetch('/ingest', { method: 'POST' });
    applySensorData(res.sensors, null, res.hdfs);
    await fetchDbRecords();
    showToast('Persisted 6 corridor readings to Cloud DB & HDFS!', 'success');
  } catch {
    showToast('Backend offline — start FastAPI via start_platform.bat', 'warning');
  }
}

async function uploadCSV(input) {
  const file = input.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  showToast(`Uploading ${file.name} to HDFS & running MapReduce…`, 'info');
  try {
    const res = await fetch(`${API_BASE}/upload-csv`, { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');
    showToast(`Imported ${data.records_imported} rows & ran MapReduce!`, 'success');
    await fetchLiveData();
    await fetchDbRecords();
    if (data.mapreduce_job) renderMapReduceResult(data.mapreduce_job);
    await fetchMapReduceJobs();
  } catch (e) {
    showToast(e.message || 'Start FastAPI backend to upload CSV', 'danger');
  } finally {
    input.value = '';
  }
}

function exportData() {
  if (State.backendOnline) {
    window.open(`${API_BASE}/export-csv`, '_blank');
    showToast('Exporting persisted Cloud DB CSV…', 'success');
  } else {
    showToast('Start FastAPI backend to export persisted database CSV', 'warning');
  }
}

// ===================== MODULE 2: ML PREDICTION & CONFUSION MATRIX =====================
async function loadModelMetrics() {
  try {
    const data = await apiFetch('/models/metrics');
    State.modelMetrics = data.models || {};
    if ($('datasetBadge')) {
      const src = data.dataset_source ? `${data.dataset_source} · ` : '';
      $('datasetBadge').textContent = `${src}${data.test_rows?.toLocaleString() || '1,200'} Held-Out Test Rows`;
    }
    if ($('stat-accuracy')) $('stat-accuracy').textContent = `${State.modelMetrics.xgb?.accuracy || 91.9}%`;

    if (data.feature_importance && State.chartInstances.feature) {
      const entries = Object.entries(data.feature_importance);
      State.chartInstances.feature.data.labels = entries.map(e => e[0]);
      State.chartInstances.feature.data.datasets[0].data = entries.map(e => e[1]);
      State.chartInstances.feature.update('none');
    }
    if (State.chartInstances.model) {
      State.chartInstances.model.data.datasets[0].data = [
        State.modelMetrics.rf?.accuracy || 91.6,
        State.modelMetrics.xgb?.accuracy || 91.9,
        State.modelMetrics.lstm?.accuracy || 91.9,
      ];
      State.chartInstances.model.update('none');
    }
    renderModelEvaluation();
  } catch { /* offline */ }
}

function renderModelEvaluation() {
  const m = State.modelMetrics[State.currentModel];
  if (!m) return;
  const badges = { rf: ['purple', 'Ensemble'], xgb: ['orange', 'Boosting'], lstm: ['blue', 'Neural Net'] };
  const [cls, lbl] = badges[State.currentModel];
  if ($('modelInfo')) {
    $('modelInfo').innerHTML = `<div class="mi-badge ${cls}">${lbl}</div><span>Test Accuracy: <b>${m.accuracy}%</b></span><span>Weighted F1: <b>${m.f1_score}%</b></span>`;
  }
  if ($('cmModelTitle')) $('cmModelTitle').textContent = m.name || State.currentModel.toUpperCase();

  // Confusion Matrix
  const cmBox = $('confusionMatrixBox');
  if (cmBox && m.confusion_matrix) {
    const labels = ['LOW', 'MED', 'HIGH'];
    let html = `<div class="cm-grid"><div class="cm-hdr">Act\\Pred</div>` + labels.map(l => `<div class="cm-hdr">${l}</div>`).join('');
    m.confusion_matrix.forEach((row, rIdx) => {
      html += `<div class="cm-hdr">${labels[rIdx]}</div>`;
      row.forEach((val, cIdx) => {
        html += `<div class="cm-cell ${rIdx === cIdx ? 'diag' : ''}">${val}</div>`;
      });
    });
    html += '</div>';
    cmBox.innerHTML = html;
  }

  // Per-class Precision / Recall / F1
  const pcBody = $('perClassBody');
  if (pcBody && m.per_class) {
    pcBody.innerHTML = ['LOW', 'MEDIUM', 'HIGH'].map(k => {
      const c = m.per_class[k] || {};
      const pCls = k === 'LOW' ? 'pill-green' : k === 'MEDIUM' ? 'pill-orange' : 'pill-red';
      return `<tr><td><span class="${pCls}">${k}</span></td><td>${c.precision}%</td><td>${c.recall}%</td><td><b>${c.f1}%</b></td><td>${c.support}</td></tr>`;
    }).join('');
  }
}

function prefillMLFromRoad(roadId) {
  const d = State.sensorData[roadId];
  if (!d) { showToast('Telemetry not loaded yet', 'warning'); return; }
  if ($('inp-vehicles')) $('inp-vehicles').value = d.count;
  if ($('inp-speed')) $('inp-speed').value = Math.round(d.speed);
  if ($('inp-density')) $('inp-density').value = Math.round(d.density);
  const w = (d.weather || 'clear').toLowerCase();
  if ($('inp-weather') && [...$('inp-weather').options].some(o => o.value === w)) $('inp-weather').value = w;
  const hr = new Date().getHours();
  if ($('inp-time')) $('inp-time').value = (hr >= 7 && hr <= 10) ? 'morning_peak' : (hr >= 17 && hr <= 20) ? 'evening_peak' : (hr >= 21 || hr < 6) ? 'night' : 'midday';
  updatePrediction();
  runPrediction(false);
  document.getElementById('module2')?.scrollIntoView({ behavior: 'smooth' });
}

function selectModel(btn, model) {
  document.querySelectorAll('.mtab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  State.currentModel = model;
  renderModelEvaluation();
  runPrediction(true);
}

function updatePrediction() {
  ['vehicles', 'speed', 'density'].forEach(p => {
    const el = $(`inp-${p}`), valEl = $(`inp-${p}-val`);
    if (el && valEl) valEl.textContent = el.value;
  });
}

async function runPrediction(silent = false) {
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
    const res = await apiFetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const level = res.congestion_level, score = res.congestion_score;
    const color = level === 'LOW' ? '#22c55e' : level === 'MEDIUM' ? '#f59e0b' : '#ef4444';

    if ($('predLevel')) { $('predLevel').textContent = level; $('predLevel').style.color = color; }
    if ($('gaugePercent')) $('gaugePercent').textContent = `${score}%`;
    if ($('predConf')) $('predConf').textContent = `${res.confidence}%`;
    if ($('confBar')) { $('confBar').style.width = `${score}%`; $('confBar').style.background = color; }
    if ($('probLowBar')) $('probLowBar').style.width = `${res.probabilities.LOW}%`;
    if ($('probLowPct')) $('probLowPct').textContent = `${res.probabilities.LOW}%`;
    if ($('probMedBar')) $('probMedBar').style.width = `${res.probabilities.MEDIUM}%`;
    if ($('probMedPct')) $('probMedPct').textContent = `${res.probabilities.MEDIUM}%`;
    if ($('probHighBar')) $('probHighBar').style.width = `${res.probabilities.HIGH}%`;
    if ($('probHighPct')) $('probHighPct').textContent = `${res.probabilities.HIGH}%`;
    if ($('predVolume')) $('predVolume').textContent = `${Number(res.expected_volume).toLocaleString()} veh/hr`;
    if ($('predAccuracy')) $('predAccuracy').textContent = `${res.model_accuracy}%`;
    if ($('predDelay')) $('predDelay').textContent = `~${res.estimated_delay_min} min`;
    if (res.hourly_forecast && State.chartInstances.forecast) {
      State.chartInstances.forecast.data.datasets[0].data = res.hourly_forecast;
      State.chartInstances.forecast.update('none');
    }
    await fetchPredictionHistory();
    if (!silent) showToast(`${res.model_used.toUpperCase()} predicted ${level} (${res.confidence}% conf) — logged to Cloud DB`, 'success');
  } catch (err) {
    console.error('Prediction error:', err);
    if (!silent) showToast(`Prediction failed (${err.message || 'Backend unreachable'})`, 'warning');
  }
}

function renderCloudStatus(cloud) {
  const modeNames = {
    uci_replay: 'UCI 48k Real Dataset',
    physics: 'Bengaluru Physics + Open-Meteo',
    tomtom: 'TomTom Live Traffic API',
  };
  if ($('activeDataModeLabel')) $('activeDataModeLabel').textContent = modeNames[cloud.data_mode] || cloud.data_mode;
  if ($('dataModeSelect') && $('dataModeSelect').value !== cloud.data_mode) {
    $('dataModeSelect').value = cloud.data_mode;
  }
  if ($('firebaseSyncLabel')) {
    $('firebaseSyncLabel').textContent = cloud.firebase_connected
      ? `Connected (${cloud.synced_batches} batches · ${cloud.last_sync_at || 'ready'})`
      : 'Not Connected (SQLite + HDFS active)';
  }
}

function toggleCloudConfig() {
  const d = $('cloudConfigDrawer');
  if (d) d.style.display = d.style.display === 'none' ? 'flex' : 'none';
}

async function changeDataMode(mode) {
  try {
    const res = await apiFetch('/cloud/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data_mode: mode }),
    });
    renderCloudStatus(res);
    await simulateIngest();
    showToast(`Switched live stream to ${mode}`, 'info');
  } catch {
    showToast('Start FastAPI backend to switch live stream source', 'warning');
  }
}

async function saveCloudConfig() {
  const fb = $('cfgFirebaseUrl')?.value || '';
  const tt = $('cfgTomtomKey')?.value || '';
  try {
    const res = await apiFetch('/cloud/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        firebase_url: fb,
        tomtom_api_key: tt,
        data_mode: tt ? 'tomtom' : undefined,
      }),
    });
    renderCloudStatus(res);
    toggleCloudConfig();
    await simulateIngest();
    showToast('Cloud & API integration saved!', 'success');
  } catch {
    showToast('Backend offline — start FastAPI first', 'warning');
  }
}

async function retrainModels(datasetSource = 'bangalore') {
  const btn = datasetSource === 'uci' ? $('trainUciBtn') : $('retrainBtn');
  const orig = btn ? btn.innerHTML : '';
  if (btn) { btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Training…'; btn.disabled = true; }
  try {
    await apiFetch('/models/retrain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_source: datasetSource }),
    });
    await loadModelMetrics();
    await runPrediction(true);
    showToast(`All 3 ML models trained on ${datasetSource === 'uci' ? 'UCI 48k real dataset' : 'Bengaluru dataset'}!`, 'success');
  } catch {
    showToast('Retraining requires running FastAPI backend', 'warning');
  } finally {
    if (btn) { btn.innerHTML = orig; btn.disabled = false; }
  }
}

async function fetchPredictionHistory() {
  const body = $('predHistoryBody');
  if (!body) return;
  try {
    const data = await apiFetch('/predictions/history');
    const rows = data.history || [];
    body.innerHTML = rows.map(r => {
      const cls = r.predicted_level === 'LOW' ? 'pill-green' : r.predicted_level === 'MEDIUM' ? 'pill-orange' : 'pill-red';
      const ts = r.timestamp ? r.timestamp.slice(11, 19) : '--';
      return `<tr>
        <td style="font-family:'JetBrains Mono',monospace">${ts}</td>
        <td><b>${r.model_name}</b></td>
        <td>${r.vehicle_count}</td>
        <td>${r.avg_speed} km/h</td>
        <td>${r.road_density}%</td>
        <td style="text-transform:capitalize">${r.weather}</td>
        <td><span class="${cls}">${r.predicted_level}</span></td>
        <td>${r.congestion_score}%</td>
        <td>${r.confidence}%</td>
      </tr>`;
    }).join('');
  } catch { /* offline */ }
}

// ===================== MODULE 3: OSRM STREET-SNAPPED ROUTING =====================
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
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { attribution: '© OpenStreetMap', maxZoom: 18 }).addTo(State.map);

  Object.entries(LOCS).forEach(([key, coords]) => {
    const m = L.circleMarker(coords, { radius: 6, color: '#fff', weight: 2, fillColor: '#2563eb', fillOpacity: 0.95 }).addTo(State.map);
    m.bindTooltip(key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()));
    State.mapLayers.markers.push(m);
  });

  [[12.9719, 77.6085, 0.7], [12.9177, 77.6238, 0.95], [12.9591, 77.6974, 0.85], [13.0358, 77.597, 0.35]].forEach(([lat, lng, w]) => {
    State.mapLayers.heatCircles.push(L.circle([lat, lng], {
      radius: 1400 + w * 1800, color: 'transparent', fillColor: w > 0.75 ? '#ef4444' : w > 0.5 ? '#f59e0b' : '#22c55e', fillOpacity: 0.22,
    }));
  });
}

function updateMapSegments(segments) {
  if (!State.map || !segments) return;
  State.mapLayers.segments.forEach(l => State.map.removeLayer(l));
  State.mapLayers.segments = [];
  segments.forEach(seg => {
    const line = L.polyline(seg.coords, { color: LEVEL_COLORS[seg.level] || '#3b82f6', weight: seg.level === 'high' ? 5 : 3.5, opacity: 0.65 });
    line.bindPopup(`<b>${seg.name}</b><br>Flow: ${seg.count} veh/hr · Speed: ${seg.speed} km/h<br>Density: ${seg.density}% (<b style="color:${LEVEL_COLORS[seg.level]}">${seg.level.toUpperCase()}</b>)`);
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

  State.computedRoutes.forEach((rt, i) => {
    if (!rt.coordinates?.length) return;
    const isSel = i === idx;
    const poly = L.polyline(rt.coordinates, {
      color: isSel ? '#2563eb' : '#94a3b8', weight: isSel ? 6 : 3, opacity: isSel ? 0.95 : 0.4, dashArray: isSel ? null : '6,6',
    }).addTo(State.map);
    State.mapLayers.routeLines.push(poly);
    if (isSel) State.map.fitBounds(poly.getBounds(), { padding: [45, 45] });
  });
  renderRouteDetails(State.computedRoutes[idx]);
}

function renderRouteDetails(rt) {
  if (!rt) return;
  if ($('snapBadge')) {
    $('snapBadge').textContent = rt.street_snapped ? 'OSRM Street-Snapped' : 'Junction Graph';
  }
  const segBox = $('routeSegmentsList');
  if (segBox) {
    segBox.innerHTML = (rt.segments || []).map(s => {
      const cls = s.congestion === 'low' ? 'pill-green' : s.congestion === 'medium' ? 'pill-orange' : 'pill-red';
      return `<div class="seg-item"><span><b>${s.road}</b> (${s.from} → ${s.to})</span><span class="${cls}">${s.distance_km} km · ${s.time_min}m</span></div>`;
    }).join('');
  }
  const stepsBox = $('routeStepsList');
  if (stepsBox) {
    stepsBox.innerHTML = (rt.steps || []).map(st => `<li>${st.instruction}<span>${st.distance}</span></li>`).join('');
  }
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
  const f = from.value, t = to.value;
  if ([...from.options].some(o => o.value === t) && [...to.options].some(o => o.value === f)) {
    from.value = t; to.value = f; findRoute(true);
  }
}

async function findRoute(silent = false) {
  const source = $('routeFrom')?.value || 'airport';
  const target = $('routeTo')?.value || 'city_center';
  const algorithm = $('routeAlgo')?.value || 'dijkstra';
  const btn = document.querySelector('[onclick="findRoute()"]');
  if (btn && !silent) { btn.innerHTML = `<i class="fas fa-spinner fa-spin"></i> Computing Street Route…`; btn.disabled = true; }

  try {
    const data = await apiFetch('/route', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source, target, algorithm }) });
    const routes = data.routes || [];
    State.computedRoutes = routes;
    const maxDur = Math.max(...routes.map(r => r.duration_min), 1);

    for (let i = 0; i < 3; i++) {
      const idx = i + 1, rt = routes[i], card = document.querySelectorAll('.route-card')[i];
      if (!rt) { if (card) card.style.display = 'none'; continue; }
      if (card) card.style.display = 'block';
      const prefix = i === 0 ? `${data.algorithm === 'astar' ? 'A*' : 'Dijkstra'}: ` : '';
      if ($(`rt${idx}-name`)) $(`rt${idx}-name`).textContent = prefix + (rt.roads?.slice(0, 3).join(' → ') || 'Direct');
      if ($(`rt${idx}-path`)) $(`rt${idx}-path`).textContent = rt.node_names?.join(' → ') || '';
      if ($(`rt${idx}-dist`)) $(`rt${idx}-dist`).textContent = `${rt.distance_km} km`;
      if ($(`rt${idx}-time`)) $(`rt${idx}-time`).textContent = `${rt.duration_min} min`;
      if ($(`rt${idx}-eta`)) $(`rt${idx}-eta`).textContent = `ETA: ${rt.duration_min} min`;
      const congEl = $(`rt${idx}-cong`);
      if (congEl) {
        congEl.className = rt.congestion === 'low' ? 'pill-green' : rt.congestion === 'medium' ? 'pill-orange' : 'pill-red';
        congEl.textContent = `● ${rt.congestion.toUpperCase()}`;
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
    if (!silent) showToast(`Street-snapped ${algorithm.toUpperCase()} route ready (${routes[0]?.distance_km} km · ${routes[0]?.duration_min} min)`, 'success');
  } catch {
    if (!silent) showToast('Backend offline — start FastAPI for OSRM street routing', 'warning');
  } finally {
    if (btn && !silent) { btn.innerHTML = '<i class="fas fa-route"></i> Compute Street Route'; btn.disabled = false; }
  }
}

// ===================== ALERTS, MAPREDUCE & ANALYTICS =====================
async function fetchAlerts() {
  try {
    const data = await apiFetch('/alerts');
    const alerts = data.alerts || [];
    const list = $('alertsList');
    if (!list) return;
    if ($('alertCount')) $('alertCount').textContent = `${alerts.length} Active`;
    if ($('kpi-alerts')) $('kpi-alerts').textContent = alerts.length;
    list.innerHTML = alerts.map(a => {
      const icon = a.level === 'high' ? 'fa-exclamation-triangle' : a.level === 'medium' ? 'fa-exclamation-circle' : 'fa-info-circle';
      return `<div class="alert-item ${a.level}-alert">
        <div class="ai-icon"><i class="fas ${icon}"></i></div>
        <div class="ai-body"><b>${a.title}</b><p>${a.message}</p></div>
        <div class="ai-right"><span class="ai-time">${a.timestamp?.slice(11, 19) || 'Live'}</span><button class="dismiss-btn" onclick="dismissAlert(this, ${a.id})"><i class="fas fa-times"></i></button></div>
      </div>`;
    }).join('');
  } catch { /* offline */ }
}

async function dismissAlert(btn, id) {
  btn.closest('.alert-item')?.remove();
  try { await apiFetch(`/alerts/${id}`, { method: 'DELETE' }); } catch {}
}

async function clearAlerts() {
  if ($('alertsList')) $('alertsList').innerHTML = '';
  if ($('alertCount')) $('alertCount').textContent = '0 Active';
  try { await apiFetch('/alerts/clear', { method: 'POST' }); } catch {}
}

async function triggerMapReduce() {
  const btn = $('runMrBtn');
  if (btn) { btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running…'; btn.disabled = true; }
  try {
    const res = await apiFetch('/mapreduce/run', { method: 'POST' });
    renderMapReduceResult(res);
    await fetchMapReduceJobs();
    showToast(`MapReduce ${res.job_id} processed ${res.records_processed} HDFS records in ${res.duration_ms} ms!`, 'success');
  } catch {
    showToast('Backend offline', 'warning');
  } finally {
    if (btn) { btn.innerHTML = '<i class="fas fa-play"></i> Run MapReduce Job'; btn.disabled = false; }
  }
}

function renderMapReduceResult(job) {
  if ($('mrOutMeta')) $('mrOutMeta').textContent = `${job.job_id} · ${job.records_processed} HDFS records · ${job.duration_ms} ms → ${job.output_path || '/aggregated/'}`;
  const grid = $('mrOutputGrid');
  if (!grid || !job.results?.length) return;
  grid.innerHTML = job.results.map(r => {
    const cb = r.congestion_breakdown || { LOW: 0, MEDIUM: 0, HIGH: 0 };
    const tot = Math.max(1, cb.LOW + cb.MEDIUM + cb.HIGH);
    return `<div class="mro-card">
      <h5>${r.road_name || r.road_id}</h5>
      <div class="mro-row"><span>Records Mapped</span><b>${r.records}</b></div>
      <div class="mro-row"><span>Avg Vehicles/hr</span><b>${r.avg_vehicle_count}</b></div>
      <div class="mro-row"><span>Avg Speed</span><b>${r.avg_speed_kmh} km/h</b></div>
      <div class="mro-row"><span>Avg / Peak Density</span><b>${r.avg_density_pct}% / ${r.peak_density_pct}%</b></div>
      <div class="mro-row"><span>Peak Hour · L/M/H</span><b>${r.peak_hour} · ${cb.LOW}/${cb.MEDIUM}/${cb.HIGH}</b></div>
      <div class="mro-cong-bar" title="LOW / MEDIUM / HIGH distribution">
        <div style="width:${(cb.LOW / tot) * 100}%;background:#22c55e"></div>
        <div style="width:${(cb.MEDIUM / tot) * 100}%;background:#f59e0b"></div>
        <div style="width:${(cb.HIGH / tot) * 100}%;background:#ef4444"></div>
      </div>
    </div>`;
  }).join('');
}

async function fetchMapReduceJobs() {
  try {
    const data = await apiFetch('/mapreduce/jobs');
    const jobs = data.jobs || [];
    const tbl = $('mrJobsTable');
    if (!tbl || !jobs.length) return;
    tbl.innerHTML = `<div class="jt-head"><span>Job ID</span><span>Task</span><span>Records / Time</span><span>Status</span><span>Node</span></div>` +
      jobs.map(j => `<div class="jt-row"><span class="jid">${j.job_id}</span><span>${j.task_name}</span><div class="jp"><span>${j.records_processed} rec · ${j.duration_ms}ms</span></div><span class="js done">${j.status}</span><span class="jnode">${j.node}</span></div>`).join('');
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
      State.chartInstances.speed.data.datasets[0].data = ROAD_KEYS.map(k => spd[k] || 40);
      State.chartInstances.speed.update('none');
    }
  } catch { /* offline */ }
}

function initScrollSpy() {
  const links = document.querySelectorAll('.nav-links a');
  window.addEventListener('scroll', () => {
    let cur = '';
    document.querySelectorAll('section[id]').forEach(s => { if (window.scrollY >= s.offsetTop - 110) cur = s.id; });
    links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === `#${cur}`));
  }, { passive: true });
}

function initHamburger() {
  const btn = $('hamburger'), links = $('navLinks');
  if (btn && links) btn.addEventListener('click', () => links.classList.toggle('open'));
}

document.addEventListener('DOMContentLoaded', () => {
  runLoader(async () => {
    initHeroCanvas();
    initCityCanvas();
    initCharts();
    initMap();
    initScrollSpy();
    initHamburger();

    await fetchLiveData();
    await fetchDbRecords();
    await loadModelMetrics();
    await fetchAlerts();
    await fetchMapReduceJobs();
    await fetchAnalytics();
    await runPrediction(true);
    await findRoute(true);

    setInterval(fetchLiveData, 5000);
    setInterval(fetchDbRecords, 10000);
    setInterval(fetchAlerts, 15000);
    setInterval(fetchAnalytics, 15000);
  });
});
