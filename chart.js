// Dashboard logic: overview (map + list) + per-district detail panel.

const state = { overview: [], filter: 'all', sort: 'name', selected: null, detailData: null, language: 'en' };

const listEl = document.getElementById('district-list');
const mapGrid = document.getElementById('map-grid');
const mapLoading = document.getElementById('map-loading');
const searchEl = document.getElementById('search');
const logConsole = document.getElementById('log-console');
const detailPanel = document.getElementById('detail-panel');
const riseAlert = document.getElementById('rise-alert');
let chartInstance = null;

const TIER_RANK = { critical: 0, watch: 1, normal: 2, no_data: 3 };
const TIER_CLASS = { critical: 'dot-critical', watch: 'dot-watch', normal: 'dot-normal', no_data: 'dot-nodata' };

function log(stage) {
  const ts = new Date().toISOString().split('T')[1].slice(0, 8);
  logConsole.textContent += `[${ts}] ${stage}\n`;
  logConsole.scrollTop = logConsole.scrollHeight;
}

async function parseApiResponse(response) {
  const text = await response.text();
  // Python's JSON encoder can emit these non-standard numeric values; treat them as unavailable.
  const validJson = text.replace(/(^|[:,\[]\s*)(?:-?Infinity|NaN)(?=\s*[,}\]])/g, '$1null');
  return JSON.parse(validJson);
}

function applyLanguage(language) {
  state.language = language;
  document.documentElement.lang = language;
  document.querySelectorAll('[data-en][data-bn]').forEach(element => {
    element.textContent = element.dataset[language];
  });
  document.querySelectorAll('[data-en-placeholder][data-bn-placeholder]').forEach(element => {
    element.placeholder = element.dataset[`${language}Placeholder`];
  });
  document.querySelectorAll('[data-en-aria-label][data-bn-aria-label]').forEach(element => {
    element.setAttribute('aria-label', element.dataset[`${language}AriaLabel`]);
  });

  const toggle = document.getElementById('language-toggle');
  toggle.setAttribute('aria-pressed', language === 'bn');
  toggle.setAttribute('aria-label', language === 'en' ? 'Switch language to Bangla' : 'Switch language to English');
  toggle.querySelectorAll('[data-lang-code]').forEach(option =>
    option.classList.toggle('lang-code-active', option.dataset.langCode === language));

  try { localStorage.setItem('dashboard-language', language); } catch (_) { /* storage is optional */ }
  if (state.detailData) {
    renderChart(state.detailData.observed, state.detailData.forecast);
    renderTable(state.detailData.observed, state.detailData.forecast);
  }
}

function setTelemetry(t) {
  document.getElementById('tel-version').textContent = t.model_version;
  document.getElementById('tel-env').textContent = t.env;
  document.getElementById('tel-ms').textContent = t.inference_ms;
  document.getElementById('tel-wh').textContent = `${t.input_window}d / ${t.output_horizon}d`;
  document.getElementById('tel-status').textContent = t.status;
}

function visibleRows() {
  const q = searchEl.value.trim().toLowerCase();
  let rows = state.overview.filter(r => !q || r.district.toLowerCase().includes(q));
  if (state.filter === 'critical') rows = rows.filter(r => r.tier === 'critical');
  rows = [...rows].sort((a, b) => {
    if (state.sort === 'risk') return TIER_RANK[a.tier] - TIER_RANK[b.tier];
    return a.district.localeCompare(b.district);
  });
  return rows;
}

function renderCounts(counts) {
  document.getElementById('count-normal').textContent = counts.normal || 0;
  document.getElementById('count-watch').textContent = counts.watch || 0;
  document.getElementById('count-critical').textContent = counts.critical || 0;
  document.getElementById('count-no-data').textContent = counts.no_data || 0;
}

function renderList() {
  const rows = visibleRows();
  listEl.innerHTML = rows.map(r => `
    <button class="list-row ${TIER_CLASS[r.tier]} ${state.selected === r.district ? 'list-row-active' : ''}" data-district="${r.district}">
      <span class="font-mono text-xs text-dim">#${r.id}</span>
      <span class="flex-1 text-left px-2 truncate">${r.district}</span>
      <span class="font-mono text-xs">${r.forecast_mean ?? '-'}</span>
    </button>`).join('');
  listEl.querySelectorAll('[data-district]').forEach(btn =>
    btn.addEventListener('click', () => selectDistrict(btn.dataset.district)));
}

function renderMap() {
  const rows = visibleRows();
  const maxVal = Math.max(1, ...rows.map(r => r.forecast_mean || 0));
  mapGrid.innerHTML = rows.map(r => {
    const size = 14 + Math.round(((r.forecast_mean || 0) / maxVal) * 34);
    return `<button class="map-dot ${TIER_CLASS[r.tier]} ${state.selected === r.district ? 'map-dot-active' : ''}"
              style="width:${size}px;height:${size}px" data-district="${r.district}" title="${r.district}"></button>`;
  }).join('');
  mapGrid.querySelectorAll('[data-district]').forEach(btn =>
    btn.addEventListener('click', () => selectDistrict(btn.dataset.district)));
}

function renderAll() {
  renderList();
  renderMap();
}

async function loadOverview() {
  log('stage=overview_fetch');
  try {
    const res = await fetch('/api/overview');
    const data = await parseApiResponse(res);
    if (!res.ok || data.status !== 'OK') {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }

    state.overview = data.districts.map(row => {
      const hasForecast = Number.isFinite(row.forecast_mean);
      return { ...row, forecast_mean: hasForecast ? row.forecast_mean : null,
        tier: hasForecast ? row.tier : 'no_data' };
    });
    const counts = state.overview.reduce((result, row) => {
      result[row.tier] = (result[row.tier] || 0) + 1;
      return result;
    }, { normal: 0, watch: 0, critical: 0, no_data: 0 });

    renderCounts(counts);
    renderAll();
    document.getElementById('updated-time').textContent =
      new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    document.getElementById('overview-error').classList.add('hidden');
    document.getElementById('no-data-note').classList.toggle('hidden', counts.no_data === 0);
    mapLoading.classList.add('hidden');
    mapGrid.classList.remove('hidden');
    log(`stage=overview_render districts=${state.overview.length} no_data=${counts.no_data}`);
  } catch (error) {
    mapLoading.classList.add('hidden');
    document.getElementById('overview-error').classList.remove('hidden');
    log(`stage=overview_error detail=${error.message}`);
  }
}

function setModelInfoStatus(english, bangla) {
  const status = document.getElementById('model-info-status');
  status.dataset.en = english;
  status.dataset.bn = bangla;
  status.textContent = state.language === 'bn' ? bangla : english;
  status.classList.remove('hidden');
}

async function loadModelInfo() {
  try {
    const response = await fetch('/api/model-info');
    const info = await parseApiResponse(response);
    if (!response.ok && info.status !== 'WARN') {
      throw new Error(info.detail || `HTTP ${response.status}`);
    }

    const config = info.best_config || {};
    document.getElementById('model-cell-type').textContent = config.cell_type || '—';
    document.getElementById('model-hidden-size').textContent = config.hidden_size ?? '—';
    document.getElementById('model-layers').textContent = config.num_layers ?? '—';
    document.getElementById('model-dropout').textContent = config.dropout ?? '—';
    document.getElementById('model-input-window').textContent = info.input_window ?? '—';
    document.getElementById('model-output-horizon').textContent = info.output_horizon ?? '—';

    const metricKeys = ['test_mae', 'test_rmse', 'baseline_mae', 'baseline_rmse'];
    const hasMetrics = info.status === 'OK' && metricKeys.every(key => Number.isFinite(info[key]));
    if (hasMetrics) {
      document.getElementById('model-test-mae').textContent = String(info.test_mae);
      document.getElementById('model-test-rmse').textContent = String(info.test_rmse);
      document.getElementById('model-baseline-mae').textContent = String(info.baseline_mae);
      document.getElementById('model-baseline-rmse').textContent = String(info.baseline_rmse);
      document.getElementById('model-metrics').classList.remove('hidden');
      document.getElementById('model-info-status').classList.add('hidden');
    } else {
      setModelInfoStatus(
        'Test metrics are not yet in metrics.json. Run python write_metrics.py to enter the prior training output; this does not retrain the model.',
        'metrics.json-এ পরীক্ষার ফল এখনো নেই। আগের প্রশিক্ষণের ফল লিখতে python write_metrics.py চালান; এতে মডেল পুনরায় প্রশিক্ষিত হবে না।'
      );
    }

    if (Number.isFinite(info.best_epoch)) {
      document.getElementById('model-best-epoch').textContent = info.best_epoch;
      document.getElementById('model-best-epoch-row').classList.remove('hidden');
    }
  } catch (error) {
    setModelInfoStatus(
      'Model information could not be loaded.',
      'মডেলের তথ্য লোড করা যায়নি।'
    );
  }
}

function renderChart(observed, forecast) {
  const labels = [...observed.map(o => o.date), ...forecast.map(f => f.date)];
  const observedSeries = [...observed.map(o => o.admissions), ...Array(forecast.length).fill(null)];
  const forecastSeries = [...Array(observed.length - 1).fill(null),
                           observed[observed.length - 1].admissions,
                           ...forecast.map(f => f.admissions)];
  if (chartInstance) chartInstance.destroy();
  chartInstance = new Chart(document.getElementById('forecast-chart'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: state.language === 'bn' ? 'পর্যবেক্ষিত' : 'Observed', data: observedSeries, borderColor: '#8fa888', backgroundColor: '#8fa888', pointRadius: 1, tension: 0.1 },
        { label: state.language === 'bn' ? 'পূর্বাভাস' : 'Forecast', data: forecastSeries, borderColor: '#35d5ce', backgroundColor: '#35d5ce', borderDash: [4, 3],
          pointRadius: (ctx) => (ctx.dataIndex >= observed.length - 1 ? 3 : 0), tension: 0.1 },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: '#8a978f', font: { family: 'JetBrains Mono', size: 9 } } } },
      scales: {
        x: { ticks: { color: '#8a978f', font: { size: 8 }, maxRotation: 60 }, grid: { color: '#27362f' } },
        y: { ticks: { color: '#8a978f', font: { size: 9 } }, grid: { color: '#27362f' } },
      },
    },
  });
}

function renderCells(forecast, trailingMean) {
  const cellsEl = document.getElementById('forecast-cells');
  cellsEl.innerHTML = forecast.map((f, i) => {
    const available = Number.isFinite(f.admissions);
    const up = available && f.admissions > trailingMean;
    const value = available ? f.admissions : (state.language === 'bn' ? 'তথ্য নেই' : 'unavailable');
    return `<div class="cell ${available ? (up ? 'cell-up' : 'cell-down') : 'cell-unavailable'}" title="${f.date}: ${value}">${available ? i + 1 : '–'}</div>`;
  }).join('');
}

function renderTable(observed, forecast) {
  const body = document.getElementById('data-table-body');
  const observedLabel = state.language === 'bn' ? 'পর্যবেক্ষিত' : 'observed';
  const forecastLabel = state.language === 'bn' ? 'পূর্বাভাস' : 'forecast';
  body.innerHTML = '';
  for (const row of observed) {
    body.insertAdjacentHTML('beforeend',
      `<tr class="row-observed border-b border-hairline"><td class="py-1 pr-4">${row.date}</td><td class="py-1 pr-4">${observedLabel}</td><td class="py-1 text-right">${Number.isFinite(row.admissions) ? row.admissions : '–'}</td></tr>`);
  }
  for (const row of forecast) {
    body.insertAdjacentHTML('beforeend',
      `<tr class="row-forecast border-b border-hairline"><td class="py-1 pr-4">${row.date}</td><td class="py-1 pr-4">${forecastLabel}</td><td class="py-1 text-right">${Number.isFinite(row.admissions) ? row.admissions : '–'}</td></tr>`);
  }
}

async function selectDistrict(district) {
  state.selected = district;
  renderAll();
  detailPanel.classList.remove('hidden');
  document.getElementById('detail-id').textContent = (state.overview.find(r => r.district === district) || {}).id || '-';
  document.getElementById('detail-name').textContent = district;
  log(`stage=detail_fetch district=${district}`);

  const res = await fetch(`/api/forecast?district=${encodeURIComponent(district)}`);
  const data = await parseApiResponse(res);
  if (!res.ok || data.status !== 'OK') { log(`stage=detail_error detail=${data.detail}`); return; }

  state.detailData = data;
  setTelemetry(data.telemetry);
  renderChart(data.observed, data.forecast);
  renderCells(data.forecast, data.trailing_mean);
  renderTable(data.observed, data.forecast);
  const forecastAvailable = data.forecast.every(row => Number.isFinite(row.admissions));
  document.getElementById('detail-ratio').textContent =
    `${forecastAvailable ? data.forecast_mean : '–'} / ${data.trailing_mean}`;
  riseAlert.classList.toggle('hidden', !forecastAvailable || !data.rise_flag);

  const savedNotes = localStorage.getItem(`notes:${district}`) || '';
  document.getElementById('notes').value = savedNotes;
  log(`stage=detail_render tier=${data.tier}`);
}

document.getElementById('detail-close').addEventListener('click', () => {
  state.selected = null;
  detailPanel.classList.add('hidden');
  renderAll();
});

document.getElementById('notes-save').addEventListener('click', () => {
  if (!state.selected) return;
  localStorage.setItem(`notes:${state.selected}`, document.getElementById('notes').value);
  log(`stage=notes_saved district=${state.selected} (browser-local only)`);
});

document.querySelectorAll('#filter-tabs .tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#filter-tabs .tab').forEach(b => b.classList.remove('tab-active'));
    btn.classList.add('tab-active');
    state.filter = btn.dataset.filter;
    renderAll();
  });
});

document.querySelectorAll('.sort-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.sort-btn').forEach(b => b.classList.remove('sort-active'));
    btn.classList.add('sort-active');
    state.sort = btn.dataset.sort;
    renderAll();
  });
});

searchEl.addEventListener('input', renderAll);

function showLossCurveFallback() {
  const image = document.getElementById('loss-curve-image');
  image.classList.add('hidden');
  document.getElementById('loss-curve-caption').classList.add('hidden');
  document.getElementById('loss-curve-fallback').classList.remove('hidden');
}
const lossCurveImage = document.getElementById('loss-curve-image');
lossCurveImage.addEventListener('error', showLossCurveFallback);
if (lossCurveImage.complete && lossCurveImage.naturalWidth === 0) showLossCurveFallback();

document.getElementById('language-toggle').addEventListener('click', () => {
  applyLanguage(state.language === 'en' ? 'bn' : 'en');
});
let preferredLanguage = 'en';
try {
  preferredLanguage = localStorage.getItem('dashboard-language') === 'bn' ? 'bn' : 'en';
} catch (_) { /* storage is optional */ }
applyLanguage(preferredLanguage);

log('stage=init');
loadOverview();
loadModelInfo();
setInterval(loadOverview, 60000); // refresh the map/list every minute, like the reference dashboard's clock
