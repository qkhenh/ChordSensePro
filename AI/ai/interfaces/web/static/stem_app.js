const MODEL_COLORS = [
  { wave: 'rgba(108, 99, 255, 0.38)', prog: 'rgba(108, 99, 255, 0.92)', cur: '#c7c3ff' },
  { wave: 'rgba(255, 107, 157, 0.38)', prog: 'rgba(255, 107, 157, 0.92)', cur: '#ffc1d7' },
  { wave: 'rgba(34, 197, 94, 0.36)', prog: 'rgba(34, 197, 94, 0.90)', cur: '#bbf7d0' },
  { wave: 'rgba(234, 179, 8, 0.36)', prog: 'rgba(234, 179, 8, 0.90)', cur: '#fef08a' },
  { wave: 'rgba(249, 115, 22, 0.38)', prog: 'rgba(249, 115, 22, 0.92)', cur: '#fed7aa' },
  { wave: 'rgba(168, 85, 247, 0.38)', prog: 'rgba(168, 85, 247, 0.92)', cur: '#e9d5ff' },
  { wave: 'rgba(56, 189, 248, 0.38)', prog: 'rgba(56, 189, 248, 0.92)', cur: '#bae6fd' },
  { wave: 'rgba(244, 63, 94, 0.38)', prog: 'rgba(244, 63, 94, 0.92)', cur: '#fecdd3' },
];

let wsRaw = null;
const mediaRaw = new Audio();
mediaRaw.preload = 'auto';

let modelTracks = {};
let modelOrder = [];
let currentResult = null;
let activeSource = 'raw';
let activeStem = 'harmonic';
let masterVolume = 0.85;
let isSyncing = false;
let switchToken = 0;

function formatTime(s) {
  const safe = Number.isFinite(s) && s >= 0 ? s : 0;
  const m = Math.floor(safe / 60);
  const sec = (safe % 60).toFixed(1);
  return `${m}:${sec.padStart(4, '0')}`;
}

function getAllTracksList() {
  const list = [{ id: 'raw', media: mediaRaw, ws: wsRaw, available: Boolean(mediaRaw.src) }];
  for (const mId of modelOrder) {
    const t = modelTracks[mId];
    if (t) list.push(t);
  }
  return list;
}

function getActiveMedia() {
  if (activeSource !== 'raw' && modelTracks[activeSource] && modelTracks[activeSource].available) {
    return modelTracks[activeSource].media;
  }
  return mediaRaw;
}

function getLoadedMedias() {
  const out = [];
  if (mediaRaw.src) out.push(mediaRaw);
  for (const mId of modelOrder) {
    const t = modelTracks[mId];
    if (t && t.available && t.media.src) {
      out.push(t.media);
    }
  }
  return out;
}

function destroyModelTracks() {
  for (const mId of modelOrder) {
    const t = modelTracks[mId];
    if (!t) continue;
    try {
      t.media.pause();
      t.media.removeAttribute('src');
    } catch (e) {}
    try {
      if (t.ws) t.ws.destroy();
    } catch (e) {}
  }
  modelTracks = {};
  modelOrder = [];
  document.getElementById('modelTracksContainer').innerHTML = '';
}

function applyMuteStates() {
  mediaRaw.muted = activeSource !== 'raw';
  mediaRaw.volume = masterVolume;

  document.getElementById('trackCardRaw').classList.toggle('is-active', activeSource === 'raw');

  for (const mId of modelOrder) {
    const t = modelTracks[mId];
    if (!t) continue;
    const isAct = activeSource === mId && t.available;
    t.media.muted = !isAct;
    t.media.volume = masterVolume;
    t.cardEl.classList.toggle('is-active', isAct);
    t.listenBtnEl.classList.toggle('active', isAct);
    t.listenBtnEl.textContent = isAct ? '🔊 Đang nghe' : '🎧 Nghe';
  }

  for (const btn of document.querySelectorAll('#sourceSwitch .src-btn')) {
    btn.classList.toggle('active', btn.dataset.src === activeSource);
  }

  for (const tr of document.querySelectorAll('#metricsBody tr')) {
    tr.classList.toggle('active-row', tr.dataset.model === activeSource);
  }

  const badge = document.getElementById('activeListenBadge');
  if (activeSource === 'raw') {
    badge.textContent = '🎧 Đang nghe: Raw Gốc';
  } else {
    badge.textContent = `🎧 Đang nghe: ${activeSource} · ${activeStem}`;
  }
}

function syncAllToTime(targetSec) {
  if (isSyncing) return;
  isSyncing = true;
  const clamped = Math.max(0, targetSec);
  for (const m of getLoadedMedias()) {
    try {
      m.currentTime = clamped;
    } catch (e) {}
  }
  setTimeout(() => { isSyncing = false; }, 40);
}

function syncDriftFromMaster() {
  const master = getActiveMedia();
  if (!master || master.paused) return;
  const t = master.currentTime || 0;
  for (const m of getLoadedMedias()) {
    if (m !== master && Math.abs((m.currentTime || 0) - t) > 0.08) {
      try {
        m.currentTime = t;
      } catch (e) {}
    }
  }
}

function playAll() {
  const t = getActiveMedia().currentTime || 0;
  for (const m of getLoadedMedias()) {
    if (Math.abs((m.currentTime || 0) - t) > 0.08) {
      try {
        m.currentTime = t;
      } catch (e) {}
    }
    const p = m.play();
    if (p && typeof p.catch === 'function') p.catch(() => {});
  }
  document.getElementById('playBtn').textContent = '⏸';
}

function pauseAll() {
  mediaRaw.pause();
  for (const mId of modelOrder) {
    if (modelTracks[mId]) modelTracks[mId].media.pause();
  }
  document.getElementById('playBtn').textContent = '▶';
}

function togglePlayPause() {
  const master = getActiveMedia();
  if (!master || !master.src) return;
  if (master.paused) {
    playAll();
  } else {
    pauseAll();
  }
}

function seekBy(deltaSec) {
  const master = getActiveMedia();
  if (!master || !master.src) return;
  const dur = master.duration || 0;
  const next = Math.max(0, Math.min(dur > 0 ? dur : 1e9, (master.currentTime || 0) + deltaSec));
  syncAllToTime(next);
}

function initRawWaveform() {
  if (wsRaw) wsRaw.destroy();
  const timelinePlugin = WaveSurfer.Timeline.create({
    height: 18,
    timeInterval: 5,
    primaryLabelInterval: 10,
    style: { fontSize: '11px', color: '#8888a4' },
  });
  wsRaw = WaveSurfer.create({
    container: '#waveformRaw',
    media: mediaRaw,
    waveColor: 'rgba(34, 211, 238, 0.35)',
    progressColor: 'rgba(34, 211, 238, 0.88)',
    cursorColor: '#ffffff',
    cursorWidth: 2,
    height: 76,
    barWidth: 2,
    barGap: 1,
    barRadius: 2,
    plugins: [timelinePlugin],
  });
  wsRaw.on('interaction', (newTime) => syncAllToTime(newTime));
}

function updateTransportDisplay() {
  const master = getActiveMedia();
  const cur = master && Number.isFinite(master.currentTime) ? master.currentTime : 0;
  const dur = master && Number.isFinite(master.duration) ? master.duration : 0;
  document.getElementById('timeDisplay').textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  syncDriftFromMaster();
}

mediaRaw.addEventListener('timeupdate', updateTransportDisplay);
mediaRaw.addEventListener('ended', pauseAll);

function switchSource(src) {
  if (src !== 'raw') {
    const t = modelTracks[src];
    if (!t || !t.available) return;
  }
  activeSource = src;
  applyMuteStates();
}

function loadMediaAtTime(mediaEl, wsEl, url, peaks, durSec, targetTime, wasPlaying, token) {
  return new Promise((resolve) => {
    mediaEl.src = url;
    wsEl.load(url, peaks ? [peaks] : undefined, durSec);
    const applyTime = () => {
      if (token !== switchToken) {
        resolve();
        return;
      }
      try {
        mediaEl.currentTime = targetTime;
      } catch (e) {}
      if (wasPlaying) {
        const p = mediaEl.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
      resolve();
    };
    if (mediaEl.readyState >= 1) {
      applyTime();
    } else {
      mediaEl.addEventListener('loadedmetadata', applyTime, { once: true });
    }
  });
}

function buildMetricsMatrix(res, stemId) {
  document.getElementById('matrixStemLabel').textContent = stemId;
  const tbody = document.getElementById('metricsBody');
  tbody.innerHTML = '';

  res.models.forEach((m, idx) => {
    const tr = document.createElement('tr');
    tr.dataset.model = m.model;
    const met = m.metrics && m.metrics[stemId] ? m.metrics[stemId] : null;
    const keyNum = idx + 1;

    if (m.error) {
      tr.innerHTML = `
        <td class="mono">${keyNum}</td>
        <td><strong>${m.model}</strong></td>
        <td colspan="6" style="color:var(--red)">Lỗi: ${m.error}</td>
      `;
    } else if (!met) {
      tr.innerHTML = `
        <td class="mono">${keyNum}</td>
        <td><strong>${m.model}</strong></td>
        <td>${m.sources.length} (${m.sources.join(', ')})</td>
        <td class="mono">${(m.elapsed_ms / 1000).toFixed(2)}s</td>
        <td colspan="4" style="color:var(--text-dim)">Model này không tách stem "${stemId}"</td>
      `;
    } else {
      tr.innerHTML = `
        <td class="mono">${keyNum}</td>
        <td><strong>${m.model}</strong></td>
        <td>${m.sources.length} (${m.sources.join(', ')})</td>
        <td class="mono">${(m.elapsed_ms / 1000).toFixed(2)}s</td>
        <td class="mono">${met.rms_dbfs} dBFS</td>
        <td class="mono">${met.peak_dbfs} dBFS</td>
        <td class="mono"><strong>${met.energy_pct}%</strong></td>
        <td>
          <button type="button" class="mini-btn" data-listen="${m.model}">▶ Nghe</button>
          <a class="dl-btn" href="/stem_audio/${res.job_id}/${m.model}/${stemId}?download=1">⬇ WAV</a>
        </td>
      `;
      tr.addEventListener('click', (ev) => {
        if (ev.target.tagName === 'A') return;
        switchSource(m.model);
        if (getActiveMedia().paused) playAll();
      });
    }
    tbody.appendChild(tr);
  });
}

async function selectStem(stemId) {
  if (!currentResult) return;
  activeStem = stemId;
  const token = ++switchToken;

  for (const btn of document.querySelectorAll('#stemPills .stem-pill')) {
    btn.classList.toggle('active', btn.dataset.stem === stemId);
  }

  const master = getActiveMedia();
  const savedTime = master ? (master.currentTime || 0) : 0;
  const wasPlaying = master ? !master.paused : false;
  const durSec = (currentResult.clip_duration_ms || 0) / 1000.0;

  const promises = [];
  for (const mRes of currentResult.models) {
    const t = modelTracks[mRes.model];
    if (!t) continue;
    const peaksMap = currentResult.peaks_by_model[mRes.model] || {};
    const peaks = peaksMap[stemId];

    if (mRes.error || !peaks) {
      t.available = false;
      t.media.pause();
      t.media.removeAttribute('src');
      t.dlEl.style.display = 'none';
      t.listenBtnEl.disabled = true;
      t.statusEl.textContent = mRes.error
        ? `Lỗi: ${mRes.error}`
        : `Không có stem "${stemId}"`;
      if (t.switchBtnEl) t.switchBtnEl.disabled = true;
    } else {
      t.available = true;
      const url = `/stem_audio/${currentResult.job_id}/${encodeURIComponent(mRes.model)}/${encodeURIComponent(stemId)}`;
      const met = mRes.metrics[stemId];
      t.statusEl.textContent = met
        ? `RMS ${met.rms_dbfs} dBFS · Peak ${met.peak_dbfs} dBFS · ${met.energy_pct}%`
        : stemId;
      t.dlEl.href = `${url}?download=1`;
      t.dlEl.style.display = 'inline-block';
      t.listenBtnEl.disabled = false;
      if (t.switchBtnEl) t.switchBtnEl.disabled = false;
      promises.push(loadMediaAtTime(t.media, t.ws, url, peaks, durSec, savedTime, wasPlaying, token));
    }
  }

  if (activeSource !== 'raw' && (!modelTracks[activeSource] || !modelTracks[activeSource].available)) {
    const firstAvail = modelOrder.find((id) => modelTracks[id] && modelTracks[id].available);
    activeSource = firstAvail || 'raw';
  }

  buildMetricsMatrix(currentResult, stemId);
  await Promise.all(promises);
  if (token === switchToken) {
    applyMuteStates();
  }
}

function collectUnionStems(res) {
  const seen = new Set();
  const out = [];
  for (const m of res.models) {
    for (const s of m.stems || []) {
      if (!seen.has(s.id)) {
        seen.add(s.id);
        out.push(s);
      }
    }
  }
  return out;
}

function renderAllModelsResult(res) {
  currentResult = res;
  destroyModelTracks();

  document.getElementById('diagBar').style.display = 'flex';
  const soloChip = document.getElementById('soloChip');
  soloChip.classList.remove('is-solo', 'is-mix');
  if (res.solo_detected) {
    soloChip.textContent = '🎹 Solo / Clean detected (bypass Demucs khi suy luận)';
    soloChip.classList.add('is-solo');
  } else {
    soloChip.textContent = '🥁 Full-Band Mix detected (cần tách stem)';
    soloChip.classList.add('is-mix');
  }

  document.getElementById('songMetaChip').textContent =
    `🎵 ${res.filename} · Tổng ${(res.song_duration_ms / 1000).toFixed(1)}s · ${res.sample_rate} Hz`;
  document.getElementById('clipRangeChip').textContent =
    `✂️ Đoạn so sánh: ${res.clip_start_s}s → ${res.clip_end_s}s (${(res.clip_duration_ms / 1000).toFixed(1)}s)`;
  const sumSec = res.models.reduce((acc, m) => acc + (m.elapsed_ms || 0), 0) / 1000.0;
  document.getElementById('totalTimeChip').textContent =
    `⏱️ Chạy xong ${res.models.length} models trong ${sumSec.toFixed(1)}s`;

  const rawUrl = `/stem_audio/${res.job_id}/raw/raw`;
  const durSec = (res.clip_duration_ms || 0) / 1000.0;
  document.getElementById('rawRangeTag').textContent = `(${res.clip_start_s}s – ${res.clip_end_s}s)`;
  document.getElementById('statusRaw').textContent = `${(durSec).toFixed(1)}s @ ${res.sample_rate} Hz`;
  const dlRaw = document.getElementById('dlRaw');
  dlRaw.href = `${rawUrl}?download=1`;
  dlRaw.style.display = 'inline-block';
  mediaRaw.src = rawUrl;
  wsRaw.load(rawUrl, [res.raw_peaks], durSec);

  const unionStems = collectUnionStems(res);
  const pillsEl = document.getElementById('stemPills');
  pillsEl.innerHTML = '';
  for (const s of unionStems) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `stem-pill${s.is_composite ? ' composite' : ''}`;
    btn.dataset.stem = s.id;
    btn.textContent = s.label;
    btn.addEventListener('click', () => selectStem(s.id));
    pillsEl.appendChild(btn);
  }

  const switchEl = document.getElementById('sourceSwitch');
  switchEl.innerHTML = '';
  const rawSwitchBtn = document.createElement('button');
  rawSwitchBtn.type = 'button';
  rawSwitchBtn.className = 'src-btn';
  rawSwitchBtn.dataset.src = 'raw';
  rawSwitchBtn.textContent = '[0] Raw Gốc';
  rawSwitchBtn.addEventListener('click', () => switchSource('raw'));
  switchEl.appendChild(rawSwitchBtn);

  const tracksContainer = document.getElementById('modelTracksContainer');

  res.models.forEach((mRes, idx) => {
    const keyNum = idx + 1;
    const palette = MODEL_COLORS[idx % MODEL_COLORS.length];

    const swBtn = document.createElement('button');
    swBtn.type = 'button';
    swBtn.className = 'src-btn is-model';
    swBtn.dataset.src = mRes.model;
    swBtn.textContent = `[${keyNum}] ${mRes.model}`;
    swBtn.addEventListener('click', () => switchSource(mRes.model));
    switchEl.appendChild(swBtn);

    const card = document.createElement('div');
    card.className = `track-card is-model${mRes.error ? ' has-error' : ''}`;
    card.dataset.source = mRes.model;

    const head = document.createElement('div');
    head.className = 'track-head';

    const titleGroup = document.createElement('div');
    titleGroup.className = 'track-title-group';
    const keySpan = document.createElement('span');
    keySpan.className = 'key-badge';
    keySpan.textContent = String(keyNum);

    const titleSpan = document.createElement('span');
    titleSpan.className = 'track-title';
    titleSpan.textContent = mRes.model;

    const metaSpan = document.createElement('span');
    metaSpan.className = 'model-pill-meta';
    metaSpan.textContent = mRes.error
      ? 'Lỗi'
      : `${(mRes.elapsed_ms / 1000).toFixed(2)}s · ${mRes.sources.length} stems (${mRes.sources.join(', ')})`;

    titleGroup.appendChild(keySpan);
    titleGroup.appendChild(titleSpan);
    titleGroup.appendChild(metaSpan);

    const actions = document.createElement('div');
    actions.className = 'track-actions';

    const statusSpan = document.createElement('span');
    statusSpan.className = 'track-status';
    statusSpan.textContent = '—';

    const listenBtn = document.createElement('button');
    listenBtn.type = 'button';
    listenBtn.className = 'listen-btn';
    listenBtn.textContent = '🎧 Nghe';
    listenBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      switchSource(mRes.model);
      if (getActiveMedia().paused) playAll();
    });

    const dlBtn = document.createElement('a');
    dlBtn.className = 'dl-btn';
    dlBtn.textContent = '⬇ WAV';
    dlBtn.style.display = 'none';
    dlBtn.addEventListener('click', (ev) => ev.stopPropagation());

    actions.appendChild(statusSpan);
    actions.appendChild(listenBtn);
    actions.appendChild(dlBtn);

    head.appendChild(titleGroup);
    head.appendChild(actions);
    head.addEventListener('click', () => switchSource(mRes.model));

    const waveDiv = document.createElement('div');
    waveDiv.className = 'waveform-box';
    waveDiv.id = `waveform_model_${mRes.model}`;

    card.appendChild(head);
    card.appendChild(waveDiv);
    tracksContainer.appendChild(card);

    const audioEl = new Audio();
    audioEl.preload = 'auto';
    audioEl.addEventListener('timeupdate', updateTransportDisplay);
    audioEl.addEventListener('ended', pauseAll);

    const ws = WaveSurfer.create({
      container: waveDiv,
      media: audioEl,
      waveColor: palette.wave,
      progressColor: palette.prog,
      cursorColor: palette.cur,
      cursorWidth: 2,
      height: 58,
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
    });
    ws.on('interaction', (newTime) => syncAllToTime(newTime));

    modelOrder.push(mRes.model);
    modelTracks[mRes.model] = {
      id: mRes.model,
      media: audioEl,
      ws,
      available: false,
      cardEl: card,
      statusEl: statusSpan,
      listenBtnEl: listenBtn,
      dlEl: dlBtn,
      switchBtnEl: swBtn,
    };
  });

  document.getElementById('auditionRows').style.display = 'flex';
  document.getElementById('metricsCard').style.display = 'block';

  const firstGood = res.models.find((m) => !m.error);
  activeSource = firstGood ? firstGood.model : 'raw';
  const defaultStem = unionStems.find((s) => s.id === 'harmonic')
    ? 'harmonic'
    : (unionStems[0] ? unionStems[0].id : 'vocals');
  selectStem(defaultStem);
}

function getSelectedModelIds() {
  return Array.from(document.querySelectorAll('.model-cb:checked')).map((el) => el.value);
}

function updateSelectedCount() {
  const cbs = document.querySelectorAll('.model-cb');
  for (const cb of cbs) {
    cb.closest('.model-check-pill').classList.toggle('is-checked', cb.checked);
  }
  const checked = getSelectedModelIds();
  document.getElementById('selectedCount').textContent = String(checked.length);
  const songSelected = Boolean(document.getElementById('songSelect').value);
  document.getElementById('runAllBtn').disabled = !songSelected || checked.length === 0;
}

for (const cb of document.querySelectorAll('.model-cb')) {
  cb.addEventListener('change', updateSelectedCount);
}

document.getElementById('selectAllModelsBtn').addEventListener('click', () => {
  for (const cb of document.querySelectorAll('.model-cb')) cb.checked = true;
  updateSelectedCount();
});

document.getElementById('unselectAllModelsBtn').addEventListener('click', () => {
  for (const cb of document.querySelectorAll('.model-cb')) cb.checked = false;
  updateSelectedCount();
});

document.getElementById('trackCardRaw').querySelector('.track-head').addEventListener('click', () => {
  switchSource('raw');
});

function setProgress(pct, text) {
  document.getElementById('loadingText').textContent = text;
  document.getElementById('progressBar').style.width = `${pct}%`;
  document.getElementById('progressPct').textContent = `${pct}%`;
}

document.getElementById('songSelect').addEventListener('change', async (e) => {
  const fn = e.target.value;
  updateSelectedCount();
  pauseAll();
  currentResult = null;
  destroyModelTracks();
  activeSource = 'raw';
  document.getElementById('diagBar').style.display = 'none';
  document.getElementById('auditionRows').style.display = 'none';
  document.getElementById('metricsCard').style.display = 'none';
  document.getElementById('dlRaw').style.display = 'none';
  document.getElementById('rawRangeTag').textContent = '';
  applyMuteStates();

  if (!fn) {
    document.getElementById('statusRaw').textContent = 'Chưa chọn bài hát';
    return;
  }
  document.getElementById('statusRaw').textContent = 'Đang tải waveform gốc...';
  const audioUrl = `/audio/${encodeURIComponent(fn)}`;
  try {
    const resp = await fetch(`/peaks/${encodeURIComponent(fn)}?n=900`);
    const data = await resp.json();
    mediaRaw.src = audioUrl;
    wsRaw.load(audioUrl, [data.peaks]);
    document.getElementById('statusRaw').textContent = 'Sẵn sàng';
  } catch (err) {
    mediaRaw.src = audioUrl;
    wsRaw.load(audioUrl);
    document.getElementById('statusRaw').textContent = 'Sẵn sàng';
  }
});

document.getElementById('uploadBtn').addEventListener('click', () => {
  document.getElementById('uploadInput').click();
});

document.getElementById('uploadInput').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const overlay = document.getElementById('loadingOverlay');
  setProgress(35, `Đang tải file ${file.name} lên server...`);
  overlay.classList.add('show');

  try {
    const form = new FormData();
    form.append('file', file);
    const resp = await fetch('/upload', { method: 'POST', body: form });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || 'Upload thất bại');
    }
    const sel = document.getElementById('songSelect');
    sel.innerHTML = '<option value="">-- Chọn bài hát --</option>';
    for (const s of data.songs) {
      const opt = document.createElement('option');
      opt.value = s.filename;
      opt.textContent = s.name;
      sel.appendChild(opt);
    }
    sel.value = data.filename;
    sel.dispatchEvent(new Event('change'));
  } catch (err) {
    alert('Lỗi upload: ' + err.message);
  } finally {
    overlay.classList.remove('show');
    e.target.value = '';
  }
});

document.getElementById('runAllBtn').addEventListener('click', async () => {
  const fn = document.getElementById('songSelect').value;
  const selectedModels = getSelectedModelIds();
  if (!fn || selectedModels.length === 0) return;

  const clipSeconds = document.getElementById('clipSecondsSelect').value;
  const startSeconds = document.getElementById('startSecondsInput').value.trim();
  const segment = document.getElementById('segmentSelect').value;

  pauseAll();
  const overlay = document.getElementById('loadingOverlay');
  setProgress(2, `Đang khởi tạo tách âm cho ${selectedModels.length} models...`);
  overlay.classList.add('show');

  const qs = new URLSearchParams({
    models: selectedModels.join(','),
    clip_seconds: clipSeconds,
    segment,
  });
  if (startSeconds) qs.set('start_seconds', startSeconds);

  try {
    const startResp = await fetch(`/analyze/${encodeURIComponent(fn)}?${qs.toString()}`);
    const startData = await startResp.json();
    if (!startResp.ok || startData.error) {
      throw new Error(startData.error || 'Không thể khởi chạy job');
    }

    await new Promise((resolve, reject) => {
      const es = new EventSource(`/analyze/stream/${startData.job_id}`);
      es.addEventListener('progress', (ev) => {
        const d = JSON.parse(ev.data);
        setProgress(d.pct, d.msg);
      });
      es.addEventListener('done', (ev) => {
        es.close();
        setProgress(100, 'Hoàn tất!');
        renderAllModelsResult(JSON.parse(ev.data));
        resolve();
      });
      es.addEventListener('error', (ev) => {
        es.close();
        let msg = 'Mất kết nối xử lý';
        if (ev.data) {
          try {
            msg = JSON.parse(ev.data).error || msg;
          } catch (e) {}
        }
        reject(new Error(msg));
      });
    });

    const refreshed = await fetch('/models');
    if (refreshed.ok) {
      const info = await refreshed.json();
      const cacheMap = {};
      for (const m of info.models || []) cacheMap[m.id] = m.cached;
      for (const cb of document.querySelectorAll('.model-cb')) {
        const badge = cb.closest('.model-check-pill').querySelector('.mc-cache');
        if (badge && cb.value in cacheMap) {
          badge.className = `mc-cache ${cacheMap[cb.value] ? 'cached' : 'uncached'}`;
          badge.textContent = cacheMap[cb.value] ? '✓' : '⬇';
        }
      }
    }
  } catch (err) {
    alert('Lỗi tách âm: ' + err.message);
  } finally {
    overlay.classList.remove('show');
  }
});

document.getElementById('playBtn').addEventListener('click', togglePlayPause);
document.getElementById('seekBackBtn').addEventListener('click', () => seekBy(-5));
document.getElementById('seekFwdBtn').addEventListener('click', () => seekBy(5));
document.getElementById('restartBtn').addEventListener('click', () => syncAllToTime(0));

document.getElementById('volumeSlider').addEventListener('input', (e) => {
  masterVolume = parseFloat(e.target.value);
  applyMuteStates();
});

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  if (e.code === 'Space') {
    e.preventDefault();
    togglePlayPause();
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault();
    seekBy(-5);
  } else if (e.code === 'ArrowRight') {
    e.preventDefault();
    seekBy(5);
  } else if (e.key === '0') {
    e.preventDefault();
    switchSource('raw');
  } else if (/^[1-9]$/.test(e.key)) {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < modelOrder.length) {
      e.preventDefault();
      switchSource(modelOrder[idx]);
    }
  }
});

initRawWaveform();
applyMuteStates();
updateSelectedCount();
