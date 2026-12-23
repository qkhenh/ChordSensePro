let wavesurfer = null;
let chords = [];
let chordsB = [];
let compareRows = [];
let isCompareMode = false;
let compareModelAName = '';
let compareModelBName = '';
let compareDemucsAName = '';
let compareDemucsBName = '';
let compareAgreementPct = 0;
let verdicts = {};
let corrections = {};
let feedbacks = {};
let currentSegIdx = -1;
let currentSegIdxB = -1;
let currentCompareRowIdx = -1;
let regionsPlugin = null;

function initWavesurfer() {
  if (wavesurfer) {
    wavesurfer.destroy();
  }

  regionsPlugin = WaveSurfer.Regions.create();
  const timelinePlugin = WaveSurfer.Timeline.create({
    height: 20,
    timeInterval: 5,
    primaryLabelInterval: 10,
    style: { fontSize: '11px', color: '#8888a4' },
  });

  wavesurfer = WaveSurfer.create({
    container: '#waveform',
    waveColor: 'rgba(108, 99, 255, 0.4)',
    progressColor: 'rgba(108, 99, 255, 0.85)',
    cursorColor: '#ff6b9d',
    cursorWidth: 2,
    height: 128,
    barWidth: 2,
    barGap: 1,
    barRadius: 2,
    responsive: true,
    plugins: [regionsPlugin, timelinePlugin],
  });

  wavesurfer.on('timeupdate', onTimeUpdate);
  wavesurfer.on('play', () => { document.getElementById('playBtn').textContent = '⏸'; });
  wavesurfer.on('pause', () => { document.getElementById('playBtn').textContent = '▶'; });

  document.getElementById('volumeSlider').addEventListener('input', (e) => {
    wavesurfer.setVolume(parseFloat(e.target.value));
  });
}

function formatTime(s) {
  const m = Math.floor(s / 60);
  const sec = (s % 60).toFixed(1);
  return `${m}:${sec.padStart(4, '0')}`;
}

function findChordAtMs(list, ms) {
  for (let i = 0; i < list.length; i++) {
    if (ms >= list[i].start_ms && ms < list[i].end_ms) {
      return i;
    }
  }
  return -1;
}

function onTimeUpdate(currentTime) {
  const dur = wavesurfer.getDuration();
  document.getElementById('timeDisplay').textContent =
    `${formatTime(currentTime)} / ${formatTime(dur)}`;
  document.getElementById('currentTime').textContent = formatTime(currentTime);
  const cmpTimeEl = document.getElementById('compareCurrentTime');
  if (cmpTimeEl) cmpTimeEl.textContent = formatTime(currentTime);

  const ms = currentTime * 1000;
  updateChordTimelinePlayhead(ms);

  if (isCompareMode) {
    const idxA = findChordAtMs(chords, ms);
    const idxB = findChordAtMs(chordsB, ms);
    if (idxA !== currentSegIdx || idxB !== currentSegIdxB) {
      currentSegIdx = idxA;
      currentSegIdxB = idxB;
      const cA = idxA >= 0 ? chords[idxA] : null;
      const cB = idxB >= 0 ? chordsB[idxB] : null;
      document.getElementById('currentChordA').textContent = cA ? cA.chord : '—';
      document.getElementById('currentConfA').textContent = cA ? `${(cA.confidence * 100).toFixed(1)}%` : '—';
      document.getElementById('currentChordB').textContent = cB ? cB.chord : '—';
      document.getElementById('currentConfB').textContent = cB ? `${(cB.confidence * 100).toFixed(1)}%` : '—';
      const badge = document.getElementById('compareMatchBadge');
      badge.classList.remove('match', 'diff');
      if (cA && cB) {
        if (cA.chord === cB.chord) {
          badge.textContent = '✓ Trùng khớp';
          badge.classList.add('match');
        } else {
          badge.textContent = '≠ Khác nhau';
          badge.classList.add('diff');
        }
      } else {
        badge.textContent = '—';
      }
    }

    const rowIdx = findChordAtMs(compareRows, ms);
    if (rowIdx !== currentCompareRowIdx) {
      currentCompareRowIdx = rowIdx;
      highlightCompareRow(rowIdx);
    }
    return;
  }

  const segIdx = findChordAtMs(chords, ms);
  if (segIdx !== currentSegIdx) {
    currentSegIdx = segIdx;
    highlightRow(segIdx);
    if (segIdx >= 0) {
      const c = chords[segIdx];
      document.getElementById('currentChord').textContent = c.chord;
      document.getElementById('currentConf').textContent = (c.confidence * 100).toFixed(1) + '%';
      document.getElementById('currentSegIdx').textContent = `${segIdx + 1} / ${chords.length}`;
    } else {
      document.getElementById('currentChord').textContent = '—';
      document.getElementById('currentConf').textContent = '—';
      document.getElementById('currentSegIdx').textContent = '—';
    }
  }
}

function highlightRow(idx) {
  document.querySelectorAll('#resultsBody tr').forEach((row, i) => {
    row.classList.toggle('active-row', i === idx);
  });
}

function highlightCompareRow(rowIdx) {
  document.querySelectorAll('#compareResultsBody tr').forEach((row) => {
    const idx = parseInt(row.dataset.rowIdx, 10);
    row.classList.toggle('active-row', idx === rowIdx);
  });
}

function togglePlay() {
  if (wavesurfer) wavesurfer.playPause();
}

function skipBack() {
  if (wavesurfer) {
    const t = Math.max(0, wavesurfer.getCurrentTime() - 5);
    wavesurfer.seekTo(t / wavesurfer.getDuration());
  }
}

function skipForward() {
  if (wavesurfer) {
    const dur = wavesurfer.getDuration();
    const t = Math.min(dur, wavesurfer.getCurrentTime() + 5);
    wavesurfer.seekTo(t / dur);
  }
}

function seekTo(ms) {
  if (wavesurfer) {
    const dur = wavesurfer.getDuration();
    wavesurfer.seekTo((ms / 1000) / dur);
  }
}

let currentModelName = document.getElementById('modelBadge').textContent.trim();

const modelSelectEl = document.getElementById('modelSelect');
if (modelSelectEl) {
  modelSelectEl.addEventListener('change', async (e) => {
    const filename = e.target.value;
    if (!filename || filename === currentModelName) return;

    const overlay = document.getElementById('loadingOverlay');
    const loadingText = document.getElementById('loadingText');
    const progressFill = document.getElementById('progressBarFill');

    overlay.classList.remove('hidden');
    loadingText.textContent = `🔄 Đang nạp model ${filename}...`;
    progressFill.style.width = '40%';
    modelSelectEl.disabled = true;

    try {
      const r = await fetch('/models/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || 'Không thể đổi model');
      currentModelName = data.model;
      document.getElementById('modelBadge').textContent = data.model;
      progressFill.style.width = '100%';
    } catch (err) {
      modelSelectEl.value = currentModelName;
      alert('Lỗi đổi model: ' + err.message);
    } finally {
      modelSelectEl.disabled = false;
      overlay.classList.add('hidden');
    }
  });
}

document.getElementById('songSelect').addEventListener('change', (e) => {
  document.getElementById('analyzeBtn').disabled = !e.target.value;
});

const diffOnlyToggleEl = document.getElementById('diffOnlyToggle');
if (diffOnlyToggleEl) {
  diffOnlyToggleEl.addEventListener('change', () => {
    renderCompareTable();
  });
}

function syncStemSelectorsState() {
  const useDemucs = Boolean(document.getElementById('demucsToggle')?.checked);
  const cmpVal = (document.getElementById('compareModelSelect')?.value || '').trim();
  const selA = document.getElementById('demucsModelSelect');
  const selB = document.getElementById('demucsModelSelectB');
  if (selA) selA.disabled = !useDemucs;
  if (selB) selB.disabled = !useDemucs || !cmpVal;
}

const demucsToggleEl = document.getElementById('demucsToggle');
if (demucsToggleEl) demucsToggleEl.addEventListener('change', syncStemSelectorsState);
const compareModelSelectEl = document.getElementById('compareModelSelect');
if (compareModelSelectEl) compareModelSelectEl.addEventListener('change', syncStemSelectorsState);
syncStemSelectorsState();

document.getElementById('analyzeBtn').addEventListener('click', async () => {
  const filename = document.getElementById('songSelect').value;
  if (!filename) return;

  const useDemucs = document.getElementById('demucsToggle').checked;
  const demucsModel = document.getElementById('demucsModelSelect').value || 'htdemucs_ft';
  const compareModel = (document.getElementById('compareModelSelect')?.value || '').trim();
  const demucsModelB = document.getElementById('demucsModelSelectB')?.value || demucsModel;
  const overlay = document.getElementById('loadingOverlay');
  const loadingText = document.getElementById('loadingText');
  const progressFill = document.getElementById('progressBarFill');

  overlay.classList.remove('hidden');
  loadingText.textContent = '🚀 Đang khởi động job...';
  progressFill.style.width = '2%';

  chords = [];
  chordsB = [];
  compareRows = [];
  isCompareMode = false;
  verdicts = {};
  corrections = {};
  feedbacks = {};
  currentSegIdx = -1;
  currentSegIdxB = -1;
  currentCompareRowIdx = -1;

  let jobId;
  try {
    let url = `/analyze/${encodeURIComponent(filename)}?demucs=${useDemucs}&demucs_model=${encodeURIComponent(demucsModel)}`;
    if (compareModel) {
      url += `&compare_model=${encodeURIComponent(compareModel)}&demucs_model_b=${encodeURIComponent(demucsModelB)}&demucs_b=${useDemucs}`;
    }
    const r = await fetch(url);
    if (!r.ok) throw new Error(await r.text());
    const j = await r.json();
    jobId = j.job_id;
  } catch (err) {
    overlay.classList.add('hidden');
    alert('Lỗi khởi động: ' + err.message);
    return;
  }

  const es = new EventSource(`/analyze/stream/${jobId}`);

  es.addEventListener('progress', (e) => {
    const d = JSON.parse(e.data);
    loadingText.textContent = d.msg;
    progressFill.style.width = (d.pct || 0) + '%';
  });

  es.addEventListener('done', async (e) => {
    es.close();
    const data = JSON.parse(e.data);

    chords = data.chords || [];
    chordsB = Array.isArray(data.chords_b) ? data.chords_b : [];
    isCompareMode = Boolean(data.model_b && Array.isArray(data.chords_b));
    compareModelAName = data.model_a || currentModelName;
    compareModelBName = data.model_b || '';
    compareDemucsAName = data.demucs_a || (useDemucs ? demucsModel : 'off');
    compareDemucsBName = data.demucs_b || (useDemucs ? demucsModelB : 'off');

    progressFill.style.width = '95%';
    loadingText.textContent = '📊 Đang hiển thị waveform...';

    initWavesurfer();
    const durationSec = data.duration_ms / 1000;
    const peaks = (data.peaks && data.peaks.length > 0) ? [data.peaks] : null;

    await new Promise((resolve, reject) => {
      wavesurfer.on('ready', resolve);
      wavesurfer.on('error', reject);
      if (peaks) {
        wavesurfer.load(`/audio/${filename}`, peaks, durationSec);
      } else {
        wavesurfer.load(`/audio/${filename}`);
      }
    });

    if (isCompareMode) {
      compareRows = buildCompareRows(chords, chordsB, data.duration_ms);
      drawChordRegions();
      drawChordTimeline(data.duration_ms);
      renderCompareTable();

      document.getElementById('singleChordDisplay').style.display = 'none';
      document.getElementById('compareChordDisplay').style.display = 'flex';
      document.getElementById('compareLabelA').textContent = `Model A · ${compareModelAName} [${compareDemucsAName}]`;
      document.getElementById('compareLabelB').textContent = `Model B · ${compareModelBName} [${compareDemucsBName}]`;
      document.getElementById('thModelA').textContent = `A: ${compareModelAName} [${compareDemucsAName}]`;
      document.getElementById('thModelB').textContent = `B: ${compareModelBName} [${compareDemucsBName}]`;

      document.getElementById('statsRow').style.display = 'none';
      document.getElementById('tableWrapper').style.display = 'none';
      document.getElementById('compareStatsRow').style.display = 'flex';
      document.getElementById('compareTableWrapper').style.display = 'block';

      const diffCount = compareRows.filter((r) => !r.match).length;
      document.getElementById('statAgreement').textContent = `${compareAgreementPct.toFixed(1)}%`;
      document.getElementById('statTotalA').textContent = chords.length;
      document.getElementById('statTotalB').textContent = chordsB.length;
      document.getElementById('statDiffCount').textContent = diffCount;
      document.getElementById('statCompareTime').textContent =
        `${data.elapsed_a_ms}ms / ${data.elapsed_b_ms}ms`;
    } else {
      drawChordRegions();
      drawChordTimeline(data.duration_ms);
      renderTable();

      document.getElementById('singleChordDisplay').style.display = 'flex';
      document.getElementById('compareChordDisplay').style.display = 'none';
      document.getElementById('compareStatsRow').style.display = 'none';
      document.getElementById('compareTableWrapper').style.display = 'none';

      document.getElementById('statsRow').style.display = 'flex';
      document.getElementById('tableWrapper').style.display = 'block';
      document.getElementById('statTotal').textContent = chords.length;
      document.getElementById('statInferTime').textContent = data.elapsed_ms + 'ms';
      updateStats();
    }

    progressFill.style.width = '100%';
    overlay.classList.add('hidden');
  });

  es.addEventListener('error', (e) => {
    es.close();
    overlay.classList.add('hidden');
    try {
      const d = JSON.parse(e.data);
      alert('Lỗi: ' + (d.error || 'Unknown'));
    } catch {
      alert('Lỗi khi phân tích. Xem console để biết thêm.');
    }
    console.error('SSE error', e);
  });
});

function buildCompareRows(listA, listB, durMs) {
  const pts = new Set();
  listA.forEach((c) => {
    pts.add(Math.round(c.start_ms));
    pts.add(Math.round(c.end_ms));
  });
  listB.forEach((c) => {
    pts.add(Math.round(c.start_ms));
    pts.add(Math.round(c.end_ms));
  });
  const sorted = Array.from(pts).sort((a, b) => a - b);
  const raw = [];
  for (let i = 0; i < sorted.length - 1; i++) {
    const s = sorted[i];
    const e = sorted[i + 1];
    if (e - s < 40) continue;
    const mid = 0.5 * (s + e);
    const idxA = findChordAtMs(listA, mid);
    const idxB = findChordAtMs(listB, mid);
    const cA = idxA >= 0 ? listA[idxA] : null;
    const cB = idxB >= 0 ? listB[idxB] : null;
    const chordA = cA ? cA.chord : '—';
    const chordB = cB ? cB.chord : '—';
    if (chordA === '—' && chordB === '—') continue;
    raw.push({
      start_ms: s,
      end_ms: e,
      chord_a: chordA,
      conf_a: cA ? cA.confidence : 0,
      chord_b: chordB,
      conf_b: cB ? cB.confidence : 0,
      match: chordA === chordB,
    });
  }

  const merged = [];
  for (const row of raw) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      prev.chord_a === row.chord_a &&
      prev.chord_b === row.chord_b &&
      Math.abs(prev.end_ms - row.start_ms) <= 60
    ) {
      prev.end_ms = row.end_ms;
      prev.conf_a = Math.max(prev.conf_a, row.conf_a);
      prev.conf_b = Math.max(prev.conf_b, row.conf_b);
    } else {
      merged.push({ ...row });
    }
  }

  let matchDur = 0;
  let totalDur = 0;
  merged.forEach((r) => {
    const d = r.end_ms - r.start_ms;
    totalDur += d;
    if (r.match) matchDur += d;
  });
  compareAgreementPct = totalDur > 0 ? (matchDur / totalDur) * 100 : (durMs > 0 ? 0 : 100);
  return merged;
}

const REGION_COLORS = [
  'rgba(108,99,255,0.18)',
  'rgba(255,107,157,0.18)',
  'rgba(34,197,94,0.18)',
  'rgba(234,179,8,0.18)',
  'rgba(99,220,255,0.18)',
  'rgba(255,159,64,0.18)',
];

const BLOCK_COLORS = [
  '#4f46e5','#7c3aed','#db2777','#059669','#d97706',
  '#0891b2','#dc2626','#16a34a','#9333ea','#c2410c',
  '#0284c7','#65a30d','#b45309','#6d28d9','#047857',
];

function drawChordRegions() {
  if (!regionsPlugin) return;
  regionsPlugin.clearRegions();

  if (isCompareMode) {
    compareRows.forEach((r) => {
      if (!r.match) {
        regionsPlugin.addRegion({
          start: r.start_ms / 1000,
          end: r.end_ms / 1000,
          color: 'rgba(234,179,8,0.22)',
          drag: false,
          resize: false,
        });
      }
    });
    return;
  }

  chords.forEach((c, i) => {
    regionsPlugin.addRegion({
      start: c.start_ms / 1000,
      end: c.end_ms / 1000,
      color: REGION_COLORS[i % REGION_COLORS.length],
      drag: false,
      resize: false,
    });
  });
}

let totalDurationMs = 0;
const MIN_BLOCK_PX = 72;
let timelineWidthPx = 0;

function renderTimelineTrack(container, playhead, list, otherList) {
  container.innerHTML = '';
  container.appendChild(playhead);
  container.style.width = timelineWidthPx + 'px';

  list.forEach((c, i) => {
    const leftPx = (c.start_ms / totalDurationMs) * timelineWidthPx;
    const widthPx = Math.max(2, ((c.end_ms - c.start_ms) / totalDurationMs) * timelineWidthPx);
    const color = BLOCK_COLORS[i % BLOCK_COLORS.length];

    const block = document.createElement('div');
    block.className = 'chord-block';
    if (otherList && otherList.length) {
      const mid = 0.5 * (c.start_ms + c.end_ms);
      const oIdx = findChordAtMs(otherList, mid);
      const oChord = oIdx >= 0 ? otherList[oIdx].chord : null;
      if (oChord && oChord !== c.chord) {
        block.classList.add('diff-block');
      }
    }
    block.style.left = leftPx + 'px';
    block.style.width = widthPx + 'px';
    block.style.background = color;
    block.dataset.idx = i;
    block.title = `${c.chord}  ${(c.start_ms / 1000).toFixed(2)}s – ${(c.end_ms / 1000).toFixed(2)}s  conf: ${(c.confidence * 100).toFixed(1)}%`;

    const label = document.createElement('span');
    label.textContent = c.chord;
    block.appendChild(label);

    block.addEventListener('click', () => seekTo(c.start_ms));
    container.appendChild(block);
  });
}

function drawChordTimeline(durMs) {
  const scrollEl = document.getElementById('chordTimelineScroll');
  const containerA = document.getElementById('chordTimeline');
  const playheadA = document.getElementById('chordPlayhead');
  const rowB = document.getElementById('chordTimelineRowB');
  const containerB = document.getElementById('chordTimelineB');
  const playheadB = document.getElementById('chordPlayheadB');
  const labelA = document.getElementById('trackLabelA');
  const labelB = document.getElementById('trackLabelB');

  const maxEndA = chords.length ? chords[chords.length - 1].end_ms : 0;
  const maxEndB = chordsB.length ? chordsB[chordsB.length - 1].end_ms : 0;
  totalDurationMs = Math.max(durMs || 0, maxEndA, maxEndB);
  if (!totalDurationMs) return;

  const viewW = scrollEl.clientWidth || 800;
  const maxBlocks = Math.max(chords.length, isCompareMode ? chordsB.length : 0, 1);
  timelineWidthPx = Math.max(viewW, maxBlocks * MIN_BLOCK_PX);

  renderTimelineTrack(containerA, playheadA, chords, isCompareMode ? chordsB : null);

  if (isCompareMode) {
    labelA.style.display = 'inline-block';
    labelA.textContent = `A · ${compareModelAName} [${compareDemucsAName}] (${chords.length} đoạn)`;
    rowB.style.display = 'block';
    labelB.textContent = `B · ${compareModelBName} [${compareDemucsBName}] (${chordsB.length} đoạn)`;
    renderTimelineTrack(containerB, playheadB, chordsB, chords);
    document.getElementById('chordTimelineInfo').textContent =
      `A: ${chords.length} đoạn · B: ${chordsB.length} đoạn · viền vàng = lệch giữa 2 model`;
  } else {
    labelA.style.display = 'none';
    rowB.style.display = 'none';
    document.getElementById('chordTimelineInfo').textContent =
      `${chords.length} hợp âm · scroll ngang để xem toàn bộ`;
  }
  document.getElementById('chordTimelineWrap').style.display = 'block';
}

function updateChordTimelinePlayhead(currentMs) {
  if (!totalDurationMs || !timelineWidthPx) return;
  const px = Math.min(timelineWidthPx, (currentMs / totalDurationMs) * timelineWidthPx);
  const playheadA = document.getElementById('chordPlayhead');
  if (playheadA) playheadA.style.left = px + 'px';
  const playheadB = document.getElementById('chordPlayheadB');
  if (playheadB && isCompareMode) playheadB.style.left = px + 'px';

  const scrollEl = document.getElementById('chordTimelineScroll');
  document.querySelectorAll('#chordTimeline .chord-block').forEach((el, i) => {
    const c = chords[i];
    if (!c) return;
    const isActive = currentMs >= c.start_ms && currentMs < c.end_ms;
    el.classList.toggle('active-block', isActive);
    if (isActive && scrollEl) {
      const elLeft = parseFloat(el.style.left);
      const viewLeft = scrollEl.scrollLeft;
      const viewRight = viewLeft + scrollEl.clientWidth;
      if (elLeft < viewLeft + 40 || elLeft > viewRight - 100) {
        scrollEl.scrollTo({ left: Math.max(0, elLeft - scrollEl.clientWidth / 2), behavior: 'smooth' });
      }
    }
  });

  if (isCompareMode) {
    document.querySelectorAll('#chordTimelineB .chord-block').forEach((el, i) => {
      const c = chordsB[i];
      if (!c) return;
      const isActive = currentMs >= c.start_ms && currentMs < c.end_ms;
      el.classList.toggle('active-block', isActive);
    });
  }
}

function renderCompareTable() {
  const tbody = document.getElementById('compareResultsBody');
  if (!tbody) return;
  tbody.innerHTML = '';
  const diffOnly = Boolean(document.getElementById('diffOnlyToggle')?.checked);

  let displayNum = 0;
  compareRows.forEach((r, idx) => {
    if (diffOnly && r.match) return;
    displayNum += 1;
    const tr = document.createElement('tr');
    tr.dataset.rowIdx = idx;
    tr.className = r.match ? 'match-row' : 'diff-row';

    const startS = (r.start_ms / 1000).toFixed(2);
    const endS = (r.end_ms / 1000).toFixed(2);
    const durS = ((r.end_ms - r.start_ms) / 1000).toFixed(2);
    const confA = r.conf_a ? ` <span style="color:var(--text-dim);font-size:0.75rem">(${(r.conf_a * 100).toFixed(0)}%)</span>` : '';
    const confB = r.conf_b ? ` <span style="color:var(--text-dim);font-size:0.75rem">(${(r.conf_b * 100).toFixed(0)}%)</span>` : '';
    const statusHtml = r.match
      ? '<span class="status-pill match">✓ Trùng</span>'
      : '<span class="status-pill diff">≠ Khác</span>';

    tr.innerHTML = `
      <td style="color:var(--text-dim)">${displayNum}</td>
      <td><button class="seek-btn" onclick="seekTo(${r.start_ms})">${startS}s</button></td>
      <td>${endS}s</td>
      <td style="color:var(--text-dim)">${durS}s</td>
      <td class="chord-cell">${r.chord_a}${confA}</td>
      <td class="chord-cell-b">${r.chord_b}${confB}</td>
      <td>${statusHtml}</td>
      <td><button class="seek-btn" onclick="seekTo(${r.start_ms})">▶</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderTable() {
  const tbody = document.getElementById('resultsBody');
  tbody.innerHTML = '';

  chords.forEach((c, i) => {
    const tr = document.createElement('tr');
    tr.dataset.idx = i;

    const startS = (c.start_ms / 1000).toFixed(2);
    const endS = (c.end_ms / 1000).toFixed(2);
    const confPct = (c.confidence * 100).toFixed(1);
    const barWidth = Math.max(4, Math.round(c.confidence * 100));

    tr.innerHTML = `
      <td style="color:var(--text-dim)">${i + 1}</td>
      <td><button class="seek-btn" onclick="seekTo(${c.start_ms})">${startS}s</button></td>
      <td>${endS}s</td>
      <td class="chord-cell">${c.chord}</td>
      <td>
        <span style="margin-right:6px">${confPct}%</span>
        <span class="conf-bar" style="width:${barWidth}px;opacity:${0.4 + c.confidence * 0.6}"></span>
      </td>
      <td>
        <div class="verdict-btns">
          <button class="v-correct" onclick="setVerdict(${i},'correct')" title="Đúng">✓</button>
          <button class="v-incorrect" onclick="setVerdict(${i},'incorrect')" title="Sai">✗</button>
        </div>
      </td>
      <td>
        <input class="feedback-input correction-input" placeholder="Hợp âm đúng..."
               data-idx="${i}" oninput="setCorrection(${i}, this.value)"
               style="display:none;max-width:120px">
      </td>
      <td>
        <input class="feedback-input" placeholder="Ghi chú..."
               data-idx="${i}" oninput="setFeedback(${i}, this.value)">
      </td>
      <td><button class="seek-btn" onclick="seekTo(${c.start_ms})">▶</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function setVerdict(idx, verdict) {
  if (verdicts[idx] === verdict) {
    delete verdicts[idx];
  } else {
    verdicts[idx] = verdict;
  }

  const row = document.querySelectorAll('#resultsBody tr')[idx];
  if (!row) return;

  row.classList.remove('correct', 'incorrect');
  const btns = row.querySelectorAll('.verdict-btns button');
  btns.forEach(b => b.classList.remove('selected'));

  const correctionInput = row.querySelector('.correction-input');

  if (verdicts[idx] === 'correct') {
    row.classList.add('correct');
    btns[0].classList.add('selected');
    if (correctionInput) correctionInput.style.display = 'none';
  } else if (verdicts[idx] === 'incorrect') {
    row.classList.add('incorrect');
    btns[1].classList.add('selected');
    if (correctionInput) correctionInput.style.display = 'block';
  } else {
    if (correctionInput) correctionInput.style.display = 'none';
  }

  updateStats();
}

function setCorrection(idx, value) {
  corrections[idx] = value;
}

function setFeedback(idx, value) {
  feedbacks[idx] = value;
}

function markAllCorrect() {
  chords.forEach((_, i) => setVerdict(i, 'correct'));
}

function clearAllVerdicts() {
  chords.forEach((_, i) => {
    delete verdicts[i];
    delete corrections[i];
    delete feedbacks[i];
  });
  renderTable();
  updateStats();
}

function updateStats() {
  const total = chords.length;
  const reviewed = Object.keys(verdicts).length;
  const correct = Object.values(verdicts).filter(v => v === 'correct').length;
  const incorrect = Object.values(verdicts).filter(v => v === 'incorrect').length;

  document.getElementById('statReviewed').textContent = `${reviewed} / ${total}`;
  document.getElementById('statCorrect').textContent = correct;
  document.getElementById('statIncorrect').textContent = incorrect;

  if (reviewed > 0) {
    const acc = ((correct / reviewed) * 100).toFixed(1);
    document.getElementById('statAccuracy').textContent = acc + '%';
  } else {
    document.getElementById('statAccuracy').textContent = '—';
  }
}

function exportResults() {
  const songName = document.getElementById('songSelect').value;
  const result = {
    song: songName,
    model: document.getElementById('modelBadge').textContent,
    timestamp: new Date().toISOString(),
    total_segments: chords.length,
    reviewed: Object.keys(verdicts).length,
    correct: Object.values(verdicts).filter(v => v === 'correct').length,
    incorrect: Object.values(verdicts).filter(v => v === 'incorrect').length,
    segments: chords.map((c, i) => ({
      ...c,
      verdict: verdicts[i] || null,
      correction: corrections[i] || null,
      feedback: feedbacks[i] || null,
    })),
  };

  const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `test_results_${songName.replace(/\.[^.]+$/, '')}_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function exportCompareResults() {
  const songName = document.getElementById('songSelect').value;
  const result = {
    song: songName,
    model_a: compareModelAName,
    model_b: compareModelBName,
    demucs_a: compareDemucsAName,
    demucs_b: compareDemucsBName,
    timestamp: new Date().toISOString(),
    agreement_pct: Number(compareAgreementPct.toFixed(2)),
    total_segments_a: chords.length,
    total_segments_b: chordsB.length,
    segments_a: chords,
    segments_b: chordsB,
    aligned_diff: compareRows,
  };

  const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `compare_${songName.replace(/\.[^.]+$/, '')}_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  switch (e.code) {
    case 'Space':
      e.preventDefault();
      togglePlay();
      break;
    case 'ArrowLeft':
      e.preventDefault();
      skipBack();
      break;
    case 'ArrowRight':
      e.preventDefault();
      skipForward();
      break;
    case 'KeyC':
      if (!isCompareMode && currentSegIdx >= 0) setVerdict(currentSegIdx, 'correct');
      break;
    case 'KeyX':
      if (!isCompareMode && currentSegIdx >= 0) setVerdict(currentSegIdx, 'incorrect');
      break;
  }
});
