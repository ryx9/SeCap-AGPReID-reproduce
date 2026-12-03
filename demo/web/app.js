(() => {
  'use strict';

  const ACTIVE_STATES = new Set(['queued', 'initializing', 'running', 'encoding']);

  const state = {
    searchInputMode: 'upload', // 'upload' | 'path'
    videoMode: 'tracking',     // 'tracking' | 'gallery'
    liveMode: 'tracking',      // 'tracking' | 'gallery'
    taskFilter: 'all',         // 'all' | 'active' | 'complete' | 'issue'
    tasks: [],
    taskMap: new Map(),
    prevStatus: new Map(),
    selectedSearchId: null,
    selectedVideoId: null,
    renderedSearchKey: null,
    renderedVideoKey: null,
    liveCards: new Map(),      // tid -> { el, statusEl, metaEl, stopBtn, resetBtn, status }
    healthOk: true,
    pollTimer: null,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  // -------------------------------------------------------------------------
  // Utilities & Safe Rendering
  // -------------------------------------------------------------------------

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatDuration(sec) {
    if (sec == null || Number.isNaN(sec)) return '—';
    if (sec < 60) return `${sec.toFixed(1)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return `${m}m ${s}s`;
  }

  class ApiError extends Error {
    constructor(message, { code = 'REQUEST_FAILED', hint = '', status = 0 } = {}) {
      super(message);
      this.code = code;
      this.hint = hint;
      this.status = status;
    }
  }

  async function apiFetch(url, options = {}) {
    let resp;
    try {
      resp = await fetch(url, options);
    } catch (networkErr) {
      throw new ApiError('Cannot reach the local SeCap server.', {
        code: 'NETWORK_ERROR',
        hint: 'Ensure `demo/app.py` is running and accessible at this host/port.',
      });
    }

    const contentType = resp.headers.get('content-type') || '';
    let data = null;
    if (contentType.includes('application/json')) {
      try {
        data = await resp.json();
      } catch (_) {
        data = null;
      }
    }

    if (!resp.ok) {
      const msg = (data && data.error) || `Server responded with HTTP ${resp.status}.`;
      const code = (data && data.code) || `HTTP_${resp.status}`;
      const hint = (data && data.hint) || '';
      throw new ApiError(msg, { code, hint, status: resp.status });
    }
    return data ?? {};
  }

  // -------------------------------------------------------------------------
  // Toasts & Alert Boxes
  // -------------------------------------------------------------------------

  function showToast(title, detail = '', tone = 'info', ttl = 4800) {
    const stack = $('#toasts');
    if (!stack) return;
    const el = document.createElement('div');
    el.className = `toast ${tone}`;
    el.innerHTML = `<strong>${esc(title)}</strong>${detail ? `<small>${esc(detail)}</small>` : ''}`;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transform = 'translateY(6px)';
      el.style.transition = 'opacity 0.2s, transform 0.2s';
      setTimeout(() => el.remove(), 220);
    }, ttl);
  }

  function showAlert(el, err, tone = 'error') {
    if (!el) return;
    if (!err) {
      el.classList.add('hidden');
      el.innerHTML = '';
      return;
    }
    const code = err.code || (tone === 'warn' ? 'WARNING' : 'ERROR');
    const message = err.message || String(err);
    const hint = err.hint || '';
    el.className = `alert-box ${tone === 'warn' ? 'warn' : ''}`;
    el.innerHTML = `
      <div class="alert-head">
        <span class="pill ${tone === 'warn' ? 'warn' : 'error'}">${esc(code)}</span>
        <span>${esc(message)}</span>
      </div>
      ${hint ? `<div class="alert-hint">Hint: ${esc(hint)}</div>` : ''}
    `;
  }

  // -------------------------------------------------------------------------
  // Lightbox Modal
  // -------------------------------------------------------------------------

  function openLightbox(src, caption = '') {
    if (!src) return;
    $('#lightbox-img').src = src;
    $('#lightbox-caption').textContent = caption;
    $('#lightbox').classList.remove('hidden');
  }
  window.secapOpenLightbox = openLightbox;

  function closeLightbox() {
    $('#lightbox').classList.add('hidden');
    $('#lightbox-img').src = '';
  }

  $('#lightbox-close').addEventListener('click', closeLightbox);
  $('#lightbox').addEventListener('click', (e) => {
    if (e.target === $('#lightbox')) closeLightbox();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('#lightbox').classList.contains('hidden')) {
      closeLightbox();
    }
  });

  // -------------------------------------------------------------------------
  // Segmented Mode Toggles
  // -------------------------------------------------------------------------

  function bindSegmented(groupName, onChange) {
    const group = document.querySelector(`[data-toggle-group="${groupName}"]`);
    if (!group) return;
    group.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-value]');
      if (!btn) return;
      $$('button[data-value]', group).forEach((b) => b.classList.toggle('active', b === btn));
      onChange(btn.dataset.value);
    });
  }

  bindSegmented('search-input', (val) => {
    state.searchInputMode = val;
    $('#search-upload-row').classList.toggle('hidden', val !== 'upload');
    $('#search-path-row').classList.toggle('hidden', val !== 'path');
    showAlert($('#search-error'), null);
  });

  bindSegmented('video-mode', (val) => {
    state.videoMode = val;
    $('#video-gallery-fields').classList.toggle('hidden', val !== 'gallery');
    showAlert($('#video-error'), null);
  });

  bindSegmented('live-mode', (val) => {
    state.liveMode = val;
    $('#live-gallery-fields').classList.toggle('hidden', val !== 'gallery');
    $('#shared-bank-wrap').classList.toggle('hidden', val !== 'tracking');
    showAlert($('#live-error'), null);
  });

  bindSegmented('task-filter', (val) => {
    state.taskFilter = val;
    renderTaskList();
  });

  // Folder picker for gallery retrieval
  $('#gallery-folder-btn').addEventListener('click', () => $('#gallery-folder-input').click());
  $('#gallery-folder-input').addEventListener('change', (e) => {
    const dt = new DataTransfer();
    for (const file of e.target.files) {
      if (file.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp)$/i.test(file.name)) {
        dt.items.add(file);
      }
    }
    $('#search-gallery-files').files = dt.files;
    $('#search-status').textContent = dt.files.length
      ? `${dt.files.length} gallery image(s) selected from folder.`
      : 'Selected folder contains no supported images.';
    showAlert($('#search-error'), null);
  });

  // -------------------------------------------------------------------------
  // Runtime Health Telemetry
  // -------------------------------------------------------------------------

  async function pollHealth() {
    try {
      const h = await apiFetch('/api/health');
      if (!state.healthOk) {
        state.healthOk = true;
        showAlert($('#global-alert'), null);
        showToast('Reconnected to local server', '', 'ok');
      }

      const models = h.models || {};
      const entries = Object.entries(models);
      const availCount = entries.filter(([, m]) => m.available).length;
      const loadedCount = entries.filter(([, m]) => m.loaded).length;
      const runtime = h.runtime || {};

      $('#stat-models').textContent = `${availCount}/${entries.length}`;
      $('#health-summary').textContent = runtime.cuda_available
        ? `CUDA · ${runtime.gpu_name || 'GPU'}`
        : 'CPU inference mode';

      const pulse = $('#runtime-pulse');
      pulse.className = `pulse ${availCount === 0 ? 'error' : availCount < entries.length ? 'warn' : ''}`;

      const pillsHtml = entries
        .map(([k, m]) => {
          const cls = m.loaded ? 'ok' : m.available ? 'acid' : 'error';
          const label = m.loaded ? 'loaded' : m.available ? 'ready' : 'missing';
          return `<span class="pill ${cls}">${esc(k.toUpperCase())} ${label}</span>`;
        })
        .concat([
          `<span class="pill ${runtime.ffmpeg ? 'ok' : 'warn'}">FFmpeg ${runtime.ffmpeg ? 'OK' : 'off'}</span>`,
        ])
        .join('');
      $('#runtime-pills').innerHTML = pillsHtml;

      const missing = entries.filter(([, m]) => !m.available).map(([k]) => k.toUpperCase());
      if (missing.length) {
        $('#hero-device-note').innerHTML = `Missing checkpoint(s): <strong>${esc(missing.join(', '))}</strong>. Run <code>uv run python demo/setup_artifacts.py</code> to extract them.`;
      } else {
        $('#hero-device-note').textContent = `${availCount} checkpoints verified (${loadedCount} loaded in memory) · Max upload ${runtime.max_upload_mb || 512} MB.`;
      }
    } catch (err) {
      state.healthOk = false;
      $('#runtime-pulse').className = 'pulse error';
      $('#health-summary').textContent = 'Server offline';
      showAlert($('#global-alert'), err, 'error');
    }
  }

  // -------------------------------------------------------------------------
  // Section 01: Gallery Retrieval Submit & Rendering
  // -------------------------------------------------------------------------

  $('#search-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    showAlert($('#search-error'), null);

    const form = e.currentTarget;
    const model = $('#search-model').value;
    const fd = new FormData();
    fd.set('model', model);

    if (state.searchInputMode === 'upload') {
      const qFiles = $('#search-query-files').files;
      const gFiles = $('#search-gallery-files').files;
      if (!qFiles || !qFiles.length) {
        showAlert($('#search-error'), new ApiError('Please select at least one query image.', { code: 'VALIDATION_ERROR' }));
        return;
      }
      if (!gFiles || !gFiles.length) {
        showAlert($('#search-error'), new ApiError('Please select gallery images or choose a gallery folder.', { code: 'VALIDATION_ERROR' }));
        return;
      }
      for (const f of qFiles) fd.append('query_files', f);
      for (const f of gFiles) fd.append('gallery_files', f);
      fd.set('top_k', form.querySelector('input[name="top_k"]').value || '10');
      fd.set('max_gallery', form.querySelector('input[name="max_gallery"]').value || '2000');
    } else {
      const qPath = $('#search-query-path').value.trim();
      const gPath = $('#search-gallery-path').value.trim();
      if (!qPath || !gPath) {
        showAlert($('#search-error'), new ApiError('Provide both a local query path and a local gallery folder path.', { code: 'VALIDATION_ERROR' }));
        return;
      }
      fd.set('query_path', qPath);
      fd.set('gallery_path', gPath);
      fd.set('top_k', form.querySelector('input[name="top_k_path"]').value || '10');
      fd.set('max_gallery', form.querySelector('input[name="max_gallery_path"]').value || '2000');
    }

    const btn = $('#search-submit');
    btn.disabled = true;
    $('#search-status').textContent = 'Submitting retrieval task…';
    try {
      const res = await apiFetch('/api/search', { method: 'POST', body: fd });
      state.selectedSearchId = res.id;
      state.renderedSearchKey = null;
      $('#search-status').textContent = `Queued retrieval task (${res.id})…`;
      showToast('Retrieval task queued', `${model.toUpperCase()} · ${res.id}`, 'info');
      await pollTasks();
    } catch (err) {
      showAlert($('#search-error'), err);
      $('#search-status').textContent = 'Retrieval submission failed.';
      showToast('Retrieval failed', err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  function renderMatchGrid(matches) {
    if (!matches || !matches.length) {
      return '<p class="annotation">No gallery matches returned.</p>';
    }
    return `
      <div class="match-grid">
        ${matches
          .map((m) => {
            const pct = Math.max(0, Math.min(100, Math.round((m.score || 0) * 100)));
            const thumb = m.thumb
              ? `<img src="${esc(m.thumb)}" alt="${esc(m.name)}" loading="lazy" data-lightbox-src="${esc(m.thumb)}" data-lightbox-cap="#${m.rank} · ${esc(m.name)} (${m.score.toFixed(4)})">`
              : `<div class="no-thumb">No preview</div>`;
            return `
              <div class="match-card" title="${esc(m.path)}">
                ${thumb}
                <div class="match-body">
                  <div class="match-top">
                    <span class="match-rank">#${m.rank}</span>
                    <span class="match-score">${m.score.toFixed(4)}</span>
                  </div>
                  <div class="score-bar"><span style="width:${pct}%"></span></div>
                  <div class="match-name">${esc(m.name)}</div>
                </div>
              </div>
            `;
          })
          .join('')}
      </div>
    `;
  }

  function renderSelectedSearch(task) {
    const statusEl = $('#search-status');
    const errorEl = $('#search-error');
    const resultsEl = $('#search-results');

    if (!task) return;

    if (ACTIVE_STATES.has(task.status)) {
      statusEl.innerHTML = `<span class="pill ${esc(task.status)}">${esc(task.stage || task.status)}</span> <span>${esc(task.progress)} (${task.progress_pct}%)</span>`;
      showAlert(errorEl, null);
      return;
    }

    if (task.status === 'failed') {
      statusEl.textContent = `Retrieval task ${task.id} failed.`;
      showAlert(errorEl, task.error || { code: 'FAILED', message: task.progress });
      return;
    }

    if (task.status === 'stopped') {
      statusEl.textContent = `Retrieval task ${task.id} was stopped.`;
      showAlert(errorEl, null);
      return;
    }

    const renderKey = `${task.id}:${task.status}:${task.finished_at}`;
    if (state.renderedSearchKey === renderKey) return;
    state.renderedSearchKey = renderKey;

    showAlert(errorEl, null);
    const res = task.result;
    if (!res) return;

    const warnHtml = (task.warnings || []).length
      ? `<span class="pill warn">${task.warnings.length} warning(s)</span>`
      : '';
    const reportLink = task.has_report
      ? `<a class="btn secondary btn-sm" href="/api/tasks/${esc(task.id)}/report">Download JSON report</a>`
      : '';

    statusEl.innerHTML = `
      <span class="pill ok">Complete</span>
      <span>${res.query_images} query image(s) ranked against ${res.gallery_images} gallery images in ${formatDuration(task.elapsed_s)}.</span>
      ${warnHtml}
      ${reportLink}
    `;

    if (res.compare && res.by_model) {
      const models = res.models || Object.keys(res.by_model);
      const firstRows = res.by_model[models[0]]?.results || [];
      resultsEl.innerHTML = firstRows
        .map((row, idx) => {
          const qThumb = row.query_thumb
            ? `<img class="query-thumb" src="${esc(row.query_thumb)}" alt="${esc(row.query)}" data-lightbox-src="${esc(row.query_thumb)}" data-lightbox-cap="Query: ${esc(row.query)}">`
            : '';
          const cols = models
            .map((mName) => {
              const mData = res.by_model[mName];
              const mRow = mData?.results?.[idx];
              const top1 = mRow?.matches?.[0]?.score;
              return `
                <div class="compare-col">
                  <div class="compare-col-head">
                    <span>SeCap-${esc(mName.toUpperCase())}</span>
                    <span>Top-1: ${top1 != null ? top1.toFixed(4) : '—'}</span>
                  </div>
                  ${renderMatchGrid(mRow?.matches || [])}
                </div>
              `;
            })
            .join('');
          return `
            <article class="query-card">
              <div class="query-head">
                ${qThumb}
                <div class="query-meta">
                  <h3>Query ${idx + 1}: ${esc(row.query)}</h3>
                  <p>Side-by-side ranking across ${models.map((m) => m.toUpperCase()).join(' vs ')}</p>
                </div>
              </div>
              <div class="compare-columns">${cols}</div>
            </article>
          `;
        })
        .join('');
    } else {
      const rows = res.results || [];
      resultsEl.innerHTML = rows
        .map((row, idx) => {
          const qThumb = row.query_thumb
            ? `<img class="query-thumb" src="${esc(row.query_thumb)}" alt="${esc(row.query)}" data-lightbox-src="${esc(row.query_thumb)}" data-lightbox-cap="Query: ${esc(row.query)}">`
            : '';
          const top1 = row.matches?.[0]?.score;
          return `
            <article class="query-card">
              <div class="query-head">
                ${qThumb}
                <div class="query-meta">
                  <h3>Query ${idx + 1}: ${esc(row.query)}</h3>
                  <p>Model: SeCap-${esc(task.model.toUpperCase())} · Top-1 similarity: ${top1 != null ? top1.toFixed(4) : '—'}</p>
                </div>
              </div>
              ${renderMatchGrid(row.matches || [])}
            </article>
          `;
        })
        .join('');
    }
  }

  // Click delegation for lightbox images inside search results
  $('#search-results').addEventListener('click', (e) => {
    const img = e.target.closest('img[data-lightbox-src]');
    if (img) openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxCap || '');
  });

  // -------------------------------------------------------------------------
  // Section 02: Batch Video Analysis Submit & Inline Theater
  // -------------------------------------------------------------------------

  $('#video-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    showAlert($('#video-error'), null);

    const form = e.currentTarget;
    const vFiles = $('#video-file-input').files;
    const vPaths = $('#video-paths-input').value.trim();
    if ((!vFiles || !vFiles.length) && !vPaths) {
      showAlert($('#video-error'), new ApiError('Select at least one video file or paste a local server video path.', { code: 'VALIDATION_ERROR' }));
      return;
    }

    const fd = new FormData(form);
    fd.set('model', $('#video-model').value);
    fd.set('mode', state.videoMode);

    if (state.videoMode === 'gallery') {
      const gFiles = $('#video-gallery-files').files;
      const gPath = $('#video-gallery-path').value.trim();
      if ((!gFiles || !gFiles.length) && !gPath) {
        showAlert($('#video-error'), new ApiError('Gallery-guided mode requires gallery images or a local gallery path.', { code: 'VALIDATION_ERROR' }));
        return;
      }
    }

    const btn = $('#video-submit');
    btn.disabled = true;
    $('#video-status').textContent = 'Uploading & queuing video task(s)…';
    try {
      const res = await apiFetch('/api/video', { method: 'POST', body: fd });
      const ids = res.ids || [];
      if (ids.length) {
        state.selectedVideoId = ids[0];
        state.renderedVideoKey = null;
      }
      $('#video-status').textContent = `Queued ${ids.length} video task(s). Track live progress in the Multi-Task Queue below.`;
      showToast(`Queued ${ids.length} video task(s)`, `${$('#video-model').value.toUpperCase()} · ${state.videoMode}`, 'info');
      await pollTasks();
    } catch (err) {
      showAlert($('#video-error'), err);
      $('#video-status').textContent = 'Video submission failed.';
      showToast('Video submission failed', err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  function renderSelectedVideo(task) {
    const statusEl = $('#video-status');
    const errorEl = $('#video-error');
    const theater = $('#video-theater');
    if (!task) return;

    if (ACTIVE_STATES.has(task.status)) {
      const eta = task.metrics?.eta_s ? ` · ETA ${formatDuration(task.metrics.eta_s)}` : '';
      statusEl.innerHTML = `<span class="pill ${esc(task.status)}">${esc(task.stage || task.status)}</span> <span>${esc(task.progress)} (${task.progress_pct}%)${eta}</span>`;
      showAlert(errorEl, null);
      return;
    }

    if (task.status === 'failed') {
      statusEl.textContent = `${task.title} failed.`;
      showAlert(errorEl, task.error || { code: 'FAILED', message: task.progress });
      return;
    }

    if (task.status === 'stopped') {
      statusEl.textContent = `${task.title} was stopped.`;
      showAlert(errorEl, null);
      return;
    }

    const renderKey = `${task.id}:${task.status}:${task.finished_at}`;
    if (state.renderedVideoKey === renderKey) return;
    state.renderedVideoKey = renderKey;

    showAlert(errorEl, null);
    const r = task.result;
    if (!r || !task.has_video) return;

    statusEl.innerHTML = `<span class="pill ok">Complete</span> <span>${esc(task.title)} ready for inline playback.</span>`;
    theater.classList.remove('hidden');

    const topChips = (r.top_identities || [])
      .slice(0, 8)
      .map((item) => `<span class="pill">${esc(item.label)} (${item.detections})</span>`)
      .join('');

    const warnBanner = (task.warnings || []).length
      ? `<div class="alert-box warn"><div class="alert-head"><span>Warnings</span></div><div class="alert-hint">${esc(task.warnings.join(' · '))}</div></div>`
      : '';

    theater.innerHTML = `
      <div class="theater-head">
        <h3>${esc(task.title)}</h3>
        <div class="task-actions">
          <a class="btn btn-sm" href="${esc(r.download_url)}">Download MP4</a>
          <a class="btn secondary btn-sm" href="${esc(r.report_url)}">JSON report</a>
        </div>
      </div>
      <video controls playsinline preload="metadata" ${r.keyframe_url ? `poster="${esc(r.keyframe_url)}"` : ''} src="${esc(r.video_url)}"></video>
      <div class="kpi-strip">
        <div class="kpi-tile"><span>Frames</span><strong>${r.frames_processed}</strong></div>
        <div class="kpi-tile"><span>Proc FPS</span><strong>${r.processing_fps}</strong></div>
        <div class="kpi-tile"><span>Unique IDs</span><strong>${r.unique_identities}</strong></div>
        <div class="kpi-tile"><span>Peak People</span><strong>${r.peak_people}</strong></div>
        <div class="kpi-tile"><span>Mean Sim</span><strong>${r.mean_similarity != null ? r.mean_similarity.toFixed(3) : '—'}</strong></div>
        <div class="kpi-tile"><span>Codec</span><strong>${esc(String(r.codec || '').toUpperCase())}</strong></div>
      </div>
      ${topChips ? `<div class="runtime-pills">${topChips}</div>` : ''}
      ${warnBanner}
    `;
  }

  // -------------------------------------------------------------------------
  // Section 03: Live Camera Wall
  // -------------------------------------------------------------------------

  $('#scan-cameras').addEventListener('click', async () => {
    const box = $('#camera-list');
    const textarea = $('#live-sources');
    const btn = $('#scan-cameras');
    btn.disabled = true;
    box.innerHTML = '<span>Scanning local video devices…</span>';
    try {
      const data = await apiFetch('/api/cameras');
      const cams = data.cameras || [];
      if (!cams.length) {
        box.innerHTML = '<span>No attached webcams detected. You can paste RTSP URLs or a local MP4 path below.</span>';
      } else {
        box.innerHTML = '';
        for (const cam of cams) {
          const b = document.createElement('button');
          b.type = 'button';
          b.textContent = `+ ${cam.name}`;
          b.addEventListener('click', () => {
            const lines = textarea.value
              .split('\n')
              .map((s) => s.trim())
              .filter(Boolean);
            if (!lines.includes(cam.source)) lines.push(cam.source);
            textarea.value = lines.join('\n');
          });
          box.appendChild(b);
        }
      }
    } catch (err) {
      box.innerHTML = `<span>Camera scan error: ${esc(err.message)}</span>`;
      showToast('Camera scan failed', err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  $('#live-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    showAlert($('#live-error'), null);

    const form = e.currentTarget;
    const sourcesText = $('#live-sources').value.trim();
    if (!sourcesText) {
      showAlert($('#live-error'), new ApiError('Enter at least one webcam index, RTSP URL, or video path.', { code: 'VALIDATION_ERROR' }));
      return;
    }

    const fd = new FormData(form);
    fd.set('model', $('#live-model').value);
    fd.set('mode', state.liveMode);
    fd.set('shared_bank', $('#live-shared-bank').checked ? 'true' : 'false');
    fd.set('loop_video', $('#live-loop-video').checked ? 'true' : 'false');

    const btn = $('#live-submit');
    btn.disabled = true;
    $('#live-status').textContent = 'Opening live camera stream(s)…';
    try {
      const res = await apiFetch('/api/live', { method: 'POST', body: fd });
      const ids = res.ids || [];
      $('#live-status').textContent = `Launched ${ids.length} live stream(s).`;
      showToast(`Started ${ids.length} live stream(s)`, `${$('#live-model').value.toUpperCase()}`, 'ok');
      await pollTasks();
    } catch (err) {
      showAlert($('#live-error'), err);
      $('#live-status').textContent = 'Could not open live stream(s).';
      showToast('Live stream error', err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  function syncLiveWall(tasks) {
    const grid = $('#streams');
    const liveTasks = tasks.filter((t) => t.kind === 'live');
    const activeIds = new Set(liveTasks.map((t) => t.id));

    // Remove deleted live cards
    for (const [tid, entry] of state.liveCards.entries()) {
      if (!activeIds.has(tid)) {
        entry.el.remove();
        state.liveCards.delete(tid);
      }
    }

    // Create or update live cards without tearing down MJPEG <img> elements
    for (const task of liveTasks) {
      let entry = state.liveCards.get(task.id);
      if (!entry) {
        const card = document.createElement('article');
        card.className = 'stream-card';
        card.dataset.tid = task.id;
        card.innerHTML = `
          <div class="stream-head">
            <h3>${esc(task.title)}</h3>
            <div class="runtime-pills">
              <span class="pill acid">${esc(task.model.toUpperCase())}</span>
              ${task.shared_bank ? '<span class="pill ok">Shared IDs</span>' : ''}
              <span class="pill" data-role="status">starting</span>
            </div>
          </div>
          <div class="stream-frame">
            <img src="/api/live/${esc(task.id)}/stream" alt="${esc(task.title)}">
          </div>
          <div class="stream-meta">
            <span data-role="meta">${esc(task.progress)}</span>
            <div class="stream-actions">
              <a class="btn secondary btn-sm" href="/api/live/${esc(task.id)}/snapshot?download=1" title="Download current JPEG snapshot">Snapshot</a>
              ${task.mode === 'tracking' ? `<button type="button" class="secondary btn-sm" data-action="reset-ids">Reset IDs</button>` : ''}
              <button type="button" class="danger-btn btn-sm" data-action="stop">Stop</button>
              <button type="button" class="secondary btn-sm" data-action="remove" title="Dismiss card">✕</button>
            </div>
          </div>
          <div class="alert-box hidden" data-role="err"></div>
        `;

        card.addEventListener('click', async (ev) => {
          const actionBtn = ev.target.closest('button[data-action]');
          if (!actionBtn) return;
          const act = actionBtn.dataset.action;
          if (act === 'stop') await stopTask(task.id);
          if (act === 'remove') await deleteTask(task.id);
          if (act === 'reset-ids') await resetLiveIds(task.id);
        });

        grid.prepend(card);
        entry = {
          el: card,
          statusEl: $('[data-role="status"]', card),
          metaEl: $('[data-role="meta"]', card),
          errEl: $('[data-role="err"]', card),
          stopBtn: $('button[data-action="stop"]', card),
          resetBtn: $('button[data-action="reset-ids"]', card),
        };
        state.liveCards.set(task.id, entry);
      }

      const isActive = ACTIVE_STATES.has(task.status);
      entry.statusEl.className = `pill ${esc(task.status)}`;
      entry.statusEl.textContent = task.stage || task.status;
      const m = task.metrics || {};
      const parts = [task.progress];
      if (m.unique_ids != null) parts.push(`${m.unique_ids} IDs`);
      entry.metaEl.textContent = parts.filter(Boolean).join(' · ');
      entry.stopBtn.disabled = !isActive;
      if (entry.resetBtn) entry.resetBtn.disabled = !isActive;
      if (task.status === 'failed' && task.error) {
        showAlert(entry.errEl, task.error);
      } else {
        showAlert(entry.errEl, null);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Section 04: Multi-Task Queue & Actions
  // -------------------------------------------------------------------------

  async function stopTask(tid) {
    try {
      await apiFetch(`/api/tasks/${encodeURIComponent(tid)}/stop`, { method: 'POST' });
      showToast('Stopping task…', tid, 'warn');
      await pollTasks();
    } catch (err) {
      showToast('Could not stop task', err.message, 'error');
    }
  }

  async function deleteTask(tid) {
    try {
      await apiFetch(`/api/tasks/${encodeURIComponent(tid)}`, { method: 'DELETE' });
      if (state.selectedSearchId === tid) state.selectedSearchId = null;
      if (state.selectedVideoId === tid) {
        state.selectedVideoId = null;
        $('#video-theater').classList.add('hidden');
      }
      await pollTasks();
    } catch (err) {
      showToast('Could not remove task', err.message, 'error');
    }
  }

  async function resetLiveIds(tid) {
    try {
      await apiFetch(`/api/live/${encodeURIComponent(tid)}/reset-ids`, { method: 'POST' });
      showToast('Identity bank reset', 'Next detected person starts at Person 1.', 'ok');
      await pollTasks();
    } catch (err) {
      showToast('Reset failed', err.message, 'error');
    }
  }

  $('#stop-all-btn').addEventListener('click', async () => {
    try {
      const r = await apiFetch('/api/tasks/stop-all', { method: 'POST' });
      showToast(r.stopped ? `Stopped ${r.stopped} active task(s)` : 'No active tasks to stop', '', 'warn');
      await pollTasks();
    } catch (err) {
      showToast('Stop all failed', err.message, 'error');
    }
  });

  $('#clear-finished-btn').addEventListener('click', async () => {
    try {
      const r = await apiFetch('/api/tasks/clear', { method: 'POST' });
      showToast(r.cleared ? `Cleared ${r.cleared} finished task(s)` : 'No finished tasks to clear', '', 'info');
      await pollTasks();
    } catch (err) {
      showToast('Clear failed', err.message, 'error');
    }
  });

  function renderTaskList() {
    const container = $('#task-list');
    const tasks = state.tasks.filter((t) => {
      if (state.taskFilter === 'active') return ACTIVE_STATES.has(t.status);
      if (state.taskFilter === 'complete') return t.status === 'complete';
      if (state.taskFilter === 'issue') return t.status === 'failed' || t.status === 'stopped';
      return true;
    });

    if (!tasks.length) {
      container.innerHTML = `<div class="task-empty">No tasks match the current filter (<code>${esc(state.taskFilter)}</code>).</div>`;
      return;
    }

    container.innerHTML = tasks
      .map((t) => {
        const isActive = ACTIVE_STATES.has(t.status);
        const pct = t.kind === 'live' && isActive ? 100 : Math.max(0, Math.min(100, t.progress_pct || 0));
        const eta = isActive && t.metrics?.eta_s ? ` · ETA ${formatDuration(t.metrics.eta_s)}` : '';
        const errBlock = t.error
          ? `<div class="alert-box"><div class="alert-head"><span class="pill error">${esc(t.error.code || 'ERROR')}</span><span>${esc(t.error.message)}</span></div>${t.error.hint ? `<div class="alert-hint">Hint: ${esc(t.error.hint)}</div>` : ''}</div>`
          : '';
        const warnPills = (t.warnings || [])
          .map((w) => `<span class="pill warn">${esc(w)}</span>`)
          .join('');

        const actions = [];
        if (t.kind === 'search' && t.status === 'complete') {
          actions.push(`<button type="button" class="btn-sm" data-act="inspect-search" data-id="${esc(t.id)}">Inspect results</button>`);
        }
        if (t.kind === 'video' && t.status === 'complete' && t.has_video) {
          actions.push(`<button type="button" class="btn-sm" data-act="inspect-video" data-id="${esc(t.id)}">Play inline</button>`);
          actions.push(`<a class="btn secondary btn-sm" href="/api/download/${esc(t.id)}?download=1">MP4</a>`);
        }
        if (t.has_report) {
          actions.push(`<a class="btn secondary btn-sm" href="/api/tasks/${esc(t.id)}/report">JSON</a>`);
        }
        if (isActive) {
          actions.push(`<button type="button" class="danger-btn btn-sm" data-act="stop" data-id="${esc(t.id)}">Stop</button>`);
        } else {
          actions.push(`<button type="button" class="secondary btn-sm" data-act="delete" data-id="${esc(t.id)}">Remove</button>`);
        }

        return `
          <article class="task-card ${esc(t.status)}">
            <div class="task-top">
              <div class="task-title-group">
                <span class="pill">${esc(t.kind.toUpperCase())}</span>
                <span class="pill acid">${esc(t.model.toUpperCase())}</span>
                <strong>${esc(t.title)}</strong>
                <span class="pill ${esc(t.status)}">${esc(t.stage || t.status)}</span>
              </div>
              <div class="task-actions">${actions.join('')}</div>
            </div>
            <div class="progress-track">
              <div class="progress-fill ${esc(t.status)}" style="width:${pct}%"></div>
            </div>
            <div class="task-sub">
              <span>${esc(t.progress)}${eta}</span>
              <span>ID ${esc(t.id)} · Elapsed ${formatDuration(t.elapsed_s)}</span>
            </div>
            ${warnPills ? `<div class="runtime-pills">${warnPills}</div>` : ''}
            ${errBlock}
          </article>
        `;
      })
      .join('');
  }

  $('#task-list').addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-act]');
    if (!btn) return;
    const tid = btn.dataset.id;
    const act = btn.dataset.act;
    if (act === 'stop') {
      await stopTask(tid);
    } else if (act === 'delete') {
      await deleteTask(tid);
    } else if (act === 'inspect-search') {
      state.selectedSearchId = tid;
      state.renderedSearchKey = null;
      renderSelectedSearch(state.taskMap.get(tid));
      $('#search').scrollIntoView({ behavior: 'smooth' });
    } else if (act === 'inspect-video') {
      state.selectedVideoId = tid;
      state.renderedVideoKey = null;
      renderSelectedVideo(state.taskMap.get(tid));
      $('#video').scrollIntoView({ behavior: 'smooth' });
    }
  });

  // -------------------------------------------------------------------------
  // Unified Polling Loop
  // -------------------------------------------------------------------------

  async function pollTasks() {
    try {
      const data = await apiFetch('/api/tasks');
      const tasks = data.tasks || [];
      const counts = data.counts || {};

      // Notify on newly completed / failed tasks
      for (const t of tasks) {
        const prev = state.prevStatus.get(t.id);
        if (prev && prev !== t.status) {
          if (t.status === 'complete') {
            showToast(`${t.title} complete`, t.progress, 'ok');
          } else if (t.status === 'failed') {
            showToast(`${t.title} failed`, t.error?.message || t.progress, 'error', 6500);
          }
        }
        state.prevStatus.set(t.id, t.status);
      }

      state.tasks = tasks;
      state.taskMap = new Map(tasks.map((t) => [t.id, t]));

      // Auto-select most recent search/video task if none selected yet
      if (!state.selectedSearchId) {
        const latestSearch = tasks.find((t) => t.kind === 'search');
        if (latestSearch) state.selectedSearchId = latestSearch.id;
      }
      if (!state.selectedVideoId) {
        const latestVideo = tasks.find((t) => t.kind === 'video');
        if (latestVideo) state.selectedVideoId = latestVideo.id;
      }

      // Update counters
      const activeCount = counts.active || 0;
      $('#stat-active').textContent = String(activeCount);
      $('#stat-complete').textContent = String(counts.complete || 0);
      const badge = $('#nav-active-badge');
      badge.textContent = String(activeCount);
      badge.classList.toggle('empty', activeCount === 0);
      $('#task-summary-pill').textContent = `${counts.total || 0} total · ${activeCount} active · ${counts.failed || 0} failed`;
      $('#stop-all-btn').disabled = activeCount === 0;

      // Sync sub-views
      renderTaskList();
      syncLiveWall(tasks);
      if (state.selectedSearchId) renderSelectedSearch(state.taskMap.get(state.selectedSearchId));
      if (state.selectedVideoId) renderSelectedVideo(state.taskMap.get(state.selectedVideoId));

      scheduleNextPoll(activeCount > 0 ? 1100 : 3500);
    } catch (err) {
      scheduleNextPoll(5000);
    }
  }

  function scheduleNextPoll(delayMs) {
    if (state.pollTimer) clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollTasks, delayMs);
  }

  // Highlight active workbench subsection on scroll (only while workbench view is active)
  const wbNavLinks = $$('.side-nav a[data-nav-view="workbench"]');
  const wbSections = wbNavLinks.map((a) => $(a.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window && wbSections.length) {
    const obs = new IntersectionObserver(
      (entries) => {
        const wbView = $('.workspace-view[data-view="workbench"]');
        if (!wbView || wbView.classList.contains('hidden')) return;
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const id = `#${entry.target.id}`;
            $$('.side-nav a').forEach((a) => a.classList.toggle('active', a.getAttribute('href') === id));
          }
        }
      },
      { rootMargin: '-20% 0px -65% 0px' },
    );
    wbSections.forEach((sec) => obs.observe(sec));
  }

  // Boot
  pollHealth();
  pollTasks();
  setInterval(pollHealth, 7000);
})();
