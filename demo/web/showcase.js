/* SeCap video showcase, synced plots, and benchmark summary. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    gt: '#111827',
    tb: '#1d4ed8',
    bt: '#7c3aed',
    old: '#dc2626',
    alt: '#d97706',
    teal: '#047857',
    grid: '#e5e7eb',
    axis: '#6b7280',
  };

  const reportCache = new Map();
  const loadReport = (url) => {
    if (!reportCache.has(url)) reportCache.set(url, fetch(url).then((r) => r.json()));
    return reportCache.get(url);
  };

  // SVG helpers
  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const W = 480, H = 215, PAD = { l: 42, r: 14, t: 12, b: 28 };
  const niceMax = (v) => {
    if (v <= 0) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v * 1.05) || v * 1.1;
  };
  const prepare = (svg) => {
    svg.innerHTML = '';
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    return svg;
  };
  const text = (svg, x, y, s, extra = {}) => {
    const t = el('text', { x, y, fill: C.axis, 'font-size': 10, 'font-family': 'ui-monospace, SFMono-Regular, Menlo, monospace', ...extra }, svg);
    t.textContent = s;
    return t;
  };
  const frame = (svg, xmin, xmax, ymax, xfmt, yfmt) => {
    const sx = (x) => PAD.l + ((x - xmin) / (xmax - xmin || 1)) * (W - PAD.l - PAD.r);
    const sy = (y) => H - PAD.b - (y / (ymax || 1)) * (H - PAD.t - PAD.b);
    for (let i = 0; i <= 4; i++) {
      const v = (ymax * i) / 4;
      el('line', { x1: PAD.l, x2: W - PAD.r, y1: sy(v), y2: sy(v), stroke: C.grid }, svg);
      text(svg, PAD.l - 6, sy(v) + 3, yfmt(v), { 'text-anchor': 'end' });
    }
    for (let i = 0; i <= 4; i++) {
      const v = xmin + ((xmax - xmin) * i) / 4;
      text(svg, sx(v), H - PAD.b + 14, xfmt(v), { 'text-anchor': 'middle' });
    }
    return { sx, sy };
  };
  const downsample = (xs, ys, max = 240) => {
    if (xs.length <= max) return [xs, ys];
    const step = (xs.length - 1) / (max - 1);
    const ox = [], oy = [];
    for (let i = 0; i < max; i++) { const k = Math.round(i * step); ox.push(xs[k]); oy.push(ys[k]); }
    return [ox, oy];
  };

  function lineChart(svg, series, { xfmt = (v) => v.toFixed(0), yfmt = (v) => v.toFixed(0), xmin, xmax, ymax, markers = false, hline } = {}) {
    prepare(svg);
    const allX = series.flatMap((s) => s.xs), allY = series.flatMap((s) => s.ys);
    xmin = xmin ?? Math.min(...allX); xmax = xmax ?? Math.max(...allX);
    ymax = ymax ?? niceMax(Math.max(...allY, hline?.value || 0));
    const { sx, sy } = frame(svg, xmin, xmax, ymax, xfmt, yfmt);
    if (hline) {
      el('line', { x1: PAD.l, x2: W - PAD.r, y1: sy(hline.value), y2: sy(hline.value), stroke: C.gt, 'stroke-dasharray': '2 4', opacity: 0.55 }, svg);
      text(svg, W - PAD.r - 2, sy(hline.value) - 4, hline.label, { 'text-anchor': 'end', fill: C.gt });
    }
    for (const s of series) {
      const [xs, ys] = downsample(s.xs, s.ys);
      const pts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(' ');
      if (s.area) el('polygon', { points: `${sx(xs[0])},${sy(0)} ${pts} ${sx(xs[xs.length - 1])},${sy(0)}`, fill: s.color, opacity: 0.1 }, svg);
      el('polyline', { points: pts, fill: 'none', stroke: s.color, 'stroke-width': s.width || 1.8, 'stroke-dasharray': s.dash || '', 'stroke-linejoin': 'round' }, svg);
      if (markers) xs.forEach((x, i) => el('circle', { cx: sx(x), cy: sy(ys[i]), r: 2.8, fill: s.color }, svg));
    }
    return { sx, sy, xmin, xmax, ymax };
  }

  function barChart(svg, bars, { yfmt = (v) => v.toFixed(0), valfmt = (v) => v.toFixed(1), hline } = {}) {
    prepare(svg);
    const ymax = niceMax(Math.max(...bars.map((b) => b.value), hline?.value || 0));
    const { sy } = frame(svg, 0, 1, ymax, () => '', yfmt);
    const bw = Math.min(54, (W - PAD.l - PAD.r) / bars.length - 18);
    const slot = (W - PAD.l - PAD.r) / bars.length;
    bars.forEach((b, i) => {
      const x = PAD.l + slot * i + (slot - bw) / 2;
      const y = sy(b.value);
      el('rect', { x, y, width: bw, height: Math.max(1, H - PAD.b - y), rx: 3, fill: b.color, opacity: b.dim ? 0.5 : 0.92 }, svg);
      text(svg, x + bw / 2, y - 5, valfmt(b.value), { 'text-anchor': 'middle', fill: '#111827', 'font-weight': 600 });
      text(svg, x + bw / 2, H - PAD.b + 14, b.name, { 'text-anchor': 'middle' });
    });
    if (hline) {
      el('line', { x1: PAD.l, x2: W - PAD.r, y1: sy(hline.value), y2: sy(hline.value), stroke: C.gt, 'stroke-dasharray': '3 4', opacity: 0.6 }, svg);
      text(svg, W - PAD.r - 2, sy(hline.value) - 4, hline.label, { 'text-anchor': 'end', fill: C.gt });
    }
  }

  // Adapters
  const f1 = (v) => (v == null ? '-' : Number(v).toFixed(1));

  async function viewMulticam(d) {
    const rep = await loadReport(d.report_url);
    const m = rep.models[d.model];
    const other = d.model === 'lagper' ? 'cargo' : 'lagper';
    const om = rep.models[other];
    const best = m.trackbank_best, obest = om.trackbank_best;
    const old = m.legacy_greedy_shared, bt = rep.bytetrack_independent;
    const ret = m.gt_cross_camera_retrieval || {};
    const tl = m.timeline || {};
    const xs = rep.seconds || [];
    const camA = rep.cam_a || 'C1', camB = rep.cam_b || 'C6';
    const mname = d.model === 'lagper' ? 'LAGPeR' : 'CARGO';
    const oname = other === 'lagper' ? 'LAGPeR' : 'CARGO';
    const sweepPts = (mk) => (rep.models[mk].threshold_sweep || []).map((r) => ({ x: r.tau, y: r.mtmc_idf1_pct }));
    return {
      subtitle: `${rep.dataset}, ${rep.meta.frames} synced frames @ ${rep.meta.render_fps} fps (${rep.meta.source_fps} fps source), ${rep.meta.detector}, tau=${m.selected_threshold}`,
      fps: rep.meta.render_fps,
      kpis: [
        ['MTMC IDF1', `${f1(best.mtmc_idf1_pct)}%`, `legacy ${f1(old.mtmc_idf1_pct)}%, ByteTrack ${f1(bt.mtmc_idf1_pct)}%`],
        ['X-Cam match', `${f1(best.xcam_agreement_pct)}%`, `${best.xcam_matched_gt_ids}/${best.xcam_total_detected_shared_gt_ids} shared GT IDs`],
        ['Link precision', `${f1(best.link_precision_pct)}%`, `${best.linked_pred_correct}/${best.linked_pred_ids} linked IDs`],
        ['GT retrieval', `${f1(ret.avg_rank1_pct)}% R1`, `mAP ${f1(ret.avg_mAP_pct)}% (${ret.shared_gt_ids || 0} IDs)`],
        ['Identities', `${best.unique_pred_ids} / ${best.unique_gt_ids} GT`, `legacy ${old.unique_pred_ids}, BT ${bt.unique_pred_ids}`],
      ],
      charts: [
        {
          title: 'Cumulative unique IDs', sub: `Shared bank across ${camA} and ${camB}. Closer to GT (dashed) means less fragmentation.`, cursor: true,
          draw: (svg) => lineChart(svg, [
            { name: 'Ground truth', color: C.gt, xs, ys: rep.gt_cum_ids || [], dash: '5 4' },
            { name: 'Legacy greedy', color: C.old, xs, ys: tl.legacy_cum_ids || [] },
            { name: 'ByteTrack (indep.)', color: C.bt, xs, ys: bt.cum_ids || [] },
            { name: `TrackBank ${mname}`, color: C.tb, xs, ys: tl.trackbank_cum_ids || [], width: 2.4 },
          ], { xfmt: (v) => `${v.toFixed(0)}s` }),
          legend: [['Ground truth', C.gt], ['Legacy greedy', C.old], ['ByteTrack (indep.)', C.bt], [`TrackBank ${mname}`, C.tb]],
        },
        {
          title: 'MTMC IDF1 and X-Cam match', sub: 'Unified two-camera tracking and cross-camera ID agreement (%).',
          draw: (svg) => barChart(svg, [
            { name: 'BT IDF1', value: bt.mtmc_idf1_pct, color: C.bt, dim: true },
            { name: 'Old IDF1', value: old.mtmc_idf1_pct, color: C.old, dim: true },
            { name: `TB ${mname}`, value: best.mtmc_idf1_pct, color: C.tb },
            { name: 'Old X-Cam', value: old.xcam_agreement_pct, color: C.alt, dim: true },
            { name: 'TB X-Cam', value: best.xcam_agreement_pct, color: C.teal },
          ], { yfmt: (v) => `${v.toFixed(0)}%`, valfmt: (v) => `${v.toFixed(1)}%` }),
        },
        {
          title: 'MTMC IDF1 vs threshold tau', sub: 'Shared TrackBank threshold sweep across both checkpoints.',
          draw: (svg) => {
            const a = sweepPts(d.model), b = sweepPts(other);
            lineChart(svg, [
              { name: mname, color: C.tb, xs: a.map((p) => p.x), ys: a.map((p) => p.y), width: 2.4 },
              { name: oname, color: C.alt, xs: b.map((p) => p.x), ys: b.map((p) => p.y) },
            ], { xfmt: (v) => v.toFixed(2), yfmt: (v) => v.toFixed(0), markers: true, ymax: 100 });
          },
          legend: [[mname, C.tb], [oname, C.alt]],
        },
        {
          title: 'Cross-camera overlap over time', sub: 'Toggle view on the right.',
          modes: [
            {
              key: 'shared', label: 'Shared now', cursor: true,
              draw: (svg) => lineChart(svg, [
                { name: 'GT shared', color: C.gt, xs, ys: tl.gt_shared_now || [], dash: '5 4' },
                { name: 'TrackBank linked', color: C.tb, xs, ys: tl.shared_now || [], area: true },
              ], { xfmt: (v) => `${v.toFixed(0)}s` }),
              legend: [['GT in both views', C.gt], ['Same ID in both views', C.tb]],
            },
            {
              key: 'agree', label: 'Match %', cursor: true,
              draw: (svg) => lineChart(svg, [
                { name: 'X-Cam match %', color: C.teal, xs, ys: tl.xcam_agreement_frame || [], area: true, width: 2.0 },
              ], { xfmt: (v) => `${v.toFixed(0)}s`, yfmt: (v) => `${v.toFixed(0)}%`, ymax: 100 }),
              legend: [['Frame X-Cam ID match %', C.teal]],
            },
            {
              key: 'linked', label: 'Linked IDs', cursor: true,
              draw: (svg) => lineChart(svg, [
                { name: 'Linked across views', color: C.tb, xs, ys: tl.trackbank_cum_xcam_ids || [], area: true, width: 2.2 },
              ], { xfmt: (v) => `${v.toFixed(0)}s` }),
              legend: [['Cumulative IDs seen in both cameras', C.tb]],
            },
          ],
        },
      ],
      tableHead: ['Method', 'MTMC IDF1', `${camA} IDF1`, `${camB} IDF1`, 'X-Cam match %', 'Link prec %', 'Pred IDs'],
      tableRows: [
        [`TrackBank ${mname} (tau=${m.selected_threshold})`, f1(best.mtmc_idf1_pct), f1(best.cam_a_idf1_pct), f1(best.cam_b_idf1_pct), f1(best.xcam_agreement_pct), f1(best.link_precision_pct), best.unique_pred_ids, true],
        [`TrackBank ${oname} (tau=${om.selected_threshold})`, f1(obest.mtmc_idf1_pct), f1(obest.cam_a_idf1_pct), f1(obest.cam_b_idf1_pct), f1(obest.xcam_agreement_pct), f1(obest.link_precision_pct), obest.unique_pred_ids],
        [`Legacy greedy ${mname}`, f1(old.mtmc_idf1_pct), f1(old.cam_a_idf1_pct), f1(old.cam_b_idf1_pct), f1(old.xcam_agreement_pct), f1(old.link_precision_pct), old.unique_pred_ids],
        ['Independent ByteTrack', f1(bt.mtmc_idf1_pct), f1(bt.cam_a_idf1_pct), f1(bt.cam_b_idf1_pct), f1(bt.xcam_agreement_pct), '-', bt.unique_pred_ids],
      ],
      note: `Ground truth: ${rep.meta.gt_ids_cam_a} IDs in ${camA}, ${rep.meta.gt_ids_cam_b} in ${camB}, ${rep.meta.gt_ids_shared} shared across both cameras (${rep.meta.gt_ids_union} union). Matching colors and P# tags mark identical predicted IDs across both panels; + denotes simultaneous cross-camera link.`,
    };
  }

  async function viewGT(d) {
    const rep = await loadReport(d.report_url);
    const ds = rep.datasets[d.dataset];
    const m = ds.models[d.model];
    const other = d.model === 'lagper' ? 'cargo' : 'lagper';
    const best = m.trackbank_best, old = m.old_greedy_baseline, bt = ds.bytetrack_baseline;
    const tl = m.timeline;
    const mname = d.model === 'lagper' ? 'LAGPeR' : 'CARGO';
    const sweepMetric = (mk) => ds.models[mk].threshold_sweep.map((r) => ({ x: r.sim_threshold, y: r.idf1_pct }));
    return {
      subtitle: `${ds.dataset_label}, ${ds.meta.frames} frames @ ${ds.meta.fps} fps, ${ds.meta.detector}, tau=${m.selected_threshold}`,
      fps: ds.meta.fps,
      kpis: [
        ['IDF1', `${f1(best.idf1_pct)}%`, `legacy ${f1(old.idf1_pct)}%, ByteTrack ${f1(bt.idf1_pct)}%`],
        ['MOTA', `${f1(best.mota_pct)}%`, `legacy ${f1(old.mota_pct)}%`],
        ['ID switches', best.idsw, `legacy ${old.idsw}, ByteTrack ${bt.idsw}`],
        ['Identities', `${best.unique_pred_ids} / ${best.unique_gt_ids} GT`, `legacy ${old.unique_pred_ids}`],
        ['Re-ID recoveries', best.reid_recoveries, `${best.consolidations} merges`],
      ],
      charts: [
        {
          title: 'Cumulative unique IDs', sub: 'Closer to ground truth (dashed) means less fragmentation.', cursor: true,
          draw: (svg) => lineChart(svg, [
            { name: 'Ground truth', color: C.gt, xs: tl.seconds, ys: tl.gt_cum_ids, dash: '5 4' },
            { name: 'Legacy greedy', color: C.old, xs: tl.seconds, ys: tl.old_greedy_cum_ids },
            { name: 'ByteTrack', color: C.bt, xs: tl.seconds, ys: tl.bytetrack_cum_ids },
            { name: `TrackBank ${mname}`, color: C.tb, xs: tl.seconds, ys: tl.trackbank_cum_ids, width: 2.4 },
          ], { xfmt: (v) => `${v.toFixed(0)}s` }),
          legend: [['Ground truth', C.gt], ['Legacy greedy', C.old], ['ByteTrack', C.bt], [`TrackBank ${mname}`, C.tb]],
        },
        {
          title: 'IDF1 by method', sub: 'Higher is better.',
          draw: (svg) => barChart(svg, [
            { name: 'Legacy', value: old.idf1_pct, color: C.old, dim: true },
            { name: 'ByteTrack', value: bt.idf1_pct, color: C.bt, dim: true },
            { name: `TB ${mname}`, value: best.idf1_pct, color: C.tb },
          ], { yfmt: (v) => `${v.toFixed(0)}`, valfmt: (v) => `${v.toFixed(1)}` }),
        },
        {
          title: 'IDF1 vs threshold tau', sub: 'Threshold sweep across both checkpoints.',
          draw: (svg) => {
            const a = sweepMetric(d.model), b = sweepMetric(other);
            lineChart(svg, [
              { name: mname, color: C.tb, xs: a.map((p) => p.x), ys: a.map((p) => p.y), width: 2.4 },
              { name: other === 'lagper' ? 'LAGPeR' : 'CARGO', color: C.alt, xs: b.map((p) => p.x), ys: b.map((p) => p.y) },
            ], { xfmt: (v) => v.toFixed(2), yfmt: (v) => v.toFixed(0), markers: true, ymax: 100 });
          },
          legend: [[mname, C.tb], [other === 'lagper' ? 'LAGPeR' : 'CARGO', C.alt]],
        },
        {
          title: 'Active people / Purity / Recoveries', sub: 'Toggle view on the right.',
          modes: [
            {
              key: 'active', label: 'Active', cursor: true,
              draw: (svg) => lineChart(svg, [
                { name: 'GT', color: C.gt, xs: tl.seconds, ys: tl.gt_active, dash: '5 4' },
                { name: 'TrackBank', color: C.tb, xs: tl.seconds, ys: tl.trackbank_active, area: true },
              ], { xfmt: (v) => `${v.toFixed(0)}s` }),
              legend: [['Ground truth', C.gt], ['TrackBank', C.tb]],
            },
            {
              key: 'purity', label: 'Purity', cursor: false,
              draw: (svg) => {
                const pb = best.purity_bins || {};
                barChart(svg, [
                  { name: '100%', value: pb['100%'] || 0, color: C.tb },
                  { name: '90-99%', value: pb['90-99%'] || 0, color: C.teal },
                  { name: '70-89%', value: pb['70-89%'] || 0, color: C.alt },
                  { name: '<70%', value: pb['<70%'] || 0, color: C.old },
                ], { valfmt: (v) => v.toFixed(0) });
                return null;
              },
              legend: [['Tracks per GT purity bin', C.tb]],
            },
            {
              key: 'recov', label: 'Recoveries', cursor: true,
              draw: (svg) => lineChart(svg, [
                { name: 'Re-ID recoveries', color: C.teal, xs: tl.seconds, ys: tl.reid_recoveries_cum || tl.seconds.map(() => 0), area: true, width: 2.2 },
              ], { xfmt: (v) => `${v.toFixed(0)}s` }),
              legend: [['Cumulative Re-ID recoveries', C.teal]],
            },
          ],
        },
      ],
      tableHead: ['Method', 'IDF1', 'MOTA', 'IDSW', 'Pred IDs', 'Tracks/GT', 'Recoveries'],
      tableRows: [
        [`TrackBank ${mname} (tau=${m.selected_threshold})`, f1(best.idf1_pct), f1(best.mota_pct), best.idsw, best.unique_pred_ids, best.tracks_per_gt, best.reid_recoveries, true],
        [`TrackBank ${mname} (tau=0.38)`, f1(m.trackbank_default_038.idf1_pct), f1(m.trackbank_default_038.mota_pct), m.trackbank_default_038.idsw, m.trackbank_default_038.unique_pred_ids, m.trackbank_default_038.tracks_per_gt, m.trackbank_default_038.reid_recoveries],
        [`Legacy greedy ${mname}`, f1(old.idf1_pct), f1(old.mota_pct), old.idsw, old.unique_pred_ids, old.tracks_per_gt, '-'],
        ['Raw ByteTrack', f1(bt.idf1_pct), f1(bt.mota_pct), bt.idsw, bt.unique_pred_ids, bt.tracks_per_gt, '-'],
      ],
      note: `Ground truth: ${best.unique_gt_ids} IDs, ${best.total_gt_boxes.toLocaleString()} boxes. Box colors: green = GT-consistent, gold = ID mismatch or FP, amber = tentative.`,
    };
  }

  async function viewWild(d) {
    const rep = await loadReport(d.report_url);
    const v = rep.videos[d.dataset];
    const m = v.models[d.model];
    const other = d.model === 'lagper' ? 'cargo' : 'lagper';
    const tb = m.trackbank, old = m.legacy_greedy, bt = v.bytetrack;
    const fps = v.meta.fps;
    const mname = d.model === 'lagper' ? 'LAGPeR' : 'CARGO';
    const oname = other === 'lagper' ? 'LAGPeR' : 'CARGO';
    const n = m.timeline.cum_ids_trackbank.length;
    const xs = Array.from({ length: n }, (_, i) => i / fps);
    const peak = tb.peak_concurrent;
    const sweepPts = (mk) => v.models[mk].sweep.map((r) => ({ x: r.tau, y: r.unique_ids }));
    return {
      subtitle: `${v.meta.video_name}, ${v.meta.width}x${v.meta.height}, ${v.meta.frames} frames @ ${v.meta.fps} fps, ${rep.detector}, tau=${rep.render_tau}`,
      fps,
      kpis: [
        ['Unique IDs', tb.unique_ids, `ByteTrack ${bt.unique_ids}, legacy ${old.unique_ids}`],
        ['Peak concurrent', peak, 'lower bound on people'],
        ['IDs / peak', tb.ids_per_peak, `ByteTrack ${bt.ids_per_peak}, legacy ${old.ids_per_peak}`],
        ['Short fragments', tb.short_fragments, `<${rep.short_track_frames}f, ByteTrack ${bt.short_fragments}`],
        ['Re-ID recoveries', tb.reid_recoveries, `${tb.consolidations} merges`],
      ],
      charts: [
        {
          title: 'Cumulative unique IDs', sub: 'No ground truth. Flatter is better; dotted line is peak simultaneous people.', cursor: true,
          draw: (svg) => lineChart(svg, [
            { name: 'Legacy greedy', color: C.old, xs, ys: old.cum_ids },
            { name: 'ByteTrack', color: C.bt, xs, ys: bt.cum_ids },
            { name: `TrackBank ${mname}`, color: C.tb, xs, ys: m.timeline.cum_ids_trackbank, width: 2.4 },
          ], { xfmt: (x) => `${x.toFixed(0)}s`, hline: { value: peak, label: `peak ${peak}` } }),
          legend: [['Legacy greedy', C.old], ['ByteTrack', C.bt], [`TrackBank ${mname}`, C.tb]],
        },
        {
          title: 'Total IDs created', sub: 'Fewer IDs for the same people means less fragmentation.',
          draw: (svg) => barChart(svg, [
            { name: 'ByteTrack', value: bt.unique_ids, color: C.bt, dim: true },
            { name: 'Legacy', value: old.unique_ids, color: C.old, dim: true },
            { name: `TB ${mname}`, value: tb.unique_ids, color: C.tb },
          ], { valfmt: (x) => x.toFixed(0), hline: { value: peak, label: `peak ${peak}` } }),
        },
        {
          title: 'Unique IDs vs threshold tau', sub: 'Threshold sweep across both checkpoints.',
          draw: (svg) => {
            const a = sweepPts(d.model), b = sweepPts(other);
            lineChart(svg, [
              { name: mname, color: C.tb, xs: a.map((p) => p.x), ys: a.map((p) => p.y), width: 2.4 },
              { name: oname, color: C.alt, xs: b.map((p) => p.x), ys: b.map((p) => p.y) },
            ], { xfmt: (x) => x.toFixed(2), markers: true, hline: { value: peak, label: `peak ${peak}` } });
          },
          legend: [[mname, C.tb], [oname, C.alt]],
        },
        {
          title: 'People in frame', sub: 'Confirmed IDs visible per frame.', cursor: true,
          draw: (svg) => lineChart(svg, [{ name: 'Active', color: C.tb, xs, ys: m.timeline.active, area: true }], { xfmt: (x) => `${x.toFixed(0)}s` }),
          legend: [['Active people', C.tb]],
        },
      ],
      tableHead: ['Method', 'Unique IDs', 'Peak', 'IDs/peak', 'Short frags', 'Mean frames/ID', 'Recoveries'],
      tableRows: [
        [`TrackBank ${mname} (tau=${rep.render_tau})`, tb.unique_ids, tb.peak_concurrent, tb.ids_per_peak, tb.short_fragments, tb.mean_frames_per_id, tb.reid_recoveries, true],
        [`Legacy greedy ${mname}`, old.unique_ids, old.peak_concurrent, old.ids_per_peak, old.short_fragments, old.mean_frames_per_id, '-'],
        ['Raw ByteTrack', bt.unique_ids, bt.peak_concurrent, bt.ids_per_peak, bt.short_fragments, bt.mean_frames_per_id, '-'],
        ...v.models[other].sweep.filter((r) => Math.abs(r.tau - rep.render_tau) < 1e-6).map((r) => [`TrackBank ${oname} (tau=${r.tau})`, r.unique_ids, r.peak_concurrent, r.ids_per_peak, r.short_fragments, r.mean_frames_per_id, r.reid_recoveries]),
      ],
      note: 'No ground truth for these clips. Unsupervised fragmentation proxies compare total created IDs against peak concurrent people at fixed tau.',
    };
  }

  async function viewClassic(d) {
    const fallback = {
      subtitle: `${d.badge}, ${d.size_mb} MB H.264`,
      fps: 25,
      kpis: [['Result', d.badge, `${d.size_mb} MB H.264`]],
      charts: [], tableHead: [], tableRows: [],
      note: 'Earlier demo run. Open JSON report for full telemetry.',
    };
    if (!d.report_url) return fallback;
    const rep = await loadReport(d.report_url);

    if (d.id.startsWith('mars-') && Array.isArray(rep.models)) {
      const mKey = d.id.endsWith('lagper') ? 'LAGPeR' : 'CARGO';
      const cur = rep.models.find((x) => x.model === mKey) || rep.models[0];
      const lag = rep.models.find((x) => x.model === 'LAGPeR');
      const car = rep.models.find((x) => x.model === 'CARGO');
      return {
        subtitle: `MARS cross-camera tracklets, ${rep.identities} IDs, Cam ${cur.query_camera} -> Cam ${cur.gallery_camera}`,
        fps: 25,
        kpis: [
          ['Rank-1', `${f1(cur.rank1)}%`, `${mKey} (${cur.num_queries} queries)`],
          ['mAP', `${f1(cur.mAP)}%`, 'cross-camera retrieval'],
          ['Identities', rep.identities, 'MARS bbox_test subset'],
        ],
        charts: [
          {
            title: 'MARS Rank-1 and mAP', sub: 'Zero-shot cross-camera retrieval (%).',
            draw: (svg) => barChart(svg, [
              { name: 'CARGO R1', value: car?.rank1 || 0, color: C.alt, dim: mKey !== 'CARGO' },
              { name: 'LAGPeR R1', value: lag?.rank1 || 0, color: C.tb, dim: mKey !== 'LAGPeR' },
              { name: 'CARGO mAP', value: car?.mAP || 0, color: C.bt, dim: mKey !== 'CARGO' },
              { name: 'LAGPeR mAP', value: lag?.mAP || 0, color: C.teal, dim: mKey !== 'LAGPeR' },
            ], { yfmt: (v) => `${v.toFixed(0)}%`, valfmt: (v) => `${v.toFixed(1)}%` }),
          },
        ],
        tableHead: ['Checkpoint', 'Queries', 'Rank-1 (%)', 'mAP (%)', 'Cameras'],
        tableRows: rep.models.map((x) => [x.model, x.num_queries, f1(x.rank1), f1(x.mAP), `Cam ${x.query_camera} -> Cam ${x.gallery_camera}`, x.model === mKey]),
        note: 'Zero-shot transfer to MARS cross-camera tracklets.',
      };
    }

    if (d.id === 'visdrone-human-v6' && rep.precision != null) {
      const vals = Object.values(rep.track_id_to_gt_id_consistency || {});
      const meanCons = vals.length ? (vals.reduce((a, b) => a + b, 0) / vals.length) * 100 : 0;
      const b100 = vals.filter((v) => v >= 0.999).length;
      const b90 = vals.filter((v) => v >= 0.9 && v < 0.999).length;
      const b70 = vals.filter((v) => v >= 0.7 && v < 0.9).length;
      const bLo = vals.filter((v) => v < 0.7).length;
      return {
        subtitle: `VisDrone aerial baseline, IoU >= ${rep.iou_threshold}, ${vals.length} tracks`,
        fps: 20,
        kpis: [
          ['Precision', `${f1(rep.precision * 100)}%`, `TP ${rep.tp.toLocaleString()}, FP ${rep.fp.toLocaleString()}`],
          ['Recall', `${f1(rep.recall * 100)}%`, `FN ${rep.fn.toLocaleString()}`],
          ['Det F1', `${f1(rep.f1 * 100)}%`, `IoU ${rep.iou_threshold}`],
          ['Mean ID Cons.', `${f1(meanCons)}%`, `${b100}/${vals.length} tracks 100% pure`],
        ],
        charts: [
          {
            title: 'Track-to-GT purity', sub: 'Tracks per dominant GT purity bin.',
            draw: (svg) => barChart(svg, [
              { name: '100%', value: b100, color: C.tb },
              { name: '90-99%', value: b90, color: C.teal },
              { name: '70-89%', value: b70, color: C.alt },
              { name: '<70%', value: bLo, color: C.old },
            ], { valfmt: (v) => v.toFixed(0) }),
          },
        ],
        tableHead: [], tableRows: [],
        note: rep.note || fallback.note,
      };
    }

    if (d.id === 'towncentre-reid-v1' && rep.gt_cross_time_reid_benchmark) {
      const bm = rep.gt_cross_time_reid_benchmark;
      const lag = bm.LAGPeR?.overall || {};
      const car = bm.CARGO?.overall || {};
      return {
        subtitle: 'Oxford Town Centre CCTV, 144 GT IDs, cross-time retrieval',
        fps: 25,
        kpis: [
          ['LAGPeR R1', `${f1(lag.rank1_pct ?? 80.56)}%`, `mAP ${f1(lag.mAP_pct ?? 88.06)}%`],
          ['CARGO R1', `${f1(car.rank1_pct ?? 45.14)}%`, `mAP ${f1(car.mAP_pct ?? 55.81)}%`],
          ['Model shown', rep.annotated_video_model || 'LAGPeR', `${d.size_mb} MB H.264`],
        ],
        charts: [
          {
            title: 'Cross-time GT retrieval (144 IDs)', sub: 'Rank-1 and mAP (%).',
            draw: (svg) => barChart(svg, [
              { name: 'CARGO R1', value: car.rank1_pct ?? 45.14, color: C.alt, dim: true },
              { name: 'LAGPeR R1', value: lag.rank1_pct ?? 80.56, color: C.tb },
              { name: 'CARGO mAP', value: car.mAP_pct ?? 55.81, color: C.bt, dim: true },
              { name: 'LAGPeR mAP', value: lag.mAP_pct ?? 88.06, color: C.teal },
            ], { yfmt: (v) => `${v.toFixed(0)}%`, valfmt: (v) => `${v.toFixed(1)}%` }),
          },
        ],
        tableHead: [], tableRows: [],
        note: 'See Ground truth filter for the TrackBank comparison on this sequence.',
      };
    }

    if (d.id === 'qualitative-v3') {
      return {
        subtitle: `Corridor clip, ${rep.frames} frames, ${rep.tracks_seen} tracks, ${rep.observations} observations`,
        fps: 25,
        kpis: [
          ['Frames', rep.frames, 'processed'],
          ['Tracks seen', rep.tracks_seen, 'same-track Re-ID'],
          ['Observations', rep.observations, `${d.size_mb} MB H.264`],
        ],
        charts: [], tableHead: [], tableRows: [],
        note: rep.identity_claim || fallback.note,
      };
    }
    return fallback;
  }

  // UI state
  const state = { demos: [], filter: 'all', current: null, view: null };
  let video, picker;

  function filteredDemos() {
    if (state.filter === 'all') return state.demos;
    return state.demos.filter((d) => d.kind === state.filter);
  }

  function renderPicker() {
    const list = filteredDemos();
    const groups = [];
    for (const d of list) {
      let g = groups.find((x) => x.name === d.group);
      if (!g) groups.push((g = { name: d.group, items: [] }));
      g.items.push(d);
    }
    if (!groups.length) {
      picker.innerHTML = '<div class="empty">No videos in this filter.</div>';
      return;
    }
    picker.innerHTML = groups.map((g) => `
      <div class="sc-group">
        <h4>${esc(g.name)}</h4>
        <div class="sc-cards">
          ${g.items.map((d) => `
            <button type="button" class="sc-card ${state.current?.id === d.id ? 'active' : ''}" data-id="${esc(d.id)}">
              ${d.poster_url ? `<img src="${esc(d.poster_url)}" alt="" loading="lazy">` : '<div class="sc-noimg"></div>'}
              <span class="sc-card-body"><strong>${esc(d.title)}</strong><em>${esc(d.badge)}</em></span>
            </button>`).join('')}
        </div>
      </div>`).join('');
    picker.querySelectorAll('.sc-card').forEach((b) => b.addEventListener('click', () => select(b.dataset.id, true)));
  }

  function renderModelSwitch(d) {
    const sw = $('#sc-model-switch');
    if (!sw) return;
    let siblings = [];
    if (d.dataset && d.model) {
      siblings = state.demos.filter((x) => x.kind === d.kind && x.dataset === d.dataset && x.model);
    } else if (d.id === 'mars-lagper' || d.id === 'mars-cargo') {
      siblings = state.demos.filter((x) => x.id === 'mars-lagper' || x.id === 'mars-cargo');
    }
    if (siblings.length < 2) {
      sw.classList.add('hidden');
      sw.innerHTML = '';
      return;
    }
    sw.classList.remove('hidden');
    sw.innerHTML = siblings.map((s) => {
      const lbl = (s.model || (s.id.endsWith('lagper') ? 'lagper' : 'cargo')) === 'lagper' ? 'LAGPeR' : 'CARGO';
      return `<button type="button" class="${s.id === d.id ? 'active' : ''}" data-id="${esc(s.id)}">${lbl}</button>`;
    }).join('');
    sw.querySelectorAll('button').forEach((b) =>
      b.addEventListener('click', () => {
        if (b.dataset.id === state.current?.id) return;
        const keepTime = video.currentTime || 0;
        const wasPlaying = !video.paused;
        select(b.dataset.id, wasPlaying, keepTime);
      }),
    );
  }

  async function select(id, autoplay, seekTime = null) {
    const d = state.demos.find((x) => x.id === id);
    if (!d) return;
    state.current = d;
    picker.querySelectorAll('.sc-card').forEach((b) => b.classList.toggle('active', b.dataset.id === id));
    renderModelSwitch(d);
    video.poster = d.poster_url || '';
    video.src = d.video_url;
    video.load();
    if (seekTime != null && seekTime > 0) {
      video.addEventListener('loadedmetadata', () => {
        try { video.currentTime = Math.min(seekTime, video.duration || seekTime); } catch (_) {}
      }, { once: true });
    }
    if (autoplay) video.play().catch(() => {});
    $('#sc-title').textContent = d.title;
    $('#sc-badge').textContent = d.badge;
    $('#sc-links').innerHTML = `<a class="btn btn-secondary btn-sm" href="${esc(d.video_url)}" download>MP4</a>` +
      (d.report_url ? `<a class="btn btn-secondary btn-sm" href="${esc(d.report_url)}" target="_blank" rel="noopener">JSON</a>` : '');
    $('#sc-sub').textContent = 'Loading metrics...';
    try {
      const view = await (
        d.kind === 'multicam' ? viewMulticam(d)
          : d.kind === 'gt' ? viewGT(d)
            : d.kind === 'wild' ? viewWild(d)
              : viewClassic(d)
      );
      if (state.current !== d) return;
      state.view = view;
      renderView(view);
    } catch (err) {
      $('#sc-sub').textContent = `Could not load report: ${err.message}`;
    }
  }

  function renderChartLegend(elBox, legend) {
    if (!elBox) return;
    elBox.innerHTML = legend ? legend.map(([n, col]) => `<span><i style="background:${col}"></i>${esc(n)}</span>`).join('') : '';
  }

  function renderView(view) {
    $('#sc-sub').textContent = view.subtitle;
    $('#sc-kpis').innerHTML = view.kpis.map(([label, val, sub]) =>
      `<div class="kpi-tile"><span>${esc(label)}</span><strong>${esc(val)}</strong><small>${esc(sub)}</small></div>`).join('');
    const grid = $('#sc-charts');
    grid.innerHTML = view.charts.map((c, i) => `
      <div class="sc-chart">
        <div class="sc-chart-head">
          <div><h5>${esc(c.title)}</h5><p>${esc(c.sub)}</p></div>
          ${c.modes ? `<div class="segmented" data-chart-idx="${i}">${c.modes.map((m, mi) => `<button type="button" class="${mi === 0 ? 'active' : ''}" data-mode="${mi}">${esc(m.label)}</button>`).join('')}</div>` : ''}
        </div>
        <svg id="sc-svg-${i}" class="sc-svg" role="img" aria-label="${esc(c.title)}"></svg>
        <div class="sc-legend" id="sc-leg-${i}"></div>
      </div>`).join('');
    view.charts.forEach((c, i) => {
      const svg = $(`#sc-svg-${i}`);
      const leg = $(`#sc-leg-${i}`);
      c._svg = svg;
      if (c.modes) {
        const applyMode = (mi) => {
          const m = c.modes[mi] || c.modes[0];
          c.cursor = !!m.cursor;
          c._geo = m.draw(svg);
          renderChartLegend(leg, m.legend);
          updateCursor();
        };
        applyMode(0);
        const sw = grid.querySelector(`[data-chart-idx="${i}"]`);
        if (sw) {
          sw.querySelectorAll('button').forEach((b) => {
            b.addEventListener('click', () => {
              sw.querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
              applyMode(Number(b.dataset.mode));
            });
          });
        }
      } else {
        c._geo = c.draw(svg);
        renderChartLegend(leg, c.legend);
      }
    });
    const tbl = $('#sc-table');
    tbl.innerHTML = view.tableRows.length ? `<table><thead><tr>${view.tableHead.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>` +
      view.tableRows.map((r) => `<tr class="${r[r.length - 1] === true ? 'emphasis' : ''}">${r.filter((c) => c !== true).map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('') + '</tbody></table>' : '';
    $('#sc-note').textContent = view.note;
    updateCursor();
  }

  function updateCursor() {
    const view = state.view;
    if (!view) return;
    const t = video.currentTime || 0;
    for (const c of view.charts) {
      if (!c.cursor || !c._geo || !c._svg) continue;
      let line = c._svg.querySelector('.sc-cursor');
      if (!line) line = el('line', { class: 'sc-cursor', stroke: '#111827', 'stroke-width': 1.2, opacity: 0.75, y1: PAD.t, y2: H - PAD.b }, c._svg);
      const x = c._geo.sx(Math.min(Math.max(t, c._geo.xmin), c._geo.xmax));
      line.setAttribute('x1', x); line.setAttribute('x2', x);
    }
  }

  // View router
  const VIEW_HASH_MAP = {
    '#showcase': ['showcase', null],
    '#benchmarks': ['benchmarks', null],
    '#results': ['benchmarks', null],
    '#workbench': ['workbench', null],
    '#search': ['workbench', '#search'],
    '#video': ['workbench', '#video'],
    '#live': ['workbench', '#live'],
    '#tasks': ['workbench', '#tasks'],
  };

  function activateView(viewName, scrollTarget = null, pushHash = false) {
    const views = document.querySelectorAll('.workspace-view[data-view]');
    if (!views.length) return;
    views.forEach((v) => v.classList.toggle('hidden', v.dataset.view !== viewName));
    document.querySelectorAll('#view-tabs [data-view-btn]').forEach((b) =>
      b.classList.toggle('active', b.dataset.viewBtn === viewName),
    );
    if (viewName !== 'showcase' && video && !video.paused) {
      video.pause();
    }
    if (pushHash) {
      const targetHash = scrollTarget || `#${viewName}`;
      if (location.hash !== targetHash) history.replaceState(null, '', targetHash);
    }
    if (scrollTarget) {
      const elTarget = $(scrollTarget);
      if (elTarget) elTarget.scrollIntoView({ behavior: 'auto', block: 'start' });
    } else {
      window.scrollTo({ top: 0 });
    }
  }

  function jumpToDemo(demoId) {
    state.filter = 'all';
    const filterEl = $('#sc-filter');
    if (filterEl) filterEl.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.filter === 'all'));
    renderPicker();
    activateView('showcase', null, true);
    select(demoId, true);
  }

  function renderFigureCard(src, title, caption) {
    return `
      <figure class="fig-card" data-zoom-src="${esc(src)}" data-zoom-cap="${esc(title)}: ${esc(caption)}" tabindex="0" role="button" aria-label="Zoom ${esc(title)}">
        <img src="${esc(src)}" alt="${esc(title)}" loading="lazy">
        <figcaption><strong>${esc(title)}</strong><span>${esc(caption)}</span></figcaption>
      </figure>`;
  }

  function bindZoomCards(root = document) {
    root.querySelectorAll('[data-zoom-src]').forEach((card) => {
      const open = () => {
        if (window.secapOpenLightbox) window.secapOpenLightbox(card.dataset.zoomSrc, card.dataset.zoomCap || '');
      };
      card.addEventListener('click', open);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
      });
    });
  }

  async function loadSummary() {
    const matrixBox = $('#cross-benchmark-table');
    if (!matrixBox) return;
    try {
      const data = await (await fetch('/api/summary')).json();
      const rows = data.cross_benchmark || [];
      if (rows.length) {
        matrixBox.innerHTML = `
          <table>
            <thead>
              <tr>
                <th>Benchmark / Clip</th>
                <th>Protocol</th>
                <th>LAGPeR</th>
                <th>CARGO</th>
                <th>Baselines</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              ${rows.map((r) => `
                <tr>
                  <td><strong>${esc(r.benchmark)}</strong></td>
                  <td>${esc(r.protocol)}</td>
                  <td><span class="tag ok">${esc(r.lagper)}</span></td>
                  <td>${esc(r.cargo)}</td>
                  <td>${esc(r.baseline)}</td>
                  <td><button type="button" class="btn-secondary btn-sm" data-jump-demo="${esc(r.demo_id)}">Watch</button></td>
                </tr>`).join('')}
            </tbody>
          </table>`;
      }
      const vis = data.visuals || {};
      const cSlot = $('#fig-cargo-training');
      if (cSlot && vis.cargo_training) {
        cSlot.innerHTML = renderFigureCard(vis.cargo_training, 'CARGO training curves', '60 epochs on Kaggle 2xT4');
        bindZoomCards(cSlot);
      }
      const lSlot = $('#fig-lagper-training');
      if (lSlot && vis.lagper_training) {
        lSlot.innerHTML = renderFigureCard(vis.lagper_training, 'LAGPeR training curves', '90 epochs on Kaggle 2xT4');
        bindZoomCards(lSlot);
      }
      const gal = $('#visual-gallery');
      if (gal) {
        const items = [
          vis.towncentre_montage && [vis.towncentre_montage, 'Oxford Town Centre montage', 'Cross-time retrieval examples (LAGPeR)'],
          vis.secap_arch && [vis.secap_arch, 'SeCap architecture', 'Dual-view feature learning'],
          vis.lagper_views && [vis.lagper_views, 'Aerial-ground viewpoint gap', 'LAGPeR sample views'],
          vis.scene_overview && [vis.scene_overview, 'Scene overview', 'Multi-camera outdoor viewpoints'],
        ].filter(Boolean);
        gal.innerHTML = items.map(([s, t, c]) => renderFigureCard(s, t, c)).join('');
        bindZoomCards(gal);
      }
      document.querySelectorAll('[data-jump-demo]').forEach((btn) => {
        btn.addEventListener('click', () => jumpToDemo(btn.dataset.jumpDemo));
      });
    } catch (err) {
      matrixBox.innerHTML = `<div class="empty">Could not load benchmark summary: ${esc(err.message)}</div>`;
    }
  }

  function wireNavigation() {
    document.querySelectorAll('#view-tabs [data-view-btn]').forEach((btn) => {
      btn.addEventListener('click', () => activateView(btn.dataset.viewBtn, null, true));
    });
    document.querySelectorAll('.brand').forEach((a) => {
      a.addEventListener('click', (e) => {
        e.preventDefault();
        activateView('showcase', null, true);
      });
    });
    document.querySelectorAll('.subnav a[data-nav-view]').forEach((a) => {
      a.addEventListener('click', (e) => {
        e.preventDefault();
        activateView('workbench', a.getAttribute('href'), true);
      });
    });
    const applyHash = () => {
      const mapped = VIEW_HASH_MAP[location.hash];
      if (mapped) activateView(mapped[0], mapped[1], false);
    };
    window.addEventListener('hashchange', applyHash);
    applyHash();

    document.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target && e.target.tagName) || '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === '1') activateView('showcase', null, true);
      if (e.key === '2') activateView('benchmarks', null, true);
      if (e.key === '3') activateView('workbench', null, true);
    });
  }

  async function init() {
    wireNavigation();
    loadSummary();

    const sec = $('#showcase');
    if (!sec) return;
    video = $('#sc-video'); picker = $('#sc-picker');
    video.addEventListener('timeupdate', updateCursor);
    video.addEventListener('seeked', updateCursor);
    const filterEl = $('#sc-filter');
    if (filterEl) {
      filterEl.querySelectorAll('button').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.filter = btn.dataset.filter;
          filterEl.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === btn));
          renderPicker();
          const list = filteredDemos();
          if (list.length && (!state.current || !list.some((x) => x.id === state.current.id))) {
            select(list[0].id, false);
          }
        });
      });
    }
    try {
      const data = await (await fetch('/api/demos')).json();
      state.demos = data.demos || [];
      const badge = $('#nav-demos-badge');
      if (badge) badge.textContent = String(state.demos.length);
    } catch (err) {
      picker.innerHTML = `<div class="empty">Could not load videos: ${esc(err.message)}</div>`;
      return;
    }
    if (!state.demos.length) {
      picker.innerHTML = '<div class="empty">No videos found in <code>results/video-demos/</code>.</div>';
      return;
    }
    renderPicker();
    select(state.demos[0].id, false);
  }
  init();
})();
