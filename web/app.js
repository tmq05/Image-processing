const state = {
  width: 320,
  height: 320,
  seeds: [],
  seedPresets: {},
  histogram: null,
  colorSpace: "lab",
  denoiseMethod: "bilateral",
  refMode: "dynamic_mean",
  connectivity: 8,
  viewMode: "overlay",
  loupeEnabled: true,
  brushMode: false,
  zenMode: false,
  expandedRight: false,
  leftView: { zoom: 1.0, panX: 0, panY: 0 },
  rightView: { zoom: 1.0, panX: 0, panY: 0 },
  didDragPan: false,
  isAnimating: false,
  lastResultPng: "",
  lastRawPng: "",
  lastChartPng: "",
  lastSweepPng: "",
  splitRatio: 0.5,
  debounceTimer: null,
  toastTimer: null,
};

// Hidden offscreen canvas để đọc màu pixel thật & vẽ kính lúp 4x tức thì
const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

const SEED_PRESET_LABELS = {
  "Center": "Tâm đồng nhất (1 Seed)",
  "Off-Center": "Lệch tâm (1 Seed)",
  "Near Edge": "Sát ranh giới biên (1 Seed)",
  "Near Boundary": "Sát ranh giới biên (1 Seed)",
  "Noisy Pixel": "Trúng hạt nhiễu muối (1 Seed)",
  "Left Bright": "Vùng sáng bên trái (1 Seed)",
  "Right Dark": "Vùng tối bên phải (1 Seed)",
  "Bright Zone": "Vùng chói sáng (1 Seed)",
  "Dark Zone": "Vùng bóng tối (1 Seed)",
  "Multi-Seed": "Đa hạt giống (3 điểm phân bố)",
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toastMsg");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.remove("show"), 2400);
}

async function apiPost(url, data) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  return res.json();
}

function setSegGroup(groupId, val) {
  const grp = $(groupId);
  if (!grp) return;
  grp.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", String(b.dataset.val) === String(val));
  });
}

function getParams() {
  return {
    seeds: state.seeds,
    threshold: parseFloat($("slThresh").value),
    color_space: state.colorSpace,
    reference_mode: state.refMode,
    connectivity: state.connectivity,
    denoise_method: state.denoiseMethod,
    denoise_kernel: parseInt($("slKernel").value, 10),
    edge_method: $("edgeSelect").value,
    sobel_threshold: parseFloat($("slSobel").value),
    edge_dilate_iter: parseInt($("slDilate").value, 10),
    include_boundary_pixel: $("chkTerminal").checked,
    show_edge: $("chkShowEdge").checked,
    postprocess: $("chkPost").checked,
    overlay_color: $("overlaySelect").value,
    alpha: parseInt($("slAlpha").value, 10),
    view_mode: state.viewMode,
  };
}

function updateLivePipelineStepper() {
  const k = parseInt($("slKernel").value, 10);
  const dn = state.denoiseMethod.toUpperCase();
  $("pfDenoise").textContent = dn === "NONE" ? "KHÔNG LỌC" : `${dn} ${k}×${k}`;

  const csNames = { lab: "CIE LAB", rgb: "MÀU RGB", hsv: "TRỤ HSV", gray: "MỨC XÁM" };
  $("pfSpace").textContent = csNames[state.colorSpace] || state.colorSpace.toUpperCase();

  const ed = $("edgeSelect").value.toUpperCase();
  $("pfEdge").textContent = ed === "NONE" ? "KHÔNG BIÊN" : `BIÊN: ${ed}`;

  const t = parseFloat($("slThresh").value).toFixed(1);
  $("pfGrow").textContent = `SRG T=${t} • ${state.connectivity}H`;
}

function updateSliderFills() {
  ["slThresh", "slKernel", "slSobel", "slDilate", "slAlpha"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    const min = parseFloat(el.min);
    const max = parseFloat(el.max);
    const val = parseFloat(el.value);
    const pct = ((val - min) / Math.max(1e-6, max - min)) * 100;
    el.style.background = `linear-gradient(90deg, #38bdf8 0%, #2563eb ${pct}%, var(--bg-sub) ${pct}%, var(--bg-sub) 100%)`;
  });
}

function drawHistogram() {
  const c = $("histCanvas");
  if (!c || !state.histogram) return;
  const ctx = c.getContext("2d");
  const w = c.width;
  const h = c.height;
  ctx.clearRect(0, 0, w, h);

  // Vẽ lưới ngang & dọc mảnh cho dễ đọc
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  for (let y = 24; y < h; y += 28) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  for (let x = w / 4; x < w; x += w / 4) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }

  const drawCurve = (arr, color, fillAlpha) => {
    if (!arr || arr.length < 2) return;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = (i / (arr.length - 1)) * w;
      const y = h - 4 - v * (h - 14);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.0;
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = fillAlpha;
    ctx.fill();
  };

  if (state.colorSpace === "gray") {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    drawCurve(state.histogram.gray, isLight ? "#1e293b" : "#e2e8f0", isLight ? "rgba(30, 41, 59, 0.22)" : "rgba(226, 232, 240, 0.22)");
  } else {
    drawCurve(state.histogram.b, "#3b82f6", "rgba(59, 130, 246, 0.12)");
    drawCurve(state.histogram.g, "#10b981", "rgba(16, 185, 129, 0.12)");
    drawCurve(state.histogram.r, "#ef4444", "rgba(239, 68, 68, 0.12)");
  }

  // Vạch báo ngưỡng T
  const tVal = parseFloat($("slThresh").value);
  $("histSub").textContent = `T = ±${tVal.toFixed(0)}`;
}

function applyZoomTransform(side = "both") {
  if (side === "left" || side === "both") {
    const lv = state.leftView;
    $("imgLeft").style.transform = `translate(${lv.panX}px, ${lv.panY}px) scale(${lv.zoom})`;
  }
  if (side === "right" || side === "both") {
    const rv = state.rightView;
    $("splitContainer").style.transform = `translate(${rv.panX}px, ${rv.panY}px) scale(${rv.zoom})`;
    $("btnZoomReset").textContent = `${Math.round(rv.zoom * 100)}%`;
  }
}

function setZoom(side, nextZoom) {
  const targets = side === "both" ? ["left", "right"] : [side];
  targets.forEach((s) => {
    const v = s === "left" ? state.leftView : state.rightView;
    v.zoom = Math.max(1.0, Math.min(4.0, nextZoom));
    if (v.zoom <= 1.01) {
      v.zoom = 1.0;
      v.panX = 0;
      v.panY = 0;
    }
  });
  applyZoomTransform(side);
}

async function playWavefrontAnimation() {
  if (state.isAnimating || !state.seeds.length) {
    if (!state.seeds.length) showToast("Hãy chấm ít nhất 1 điểm hạt giống trước!");
    return;
  }
  state.isAnimating = true;
  $("btnPlayWave").textContent = "⏳ Đang loang...";
  try {
    const resp = await fetch("/api/animate_wavefront", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getParams()),
    });
    if (!resp.ok) {
      showToast("Cần tắt server cũ và chạy lại .\\run để kích hoạt Xem loang!");
      return;
    }
    const res = await resp.json();
    const frames = res.frames || [];
    if (!frames.length) {
      showToast("Không tạo được khung hình sóng loang.");
      return;
    }
    for (let i = 0; i < frames.length; i++) {
      $("imgRight").src = frames[i];
      const delayMs = parseInt($("waveSpeed")?.value || "95", 10);
      await new Promise((r) => setTimeout(r, delayMs));
    }
    if (state.lastResultPng) $("imgRight").src = state.lastResultPng;
    showToast("Hoàn tất mô phỏng sóng loang BFS!");
  } catch (err) {
    showToast("Lỗi kết nối server: hãy chạy lại .\\run!");
  } finally {
    state.isAnimating = false;
    $("btnPlayWave").textContent = "▶ Xem loang";
  }
}

function syncLabels() {
  $("valThresh").textContent = parseFloat($("slThresh").value).toFixed(1);
  const k = parseInt($("slKernel").value, 10);
  $("valKernel").textContent = `${k} × ${k}`;
  $("valSobel").textContent = parseFloat($("slSobel").value).toFixed(1);
  $("valDilate").textContent = `${$("slDilate").value} px`;
  $("valAlpha").textContent = `${$("slAlpha").value}%`;

  updateSliderFills();
  setSegGroup("csGroup", state.colorSpace);
  setSegGroup("denoiseGroup", state.denoiseMethod);
  setSegGroup("refGroup", state.refMode);
  setSegGroup("connGroup", state.connectivity);
  updateLivePipelineStepper();
  drawHistogram();
}

function scheduleSegment() {
  syncLabels();
  clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(runSegment, 45);
}

function cacheRawToOffscreen(rawSrc) {
  const tmp = new Image();
  tmp.onload = () => {
    offscreen.width = tmp.naturalWidth;
    offscreen.height = tmp.naturalHeight;
    offCtx.drawImage(tmp, 0, 0);

    // Tự tính Histogram 48-bin ngay trên trình duyệt nếu server chưa trả về (hoặc khi đổi ảnh)
    if (!state.histogram) {
      const bins = 48;
      const rB = new Float32Array(bins);
      const gB = new Float32Array(bins);
      const bB = new Float32Array(bins);
      const yB = new Float32Array(bins);
      const data = offCtx.getImageData(0, 0, offscreen.width, offscreen.height).data;
      for (let i = 0; i < data.length; i += 16) {
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const y = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
        rB[Math.min(bins - 1, (r * bins) >> 8)]++;
        gB[Math.min(bins - 1, (g * bins) >> 8)]++;
        bB[Math.min(bins - 1, (b * bins) >> 8)]++;
        yB[Math.min(bins - 1, (y * bins) >> 8)]++;
      }
      const norm = (arr) => {
        const mx = Math.max(...arr, 1);
        return Array.from(arr, (v) => +(v / mx).toFixed(3));
      };
      state.histogram = { r: norm(rB), g: norm(gB), b: norm(bB), gray: norm(yB) };
      drawHistogram();
    }
  };
  tmp.src = rawSrc;
}

async function runSegment() {
  updateLivePipelineStepper();
  $("rightStage").classList.toggle("checker-bg", state.viewMode === "cutout_checker");

  const res = await apiPost("/api/segment", getParams());
  if (res.error) return;

  $("imgLeft").src = res.left_png;
  $("imgRight").src = res.right_png;

  // Hiệu ứng tia quét AI nhẹ mỗi lần phân đoạn
  const sb = $("scanlineBar");
  if (sb) {
    sb.classList.remove("scanning");
    void sb.offsetWidth;
    sb.classList.add("scanning");
  }
  if (res.raw_png !== state.lastRawPng) {
    $("imgRaw").src = res.raw_png;
    state.lastRawPng = res.raw_png;
    cacheRawToOffscreen(res.raw_png);
  }
  state.lastResultPng = res.right_png;

  // KPIs & Animated Meters
  $("kpiSeeds").textContent = `${state.seeds.length} điểm`;
  $("kpiSeedsSub").textContent = state.seeds.length
    ? `Đầu tiên: (${state.seeds[0][0]}, ${state.seeds[0][1]})`
    : "Chưa chọn";
  $("barSeeds").style.width = `${Math.min(100, state.seeds.length * 25)}%`;

  $("kpiArea").textContent = `${res.area_px.toLocaleString("vi-VN")} px`;
  $("kpiAreaSub").textContent = `Chiếm ${res.area_pct}% ảnh`;
  $("barArea").style.width = `${Math.min(100, res.area_pct)}%`;

  $("kpiTime").textContent = `${res.elapsed_ms} ms`;
  $("barTime").style.width = `${Math.min(100, Math.max(12, 100 - res.elapsed_ms / 2))}%`;

  $("swatchSeed").style.background = res.seed_hex === "--" ? "#64748b" : res.seed_hex;
  $("swatchSeedTxt").textContent = res.seed_hex;
  $("swatchMean").style.background = res.mean_hex === "--" ? "#64748b" : res.mean_hex;
  $("swatchMeanTxt").textContent = res.mean_hex;

  const kpiIou = $("kpiIou");
  const kpiLeak = $("kpiLeak");
  kpiIou.className = "kpi-val";
  kpiLeak.className = "kpi-val";

  if (res.metrics) {
    const m = res.metrics;
    const leakPct = m.leakage_rate * 100;
    kpiIou.textContent = `${m.iou.toFixed(3)} / ${m.dice.toFixed(3)}`;
    kpiIou.classList.add(m.iou >= 0.85 ? "kpi-good" : m.iou >= 0.6 ? "kpi-warn" : "kpi-bad");
    $("kpiIouSub").textContent = `Prec: ${m.precision.toFixed(3)} • Rec: ${m.recall.toFixed(3)}`;
    $("barIou").style.width = `${(m.iou * 100).toFixed(1)}%`;

    kpiLeak.textContent = `${leakPct.toFixed(2)}%`;
    kpiLeak.classList.add(leakPct <= 2 ? "kpi-good" : leakPct <= 15 ? "kpi-warn" : "kpi-bad");
    $("kpiLeakSub").textContent = `Boundary F1: ${m.boundary_f1.toFixed(3)}`;
    $("barLeak").style.width = `${Math.max(4, Math.min(100, m.boundary_f1 * 100))}%`;
  } else {
    kpiIou.textContent = "Ảnh thực tế";
    $("kpiIouSub").textContent = "Không có Ground Truth";
    $("barIou").style.width = "100%";
    kpiLeak.textContent = "N/A";
    $("kpiLeakSub").textContent = "Dùng Tab 2 để khảo sát";
    $("barLeak").style.width = "40%";
  }
}

async function loadScene(sceneKey) {
  const info = await apiPost("/api/load_scene", { scene: sceneKey });
  applyImageInfo(info);
}

function populateSeedPresets(presets) {
  state.seedPresets = presets || {};
  const sel = $("seedPresetSelect");
  sel.innerHTML = "";
  Object.keys(state.seedPresets).forEach((key) => {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = SEED_PRESET_LABELS[key] || key;
    sel.appendChild(opt);
  });
}

function applyImageInfo(info) {
  state.width = info.width;
  state.height = info.height;
  state.seeds = [info.default_seed];
  state.histogram = info.histogram || null;
  setZoom("both", 1.0);
  populateSeedPresets(info.seed_presets);

  $("leftTitle").textContent = `Ảnh đầu vào (${info.width}×${info.height} px)`;
  state.colorSpace = info.recommended_color_space;
  state.denoiseMethod = info.recommended_denoise;
  $("slDilate").value = info.recommended_dilate;
  syncLabels();
  runSegment();
}

function imageCoordsFromEvent(imgEl, ev) {
  const rect = imgEl.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;

  const imgRatio = state.width / state.height;
  const boxRatio = rect.width / rect.height;
  let renderW = rect.width;
  let renderH = rect.height;
  let offX = 0;
  let offY = 0;

  if (boxRatio > imgRatio) {
    renderW = rect.height * imgRatio;
    offX = (rect.width - renderW) / 2;
  } else {
    renderH = rect.width / imgRatio;
    offY = (rect.height - renderH) / 2;
  }

  const x = Math.round(((ev.clientX - rect.left - offX) / renderW) * state.width);
  const y = Math.round(((ev.clientY - rect.top - offY) / renderH) * state.height);
  if (x < 0 || x >= state.width || y < 0 || y >= state.height) return null;
  return [x, y];
}

function updateLoupe(ev, pt) {
  const loupe = $("pixelLoupe");
  if (!state.loupeEnabled || !pt || offscreen.width === 0) {
    loupe.style.display = "none";
    return;
  }
  const [ix, iy] = pt;
  const px = offCtx.getImageData(ix, iy, 1, 1).data;
  const hex = `#${px[0].toString(16).padStart(2, "0")}${px[1].toString(16).padStart(2, "0")}${px[2].toString(16).padStart(2, "0")}`.toUpperCase();
  const gray = Math.round(0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]);

  $("hoverSwatch").style.background = hex;
  $("hoverInfo").textContent = `Pixel (x=${ix}, y=${iy})  •  RGB(${px[0]}, ${px[1]}, ${px[2]})  •  Mức xám: ${gray}  •  ${hex}`;
  $("loupeTag").textContent = `${hex} • G:${gray}`;

  // Vẽ phóng đại 4x vùng 25x25 quanh con trỏ
  const lc = $("loupeCanvas");
  const lctx = lc.getContext("2d");
  lctx.imageSmoothingEnabled = false;
  lctx.fillStyle = "#000";
  lctx.fillRect(0, 0, lc.width, lc.height);
  const patch = 23;
  const half = Math.floor(patch / 2);
  lctx.drawImage(offscreen, ix - half, iy - half, patch, patch, 0, 0, lc.width, lc.height);

  const stageRect = $("leftStage").getBoundingClientRect();
  let lx = ev.clientX - stageRect.left + 18;
  let ly = ev.clientY - stageRect.top - 130;
  if (lx + 126 > stageRect.width) lx = ev.clientX - stageRect.left - 134;
  if (ly < 6) ly = ev.clientY - stageRect.top + 18;

  loupe.style.left = `${lx}px`;
  loupe.style.top = `${ly}px`;
  loupe.style.display = "block";
}

function downloadDataUrl(dataUrl, filename) {
  if (!dataUrl) return;
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
  showToast(`Đã lưu tệp: ${filename}`);
}

function updateSplitView() {
  const enabled = $("chkSplit").checked && !["compare_edge", "quad_pipeline"].includes(state.viewMode);
  const rawEl = $("imgRaw");
  const divEl = $("splitDivider");
  const resEl = $("imgRight");

  if (!enabled) {
    rawEl.style.display = "none";
    divEl.style.display = "none";
    resEl.style.clipPath = "none";
    return;
  }
  rawEl.style.display = "block";
  divEl.style.display = "block";
  const pct = (state.splitRatio * 100).toFixed(2);
  divEl.style.left = `${pct}%`;
  resEl.style.clipPath = `inset(0 0 0 ${pct}%)`;
}

async function runSurvey(surveyType) {
  $("chartNote").textContent = "Đang xử lý khảo sát định lượng...";
  showToast("Đang chạy kịch bản khảo sát & vẽ biểu đồ...");
  const res = await apiPost("/api/survey", {
    ...getParams(),
    survey_type: surveyType,
    chart_metric: $("chartMetricSelect").value,
  });
  if (res.error) return;

  state.lastChartPng = res.chart_png;
  $("imgChart").src = res.chart_png;
  $("chartNote").textContent = `Hoàn tất khảo sát (${res.rows.length} cấu hình). ${
    res.has_gt ? "Hàng xanh lá = IoU cao nhất, hàng đỏ = tràn vùng ≥ 20%." : "Ảnh thực tế: theo dõi diện tích %."
  }`;

  const tbody = $("surveyTable").querySelector("tbody");
  tbody.innerHTML = "";
  const bestIou = Math.max(...res.rows.map((r) => (r.iou !== null ? r.iou : -1)));

  for (const r of res.rows) {
    const tr = document.createElement("tr");
    const hasGt = r.iou !== null;
    if (hasGt && r.leak_pct >= 20) tr.className = "row-warn";
    else if (hasGt && r.iou === bestIou && bestIou > 0) tr.className = "row-best";

    tr.innerHTML = `
      <td>${r.param}</td>
      <td>${r.mode}</td>
      <td>${r.area_px.toLocaleString("vi-VN")}</td>
      <td>${r.area_pct.toFixed(1)}%</td>
      <td>${hasGt ? r.iou.toFixed(4) : "—"}</td>
      <td>${hasGt ? r.dice.toFixed(4) : "—"}</td>
      <td>${hasGt ? r.bf1.toFixed(4) : "—"}</td>
      <td>${hasGt ? r.precision.toFixed(4) : "—"}</td>
      <td>${hasGt ? r.recall.toFixed(4) : "—"}</td>
      <td>${hasGt ? r.leak_pct.toFixed(2) + "%" : "—"}</td>
      <td>${r.elapsed_ms.toFixed(1)}</td>
    `;
    tbody.appendChild(tr);
  }
  showToast(`Đã hoàn tất ${res.rows.length} cấu hình khảo sát!`);
}

async function initGallery() {
  const res = await fetch("/api/init");
  const data = await res.json();

  // Nạp ảnh thu nhỏ (Thumbnails) cho 3 kịch bản mẫu
  if (data.thumbnails) {
    Object.entries(data.thumbnails).forEach(([k, src]) => {
      const el = $(`thumb_${k}`);
      if (el) el.src = src;
    });
  }

  const list = $("galleryList");
  list.innerHTML = "";
  data.gallery.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.className = "gallery-item" + (idx === 0 ? " active" : "");
    btn.textContent = item.title;
    btn.onclick = () => {
      document.querySelectorAll(".gallery-item").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      $("galleryTitle").textContent = `${item.title} (${item.name})`;
      $("imgGallery").src = `/api/gallery/${encodeURIComponent(item.name)}`;
    };
    list.appendChild(btn);
    if (idx === 0) btn.click();
  });
}

function bindSegGroup(groupId, onSelect) {
  $(groupId).querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      onSelect(btn.dataset.val);
      syncLabels();
      runSegment();
    });
  });
}

function bindEvents() {
  document.querySelectorAll(".card-header").forEach((hdr) => {
    hdr.addEventListener("click", () => hdr.closest(".card").classList.toggle("collapsed"));
  });

  document.querySelectorAll(".tab-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetTab = btn.dataset.tab;
      document.querySelectorAll(".tab-pill").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".rail-btn[data-rail-tab]").forEach((r) => r.classList.toggle("active", r.dataset.railTab === targetTab));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(targetTab).classList.add("active");
    });
  });

  // Left Pro Icon Rail
  document.querySelectorAll(".rail-btn[data-rail-tab]").forEach((rbtn) => {
    rbtn.addEventListener("click", () => {
      const tabBtn = document.querySelector(`.tab-pill[data-tab="${rbtn.dataset.railTab}"]`);
      if (tabBtn) tabBtn.click();
    });
  });
  $("railOpen").addEventListener("click", () => $("fileInput").click());
  $("railWave").addEventListener("click", playWavefrontAnimation);
  $("railSave").addEventListener("click", () => {
    const fname = state.viewMode === "cutout_checker" ? "tach_nen_trong_suot.png" : "ket_qua_phat_trien_vung.png";
    downloadDataUrl(state.lastResultPng, fname);
  });

  const viewNames = {
    overlay: "Phủ màu lên ảnh gốc",
    quad_pipeline: "Lưới 4 bước Pipeline (Lọc nhiễu • Biên • Mặt nạ • Kết quả)",
    cutout_checker: "Tách nền Caro (Tải về là PNG trong suốt RGBA)",
    cutout: "Tách riêng đối tượng (Nền đen)",
    cutout_white: "Tách riêng đối tượng (Nền trắng)",
    mask: "Mặt nạ nhị phân",
    compare_edge: "So sánh: Không biên vs Có biên",
    gradient: "Bản đồ biên & Gradient (Sobel)",
    denoised: "Ảnh sau lọc nhiễu (Tiền xử lý)",
  };
  document.querySelectorAll(".view-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".view-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.view;
      $("rightBadge").textContent = viewNames[state.viewMode];
      updateSplitView();
      runSegment();
    });
  });

  bindSegGroup("csGroup", (v) => { state.colorSpace = v; });
  bindSegGroup("denoiseGroup", (v) => { state.denoiseMethod = v; });
  bindSegGroup("refGroup", (v) => { state.refMode = v; });
  bindSegGroup("connGroup", (v) => { state.connectivity = parseInt(v, 10); });

  $("btnLoupeToggle").addEventListener("click", () => {
    state.loupeEnabled = !state.loupeEnabled;
    $("btnLoupeToggle").classList.toggle("active-tool", state.loupeEnabled);
    if (!state.loupeEnabled) $("pixelLoupe").style.display = "none";
    showToast(state.loupeEnabled ? "Đã bật Kính lúp soi Pixel 4×" : "Đã tắt Kính lúp soi Pixel");
  });

  $("btnBrushToggle").addEventListener("click", () => {
    state.brushMode = !state.brushMode;
    $("btnBrushToggle").classList.toggle("active-tool", state.brushMode);
    document.body.classList.toggle("brush-active", state.brushMode);
    showToast(state.brushMode ? "Đã bật Cọ vẽ Seed: giữ chuột quệt nét lên vật thể!" : "Đã chuyển về chế độ Click chấm điểm");
  });

  $("btnZenMode").addEventListener("click", () => {
    state.zenMode = !state.zenMode;
    $("btnZenMode").classList.toggle("active-tool", state.zenMode);
    document.body.classList.toggle("zen-mode", state.zenMode);
    $("zenLabel").textContent = state.zenMode ? "Thoát" : "Trình chiếu";
    showToast(state.zenMode ? "Chế độ Trình chiếu (nhấn Esc để thoát)" : "Đã hiện lại bảng điều khiển");
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.zenMode) $("btnZenMode").click();
  });

  $("btnPosterTop").addEventListener("click", async () => {
    showToast("Đang tạo Poster Báo Cáo 4 bước...");
    const res = await apiPost("/api/export_poster", getParams());
    if (res.poster_png) downloadDataUrl(res.poster_png, "poster_bao_cao_srg.png");
  });

  $("btnExpandRight").addEventListener("click", () => {
    state.expandedRight = !state.expandedRight;
    $("stageGrid").classList.toggle("expanded-right", state.expandedRight);
    $("btnExpandRight").textContent = state.expandedRight ? "◫ Cân đôi 50/50" : "⛶ Phóng rộng";
  });

  $("btnTheme").addEventListener("click", () => {
    const root = document.documentElement;
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    $("themeLabel").textContent = next === "dark" ? "Sáng" : "Tối";
    drawHistogram();
  });

  document.querySelectorAll(".thumb-card").forEach((card) => {
    card.addEventListener("click", () => {
      const sc = card.dataset.scene;
      document.querySelectorAll(".thumb-card").forEach((c) => c.classList.toggle("active", c.dataset.scene === sc));
      loadScene(sc);
    });
  });

  // Floating Toolbar: Zoom khung phải & Wavefront Animation
  $("btnZoomIn").addEventListener("click", () => setZoom("right", state.rightView.zoom + 0.35));
  $("btnZoomOut").addEventListener("click", () => setZoom("right", state.rightView.zoom - 0.35));
  $("btnZoomReset").addEventListener("click", () => setZoom("both", 1.0));
  $("btnPlayWave").addEventListener("click", playWavefrontAnimation);
  $("btnFloatSave").addEventListener("click", () => {
    const fname = state.viewMode === "cutout_checker" ? "tach_nen_trong_suot.png" : "ket_qua_phat_trien_vung.png";
    downloadDataUrl(state.lastResultPng, fname);
  });

  // Lăn chuột để Zoom & Kéo chuột để Pan ĐỘC LẬP từng khung (Trái riêng, Phải riêng)
  let panSide = null;
  let panStartX = 0;
  let panStartY = 0;
  let origPanX = 0;
  let origPanY = 0;

  [
    ["left", $("leftStage")],
    ["right", $("rightStage")],
  ].forEach(([side, st]) => {
    st.addEventListener("wheel", (e) => {
      e.preventDefault();
      const v = side === "left" ? state.leftView : state.rightView;
      const delta = e.deltaY < 0 ? 0.25 : -0.25;
      setZoom(side, v.zoom + delta);
    }, { passive: false });

    st.addEventListener("mousedown", (e) => {
      if (state.brushMode && side === "left") return;
      const v = side === "left" ? state.leftView : state.rightView;
      if (v.zoom <= 1.0) return;
      if (e.target && e.target.closest && e.target.closest("#splitDivider, .floating-toolbar")) return;
      if (e.button === 0 || e.button === 1) {
        panSide = side;
        state.didDragPan = false;
        panStartX = e.clientX;
        panStartY = e.clientY;
        origPanX = v.panX;
        origPanY = v.panY;
        if (e.button === 1) e.preventDefault();
      }
    });
  });

  window.addEventListener("mousemove", (e) => {
    if (!panSide) return;
    const dx = e.clientX - panStartX;
    const dy = e.clientY - panStartY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
      state.didDragPan = true;
      const v = panSide === "left" ? state.leftView : state.rightView;
      v.panX = origPanX + dx;
      v.panY = origPanY + dy;
      applyZoomTransform(panSide);
    }
  });

  window.addEventListener("mouseup", () => {
    panSide = null;
  });
  const triggerOpen = () => $("fileInput").click();
  $("btnOpenTop").addEventListener("click", triggerOpen);
  $("btnOpenSide").addEventListener("click", triggerOpen);
  $("fileInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const info = await apiPost("/api/upload_image", { image_b64: reader.result });
      if (!info.error) {
        applyImageInfo(info);
        showToast(`Đã nạp ảnh: ${file.name}`);
      }
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  });

  const triggerSave = () => {
    const fname = state.viewMode === "cutout_checker" ? "tach_nen_trong_suot.png" : "ket_qua_phat_trien_vung.png";
    downloadDataUrl(state.lastResultPng, fname);
  };
  $("btnSaveTop").addEventListener("click", triggerSave);
  $("btnSaveSide").addEventListener("click", triggerSave);

  $("seedPresetSelect").addEventListener("change", (e) => {
    const pts = state.seedPresets[e.target.value];
    if (pts) {
      state.seeds = pts.map((p) => [...p]);
      runSegment();
    }
  });
  $("btnSingleSeed").addEventListener("click", () => {
    if (state.seedPresets["Center"]) {
      $("seedPresetSelect").value = "Center";
      state.seeds = state.seedPresets["Center"].map((p) => [...p]);
      runSegment();
    }
  });
  $("btnMultiSeed").addEventListener("click", () => {
    if (state.seedPresets["Multi-Seed"]) {
      $("seedPresetSelect").value = "Multi-Seed";
      state.seeds = state.seedPresets["Multi-Seed"].map((p) => [...p]);
      runSegment();
    }
  });
  $("btnUndo").addEventListener("click", () => {
    if (state.seeds.length) {
      state.seeds.pop();
      runSegment();
    }
  });
  $("btnClear").addEventListener("click", () => {
    state.seeds = [];
    runSegment();
  });

  // Drag & drop ảnh trực tiếp vào khung Ảnh đầu vào
  const leftStage = $("leftStage");
  leftStage.addEventListener("dragover", (e) => {
    e.preventDefault();
    leftStage.classList.add("drag-over");
  });
  leftStage.addEventListener("dragleave", () => leftStage.classList.remove("drag-over"));
  leftStage.addEventListener("drop", (e) => {
    e.preventDefault();
    leftStage.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const info = await apiPost("/api/upload_image", { image_b64: reader.result });
      if (!info.error) {
        applyImageInfo(info);
        showToast(`Đã nạp ảnh kéo-thả: ${file.name}`);
      }
    };
    reader.readAsDataURL(file);
  });

  const imgLeft = $("imgLeft");
  let brushing = false;
  let lastBrushPt = null;

  const drawBrushStroke = (fromScreen, toScreen) => {
    const bc = $("brushOverlay");
    const stageRect = $("leftStage").getBoundingClientRect();
    if (bc.width !== Math.round(stageRect.width) || bc.height !== Math.round(stageRect.height)) {
      bc.width = Math.round(stageRect.width);
      bc.height = Math.round(stageRect.height);
    }
    const bctx = bc.getContext("2d");
    bctx.strokeStyle = "#38bdf8";
    bctx.lineWidth = 6;
    bctx.lineCap = "round";
    bctx.shadowColor = "#38bdf8";
    bctx.shadowBlur = 10;
    bctx.beginPath();
    bctx.moveTo(fromScreen[0] - stageRect.left, fromScreen[1] - stageRect.top);
    bctx.lineTo(toScreen[0] - stageRect.left, toScreen[1] - stageRect.top);
    bctx.stroke();
  };

  imgLeft.addEventListener("mousedown", (e) => {
    if (!state.brushMode || e.button !== 0) return;
    const pt = imageCoordsFromEvent(imgLeft, e);
    if (!pt) return;
    brushing = true;
    lastBrushPt = [e.clientX, e.clientY];
    state.seeds.push(pt);
  });

  window.addEventListener("mousemove", (e) => {
    if (!brushing) return;
    const pt = imageCoordsFromEvent(imgLeft, e);
    if (pt) {
      if (lastBrushPt) drawBrushStroke(lastBrushPt, [e.clientX, e.clientY]);
      lastBrushPt = [e.clientX, e.clientY];
      const prev = state.seeds[state.seeds.length - 1];
      if (!prev || Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) >= 10) {
        state.seeds.push(pt);
      }
    }
  });

  window.addEventListener("mouseup", () => {
    if (!brushing) return;
    brushing = false;
    lastBrushPt = null;
    const bc = $("brushOverlay");
    const bctx = bc.getContext("2d");
    bctx.clearRect(0, 0, bc.width, bc.height);
    runSegment();
    showToast(`Cọ vẽ đã lấy ${state.seeds.length} điểm hạt giống!`);
  });

  imgLeft.addEventListener("click", (e) => {
    if (state.brushMode) return;
    if (state.didDragPan) {
      state.didDragPan = false;
      return;
    }
    const pt = imageCoordsFromEvent(imgLeft, e);
    if (pt) {
      state.seeds.push(pt);
      runSegment();
    }
  });
  imgLeft.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    const pt = imageCoordsFromEvent(imgLeft, e);
    if (pt) {
      state.seeds = [pt];
      runSegment();
    }
  });
  imgLeft.addEventListener("mousemove", (e) => {
    const pt = imageCoordsFromEvent(imgLeft, e);
    updateLoupe(e, pt);
  });
  imgLeft.addEventListener("mouseleave", () => {
    $("pixelLoupe").style.display = "none";
  });

  ["slThresh", "slKernel", "slSobel", "slDilate", "slAlpha"].forEach((id) => {
    $(id).addEventListener("input", scheduleSegment);
  });
  ["edgeSelect", "overlaySelect", "chkTerminal", "chkShowEdge", "chkPost"].forEach((id) => {
    $(id).addEventListener("change", runSegment);
  });

  $("btnAutoT").addEventListener("click", async () => {
    const res = await apiPost("/api/suggest_threshold", getParams());
    if (res.threshold) {
      $("slThresh").value = res.threshold;
      syncLabels();
      runSegment();
      showToast(`Đã tự động gợi ý ngưỡng T = ${res.threshold}`);
    }
  });

  const applyPreset = (p) => {
    if (p === "balanced") {
      $("slThresh").value = 26; state.denoiseMethod = "bilateral"; $("slKernel").value = 5;
      $("edgeSelect").value = "combined"; $("slSobel").value = 24; $("slDilate").value = 0;
      $("chkTerminal").checked = true; $("chkPost").checked = false;
    } else if (p === "strict_edge") {
      $("slThresh").value = 42; state.denoiseMethod = "bilateral"; $("slKernel").value = 7;
      $("edgeSelect").value = "combined"; $("slSobel").value = 20; $("slDilate").value = 1;
      $("chkTerminal").checked = true; $("chkPost").checked = true;
    } else if (p === "heavy_noise") {
      $("slThresh").value = 28; state.denoiseMethod = "median"; $("slKernel").value = 5;
      $("edgeSelect").value = "combined"; $("slSobel").value = 28; $("slDilate").value = 0;
      $("chkTerminal").checked = true; $("chkPost").checked = true;
    } else if (p === "raw") {
      state.denoiseMethod = "none"; $("edgeSelect").value = "none";
      $("slDilate").value = 0; $("chkPost").checked = false;
    }
    syncLabels();
    runSegment();
    showToast(`Đã áp dụng cấu hình mẫu!`);
  };
  document.querySelectorAll(".preset-btn").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
  $("btnReset").addEventListener("click", () => {
    state.refMode = "dynamic_mean";
    state.connectivity = 8;
    $("overlaySelect").value = "cyan";
    $("slAlpha").value = 40;
    applyPreset("balanced");
  });

  $("chkSplit").addEventListener("change", updateSplitView);
  let draggingSplit = false;
  $("splitDivider").addEventListener("mousedown", () => { draggingSplit = true; });
  window.addEventListener("mouseup", () => { draggingSplit = false; });
  window.addEventListener("mousemove", (e) => {
    if (!draggingSplit) return;
    const rect = $("splitContainer").getBoundingClientRect();
    state.splitRatio = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / rect.width));
    updateSplitView();
  });

  $("btnSweepPopup").addEventListener("click", async () => {
    const res = await apiPost("/api/sweep_grid", getParams());
    if (res.grid_png) {
      state.lastSweepPng = res.grid_png;
      $("imgSweepGrid").src = res.grid_png;
      $("sweepModal").classList.add("open");
    }
  });
  $("btnCloseModal").addEventListener("click", () => $("sweepModal").classList.remove("open"));
  $("btnSaveSweep").addEventListener("click", () => downloadDataUrl(state.lastSweepPng, "so_sanh_4_moc_nguong.png"));

  $("btnSurveyTop").addEventListener("click", () => {
    document.querySelector('.tab-pill[data-tab="tabAnalytics"]').click();
    runSurvey("threshold");
  });
  $("btnRunThreshSurvey").addEventListener("click", () => runSurvey("threshold"));
  $("btnRunSeedSurvey").addEventListener("click", () => runSurvey("seed"));
  $("chartMetricSelect").addEventListener("change", async () => {
    if (!$("imgChart").src) return;
    const res = await apiPost("/api/survey_chart", { chart_metric: $("chartMetricSelect").value });
    if (res.chart_png) {
      state.lastChartPng = res.chart_png;
      $("imgChart").src = res.chart_png;
    }
  });
  $("btnSaveChart").addEventListener("click", () => downloadDataUrl(state.lastChartPng, "bieu_do_khao_sat.png"));
  $("btnExportCsv").addEventListener("click", () => { window.location.href = "/api/survey_csv"; });
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  syncLabels();
  await initGallery();
  await loadScene("color_leakage");
});
