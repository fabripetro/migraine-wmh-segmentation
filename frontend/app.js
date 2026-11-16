(() => {
  "use strict";

  const state = {
    selectedFile: null,
    jobId: null,
    result: null,
    pollHandle: null,
    timerHandle: null,
    jobStartMs: 0,
    overlayVisible: true,
    crosshairOn: true,
    nv: null,
    nvAttached: false,
    volumesLoaded: false,
    inventoryOpen: false,
  };

  const dom = {
    healthDot: document.getElementById("health-dot"),
    healthText: document.getElementById("health-text"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    emptyUploadBtn: document.getElementById("empty-upload-btn"),
    selectedFileLabel: document.getElementById("selected-file-label"),
    probThreshold: document.getElementById("prob-threshold"),
    probThresholdVal: document.getElementById("prob-threshold-val"),
    minVoxels: document.getElementById("min-voxels"),
    minVoxelsVal: document.getElementById("min-voxels-val"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeBtnText: document.getElementById("analyze-btn-text"),
    jobStatusBox: document.getElementById("job-status-box"),
    jobStatusPill: document.getElementById("job-status-pill"),
    jobIdLabel: document.getElementById("job-id-label"),
    jobTimer: document.getElementById("job-timer"),
    jobErrorMsg: document.getElementById("job-error-msg"),
    errorAlert: document.getElementById("error-alert"),
    errorAlertText: document.getElementById("error-alert-text"),
    errorAlertClose: document.getElementById("error-alert-close"),
    maskOpacity: document.getElementById("mask-opacity"),
    maskOpacityVal: document.getElementById("mask-opacity-val"),
    toggleOverlayBtn: document.getElementById("toggle-overlay-btn"),
    toggleCrosshairBtn: document.getElementById("toggle-crosshair-btn"),
    sliceButtons: document.querySelectorAll(".slice-mode-btn"),
    dlMaskBtn: document.getElementById("dl-mask-btn"),
    dlJsonBtn: document.getElementById("dl-json-btn"),
    dlPdfBtn: document.getElementById("dl-pdf-btn"),
    metricCount: document.getElementById("metric-count"),
    metricVolMm3: document.getElementById("metric-vol-mm3"),
    metricVolMl: document.getElementById("metric-vol-ml"),
    metricMeanVol: document.getElementById("metric-mean-vol"),
    metricMaxVol: document.getElementById("metric-max-vol"),
    metricBurden: document.getElementById("metric-burden"),
    metricTime: document.getElementById("metric-time"),
    metricSpacing: document.getElementById("metric-spacing"),
    glCanvas: document.getElementById("gl"),
    viewerPlaceholder: document.getElementById("viewer-placeholder"),
    crosshairReadout: document.getElementById("crosshair-readout"),
    inventoryToggleBtn: document.getElementById("inventory-toggle-btn"),
    inventoryChevron: document.getElementById("inventory-chevron"),
    inventoryPanelBody: document.getElementById("inventory-panel-body"),
    inventorySubtitle: document.getElementById("inventory-subtitle"),
    lesionTableBody: document.getElementById("lesion-table-body"),
  };

  function initNiiVueInstance() {
    if (!window.niivue || !window.niivue.Niivue) {
      dom.crosshairReadout.textContent = "WebGL viewer unavailable (CDN offline)";
      return;
    }
    try {
      const nv = new window.niivue.Niivue({
        backColor: [0.035, 0.035, 0.043, 1.0],
        crosshairColor: [0.024, 0.714, 0.831, 0.85],
        crosshairWidth: 1.0,
        loadingText: "",
        isColorbar: false,
        dragAndDropEnabled: false,
        show3Dcrosshair: true,
        isRadiologicalConvention: false,
      });
      nv.onLocationChange = (loc) => {
        if (loc && Array.isArray(loc.mm)) {
          const [x, y, z] = loc.mm.map((v) => Number(v).toFixed(1));
          dom.crosshairReadout.textContent = `RAS: (${x}, ${y}, ${z}) mm`;
        }
      };
      state.nv = nv;
    } catch (err) {
      console.error("Failed to create NiiVue instance:", err);
      dom.crosshairReadout.textContent = "WebGL2 context unavailable";
    }
  }

  async function ensureNiiVueAttached() {
    if (!state.nv) return false;
    if (!state.nvAttached) {
      await state.nv.attachTo("gl");
      state.nvAttached = true;
    }
    if (typeof state.nv.resizeListener === "function") {
      state.nv.resizeListener();
    }
    return true;
  }

  function setInventoryExpanded(expanded) {
    state.inventoryOpen = Boolean(expanded);
    dom.inventoryToggleBtn.setAttribute("aria-expanded", String(state.inventoryOpen));
    if (state.inventoryOpen) {
      dom.inventoryPanelBody.classList.remove("hidden");
      dom.inventoryChevron.classList.add("rotate-180");
    } else {
      dom.inventoryPanelBody.classList.add("hidden");
      dom.inventoryChevron.classList.remove("rotate-180");
    }
    if (state.nv && state.nvAttached && typeof state.nv.resizeListener === "function") {
      requestAnimationFrame(() => state.nv.resizeListener());
    }
  }

  function showErrorAlert(message) {
    if (!message) {
      dom.errorAlert.classList.add("hidden");
      dom.errorAlertText.textContent = "";
      return;
    }
    dom.errorAlertText.textContent = message;
    dom.errorAlert.classList.remove("hidden");
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/v1/health");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.model_loaded) {
        dom.healthDot.className = "h-1.5 w-1.5 rounded-full bg-emerald-400";
        dom.healthText.textContent = `Ready · ${String(data.device).toUpperCase()}`;
      } else {
        dom.healthDot.className = "h-1.5 w-1.5 rounded-full bg-rose-400";
        dom.healthText.textContent = "Model Offline";
      }
    } catch (err) {
      dom.healthDot.className = "h-1.5 w-1.5 rounded-full bg-rose-500";
      dom.healthText.textContent = "API Offline";
    }
  }

  function validateNiftiFile(file) {
    if (!file) return false;
    const lower = file.name.toLowerCase();
    return lower.endsWith(".nii") || lower.endsWith(".nii.gz");
  }

  function selectFile(file) {
    if (!validateNiftiFile(file)) {
      showErrorAlert("Unsupported file format. Please select a .nii or .nii.gz NIfTI volume.");
      return;
    }
    showErrorAlert(null);
    state.selectedFile = file;
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    dom.selectedFileLabel.textContent = `${file.name} (${sizeMb} MB)`;
    dom.selectedFileLabel.classList.remove("hidden");
    dom.analyzeBtn.disabled = false;
  }

  function setStatusUI(status, jobId, errorText = null) {
    dom.jobStatusBox.classList.remove("hidden");
    dom.jobIdLabel.textContent = `Job ${jobId ? jobId.slice(0, 8) : "—"}`;

    const badgeClasses = {
      queued: "bg-amber-500/15 text-amber-300 border border-amber-500/30",
      processing: "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 animate-pulse",
      completed: "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30",
      failed: "bg-rose-500/15 text-rose-300 border border-rose-500/30",
    };
    dom.jobStatusPill.className = `px-1.5 py-0.5 rounded font-mono uppercase text-[10px] ${badgeClasses[status] || "bg-[#18181b] text-zinc-300"}`;
    dom.jobStatusPill.textContent = status;

    if (errorText) {
      dom.jobErrorMsg.textContent = errorText;
      dom.jobErrorMsg.classList.remove("hidden");
      showErrorAlert(errorText);
    } else {
      dom.jobErrorMsg.classList.add("hidden");
    }
  }

  function startTimers() {
    stopTimers();
    state.jobStartMs = performance.now();
    dom.jobTimer.textContent = "0.0s";
    state.timerHandle = setInterval(() => {
      const elapsed = (performance.now() - state.jobStartMs) / 1000;
      dom.jobTimer.textContent = `${elapsed.toFixed(1)}s`;
    }, 100);
  }

  function stopTimers() {
    if (state.pollHandle) {
      clearInterval(state.pollHandle);
      state.pollHandle = null;
    }
    if (state.timerHandle) {
      clearInterval(state.timerHandle);
      state.timerHandle = null;
    }
  }

  function renderBiomarkers(result) {
    const s = result.summary;
    const lesions = result.lesions || [];

    dom.metricCount.textContent = String(s.lesion_count);
    dom.metricVolMm3.textContent = `${Number(s.total_volume_mm3).toFixed(1)} mm³`;
    dom.metricVolMl.textContent = `${Number(s.total_volume_ml).toFixed(4)} mL`;
    dom.metricMeanVol.textContent = `Mean: ${Number(s.mean_volume_mm3).toFixed(1)} mm³`;
    dom.metricMaxVol.textContent = `${Number(s.largest_lesion_mm3).toFixed(1)} mm³`;
    dom.metricTime.textContent = `${Number(s.inference_time_sec).toFixed(2)}s`;
    dom.metricSpacing.textContent = `${s.voxel_spacing_mm.map((v) => Number(v).toFixed(2)).join("×")} mm`;

    const burdenStyles = {
      Low: "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30",
      Moderate: "bg-amber-500/10 text-amber-300 border border-amber-500/30",
      High: "bg-rose-500/10 text-rose-400 border border-rose-500/30",
    };
    dom.metricBurden.className = `inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold ${burdenStyles[s.burden_level] || "bg-[#18181b] border border-[#27272a] text-zinc-400"}`;
    dom.metricBurden.textContent = s.burden_level;

    renderLesionTable(lesions, Number(s.total_volume_mm3));
  }

  function focusLesion(centroidMm, rowEl) {
    if (rowEl) {
      document.querySelectorAll(".lesion-row").forEach((r) => r.classList.remove("lesion-row-selected"));
      rowEl.classList.add("lesion-row-selected");
    }
    if (!state.nv || !state.volumesLoaded || !Array.isArray(centroidMm)) return;
    try {
      const frac = state.nv.mm2frac(centroidMm);
      if (frac && frac.length >= 3) {
        state.nv.scene.crosshairPos = frac;
        state.nv.drawScene();
        const [x, y, z] = centroidMm.map((v) => Number(v).toFixed(1));
        dom.crosshairReadout.textContent = `RAS: (${x}, ${y}, ${z}) mm`;
      }
    } catch (err) {
      console.warn("Unable to focus lesion centroid:", err);
    }
  }

  function renderLesionTable(lesions, totalVolume) {
    dom.lesionTableBody.innerHTML = "";
    dom.inventorySubtitle.textContent = `${lesions.length} lesion${lesions.length === 1 ? "" : "s"}`;

    if (!lesions.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="6" class="px-3.5 py-5 text-center text-zinc-500">No WMH lesions detected above current thresholds.</td>`;
      dom.lesionTableBody.appendChild(tr);
      return;
    }

    const denom = totalVolume > 0 ? totalVolume : 1;
    lesions.forEach((item) => {
      const share = ((Number(item.volume_mm3) / denom) * 100).toFixed(1);
      const [cx, cy, cz] = item.centroid_mm.map((v) => Number(v).toFixed(2));
      const tr = document.createElement("tr");
      tr.className = "lesion-row";
      tr.innerHTML = `
        <td class="px-3.5 py-2 font-mono font-medium text-zinc-200">#${item.id}</td>
        <td class="px-3.5 py-2 font-mono text-zinc-400">${item.voxels}</td>
        <td class="px-3.5 py-2 font-mono text-zinc-100">${Number(item.volume_mm3).toFixed(2)}</td>
        <td class="px-3.5 py-2 font-mono text-zinc-400">${share}%</td>
        <td class="px-3.5 py-2 font-mono text-zinc-400">(${cx}, ${cy}, ${cz})</td>
        <td class="px-3.5 py-2 text-right">
          <span class="inline-flex items-center px-1.5 py-0.5 rounded bg-[#18181b] border border-[#27272a] text-[#22d3ee] font-mono text-[10px]">Focus</span>
        </td>
      `;
      tr.addEventListener("click", () => focusLesion(item.centroid_mm, tr));
      dom.lesionTableBody.appendChild(tr);
    });
  }

  async function loadViewerVolumes(jobId, result) {
    if (!state.nv) return;
    const origName = state.selectedFile ? state.selectedFile.name : "input.nii.gz";
    const overlayOpacity = state.overlayVisible ? parseFloat(dom.maskOpacity.value) : 0.0;

    dom.viewerPlaceholder.classList.add("hidden");
    dom.glCanvas.classList.remove("hidden");

    try {
      await ensureNiiVueAttached();
      await state.nv.loadVolumes([
        {
          url: `/api/v1/jobs/${jobId}/input`,
          name: origName,
          colormap: "gray",
          opacity: 1.0,
        },
        {
          url: `/api/v1/jobs/${jobId}/mask`,
          name: "wmh_mask.nii.gz",
          colormap: "red",
          cal_min: 0.5,
          cal_max: 1.0,
          opacity: overlayOpacity,
        },
      ]);
      state.volumesLoaded = true;

      if (result.lesions && result.lesions.length > 0) {
        focusLesion(result.lesions[0].centroid_mm, dom.lesionTableBody.querySelector("tr"));
      }
    } catch (err) {
      console.error("Failed loading volumes into NiiVue:", err);
      dom.glCanvas.classList.add("hidden");
      dom.viewerPlaceholder.classList.remove("hidden");
      showErrorAlert("Unable to render volume in WebGL viewer.");
    }
  }

  function enableExports(enabled) {
    dom.dlMaskBtn.disabled = !enabled;
    dom.dlJsonBtn.disabled = !enabled;
    dom.dlPdfBtn.disabled = !enabled;
  }

  async function pollJob(jobId) {
    try {
      const resp = await fetch(`/api/v1/jobs/${jobId}`);
      if (!resp.ok) throw new Error(`Status check failed (HTTP ${resp.status})`);
      const data = await resp.json();

      setStatusUI(data.status, jobId, data.error);

      if (data.status === "completed") {
        stopTimers();
        state.result = data.result;
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = "Run Segmentation";
        enableExports(true);
        renderBiomarkers(data.result);
        setInventoryExpanded(Boolean(data.result?.lesions?.length));
        await loadViewerVolumes(jobId, data.result);
      } else if (data.status === "failed") {
        stopTimers();
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = "Run Segmentation";
      }
    } catch (err) {
      stopTimers();
      setStatusUI("failed", jobId, err.message || "Polling error");
      dom.analyzeBtn.disabled = false;
      dom.analyzeBtnText.textContent = "Run Segmentation";
    }
  }

  async function submitAnalysis() {
    if (!state.selectedFile) return;

    stopTimers();
    showErrorAlert(null);
    enableExports(false);
    state.result = null;
    state.volumesLoaded = false;

    dom.analyzeBtn.disabled = true;
    dom.analyzeBtnText.textContent = "Segmenting...";

    const formData = new FormData();
    formData.append("file", state.selectedFile);
    formData.append("prob_threshold", dom.probThreshold.value);
    formData.append("min_lesion_voxels", dom.minVoxels.value);

    startTimers();
    try {
      const resp = await fetch("/api/v1/analyze", {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `Upload failed (HTTP ${resp.status})`);
      }
      const queued = await resp.json();
      state.jobId = queued.job_id;
      setStatusUI(queued.status, queued.job_id);
      state.pollHandle = setInterval(() => pollJob(queued.job_id), 1000);
      await pollJob(queued.job_id);
    } catch (err) {
      stopTimers();
      setStatusUI("failed", state.jobId, err.message);
      dom.analyzeBtn.disabled = false;
      dom.analyzeBtnText.textContent = "Run Segmentation";
    }
  }

  function wireEvents() {
    dom.errorAlertClose.addEventListener("click", () => showErrorAlert(null));

    dom.probThreshold.addEventListener("input", () => {
      dom.probThresholdVal.textContent = Number(dom.probThreshold.value).toFixed(2);
    });
    dom.minVoxels.addEventListener("input", () => {
      dom.minVoxelsVal.textContent = dom.minVoxels.value;
    });

    dom.maskOpacity.addEventListener("input", () => {
      const val = parseFloat(dom.maskOpacity.value);
      dom.maskOpacityVal.textContent = val.toFixed(2);
      if (state.nv && state.volumesLoaded && state.nv.volumes && state.nv.volumes.length > 1) {
        state.nv.setOpacity(1, state.overlayVisible ? val : 0.0);
      }
    });

    dom.toggleOverlayBtn.addEventListener("click", () => {
      state.overlayVisible = !state.overlayVisible;
      dom.toggleOverlayBtn.textContent = state.overlayVisible ? "Overlay: On" : "Overlay: Off";
      dom.toggleOverlayBtn.classList.toggle("toggle-btn-active", state.overlayVisible);
      if (state.nv && state.volumesLoaded && state.nv.volumes && state.nv.volumes.length > 1) {
        state.nv.setOpacity(1, state.overlayVisible ? parseFloat(dom.maskOpacity.value) : 0.0);
      }
    });

    dom.toggleCrosshairBtn.addEventListener("click", () => {
      state.crosshairOn = !state.crosshairOn;
      dom.toggleCrosshairBtn.textContent = state.crosshairOn ? "Crosshair: On" : "Crosshair: Off";
      dom.toggleCrosshairBtn.classList.toggle("toggle-btn-active", state.crosshairOn);
      if (state.nv && state.nvAttached) {
        state.nv.opts.crosshairWidth = state.crosshairOn ? 1.0 : 0.0;
        state.nv.drawScene();
      }
    });

    dom.sliceButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        dom.sliceButtons.forEach((b) => b.classList.remove("view-btn-active"));
        btn.classList.add("view-btn-active");
        if (!state.nv || !state.nvAttached) return;
        const mode = btn.dataset.slice;
        const map = {
          multiplanar: state.nv.sliceTypeMultiplanar,
          axial: state.nv.sliceTypeAxial,
          coronal: state.nv.sliceTypeCoronal,
          sagittal: state.nv.sliceTypeSagittal,
          render: state.nv.sliceTypeRender,
        };
        if (map[mode] !== undefined) {
          state.nv.setSliceType(map[mode]);
        }
      });
    });

    dom.inventoryToggleBtn.addEventListener("click", () => {
      setInventoryExpanded(!state.inventoryOpen);
    });

    // Dropzone, Empty State CTA & File Input
    dom.dropzone.addEventListener("click", () => dom.fileInput.click());
    dom.emptyUploadBtn.addEventListener("click", () => dom.fileInput.click());
    dom.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        selectFile(e.target.files[0]);
      }
    });
    ["dragenter", "dragover"].forEach((evtName) => {
      dom.dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dom.dropzone.classList.add("dropzone-active");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      dom.dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dom.dropzone.classList.remove("dropzone-active");
      });
    });
    dom.dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        selectFile(e.dataTransfer.files[0]);
      }
    });

    dom.analyzeBtn.addEventListener("click", submitAnalysis);

    dom.dlMaskBtn.addEventListener("click", () => {
      if (state.jobId) window.location.href = `/api/v1/jobs/${state.jobId}/mask`;
    });
    dom.dlPdfBtn.addEventListener("click", () => {
      if (state.jobId) window.location.href = `/api/v1/jobs/${state.jobId}/report.pdf`;
    });
    dom.dlJsonBtn.addEventListener("click", () => {
      if (!state.result) return;
      const blob = new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `wmh_biomarkers_${(state.jobId || "result").slice(0, 8)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    window.addEventListener("resize", () => {
      if (state.nv && state.nvAttached && typeof state.nv.resizeListener === "function") {
        state.nv.resizeListener();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initNiiVueInstance();
    wireEvents();
    refreshHealth();
  });
})();
