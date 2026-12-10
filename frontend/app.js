(() => {
  "use strict";

  const state = {
    selectedFiles: [],
    isBatchMode: false,
    batchId: null,
    jobId: null,
    currentScanName: "FLAIR.nii.gz",
    result: null,
    pollHandle: null,
    pollGeneration: 0,
    viewerLoadingJobId: null,
    timerHandle: null,
    jobStartMs: 0,
    overlayVisible: true,
    crosshairOn: true,
    nv: null,
    nvAttached: false,
    volumesLoaded: false,
    inventoryOpen: false,
    qcFilterPromise: Promise.resolve(),
    qcSyncSeq: 0,
    qcPendingCount: 0,
    lastBatchData: null,
  };

  const dom = {
    healthDot: document.getElementById("health-dot"),
    healthText: document.getElementById("health-text"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    emptyUploadBtn: document.getElementById("empty-upload-btn"),
    emptyDemoBtn: document.getElementById("empty-demo-btn"),
    emptyDemoBtnText: document.getElementById("empty-demo-btn-text"),
    sidebarDemoBtn: document.getElementById("sidebar-demo-btn"),
    selectedFileLabel: document.getElementById("selected-file-label"),
    probThreshold: document.getElementById("prob-threshold"),
    probThresholdVal: document.getElementById("prob-threshold-val"),
    minVoxels: document.getElementById("min-voxels"),
    minVoxelsVal: document.getElementById("min-voxels-val"),
    skullStripToggle: document.getElementById("skull-strip-toggle"),
    ttaToggle: document.getElementById("tta-toggle"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeBtnText: document.getElementById("analyze-btn-text"),
    jobStatusBox: document.getElementById("job-status-box"),
    jobStatusPill: document.getElementById("job-status-pill"),
    jobIdLabel: document.getElementById("job-id-label"),
    jobTimer: document.getElementById("job-timer"),
    pipelineProgressBar: document.getElementById("pipeline-progress-bar"),
    pipelineSteps: document.querySelectorAll("#pipeline-steps .pipeline-step"),
    pipelineStageText: document.getElementById("pipeline-stage-text"),
    jobErrorMsg: document.getElementById("job-error-msg"),
    batchQueueBox: document.getElementById("batch-queue-box"),
    batchProgressText: document.getElementById("batch-progress-text"),
    batchProgressBar: document.getElementById("batch-progress-bar"),
    batchSubjectList: document.getElementById("batch-subject-list"),
    dlCsvBtn: document.getElementById("dl-csv-btn"),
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
    metricNormPct: document.getElementById("metric-norm-pct"),
    metricCompartmentSplit: document.getElementById("metric-compartment-split"),
    metricMeanVol: document.getElementById("metric-mean-vol"),
    metricMaxVol: document.getElementById("metric-max-vol"),
    metricLateralitySplit: document.getElementById("metric-laterality-split"),
    metricBurden: document.getElementById("metric-burden"),
    metricTime: document.getElementById("metric-time"),
    metricSpacing: document.getElementById("metric-spacing"),
    viewerTitleLabel: document.getElementById("viewer-title-label"),
    glCanvas: document.getElementById("gl"),
    viewerPlaceholder: document.getElementById("viewer-placeholder"),
    crosshairReadout: document.getElementById("crosshair-readout"),
    inventoryToggleBtn: document.getElementById("inventory-toggle-btn"),
    inventoryChevron: document.getElementById("inventory-chevron"),
    inventoryPanelBody: document.getElementById("inventory-panel-body"),
    inventorySubtitle: document.getElementById("inventory-subtitle"),
    qcSyncIndicator: document.getElementById("qc-sync-indicator"),
    lesionTableBody: document.getElementById("lesion-table-body"),
  };

  function initNiiVueInstance() {
    if (!window.niivue || !window.niivue.Niivue) {
      dom.crosshairReadout.textContent = "WebGL viewer unavailable";
      return;
    }
    try {
      const nv = new window.niivue.Niivue({
        backColor: [0.035, 0.035, 0.043, 1.0],
        crosshairColor: [0.024, 0.714, 0.831, 0.85],
        crosshairWidth: 0.7,
        crosshairGap: 8,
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

  function isSupportedUpload(file) {
    if (!file) return false;
    const lower = file.name.toLowerCase();
    return (
      lower.endsWith(".nii") ||
      lower.endsWith(".nii.gz") ||
      lower.endsWith(".dcm") ||
      lower.endsWith(".dicom") ||
      lower.endsWith(".ima") ||
      lower.endsWith(".zip") ||
      !lower.includes(".")
    );
  }

  function isDicomSliceFile(file) {
    if (!file) return false;
    const lower = file.name.toLowerCase();
    return lower.endsWith(".dcm") || lower.endsWith(".dicom") || lower.endsWith(".ima") || !lower.includes(".");
  }

  function getAnalyzeButtonLabel(files = state.selectedFiles) {
    if (!files || !files.length) return "Run Segmentation";
    if (files.length === 1) {
      return files[0].name.toLowerCase().endsWith(".zip")
        ? "Run Archive Analysis"
        : "Run Segmentation";
    }
    if (files.every(isDicomSliceFile)) return "Analyze DICOM Series";
    return `Run Batch (${files.length} files)`;
  }

  function resetResultsUI() {
    state.jobId = null;
    state.result = null;
    syncJobUrl(null);
    enableExports(false);
    dom.jobStatusBox.classList.add("hidden");
    dom.batchQueueBox.classList.add("hidden");
    dom.metricCount.textContent = "—";
    dom.metricVolMm3.textContent = "— mm³";
    dom.metricVolMl.textContent = "— mL";
    dom.metricNormPct.textContent = "Norm: — · Brain: —";
    dom.metricMeanVol.textContent = "Mean: —";
    dom.metricMaxVol.textContent = "— mm³";
    dom.metricCompartmentSplit.textContent = "PWMH: — · DWMH: —";
    dom.metricLateralitySplit.textContent = "L: — · R: — · AI: —";
    dom.metricTime.textContent = "—";
    dom.metricSpacing.textContent = "Grid: —";
    dom.metricBurden.className =
      "inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold bg-[#18181b] border border-[#27272a] text-zinc-400";
    dom.metricBurden.textContent = "—";
    dom.inventorySubtitle.textContent = "Awaiting analysis";
    dom.lesionTableBody.innerHTML = `<tr><td colspan="8" class="px-3.5 py-5 text-center text-zinc-500 text-xs">No segmentation results loaded yet.</td></tr>`;
    setInventoryExpanded(false);
  }

  function selectFiles(fileList) {
    const files = Array.from(fileList || []).filter(isSupportedUpload);
    if (!files.length) {
      showErrorAlert("Unsupported file format. Please select .nii, .nii.gz, DICOM (.dcm), or a .zip archive.");
      return;
    }
    if (files.length === 1 && isDicomSliceFile(files[0])) {
      showErrorAlert("A single 2D DICOM slice cannot build a 3D MRI scan. Select all .dcm slices of the exam or upload a DICOM .zip archive.");
      return;
    }
    showErrorAlert(null);
    state.selectedFiles = files;
    state.isBatchMode =
      files.length > 1 ||
      files.some((f) => f.name.toLowerCase().endsWith(".zip")) ||
      files.some(isDicomSliceFile);

    if (files.length === 1) {
      const f = files[0];
      const sizeMb = (f.size / (1024 * 1024)).toFixed(2);
      dom.selectedFileLabel.textContent = `${f.name} (${sizeMb} MB)`;
    } else if (files.every(isDicomSliceFile)) {
      dom.selectedFileLabel.textContent = `${files.length} DICOM slices selected`;
    } else {
      dom.selectedFileLabel.textContent = `${files.length} files queued for batch`;
    }
    dom.analyzeBtnText.textContent = getAnalyzeButtonLabel(files);
    dom.selectedFileLabel.classList.remove("hidden");
    dom.analyzeBtn.disabled = false;
  }

  async function loadDemoScan() {
    try {
      stopTimers();
      showErrorAlert(null);
      resetResultsUI();
      if (dom.emptyDemoBtn) dom.emptyDemoBtn.disabled = true;
      if (dom.emptyDemoBtnText) dom.emptyDemoBtnText.textContent = "Loading...";
      if (dom.sidebarDemoBtn) {
        dom.sidebarDemoBtn.disabled = true;
        dom.sidebarDemoBtn.textContent = "Loading demo scan...";
      }
      const resp = await fetch("/api/v1/demo-scan");
      if (!resp.ok) {
        throw new Error(`Failed to load demo volume (${resp.status})`);
      }
      const blob = await resp.blob();
      const demoFile = new File([blob], "demo_flair_subject.nii.gz", { type: "application/gzip" });
      selectFiles([demoFile]);

      if (state.nv) {
        dom.viewerTitleLabel.textContent = "MPR Viewer · demo_flair_subject.nii.gz";
        dom.viewerPlaceholder.classList.add("hidden");
        dom.glCanvas.classList.remove("hidden");
        await ensureNiiVueAttached();
        await state.nv.loadVolumes([
          {
            url: `/api/v1/demo-scan?t=${Date.now()}`,
            name: "demo_flair_subject.nii.gz",
            colormap: "gray",
            opacity: 1.0,
          },
        ]);
        state.volumesLoaded = true;
        state.nv.opts.show3Dcrosshair = state.crosshairOn;
        state.nv.opts.crosshairWidth = state.crosshairOn ? 0.7 : 0.0;
        const activeSliceBtn = document.querySelector(".slice-mode-btn.view-btn-active");
        if (activeSliceBtn) {
          const sliceMap = {
            multiplanar: state.nv.sliceTypeMultiplanar,
            axial: state.nv.sliceTypeAxial,
            coronal: state.nv.sliceTypeCoronal,
            sagittal: state.nv.sliceTypeSagittal,
            render: state.nv.sliceTypeRender,
          };
          const targetMode = sliceMap[activeSliceBtn.dataset.slice];
          if (targetMode !== undefined) {
            state.nv.setSliceType(targetMode);
          }
        }
        if (typeof state.nv.updateGLVolume === "function") {
          state.nv.updateGLVolume();
        }
        state.nv.drawScene();
      }
    } catch (err) {
      dom.glCanvas.classList.add("hidden");
      dom.viewerPlaceholder.classList.remove("hidden");
      showErrorAlert(`Could not load demo scan: ${err?.message || err}`);
    } finally {
      if (dom.emptyDemoBtn) dom.emptyDemoBtn.disabled = false;
      if (dom.emptyDemoBtnText) dom.emptyDemoBtnText.textContent = "Try Sample Volume";
      if (dom.sidebarDemoBtn) {
        dom.sidebarDemoBtn.disabled = false;
        dom.sidebarDemoBtn.textContent = "Try synthetic demo scan";
      }
    }
  }

  const PIPELINE_STAGE_ORDER = ["ingestion", "brain_mask", "inference", "morphometry", "report"];

  function renderPipelineProgress(status, stageInfo = null) {
    const stage = stageInfo?.stage || (status === "completed" ? "completed" : status === "failed" ? "failed" : "queued");
    const label =
      stageInfo?.stage_label ||
      (status === "completed"
        ? "Analysis complete"
        : status === "failed"
          ? "Analysis failed"
          : status === "processing"
            ? "Running 3D WMH segmentation pipeline..."
            : "Queued for 3D segmentation");
    const pct =
      typeof stageInfo?.progress_pct === "number"
        ? stageInfo.progress_pct
        : status === "completed"
          ? 100
          : status === "processing"
            ? 20
            : status === "queued"
              ? 5
              : 0;

    if (dom.pipelineProgressBar) {
      dom.pipelineProgressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }
    if (dom.pipelineStageText) {
      dom.pipelineStageText.textContent = label;
      dom.pipelineStageText.classList.remove("hidden");
    }
    if (dom.pipelineSteps && dom.pipelineSteps.length) {
      const activeIdx = PIPELINE_STAGE_ORDER.indexOf(stage);
      dom.pipelineSteps.forEach((el, idx) => {
        el.classList.remove("is-done", "is-active", "is-failed");
        if (status === "completed") {
          el.classList.add("is-done");
        } else if (status === "failed") {
          if (activeIdx >= 0 && idx < activeIdx) el.classList.add("is-done");
          else if (idx === Math.max(0, activeIdx)) el.classList.add("is-failed");
        } else if (activeIdx >= 0) {
          if (idx < activeIdx) el.classList.add("is-done");
          else if (idx === activeIdx) el.classList.add("is-active");
        }
      });
    }
  }

  function setStatusUI(status, jobId, errorText = null, stageInfo = null) {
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

    renderPipelineProgress(status, stageInfo);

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
    state.pollGeneration += 1;
    if (state.pollHandle) {
      clearTimeout(state.pollHandle);
      state.pollHandle = null;
    }
    if (state.timerHandle) {
      clearInterval(state.timerHandle);
      state.timerHandle = null;
    }
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function computeClientSummaryFromLesions(baseSummary, lesions) {
    const active = (lesions || []).filter((item) => item.approved !== false);
    const count = active.length;
    const totalMm3 = active.reduce((acc, l) => acc + Number(l.volume_mm3 || 0), 0);
    const totalMl = totalMm3 / 1000.0;
    const meanMm3 = count > 0 ? totalMm3 / count : 0.0;
    const maxMm3 = count > 0 ? Math.max(...active.map((l) => Number(l.volume_mm3 || 0))) : 0.0;

    const pwmhMl = active.filter((l) => l.location === "PWMH").reduce((a, l) => a + Number(l.volume_mm3 || 0), 0) / 1000.0;
    const dwmhMl = active.filter((l) => l.location === "DWMH").reduce((a, l) => a + Number(l.volume_mm3 || 0), 0) / 1000.0;
    const leftMl =
      active.reduce((a, l) => {
        if (l.left_volume_mm3 !== undefined && l.left_volume_mm3 !== null) {
          return a + Number(l.left_volume_mm3);
        }
        return a + (l.hemisphere === "Left" ? Number(l.volume_mm3 || 0) : 0);
      }, 0) / 1000.0;
    const rightMl =
      active.reduce((a, l) => {
        if (l.right_volume_mm3 !== undefined && l.right_volume_mm3 !== null) {
          return a + Number(l.right_volume_mm3);
        }
        return a + (l.hemisphere === "Right" ? Number(l.volume_mm3 || 0) : 0);
      }, 0) / 1000.0;
    const latDenom = leftMl + rightMl;
    const asym = latDenom > 0 ? (leftMl - rightMl) / latDenom : 0.0;

    const brainMl = Number(baseSummary.brain_volume_ml || 0);
    const normPct = brainMl > 0 ? (totalMl / brainMl) * 100.0 : 0.0;
    let burden = "Low";
    if (totalMm3 >= 5000) burden = "High";
    else if (totalMm3 >= 1000) burden = "Moderate";

    return {
      ...baseSummary,
      lesion_count: count,
      total_volume_mm3: Number(totalMm3.toFixed(3)),
      total_volume_ml: Number(totalMl.toFixed(4)),
      mean_volume_mm3: Number(meanMm3.toFixed(3)),
      largest_lesion_mm3: Number(maxMm3.toFixed(3)),
      burden_level: burden,
      normalized_wmh_pct: Number(normPct.toFixed(4)),
      pwmh_ml: Number(pwmhMl.toFixed(4)),
      dwmh_ml: Number(dwmhMl.toFixed(4)),
      left_wmh_ml: Number(leftMl.toFixed(4)),
      right_wmh_ml: Number(rightMl.toFixed(4)),
      asymmetry_index: Number(asym.toFixed(4)),
    };
  }

  function renderSummaryCards(s) {
    dom.metricCount.textContent = String(s.lesion_count);
    dom.metricVolMm3.textContent = `${Number(s.total_volume_mm3).toFixed(1)} mm³`;
    dom.metricVolMl.textContent = `${Number(s.total_volume_ml).toFixed(4)} mL`;
    dom.metricNormPct.textContent = `Norm: ${Number(s.normalized_wmh_pct || 0).toFixed(3)}% · Brain: ${Number(s.brain_volume_ml || 0).toFixed(0)} mL`;
    dom.metricMeanVol.textContent = `Mean: ${Number(s.mean_volume_mm3).toFixed(1)} mm³`;
    dom.metricMaxVol.textContent = `${Number(s.largest_lesion_mm3).toFixed(1)} mm³`;
    dom.metricCompartmentSplit.textContent = `PWMH: ${Number(s.pwmh_ml || 0).toFixed(3)} · DWMH: ${Number(s.dwmh_ml || 0).toFixed(3)} mL`;
    dom.metricLateralitySplit.textContent = `L: ${Number(s.left_wmh_ml || 0).toFixed(2)} · R: ${Number(s.right_wmh_ml || 0).toFixed(2)} · AI: ${Number(s.asymmetry_index || 0).toFixed(2)}`;
    dom.metricTime.textContent = `${Number(s.inference_time_sec).toFixed(2)}s`;
    dom.metricSpacing.textContent = `Grid: ${s.voxel_spacing_mm.map((v) => Number(v).toFixed(2)).join("×")} mm`;

    const burdenStyles = {
      Low: "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30",
      Moderate: "bg-amber-500/10 text-amber-300 border border-amber-500/30",
      High: "bg-rose-500/10 text-rose-400 border border-rose-500/30",
    };
    dom.metricBurden.className = `inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-semibold ${burdenStyles[s.burden_level] || "bg-[#18181b] border border-[#27272a] text-zinc-400"}`;
    dom.metricBurden.textContent = s.burden_level;
  }

  function renderBiomarkers(result) {
    renderSummaryCards(result.summary);
    renderLesionTable(result.lesions || []);
  }

  function focusLesion(lesionOrCoords, rowEl) {
    try {
      if (rowEl) {
        document.querySelectorAll(".lesion-row").forEach((r) => r.classList.remove("lesion-row-selected"));
        rowEl.classList.add("lesion-row-selected");
      }
      if (!state.nv || !state.volumesLoaded) return;

      const targetMm = Array.isArray(lesionOrCoords)
        ? lesionOrCoords
        : (lesionOrCoords?.centroid_ras_mm || lesionOrCoords?.centroid_mm);
      if (!targetMm || targetMm.length < 3) return;

      const mmVec = [Number(targetMm[0]), Number(targetMm[1]), Number(targetMm[2])];
      if (!mmVec.every((v) => Number.isFinite(v))) return;

      // Pass isForceSliceMM=true (3rd arg) so NiiVue inverts the true oblique matRAS affine
      // rather than the unrotated frac2mmOrtho matrix when isSliceMM is false.
      const baseFrac = state.nv.mm2frac(mmVec, 0, true);
      if (!baseFrac || baseFrac.length < 3 || !baseFrac.every((v) => Number.isFinite(Number(v)))) return;

      const finalFrac = new Float32Array([
        Math.min(1.0, Math.max(0.0, Number(baseFrac[0]))),
        Math.min(1.0, Math.max(0.0, Number(baseFrac[1]))),
        Math.min(1.0, Math.max(0.0, Number(baseFrac[2]))),
      ]);

      state.nv.scene.crosshairPos = finalFrac;
      if (typeof state.nv.createOnLocationChange === "function") {
        state.nv.createOnLocationChange();
      }
      state.nv.drawScene();
      const [x, y, z] = mmVec.map((v) => v.toFixed(1));
      dom.crosshairReadout.textContent = `RAS: (${x}, ${y}, ${z}) mm`;
    } catch (err) {
      console.warn("Unable to focus lesion centroid:", err);
    }
  }

  async function refreshMaskOverlay(jobId) {
    if (!state.nv || !state.nvAttached || !state.volumesLoaded) return;
    const savedCrosshair = state.nv.scene?.crosshairPos ? [...state.nv.scene.crosshairPos] : null;
    const overlayOpacity = state.overlayVisible ? parseFloat(dom.maskOpacity.value) : 0.0;
    try {
      if (state.nv.volumes && state.nv.volumes.length > 1) {
        state.nv.removeVolume(state.nv.volumes[1]);
      }
      await state.nv.addVolumeFromUrl({
        url: `/api/v1/jobs/${jobId}/mask?viewer=1&t=${Date.now()}`,
        name: "wmh_mask.nii.gz",
        colormap: "red",
        cal_min: 0.15,
        cal_max: 1.0,
        opacity: overlayOpacity,
      });
      if (savedCrosshair) {
        state.nv.scene.crosshairPos = savedCrosshair;
      }
      state.nv.drawScene();
    } catch (err) {
      console.warn("Failed refreshing filtered mask overlay:", err);
    }
  }

  function queueBackendQcSync(jobId, approvedIds) {
    const seq = ++state.qcSyncSeq;
    state.qcPendingCount += 1;
    dom.qcSyncIndicator.classList.remove("hidden");

    state.qcFilterPromise = state.qcFilterPromise
      .then(async () => {
        const resp = await fetch(`/api/v1/jobs/${jobId}/filter`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approved_lesion_ids: approvedIds }),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({}));
          throw new Error(err.detail || `QC filter failed (HTTP ${resp.status})`);
        }
        const updated = await resp.json();
        if (updated.result && state.jobId === jobId && seq === state.qcSyncSeq) {
          state.result = updated.result;
          renderSummaryCards(updated.result.summary);
          if (state.lastBatchData && Array.isArray(state.lastBatchData.items)) {
            const batchItem = state.lastBatchData.items.find((i) => i.job_id === jobId);
            if (batchItem) {
              batchItem.summary = updated.result.summary;
              renderBatchQueue(state.lastBatchData);
            }
          }
          await refreshMaskOverlay(jobId);
        }
      })
      .catch(async (err) => {
        showErrorAlert(err.message || "Failed syncing QC lesion filter.");
        if (state.jobId === jobId && seq === state.qcSyncSeq) {
          try {
            const jobResp = await fetch(`/api/v1/jobs/${jobId}`);
            if (jobResp.ok) {
              const jobData = await jobResp.json();
              if (jobData.result && state.jobId === jobId) {
                state.result = jobData.result;
                renderBiomarkers(jobData.result);
                await refreshMaskOverlay(jobId);
              }
            }
          } catch (_) {
            // Keep existing alert visible if rollback fetch also fails
          }
        }
      })
      .finally(() => {
        state.qcPendingCount = Math.max(0, state.qcPendingCount - 1);
        if (state.qcPendingCount === 0) {
          dom.qcSyncIndicator.classList.add("hidden");
        }
      });
  }

  function handleQcToggle(lesionId, checked, rowEl) {
    if (!state.result || !state.jobId) return;
    const lesions = state.result.lesions || [];
    const target = lesions.find((l) => l.id === lesionId);
    if (!target) return;
    target.approved = checked;

    rowEl.classList.toggle("lesion-row-excluded", !checked);
    const updatedSummary = computeClientSummaryFromLesions(state.result.summary, lesions);
    state.result.summary = updatedSummary;
    renderSummaryCards(updatedSummary);

    const approvedIds = lesions.filter((l) => l.approved !== false).map((l) => l.id);
    dom.inventorySubtitle.textContent = `${approvedIds.length}/${lesions.length} approved`;
    queueBackendQcSync(state.jobId, approvedIds);
  }

  function renderLesionTable(lesions) {
    dom.lesionTableBody.innerHTML = "";
    const approvedCount = lesions.filter((l) => l.approved !== false).length;
    dom.inventorySubtitle.textContent = `${approvedCount}/${lesions.length} approved`;

    if (!lesions.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="8" class="px-3.5 py-5 text-center text-zinc-500">No WMH lesions detected above current thresholds.</td>`;
      dom.lesionTableBody.appendChild(tr);
      return;
    }

    lesions.forEach((item) => {
      const lesionId = Number(item.id);
      const isApproved = item.approved !== false;
      const displayCoords = item.centroid_ras_mm || item.centroid_mm;
      const [cx, cy, cz] = displayCoords.map((v) => Number(v).toFixed(2));
      const loc = escapeHtml(item.location || "DWMH");
      const hemi = escapeHtml(item.hemisphere || "Midline");
      const locBadge =
        item.location === "PWMH"
          ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
          : "bg-zinc-800 text-zinc-300 border border-zinc-700";

      const tr = document.createElement("tr");
      tr.className = `lesion-row${isApproved ? "" : " lesion-row-excluded"}`;
      tr.dataset.lesionId = String(lesionId);
      tr.innerHTML = `
        <td class="px-3 py-2" data-qc-cell="1">
          <input type="checkbox" class="qc-checkbox" ${isApproved ? "checked" : ""} aria-label="Include lesion #${lesionId}" />
        </td>
        <td class="px-3 py-2 font-mono font-medium text-zinc-200">#${lesionId}</td>
        <td class="px-3 py-2"><span class="px-1.5 py-0.5 rounded font-mono text-[10px] ${locBadge}">${loc}</span></td>
        <td class="px-3 py-2 font-mono text-zinc-300 text-[11px]">${hemi}</td>
        <td class="px-3 py-2 font-mono text-zinc-400">${Number(item.voxels)}</td>
        <td class="px-3 py-2 font-mono text-zinc-100">${Number(item.volume_mm3).toFixed(2)}</td>
        <td class="px-3 py-2 font-mono text-zinc-400">(${cx}, ${cy}, ${cz})</td>
        <td class="px-3 py-2 text-right">
          <span class="inline-flex items-center px-1.5 py-0.5 rounded bg-[#18181b] border border-[#27272a] text-[#22d3ee] font-mono text-[10px]">Focus</span>
        </td>
      `;

      const checkbox = tr.querySelector(".qc-checkbox");
      checkbox.addEventListener("click", (e) => e.stopPropagation());
      checkbox.addEventListener("change", (e) => handleQcToggle(lesionId, e.target.checked, tr));

      tr.addEventListener("click", () => focusLesion(item, tr));
      dom.lesionTableBody.appendChild(tr);
    });
  }

  async function loadViewerVolumes(jobId, result, displayName = null) {
    if (!state.nv) return;
    const origName = displayName || state.currentScanName || "FLAIR.nii.gz";
    const overlayOpacity = state.overlayVisible ? parseFloat(dom.maskOpacity.value) : 0.0;

    dom.viewerTitleLabel.textContent = `MPR Viewer · ${origName}`;
    dom.viewerPlaceholder.classList.add("hidden");
    dom.glCanvas.classList.remove("hidden");

    try {
      await ensureNiiVueAttached();
      await state.nv.loadVolumes([
        {
          url: `/api/v1/jobs/${jobId}/input?viewer=1`,
          name: origName,
          colormap: "gray",
          opacity: 1.0,
        },
        {
          url: `/api/v1/jobs/${jobId}/mask?viewer=1&t=${Date.now()}`,
          name: "wmh_mask.nii.gz",
          colormap: "red",
          cal_min: 0.15,
          cal_max: 1.0,
          opacity: overlayOpacity,
        },
      ]);
      state.volumesLoaded = true;
      state.nv.opts.show3Dcrosshair = state.crosshairOn;
      state.nv.opts.crosshairWidth = state.crosshairOn ? 0.7 : 0.0;
      const activeSliceBtn = document.querySelector(".slice-mode-btn.view-btn-active");
      if (activeSliceBtn) {
        const sliceMap = {
          multiplanar: state.nv.sliceTypeMultiplanar,
          axial: state.nv.sliceTypeAxial,
          coronal: state.nv.sliceTypeCoronal,
          sagittal: state.nv.sliceTypeSagittal,
          render: state.nv.sliceTypeRender,
        };
        const targetMode = sliceMap[activeSliceBtn.dataset.slice];
        if (targetMode !== undefined) {
          state.nv.setSliceType(targetMode);
        }
      }
      if (typeof state.nv.updateGLVolume === "function") {
        state.nv.updateGLVolume();
      }
      state.nv.drawScene();

      const firstActive = (result.lesions || []).find((l) => l.approved !== false) || (result.lesions || [])[0];
      if (firstActive) {
        try {
          const targetRow =
            dom.lesionTableBody.querySelector(`tr[data-lesion-id="${firstActive.id}"]`) ||
            dom.lesionTableBody.querySelector("tr");
          focusLesion(firstActive, targetRow);
        } catch (focusErr) {
          console.warn("Initial lesion focus skipped:", focusErr);
        }
      }
    } catch (err) {
      console.error("Failed loading volumes into NiiVue:", err);
      dom.glCanvas.classList.add("hidden");
      dom.viewerPlaceholder.classList.remove("hidden");
      showErrorAlert(`Unable to render volume in WebGL viewer: ${err?.message || err}`);
    }
  }

  function enableExports(enabled) {
    dom.dlMaskBtn.disabled = !enabled;
    dom.dlJsonBtn.disabled = !enabled;
    dom.dlPdfBtn.disabled = !enabled;
  }

  const JOB_ID_RE = /^[0-9a-f]{32}$/;

  function syncJobUrl(jobId) {
    // Deep-link: keep ?job=<id> in the address bar so a result can be bookmarked / shared.
    try {
      const url = new URL(window.location.href);
      if (jobId && JOB_ID_RE.test(jobId)) {
        url.searchParams.set("job", jobId);
      } else {
        url.searchParams.delete("job");
      }
      window.history.replaceState(null, "", url);
    } catch (_) {
      /* non-fatal: history API unavailable */
    }
  }

  async function openJobFromUrl() {
    const jobId = new URLSearchParams(window.location.search).get("job");
    if (!jobId) return;
    if (!JOB_ID_RE.test(jobId)) {
      syncJobUrl(null);
      showErrorAlert("Invalid job link.");
      return;
    }
    try {
      const resp = await fetch(`/api/v1/jobs/${jobId}`);
      if (resp.status === 404) {
        syncJobUrl(null);
        throw new Error("This job no longer exists (results are deleted automatically after the retention period).");
      }
      if (!resp.ok) throw new Error(`Failed loading job (HTTP ${resp.status})`);
      const data = await resp.json();
      if (data.status === "completed") {
        await inspectCompletedJob(jobId, data.original_filename || null);
      } else if (data.status === "failed") {
        state.jobId = jobId;
        setStatusUI("failed", jobId, data.error || "Job failed.", data);
      } else {
        state.jobId = jobId;
        state.currentScanName = data.original_filename || `${jobId.slice(0, 8)}.nii.gz`;
        setStatusUI(data.status, jobId, null, data);
        startTimers();
        await pollJob(jobId, state.pollGeneration);
      }
    } catch (err) {
      showErrorAlert(err.message || "Unable to open the linked job.");
    }
  }

  async function inspectCompletedJob(jobId, displayName = null) {
    try {
      const resp = await fetch(`/api/v1/jobs/${jobId}`);
      if (!resp.ok) throw new Error(`Failed loading subject job (HTTP ${resp.status})`);
      const data = await resp.json();
      if (data.status !== "completed" || !data.result) {
        throw new Error(data.error || `Subject job is ${data.status}`);
      }
      state.jobId = jobId;
      syncJobUrl(jobId);
      state.currentScanName = displayName || data.original_filename || `${jobId.slice(0, 8)}.nii.gz`;
      state.result = data.result;
      setStatusUI("completed", jobId, null, data);
      enableExports(true);
      renderBiomarkers(data.result);
      setInventoryExpanded(Boolean(data.result?.lesions?.length));
      await loadViewerVolumes(jobId, data.result, state.currentScanName);
    } catch (err) {
      showErrorAlert(err.message || "Unable to open selected subject.");
    }
  }

  async function pollJob(jobId, gen) {
    if (gen !== state.pollGeneration) return;
    try {
      const resp = await fetch(`/api/v1/jobs/${jobId}`);
      if (gen !== state.pollGeneration) return;
      if (!resp.ok) throw new Error(`Status check failed (HTTP ${resp.status})`);
      const data = await resp.json();
      if (gen !== state.pollGeneration) return;

      setStatusUI(data.status, jobId, data.error, data);

      if (data.status === "completed") {
        stopTimers();
        state.result = data.result;
        if (data.original_filename) state.currentScanName = data.original_filename;
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
        enableExports(true);
        renderBiomarkers(data.result);
        setInventoryExpanded(Boolean(data.result?.lesions?.length));
        await loadViewerVolumes(jobId, data.result, state.currentScanName);
      } else if (data.status === "failed") {
        stopTimers();
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
      } else if (gen === state.pollGeneration) {
        state.pollHandle = setTimeout(() => pollJob(jobId, gen), 800);
      }
    } catch (err) {
      if (gen !== state.pollGeneration) return;
      stopTimers();
      setStatusUI("failed", jobId, err.message || "Polling error");
      dom.analyzeBtn.disabled = false;
      dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
    }
  }

  function renderBatchQueue(batchData) {
    dom.batchQueueBox.classList.remove("hidden");
    const done = Number(batchData.completed_subjects) + Number(batchData.failed_subjects);
    const total = Math.max(1, Number(batchData.total_subjects));
    dom.batchProgressText.textContent = `Processed ${done} / ${batchData.total_subjects}`;
    dom.batchProgressBar.style.width = `${Math.round((done / total) * 100)}%`;

    dom.dlCsvBtn.disabled = batchData.completed_subjects < 1;
    dom.batchSubjectList.innerHTML = "";

    (batchData.items || []).forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const activeCls = state.jobId === item.job_id ? " batch-item-active" : "";
      btn.className = `w-full text-left px-2 py-1.5 rounded border border-[#27272a] bg-[#111114] hover:bg-[#18181b] flex items-center justify-between gap-2 text-[11px] transition${activeCls}`;

      const nameSpan = document.createElement("span");
      nameSpan.className = "font-mono text-zinc-200 truncate";
      nameSpan.textContent = String(item.subject_id || "");

      const badgeSpan = document.createElement("span");
      if (item.status === "completed") {
        badgeSpan.className = "font-mono text-[10px] text-emerald-400 shrink-0";
        badgeSpan.textContent = item.summary ? `${Number(item.summary.total_volume_ml).toFixed(2)} mL` : "OK";
      } else if (item.status === "failed") {
        badgeSpan.className = "font-mono text-[10px] text-rose-400 shrink-0";
        badgeSpan.textContent = "Failed";
      } else if (item.status === "processing") {
        badgeSpan.className = "font-mono text-[10px] text-[#22d3ee] animate-pulse shrink-0";
        badgeSpan.textContent = "Running";
      } else {
        badgeSpan.className = "font-mono text-[10px] text-zinc-500 shrink-0";
        badgeSpan.textContent = "Queued";
      }

      btn.appendChild(nameSpan);
      btn.appendChild(badgeSpan);

      if (item.status === "completed") {
        btn.addEventListener("click", async () => {
          await inspectCompletedJob(item.job_id, item.filename);
          renderBatchQueue(state.lastBatchData || batchData);
        });
      } else if (item.status === "failed" && item.error) {
        btn.addEventListener("click", () => showErrorAlert(`${item.subject_id}: ${item.error}`));
      }
      dom.batchSubjectList.appendChild(btn);
    });
  }

  async function pollBatch(batchId, gen) {
    if (gen !== state.pollGeneration) return;
    try {
      const resp = await fetch(`/api/v1/batch/${batchId}`);
      if (gen !== state.pollGeneration) return;
      if (!resp.ok) throw new Error(`Batch poll failed (HTTP ${resp.status})`);
      const data = await resp.json();
      if (gen !== state.pollGeneration) return;
      state.lastBatchData = data;
      renderBatchQueue(data);

      // Auto-load the first completed subject into the 3D viewer if nothing is loaded or loading yet
      if (!state.volumesLoaded && !state.viewerLoadingJobId) {
        const firstDone = (data.items || []).find((i) => i.status === "completed");
        if (firstDone) {
          state.viewerLoadingJobId = firstDone.job_id;
          try {
            await inspectCompletedJob(firstDone.job_id, firstDone.filename);
            if (gen === state.pollGeneration) {
              renderBatchQueue(state.lastBatchData || data);
            }
          } finally {
            if (state.viewerLoadingJobId === firstDone.job_id) {
              state.viewerLoadingJobId = null;
            }
          }
        }
      }

      if (gen !== state.pollGeneration) return;
      if (data.status === "completed" || data.status === "failed") {
        stopTimers();
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
      } else {
        state.pollHandle = setTimeout(() => pollBatch(batchId, gen), 1000);
      }
    } catch (err) {
      if (gen !== state.pollGeneration) return;
      stopTimers();
      showErrorAlert(err.message || "Batch polling error.");
      dom.analyzeBtn.disabled = false;
      dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
    }
  }

  async function submitAnalysis() {
    if (!state.selectedFiles.length) return;

    stopTimers();
    showErrorAlert(null);
    enableExports(false);
    state.result = null;
    state.volumesLoaded = false;
    state.viewerLoadingJobId = null;
    state.lastBatchData = null;

    const formData = new FormData();
    formData.append("prob_threshold", dom.probThreshold.value);
    formData.append("min_lesion_voxels", dom.minVoxels.value);
    formData.append("skull_strip", dom.skullStripToggle.checked ? "true" : "false");
    formData.append("tta", dom.ttaToggle && dom.ttaToggle.checked ? "true" : "false");

    dom.analyzeBtn.disabled = true;
    startTimers();
    const gen = state.pollGeneration;

    if (state.isBatchMode) {
      syncJobUrl(null);
      dom.jobStatusBox.classList.add("hidden");
      dom.analyzeBtnText.textContent = "Processing Cohort...";
      state.selectedFiles.forEach((f) => formData.append("files", f));
      try {
        const resp = await fetch("/api/v1/batch", {
          method: "POST",
          body: formData,
        });
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `Batch upload failed (HTTP ${resp.status})`);
        }
        const batchData = await resp.json();
        state.batchId = batchData.batch_id;
        state.lastBatchData = batchData;
        state.jobId = null;
        renderBatchQueue(batchData);
        await pollBatch(batchData.batch_id, gen);
      } catch (err) {
        stopTimers();
        showErrorAlert(err.message);
        dom.analyzeBtn.disabled = false;
        dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
      }
      return;
    }

    // Single-scan workflow
    dom.batchQueueBox.classList.add("hidden");
    state.batchId = null;
    state.lastBatchData = null;
    state.currentScanName = state.selectedFiles[0].name;
    dom.analyzeBtnText.textContent = "Segmenting...";
    formData.append("file", state.selectedFiles[0]);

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
      syncJobUrl(queued.job_id);
      setStatusUI(queued.status, queued.job_id);
      await pollJob(queued.job_id, gen);
    } catch (err) {
      stopTimers();
      setStatusUI("failed", state.jobId, err.message);
      dom.analyzeBtn.disabled = false;
      dom.analyzeBtnText.textContent = getAnalyzeButtonLabel();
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
        state.nv.opts.show3Dcrosshair = state.crosshairOn;
        if (typeof state.nv.setCrosshairWidth === "function") {
          state.nv.setCrosshairWidth(state.crosshairOn ? 0.7 : 0.0);
        } else {
          state.nv.opts.crosshairWidth = state.crosshairOn ? 0.7 : 0.0;
          state.nv.drawScene();
        }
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

    dom.dropzone.addEventListener("click", () => dom.fileInput.click());
    dom.emptyUploadBtn.addEventListener("click", () => dom.fileInput.click());
    if (dom.emptyDemoBtn) {
      dom.emptyDemoBtn.addEventListener("click", loadDemoScan);
    }
    if (dom.sidebarDemoBtn) {
      dom.sidebarDemoBtn.addEventListener("click", loadDemoScan);
    }
    dom.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        selectFiles(e.target.files);
      }
      e.target.value = "";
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
        selectFiles(e.dataTransfer.files);
      }
    });

    dom.analyzeBtn.addEventListener("click", submitAnalysis);

    dom.dlMaskBtn.addEventListener("click", async () => {
      if (state.qcPendingCount > 0) await state.qcFilterPromise;
      if (state.jobId) window.location.href = `/api/v1/jobs/${state.jobId}/mask?t=${Date.now()}`;
    });
    dom.dlPdfBtn.addEventListener("click", async () => {
      if (state.qcPendingCount > 0) await state.qcFilterPromise;
      if (state.jobId) window.location.href = `/api/v1/jobs/${state.jobId}/report.pdf?t=${Date.now()}`;
    });
    dom.dlCsvBtn.addEventListener("click", () => {
      if (state.batchId) window.location.href = `/api/v1/batch/${state.batchId}/export.csv?t=${Date.now()}`;
    });
    dom.dlJsonBtn.addEventListener("click", async () => {
      if (state.qcPendingCount > 0) await state.qcFilterPromise;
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
    openJobFromUrl();
  });
})();
