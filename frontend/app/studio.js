import { StudioAPI } from '../services/api.js?v=1.2.1';

// Defensive fallback in case browser cached an older services/api.js
if (typeof StudioAPI.convertDocumentToPlotter !== 'function') {
  StudioAPI.convertDocumentToPlotter = async function(documentId, pageNumber = 1, options = {}) {
    const API_BASE = (() => {
      if (typeof window !== 'undefined') {
        const configured = window.__CNC_CONFIG__?.API_BASE_URL?.trim();
        if (configured) {
          return `${configured.replace(/\/+$/, '')}/api`;
        }
        const hostname = window.location.hostname || 'localhost';
        const port = window.location.port;
        if (port === '8000' || port === '' || !port) {
          return `${window.location.origin}/api`;
        }
        return `http://${hostname}:8000/api`;
      }
      return 'http://localhost:8000/api';
    })();
    const res = await fetch(`${API_BASE}/pipeline/document-to-plotter`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        document_id: documentId,
        page_number: pageNumber,
        options,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Document-to-plotter conversion failed');
    }
    return await res.json();
  };
}

// Preset Templates for Plotter Studio
const PRESETS = {
  welcome: `Welcome to CNC Handwriting Studio!
This platform converts digital text into physical handwritten ink.
It models human wrist movements, baseline drift, and fluid pen strokes.
Engineered for FluidNC ESP32 drawing machines.`,
  pangram: `The quick brown fox jumps over the lazy dog.
Sphinx of black quartz, judge my vow!
1234567890 - Standard Plotter Test.`,
  certificate: `CERTIFICATE OF AUTHENTICITY
Presented to the Advanced Engineering Team.
For exceptional precision in CNC single-stroke toolpaths.
Date: October 31, 2026.`,
};

class StudioApp {
  constructor() {
    this.currentMode = 'doc_engine'; // 'doc_engine' | 'plotter_studio'
    this.activeTab = 'svg'; // 'svg' | 'sim'

    // Document Ingestion State
    this.activeDoc = null;
    this.currentPageIndex = 0;
    this.docViewMode = 'extracted'; // 'extracted' | 'split'

    // Plotter Pipeline State
    this.currentSourceMode = 'text'; // 'text' | 'image'
    this.vectorizerImage = null; // { file, dataUrl, base64, filename, width, height }
    this.vectorizationResult = null;
    this.pipelineData = null;
    this.machineConfig = null;
    this.fluidncConfig = null;

    // Viewport transform state
    this.zoomLevel = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.isPanning = false;
    this.panStartX = 0;
    this.panStartY = 0;

    // Typography alignment
    this.textAlignment = 'left';

    // Simulation animation state
    this.simState = {
      isPlaying: false,
      currentSegmentIndex: 0,
      currentSubProgress: 0.0,
      playbackSpeed: 5,
      animationFrameId: null,
      lastTimestamp: null,
    };

    this.initElements();
    this.bindEvents();
    this.loadInitialConfig();
  }

  initElements() {
    // Mode Switcher
    this.modeDocEngineBtn = document.getElementById('modeDocEngineBtn');
    this.modePlotterStudioBtn = document.getElementById('modePlotterStudioBtn');
    this.docEngineView = document.getElementById('docEngineView');
    this.plotterStudioView = document.getElementById('plotterStudioView');

    // Document Engine Elements
    this.fileDropzone = document.getElementById('fileDropzone');
    this.fileUploadInput = document.getElementById('fileUploadInput');
    this.uploadProgressBarContainer = document.getElementById('uploadProgressBarContainer');
    this.uploadProgressBar = document.getElementById('uploadProgressBar');

    this.ocrModeSelect = document.getElementById('ocrModeSelect');
    this.preserveImagesCheck = document.getElementById('preserveImagesCheck');
    this.reExtractBtn = document.getElementById('reExtractBtn');

    this.directPasteInput = document.getElementById('directPasteInput');
    this.submitPasteBtn = document.getElementById('submitPasteBtn');

    this.loadSamplePdfBtn = document.getElementById('loadSamplePdfBtn');
    this.loadSampleDocxBtn = document.getElementById('loadSampleDocxBtn');
    this.loadSampleTxtBtn = document.getElementById('loadSampleTxtBtn');
    this.loadSampleImgBtn = document.getElementById('loadSampleImgBtn');

    this.docSummaryBanner = document.getElementById('docSummaryBanner');
    this.docSourceBadge = document.getElementById('docSourceBadge');
    this.docTitleText = document.getElementById('docTitleText');
    this.docIdBadge = document.getElementById('docIdBadge');
    this.statPageCount = document.getElementById('statPageCount');
    this.statWordCount = document.getElementById('statWordCount');
    this.statCharCount = document.getElementById('statCharCount');
    this.statOcrStatusBadge = document.getElementById('statOcrStatusBadge');
    this.extractionErrorCard = document.getElementById('extractionErrorCard');
    this.extractionErrorMsg = document.getElementById('extractionErrorMsg');

    this.prevPageBtn = document.getElementById('prevPageBtn');
    this.nextPageBtn = document.getElementById('nextPageBtn');
    this.pageNumberDisplay = document.getElementById('pageNumberDisplay');
    this.elementsStreamContainer = document.getElementById('elementsStreamContainer');
    this.saveCorrectionsBtn = document.getElementById('saveCorrectionsBtn');
    this.downloadJsonBtn = document.getElementById('downloadJsonBtn');
    this.sendToPlotterBtn = document.getElementById('sendToPlotterBtn');
    this.sendCurrentDocToPlotterBtn = document.getElementById('sendCurrentDocToPlotterBtn');
    this.toastNotice = document.getElementById('toastNotice');

    // Plotter Studio Elements
    // Source Mode Switcher
    this.sourceTextBtn = document.getElementById('sourceTextBtn');
    this.sourceImageBtn = document.getElementById('sourceImageBtn');
    this.sourceDocBtn = document.getElementById('sourceDocBtn');
    this.textModeContainer = document.getElementById('textModeContainer');
    this.imageModeContainer = document.getElementById('imageModeContainer');
    this.docModeContainer = document.getElementById('docModeContainer');

    // Document Mode Plotter Job Elements
    this.plotterDocTitle = document.getElementById('plotterDocTitle');
    this.plotterDocBadge = document.getElementById('plotterDocBadge');
    this.plotterDocId = document.getElementById('plotterDocId');
    this.plotterPrevPageBtn = document.getElementById('plotterPrevPageBtn');
    this.plotterPageSelect = document.getElementById('plotterPageSelect');
    this.plotterNextPageBtn = document.getElementById('plotterNextPageBtn');
    this.statPlotHeadings = document.getElementById('statPlotHeadings');
    this.statPlotParagraphs = document.getElementById('statPlotParagraphs');
    this.statPlotTables = document.getElementById('statPlotTables');
    this.statPlotGraphics = document.getElementById('statPlotGraphics');
    this.docFontFamilySelect = document.getElementById('docFontFamilySelect');
    this.docDiagramModeSelect = document.getElementById('docDiagramModeSelect');
    this.plotterBedSafetyBadge = document.getElementById('plotterBedSafetyBadge');
    this.replotDocPageBtn = document.getElementById('replotDocPageBtn');
    this.backToDocEditorBtn = document.getElementById('backToDocEditorBtn');

    // Document Plotter Margins
    this.docMarginLeftInput = document.getElementById('docMarginLeftInput');
    this.docMarginRightInput = document.getElementById('docMarginRightInput');
    this.docMarginTopInput = document.getElementById('docMarginTopInput');
    this.docMarginBottomInput = document.getElementById('docMarginBottomInput');

    // Vectorizer Elements
    this.vecImageDropzone = document.getElementById('vecImageDropzone');
    this.vecFileInput = document.getElementById('vecFileInput');
    this.vecPreviewContainer = document.getElementById('vecPreviewContainer');
    this.vecPreviewImg = document.getElementById('vecPreviewImg');
    this.vecRemoveImgBtn = document.getElementById('vecRemoveImgBtn');
    this.vecImageFilename = document.getElementById('vecImageFilename');
    this.vecImageDimensions = document.getElementById('vecImageDimensions');
    this.vecModeSelect = document.getElementById('vecModeSelect');
    this.vecThinningSelect = document.getElementById('vecThinningSelect');
    this.vecCurveFitSelect = document.getElementById('vecCurveFitSelect');
    this.vecBezierEpsInput = document.getElementById('vecBezierEpsInput');
    this.vecBezierEpsBadge = document.getElementById('vecBezierEpsBadge');
    this.vecSmoothnessInput = document.getElementById('vecSmoothnessInput');
    this.vecSmoothnessBadge = document.getElementById('vecSmoothnessBadge');
    this.vecSnapPrimitivesCheck = document.getElementById('vecSnapPrimitivesCheck');
    this.vecSubpixelCheck = document.getElementById('vecSubpixelCheck');
    this.vecCompareToggle = document.getElementById('vecCompareToggle');
    this.vecDpiInput = document.getElementById('vecDpiInput');
    this.vecDpiBadge = document.getElementById('vecDpiBadge');
    this.vecSpurInput = document.getElementById('vecSpurInput');
    this.vecSpurBadge = document.getElementById('vecSpurBadge');
    this.vecRdpInput = document.getElementById('vecRdpInput');
    this.vecRdpBadge = document.getElementById('vecRdpBadge');
    this.vecFitModeSelect = document.getElementById('vecFitModeSelect');
    this.vecOptimizeTravelCheck = document.getElementById('vecOptimizeTravelCheck');
    this.vectorizeBtn = document.getElementById('vectorizeBtn');
    this.vecStatusAlert = document.getElementById('vecStatusAlert');
    this.vecStatsCard = document.getElementById('vecStatsCard');
    this.statVecStrokes = document.getElementById('statVecStrokes');
    this.statVecPoints = document.getElementById('statVecPoints');
    this.statVecSize = document.getElementById('statVecSize');

    this.textInput = document.getElementById('documentTextInput');
    this.fontFamilySelect = document.getElementById('fontFamilySelect');
    this.fontSizeInput = document.getElementById('fontSizeInput');
    this.fontSizeBadge = document.getElementById('fontSizeBadge');
    this.lineSpacingInput = document.getElementById('lineSpacingInput');
    this.lineSpacingBadge = document.getElementById('lineSpacingBadge');
    this.letterSpacingInput = document.getElementById('letterSpacingInput');
    this.letterSpacingBadge = document.getElementById('letterSpacingBadge');
    this.wordSpacingInput = document.getElementById('wordSpacingInput');
    this.wordSpacingBadge = document.getElementById('wordSpacingBadge');
    this.alignLeftBtn = document.getElementById('alignLeftBtn');
    this.alignCenterBtn = document.getElementById('alignCenterBtn');
    this.alignRightBtn = document.getElementById('alignRightBtn');

    this.humanizeEnabled = document.getElementById('humanizeEnabledCheck');
    this.baselineJitterInput = document.getElementById('baselineJitterInput');
    this.baselineJitterBadge = document.getElementById('baselineJitterBadge');
    this.slantInput = document.getElementById('slantInput');
    this.slantBadge = document.getElementById('slantBadge');
    this.slantJitterInput = document.getElementById('slantJitterInput');
    this.slantJitterBadge = document.getElementById('slantJitterBadge');
    this.spacingJitterInput = document.getElementById('spacingJitterInput');
    this.spacingJitterBadge = document.getElementById('spacingJitterBadge');
    this.humanizeSeedInput = document.getElementById('humanizeSeedInput');
    this.randomizeSeedBtn = document.getElementById('randomizeSeedBtn');

    this.showRapidToggle = document.getElementById('showRapidToggle');

    // Canvas & Viewport Elements
    this.tabSvgBtn = document.getElementById('tabSvgBtn');
    this.downloadSvgBtn = document.getElementById('downloadSvgBtn');
    this.exportDpiSelect = document.getElementById('exportDpiSelect');
    this.downloadPngBtn = document.getElementById('downloadPngBtn');
    this.zoomInBtn = document.getElementById('zoomInBtn');
    this.zoomOutBtn = document.getElementById('zoomOutBtn');
    this.fitPageBtn = document.getElementById('fitPageBtn');
    this.resetZoomBtn = document.getElementById('resetZoomBtn');
    this.coordInspectorBadge = document.getElementById('coordInspectorBadge');
    this.mainCanvasContainer = document.getElementById('mainCanvasContainer');

    this.tabSimBtn = document.getElementById('tabSimBtn');
    this.svgContainerWrapper = document.getElementById('svgContainerWrapper');
    this.svgMountPoint = document.getElementById('svgMountPoint');
    this.simulatorCanvas = document.getElementById('simulatorCanvas');
    this.simulatorControlsBar = document.getElementById('simulatorControlsBar');

    this.simStepBackBtn = document.getElementById('simStepBackBtn');
    this.simPlayPauseBtn = document.getElementById('simPlayPauseBtn');
    this.simStepFwdBtn = document.getElementById('simStepFwdBtn');
    this.simResetBtn = document.getElementById('simResetBtn');
    this.simScrubber = document.getElementById('simScrubber');
    this.simProgressTime = document.getElementById('simProgressTime');
    this.simSegmentCount = document.getElementById('simSegmentCount');
    this.simSpeedSelect = document.getElementById('simSpeedSelect');

    this.validationPill = document.getElementById('validationPill');
    this.metricDrawDist = document.getElementById('metricDrawDist');
    this.metricRapidDist = document.getElementById('metricRapidDist');
    this.metricEstTime = document.getElementById('metricEstTime');
    this.metricPenLifts = document.getElementById('metricPenLifts');
    this.gcodeViewer = document.getElementById('gcodeViewer');

    this.fluidncIpInput = document.getElementById('fluidncIpInput');
    this.mockToggle = document.getElementById('mockToggle');
    this.statusDot = document.getElementById('statusDot');
    this.statusText = document.getElementById('statusText');
    this.refreshStatusBtn = document.getElementById('refreshStatusBtn');
    this.streamJobBtn = document.getElementById('streamJobBtn');
    this.emergencyStopBtn = document.getElementById('emergencyStopBtn');

    // Document View Mode & Split Preview
    this.docViewModeSelect = document.getElementById('docViewModeSelect');
    this.docOriginalPreviewPane = document.getElementById('docOriginalPreviewPane');
    this.docOriginalPreviewImg = document.getElementById('docOriginalPreviewImg');

    this.settingsModal = document.getElementById('settingsModal');
    this.openSettingsBtn = document.getElementById('openSettingsBtn');
    this.closeSettingsBtn = document.getElementById('closeSettingsBtn');
    this.cancelSettingsBtn = document.getElementById('cancelSettingsBtn');
    this.saveSettingsBtn = document.getElementById('saveSettingsBtn');

    this.copyGCodeBtn = document.getElementById('copyGCodeBtn');
    this.downloadGCodeBtn = document.getElementById('downloadGCodeBtn');
  }

  bindEvents() {
    // Mode Switcher
    this.modeDocEngineBtn.addEventListener('click', () => this.switchMode('doc_engine'));
    this.modePlotterStudioBtn.addEventListener('click', () => this.switchMode('plotter_studio'));

    // Drag-and-drop & File Upload
    this.fileDropzone.addEventListener('click', () => this.fileUploadInput.click());
    this.fileUploadInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length > 0) {
        this.uploadAndProcessFile(e.target.files[0]);
      }
    });

    ['dragenter', 'dragover'].forEach((eventName) => {
      this.fileDropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.fileDropzone.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach((eventName) => {
      this.fileDropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.fileDropzone.classList.remove('drag-over');
      });
    });

    this.fileDropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        this.uploadAndProcessFile(e.dataTransfer.files[0]);
      }
    });

    // Sample Fixtures
    this.loadSamplePdfBtn.addEventListener('click', () => this.loadSample('pdf'));
    this.loadSampleDocxBtn.addEventListener('click', () => this.loadSample('docx'));
    this.loadSampleTxtBtn.addEventListener('click', () => this.loadSample('txt'));
    this.loadSampleImgBtn.addEventListener('click', () => this.loadSample('image'));

    // Pasted Text
    this.submitPasteBtn.addEventListener('click', () => this.submitPastedText());

    // Re-extract
    this.reExtractBtn.addEventListener('click', () => this.reExtractCurrentDocument());

    // Page Navigator
    this.prevPageBtn.addEventListener('click', () => this.changePage(-1));
    this.nextPageBtn.addEventListener('click', () => this.changePage(1));

    // Save Corrections
    this.saveCorrectionsBtn.addEventListener('click', () => this.saveCorrections());

    // Export JSON
    this.downloadJsonBtn.addEventListener('click', () => this.exportIntermediateJson());

    // Document-to-Plotter Integration Events
    this.sendToPlotterBtn?.addEventListener('click', () => this.sendActiveDocumentToPlotter());
    this.sendCurrentDocToPlotterBtn?.addEventListener('click', () => this.sendActiveDocumentToPlotter());

    // --- Plotter Studio Events ---
    // Source Mode Switching
    if (this.sourceTextBtn) {
      this.sourceTextBtn.addEventListener('click', () => this.switchSourceMode('text'));
    }
    if (this.sourceImageBtn) {
      this.sourceImageBtn.addEventListener('click', () => this.switchSourceMode('image'));
    }
    if (this.sourceDocBtn) {
      this.sourceDocBtn.addEventListener('click', () => this.switchSourceMode('document'));
    }

    // Document Mode Plotter Controls
    this.plotterPrevPageBtn?.addEventListener('click', () => this.changePlotterDocPage(-1));
    this.plotterNextPageBtn?.addEventListener('click', () => this.changePlotterDocPage(1));
    this.plotterPageSelect?.addEventListener('change', () => this.sendActiveDocumentToPlotter(parseInt(this.plotterPageSelect.value, 10)));
    this.replotDocPageBtn?.addEventListener('click', () => this.sendActiveDocumentToPlotter(parseInt(this.plotterPageSelect.value, 10)));
    this.backToDocEditorBtn?.addEventListener('click', () => this.switchMode('doc_engine'));

    // Image Vectorizer Dropzone & File Input
    if (this.vecImageDropzone) {
      this.vecImageDropzone.addEventListener('click', () => this.vecFileInput?.click());

      ['dragenter', 'dragover'].forEach((eventName) => {
        this.vecImageDropzone.addEventListener(eventName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          this.vecImageDropzone.classList.add('drag-over');
        });
      });

      ['dragleave', 'drop'].forEach((eventName) => {
        this.vecImageDropzone.addEventListener(eventName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          this.vecImageDropzone.classList.remove('drag-over');
        });
      });

      this.vecImageDropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          this.handleImageFileSelect(e.dataTransfer.files[0]);
        }
      });
    }

    if (this.vecFileInput) {
      this.vecFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
          this.handleImageFileSelect(e.target.files[0]);
        }
      });
    }

    if (this.vecRemoveImgBtn) {
      this.vecRemoveImgBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.clearSelectedImage();
      });
    }

    // Slider badges
    if (this.vecDpiInput) {
      this.vecDpiInput.addEventListener('input', (e) => {
        if (this.vecDpiBadge) this.vecDpiBadge.textContent = `${e.target.value} DPI`;
      });
    }
    if (this.vecSpurInput) {
      this.vecSpurInput.addEventListener('input', (e) => {
        if (this.vecSpurBadge) this.vecSpurBadge.textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
      });
    }
    if (this.vecRdpInput) {
      this.vecRdpInput.addEventListener('input', (e) => {
        if (this.vecRdpBadge) this.vecRdpBadge.textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
      });
    }
    if (this.vecBezierEpsInput) {
      this.vecBezierEpsInput.addEventListener('input', (e) => {
        if (this.vecBezierEpsBadge) this.vecBezierEpsBadge.textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
      });
    }
    if (this.vecSmoothnessInput) {
      this.vecSmoothnessInput.addEventListener('input', (e) => {
        if (this.vecSmoothnessBadge) {
          const v = parseFloat(e.target.value);
          const pct = Math.round(v * 100);
          const tag = v <= 0.05 ? 'Raw' : (v < 0.35 ? 'Light' : (v < 0.7 ? 'Balanced' : 'Ultra'));
          this.vecSmoothnessBadge.textContent = `${pct}% (${tag})`;
        }
      });
    }
    if (this.vecCompareToggle) {
      this.vecCompareToggle.addEventListener('change', () => this.toggleRasterComparisonOverlay());
    }

    // Vectorize Button Action
    if (this.vectorizeBtn) {
      this.vectorizeBtn.addEventListener('click', () => this.executeVectorization());
    }

    this.fontSizeInput.addEventListener('input', (e) => {
      this.fontSizeBadge.textContent = `${e.target.value} mm`;
      this.triggerPipelineDebounced();
    });
    this.lineSpacingInput.addEventListener('input', (e) => {
      this.lineSpacingBadge.textContent = `${e.target.value} mm`;
      this.triggerPipelineDebounced();
    });
    this.letterSpacingInput.addEventListener('input', (e) => {
      this.letterSpacingBadge.textContent = `${e.target.value} mm`;
      this.triggerPipelineDebounced();
    });
    if (this.wordSpacingInput) {
      this.wordSpacingInput.addEventListener('input', (e) => {
        if (this.wordSpacingBadge) this.wordSpacingBadge.textContent = `${parseFloat(e.target.value).toFixed(1)} mm`;
        this.triggerPipelineDebounced();
      });
    }

    // Text Alignment buttons
    const setAlignment = (align) => {
      this.textAlignment = align;
      this.alignLeftBtn?.classList.toggle('active', align === 'left');
      this.alignCenterBtn?.classList.toggle('active', align === 'center');
      this.alignRightBtn?.classList.toggle('active', align === 'right');
      this.triggerPipelineDebounced();
    };
    this.alignLeftBtn?.addEventListener('click', () => setAlignment('left'));
    this.alignCenterBtn?.addEventListener('click', () => setAlignment('center'));
    this.alignRightBtn?.addEventListener('click', () => setAlignment('right'));

    this.baselineJitterInput.addEventListener('input', (e) => {
      this.baselineJitterBadge.textContent = `${e.target.value} mm`;
      this.triggerPipelineDebounced();
    });
    this.slantInput.addEventListener('input', (e) => {
      this.slantBadge.textContent = `${e.target.value}°`;
      this.triggerPipelineDebounced();
    });
    this.slantJitterInput.addEventListener('input', (e) => {
      this.slantJitterBadge.textContent = `${e.target.value}°`;
      this.triggerPipelineDebounced();
    });
    if (this.spacingJitterInput) {
      this.spacingJitterInput.addEventListener('input', (e) => {
        if (this.spacingJitterBadge) this.spacingJitterBadge.textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
        this.triggerPipelineDebounced();
      });
    }
    this.humanizeSeedInput?.addEventListener('input', () => this.triggerPipelineDebounced());
    this.randomizeSeedBtn?.addEventListener('click', () => {
      if (this.humanizeSeedInput) {
        this.humanizeSeedInput.value = Math.floor(Math.random() * 10000);
      }
      this.triggerPipelineDebounced();
    });

    // Document Margin Inputs
    [this.docMarginLeftInput, this.docMarginRightInput, this.docMarginTopInput, this.docMarginBottomInput].forEach((inp) => {
      inp?.addEventListener('change', () => {
        if (this.currentSourceMode === 'document') {
          this.sendActiveDocumentToPlotter();
        }
      });
    });

    this.fontFamilySelect.addEventListener('change', () => this.triggerPipelineDebounced());
    this.humanizeEnabled.addEventListener('change', () => this.triggerPipelineDebounced());
    this.showRapidToggle.addEventListener('change', () => {
      if (this.currentSourceMode === 'image' && this.pipelineData?.rendered) {
        this.reRenderImageSVG();
      } else {
        this.triggerPipelineDebounced();
      }
    });
    this.textInput.addEventListener('input', () => this.triggerPipelineDebounced());

    // Document View Mode (Extracted vs Split Preview)
    this.docViewModeSelect?.addEventListener('change', () => this.updateDocViewMode());

    // Zoom & Pan Buttons
    this.zoomInBtn?.addEventListener('click', () => this.adjustZoom(1.25));
    this.zoomOutBtn?.addEventListener('click', () => this.adjustZoom(0.8));
    this.fitPageBtn?.addEventListener('click', () => this.resetZoomFit());
    this.resetZoomBtn?.addEventListener('click', () => this.resetZoom100());

    // Interactive Pan & Drag on Viewport
    if (this.mainCanvasContainer) {
      this.mainCanvasContainer.addEventListener('mousedown', (e) => {
        if (e.button === 0 || e.button === 1) { // Left or middle mouse
          this.isPanning = true;
          this.panStartX = e.clientX - this.panX;
          this.panStartY = e.clientY - this.panY;
          if (this.svgContainerWrapper) {
            this.svgContainerWrapper.style.transition = 'none';
          }
        }
      });
      window.addEventListener('mousemove', (e) => {
        if (this.isPanning) {
          this.panX = e.clientX - this.panStartX;
          this.panY = e.clientY - this.panStartY;
          this.applyCanvasTransform();
        }
      });
      window.addEventListener('mouseup', () => {
        if (this.isPanning) {
          this.isPanning = false;
          if (this.svgContainerWrapper) {
            this.svgContainerWrapper.style.transition = 'transform 0.15s ease';
          }
        }
      });
      this.mainCanvasContainer.addEventListener('wheel', (e) => {
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.15 : 0.85;
          this.adjustZoom(factor);
        }
      }, { passive: false });
    }

    // Interactive Millimeter Coordinate Inspector
    if (this.svgMountPoint) {
      this.svgMountPoint.addEventListener('mousemove', (e) => {
        const svg = this.svgMountPoint.querySelector('svg');
        if (!svg) return;
        try {
          const pt = svg.createSVGPoint();
          pt.x = e.clientX;
          pt.y = e.clientY;
          const ctm = svg.getScreenCTM();
          if (ctm) {
            const svgP = pt.matrixTransform(ctm.inverse());
            if (this.coordInspectorBadge) {
              this.coordInspectorBadge.textContent = `X: ${svgP.x.toFixed(1)} Y: ${svgP.y.toFixed(1)} mm`;
            }
          }
        } catch {}
      });
      this.svgMountPoint.addEventListener('mouseleave', () => {
        if (this.coordInspectorBadge) {
          this.coordInspectorBadge.textContent = 'X: 0.0 Y: 0.0 mm';
        }
      });
    }

    // Raster PNG Export Download
    this.downloadPngBtn?.addEventListener('click', () => this.downloadRasterPNG());

    this.tabSvgBtn.addEventListener('click', () => this.switchTab('svg'));
    this.tabSimBtn.addEventListener('click', () => this.switchTab('sim'));

    // Simulator Step Controls
    this.simStepBackBtn?.addEventListener('click', () => this.stepSim(-1));
    this.simStepFwdBtn?.addEventListener('click', () => this.stepSim(1));
    this.simPlayPauseBtn.addEventListener('click', () => this.toggleSimPlay());
    this.simResetBtn.addEventListener('click', () => this.resetSim());
    this.simSpeedSelect.addEventListener('change', (e) => {
      this.simState.playbackSpeed = parseFloat(e.target.value);
    });
    this.simScrubber.addEventListener('input', (e) => {
      this.scrubSim(parseFloat(e.target.value));
    });

    this.openSettingsBtn.addEventListener('click', () => this.openSettings());
    this.closeSettingsBtn.addEventListener('click', () => this.closeSettings());
    this.cancelSettingsBtn.addEventListener('click', () => this.closeSettings());
    this.saveSettingsBtn.addEventListener('click', () => this.saveSettings());

    this.refreshStatusBtn.addEventListener('click', () => this.pollFluidNCStatus());
    this.streamJobBtn.addEventListener('click', () => this.streamJob());
    this.emergencyStopBtn?.addEventListener('click', () => this.emergencyStop());

    document.getElementById('jogXMinusBtn').addEventListener('click', () => this.jog('$J=G91 X-10 F2000'));
    document.getElementById('jogXPlusBtn').addEventListener('click', () => this.jog('$J=G91 X10 F2000'));
    document.getElementById('jogYMinusBtn').addEventListener('click', () => this.jog('$J=G91 Y-10 F2000'));
    document.getElementById('jogYPlusBtn').addEventListener('click', () => this.jog('$J=G91 Y10 F2000'));
    document.getElementById('jogHomeBtn').addEventListener('click', () => this.jog('$H'));

    this.copyGCodeBtn.addEventListener('click', () => {
      if (this.pipelineData?.gcode?.gcode) {
        navigator.clipboard.writeText(this.pipelineData.gcode.gcode);
        this.copyGCodeBtn.textContent = 'Copied!';
        setTimeout(() => (this.copyGCodeBtn.textContent = 'Copy'), 1800);
      }
    });

    this.downloadGCodeBtn.addEventListener('click', () => {
      if (!this.pipelineData?.gcode?.gcode) return;
      const blob = new Blob([this.pipelineData.gcode.gcode], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = this.pipelineData.gcode.filename || 'handwriting.gcode';
      a.click();
      URL.revokeObjectURL(url);
    });

    if (this.downloadSvgBtn) {
      this.downloadSvgBtn.addEventListener('click', () => {
        if (!this.pipelineData?.svg?.svg_content) {
          this.showToast('No SVG content available to download.');
          return;
        }
        const blob = new Blob([this.pipelineData.svg.svg_content], { type: 'image/svg+xml;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'drawing.svg';
        a.click();
        URL.revokeObjectURL(url);
        this.showToast('SVG downloaded successfully.');
      });
    }

    window.addEventListener('resize', () => {
      if (this.activeTab === 'sim') this.resizeCanvas();
    });
  }

  // --- Mode Switching ---

  switchMode(mode) {
    this.currentMode = mode;
    if (mode === 'doc_engine') {
      this.modeDocEngineBtn.classList.add('active');
      this.modePlotterStudioBtn.classList.remove('active');
      this.docEngineView.style.display = 'block';
      this.plotterStudioView.style.display = 'none';
    } else {
      this.modePlotterStudioBtn.classList.add('active');
      this.modeDocEngineBtn.classList.remove('active');
      this.docEngineView.style.display = 'none';
      this.plotterStudioView.style.display = 'grid';
      this.triggerPipelineDebounced();
    }
  }

  // --- Document Ingestion & Extraction ---

  showToast(msg) {
    this.toastNotice.textContent = msg;
    this.toastNotice.classList.add('show');
    setTimeout(() => this.toastNotice.classList.remove('show'), 2400);
  }

  hideError() {
    this.extractionErrorCard.style.display = 'none';
  }

  showError(msg) {
    this.extractionErrorCard.style.display = 'block';
    this.extractionErrorMsg.textContent = msg;
  }

  async uploadAndProcessFile(file) {
    this.hideError();
    this.uploadProgressBarContainer.style.display = 'block';
    this.uploadProgressBar.style.width = '10%';

    try {
      // 1. Upload
      const uploadRes = await StudioAPI.uploadDocument(file, (pct) => {
        this.uploadProgressBar.style.width = `${Math.min(90, Math.max(10, pct))}%`;
      });

      this.uploadProgressBar.style.width = '95%';

      // 2. Extract
      const ocrMode = this.ocrModeSelect.value;
      const preserveImages = this.preserveImagesCheck.checked;

      const intDoc = await StudioAPI.extractDocument(uploadRes.document_id, {
        ocr_mode: ocrMode,
        preserve_images: preserveImages,
      });

      this.uploadProgressBar.style.width = '100%';
      setTimeout(() => {
        this.uploadProgressBarContainer.style.display = 'none';
        this.uploadProgressBar.style.width = '0%';
      }, 500);

      this.activeDoc = intDoc;
      this.currentPageIndex = 0;
      this.renderDocumentUI();
      this.showToast('Document extracted successfully!');

    } catch (e) {
      this.uploadProgressBarContainer.style.display = 'none';
      this.showError(`Upload / Extraction failed: ${e.message}`);
    }
  }

  async submitPastedText() {
    const text = this.directPasteInput.value.trim();
    if (!text) {
      alert('Please enter or paste some text first.');
      return;
    }

    this.hideError();
    try {
      const uploadRes = await StudioAPI.uploadPastedText(text, 'Pasted_Notes');
      const intDoc = await StudioAPI.extractDocument(uploadRes.document_id);
      this.activeDoc = intDoc;
      this.currentPageIndex = 0;
      this.renderDocumentUI();
      this.directPasteInput.value = '';
      this.showToast('Pasted text ingested and parsed!');
    } catch (e) {
      this.showError(`Pasted text processing error: ${e.message}`);
    }
  }

  async loadSample(sampleType) {
    this.hideError();
    try {
      const intDoc = await StudioAPI.loadSampleDocument(sampleType);
      this.activeDoc = intDoc;
      this.currentPageIndex = 0;
      this.renderDocumentUI();
      this.showToast(`Loaded ${sampleType.toUpperCase()} sample fixture!`);
    } catch (e) {
      this.showError(`Could not load ${sampleType} sample: ${e.message}`);
    }
  }

  async reExtractCurrentDocument() {
    if (!this.activeDoc) {
      alert('No active document loaded.');
      return;
    }

    this.hideError();
    const docId = this.activeDoc.document_id;
    try {
      const intDoc = await StudioAPI.extractDocument(docId, {
        ocr_mode: this.ocrModeSelect.value,
        preserve_images: this.preserveImagesCheck.checked,
      });
      this.activeDoc = intDoc;
      this.renderDocumentUI();
      this.showToast('Document re-extracted!');
    } catch (e) {
      this.showError(`Re-extraction error: ${e.message}`);
    }
  }

  renderDocumentUI() {
    if (!this.activeDoc) return;
    const doc = this.activeDoc;
    const meta = doc.metadata;

    // Summary Banner
    this.docSummaryBanner.style.display = 'flex';
    if (this.sendCurrentDocToPlotterBtn) {
      this.sendCurrentDocToPlotterBtn.style.display = 'block';
    }
    this.docTitleText.textContent = doc.filename;
    this.docIdBadge.textContent = doc.document_id;

    this.docSourceBadge.className = `source-badge ${meta.source_type}`;
    this.docSourceBadge.textContent = meta.source_type.toUpperCase();

    this.statPageCount.textContent = meta.page_count;
    this.statWordCount.textContent = meta.total_words;
    this.statCharCount.textContent = meta.total_characters;

    if (meta.status === 'warning') {
      this.statOcrStatusBadge.innerHTML = '<span class="type-chip" style="background: rgba(245, 158, 11, 0.2); color: #fbbf24;">Completed with warnings</span>';
      if (meta.warning_message) {
        this.extractionErrorCard.style.display = 'block';
        this.extractionErrorCard.style.borderColor = 'var(--accent-amber)';
        this.extractionErrorCard.style.background = 'rgba(245, 158, 11, 0.1)';
        this.extractionErrorMsg.textContent = `Warning: ${meta.warning_message}`;
      }
    } else if (meta.ocr_applied) {
      this.statOcrStatusBadge.innerHTML = '<span class="type-chip" style="background: rgba(168, 85, 247, 0.2); color: #c084fc;">OCR Applied</span>';
    } else if (meta.ocr_needed) {
      this.statOcrStatusBadge.innerHTML = '<span class="type-chip" style="background: rgba(245, 158, 11, 0.2); color: #fbbf24;">OCR Needed</span>';
    } else {
      this.statOcrStatusBadge.innerHTML = '<span class="type-chip" style="background: rgba(6, 182, 212, 0.15); color: var(--accent-cyan);">Native Vector</span>';
    }

    // Page Navigation
    const totalPages = doc.pages.length || 1;
    this.pageNumberDisplay.textContent = `Page ${this.currentPageIndex + 1} / ${totalPages}`;
    this.prevPageBtn.disabled = this.currentPageIndex === 0;
    this.nextPageBtn.disabled = this.currentPageIndex >= totalPages - 1;

    // Elements Stream
    this.renderCurrentPageElements();
    this.updateDocViewMode();
  }

  changePage(delta) {
    if (!this.activeDoc) return;
    const newIdx = this.currentPageIndex + delta;
    if (newIdx >= 0 && newIdx < this.activeDoc.pages.length) {
      this.currentPageIndex = newIdx;
      this.renderDocumentUI();
    }
  }

  renderCurrentPageElements() {
    this.elementsStreamContainer.innerHTML = '';
    const page = this.activeDoc.pages[this.currentPageIndex];

    if (!page || !page.elements || page.elements.length === 0) {
      this.elementsStreamContainer.innerHTML = `
        <div style="text-align: center; padding: 40px; color: var(--text-muted);">
          No structural elements found on Page ${this.currentPageIndex + 1}.
        </div>`;
      return;
    }

    page.elements.forEach((elem, elemIdx) => {
      const card = document.createElement('div');
      card.className = `element-card glass-panel ${elem.type}`;
      card.dataset.elemIdx = elemIdx;

      let html = '';

      if (elem.type === 'heading') {
        const ocrBadge = elem.ocr_confidence != null 
          ? `<span style="font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3);">OCR: ${Math.round(elem.ocr_confidence * 100)}%</span>`
          : '';
        const correctedBadge = elem.ocr_corrected
          ? `<span style="font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3);">✓ Corrected</span>`
          : '';

        let runsPreview = '';
        if (elem.runs && elem.runs.length > 0) {
          const runsHtml = elem.runs.map(r => {
            const fmt = r.formatting || {};
            const styles = [];
            if (fmt.bold) styles.push('font-weight: 700;');
            if (fmt.italic) styles.push('font-style: italic;');
            if (fmt.underline) styles.push('text-decoration: underline;');
            if (fmt.color) styles.push(`color: ${fmt.color};`);
            if (fmt.highlight) styles.push('background: rgba(250, 204, 21, 0.25);');
            return `<span style="${styles.join(' ')}">${this.escapeHtml(r.text)}</span>`;
          }).join('');
          runsPreview = `<div class="runs-visual-preview" style="padding: 6px 10px; background: rgba(0,0,0,0.3); border-radius: 6px; margin-bottom: 6px; border: 1px solid rgba(255,255,255,0.05);">${runsHtml}</div>`;
        }

        html = `
          <div class="elem-meta-header">
            <div style="display: flex; align-items: center; gap: 8px;">
              <span class="elem-type-tag" style="color: #c084fc;">HEADING LEVEL ${elem.level}</span>
              ${ocrBadge}
              ${correctedBadge}
            </div>
            <span style="font-family: var(--font-mono); font-size: 0.72rem; color: var(--text-muted);">H${elem.level}</span>
          </div>
          ${runsPreview}
          <input type="text" class="elem-content-input" value="${this.escapeHtml(elem.content)}" data-field="content" style="font-weight: 700;">
        `;
      } else if (elem.type === 'paragraph') {
        const fmtBadges = [];
        if (elem.formatting?.bold) fmtBadges.push('Bold');
        if (elem.formatting?.italic) fmtBadges.push('Italic');
        if (elem.formatting?.font_name) fmtBadges.push(elem.formatting.font_name);
        if (elem.formatting?.color) fmtBadges.push(elem.formatting.color);
        const fmtStr = fmtBadges.length ? `[${fmtBadges.join(', ')}]` : '';

        const ocrBadge = elem.ocr_confidence != null 
          ? `<span style="font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3);">OCR: ${Math.round(elem.ocr_confidence * 100)}%</span>`
          : '';
        const correctedBadge = elem.ocr_corrected
          ? `<span style="font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3);">✓ Corrected</span>`
          : '';

        let runsPreview = '';
        if (elem.runs && elem.runs.length > 0) {
          const runsHtml = elem.runs.map(r => {
            const fmt = r.formatting || {};
            const styles = [];
            if (fmt.bold) styles.push('font-weight: 700;');
            if (fmt.italic) styles.push('font-style: italic;');
            if (fmt.underline) styles.push('text-decoration: underline;');
            if (fmt.color) styles.push(`color: ${fmt.color};`);
            if (fmt.highlight) styles.push('background: rgba(250, 204, 21, 0.25);');
            const subSup = fmt.superscript ? 'sup' : (fmt.subscript ? 'sub' : null);
            const escaped = this.escapeHtml(r.text);
            const inner = subSup ? `<${subSup}>${escaped}</${subSup}>` : escaped;
            return `<span style="${styles.join(' ')}">${inner}</span>`;
          }).join('');
          runsPreview = `<div class="runs-visual-preview" style="padding: 6px 10px; background: rgba(0,0,0,0.3); border-radius: 6px; margin-bottom: 6px; border: 1px solid rgba(255,255,255,0.05);">${runsHtml}</div>`;
        }

        html = `
          <div class="elem-meta-header">
            <div style="display: flex; align-items: center; gap: 8px;">
              <span class="elem-type-tag">PARAGRAPH</span>
              ${ocrBadge}
              ${correctedBadge}
            </div>
            <span style="font-size: 0.72rem; color: var(--accent-cyan);">${fmtStr}</span>
          </div>
          ${runsPreview}
          <textarea class="elem-content-input" data-field="content">${this.escapeHtml(elem.content)}</textarea>
        `;
      } else if (elem.type === 'list') {
        const listItemsHtml = (elem.items || [])
          .map((item, i) => `<li><input type="text" class="elem-content-input list-item-input" data-item-idx="${i}" value="${this.escapeHtml(item)}" style="margin-bottom: 4px;"></li>`)
          .join('');

        const tag = elem.list_type === 'numbered' ? 'ol' : 'ul';
        html = `
          <div class="elem-meta-header">
            <span class="elem-type-tag">LIST (${elem.list_type.toUpperCase()})</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">${(elem.items || []).length} items</span>
          </div>
          <${tag} style="padding-left: 20px;">
            ${listItemsHtml}
          </${tag}>
        `;
      } else if (elem.type === 'table') {
        let headersHtml = '';
        if (elem.headers && elem.headers.length) {
          headersHtml = '<tr>' + elem.headers.map((h, hi) => `<th><input type="text" class="elem-content-input table-hdr-input" data-hdr-idx="${hi}" value="${this.escapeHtml(h)}" style="font-weight: 600;"></th>`).join('') + '</tr>';
        }

        let rowsHtml = '';
        (elem.rows || []).forEach((row, ri) => {
          rowsHtml += '<tr>' + row.map((c, ci) => `<td><input type="text" class="elem-content-input table-cell-input" data-row-idx="${ri}" data-col-idx="${ci}" value="${this.escapeHtml(c)}"></td>`).join('') + '</tr>';
        });

        html = `
          <div class="elem-meta-header">
            <span class="elem-type-tag" style="color: #fbbf24;">TABLE</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">${(elem.rows || []).length} rows × ${(elem.headers || []).length || (elem.rows?.[0]?.length || 0)} cols</span>
          </div>
          <div style="overflow-x: auto;">
            <table class="styled-preview-table">
              <thead>${headersHtml}</thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        `;
      } else if (elem.type === 'diagram' || elem.type === 'image') {
        const imgSrc = elem.file_path ? `/${elem.file_path}` : '';
        const isDiag = elem.type === 'diagram' || elem.is_diagram;
        const tagLabel = isDiag ? 'PRESERVED DIAGRAM / GRAPHIC' : 'EMBEDDED IMAGE';
        const badgeColor = isDiag ? '#fb7185' : '#60a5fa';

        html = `
          <div class="elem-meta-header">
            <span class="elem-type-tag" style="color: ${badgeColor};">${tagLabel}</span>
            <span style="font-size: 0.72rem; color: var(--text-muted);">${elem.width_mm || 0} × ${elem.height_mm || 0} mm</span>
          </div>
          <div class="diagram-preview-box">
            ${imgSrc ? `<img src="${imgSrc}" class="diagram-thumbnail" alt="${elem.description || elem.caption || 'Graphic'}" onerror="this.style.display='none'">` : ''}
            <div>
              <div style="font-weight: 600; font-size: 0.86rem; color: var(--text-primary);">${this.escapeHtml(elem.description || elem.caption || 'Embedded Graphic Object')}</div>
              <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;">Preserved as non-text vector graphic. Bounding box and dimensions retained for plotter layout.</div>
            </div>
          </div>
        `;
      }

      card.innerHTML = html;
      this.elementsStreamContainer.appendChild(card);
    });
  }

  escapeHtml(str) {
    if (!str) return '';
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // --- OCR & Content Corrections ---

  collectPageCorrections() {
    if (!this.activeDoc) return;
    const page = this.activeDoc.pages[this.currentPageIndex];
    if (!page || !page.elements) return;

    const cards = this.elementsStreamContainer.querySelectorAll('.element-card');
    cards.forEach((card) => {
      const elemIdx = parseInt(card.dataset.elemIdx, 10);
      const elem = page.elements[elemIdx];
      if (!elem) return;

      if (elem.type === 'heading' || elem.type === 'paragraph') {
        const input = card.querySelector('.elem-content-input');
        if (input && input.value !== elem.content) {
          elem.content = input.value;
          elem.ocr_corrected = true;
        }
      } else if (elem.type === 'list') {
        const itemInputs = card.querySelectorAll('.list-item-input');
        const newItems = Array.from(itemInputs).map((inp) => inp.value);
        if (JSON.stringify(newItems) !== JSON.stringify(elem.items)) {
          elem.items = newItems;
          elem.ocr_corrected = true;
        }
      } else if (elem.type === 'table') {
        const hdrInputs = card.querySelectorAll('.table-hdr-input');
        if (hdrInputs.length) {
          elem.headers = Array.from(hdrInputs).map((inp) => inp.value);
        }
        const cellInputs = card.querySelectorAll('.table-cell-input');
        cellInputs.forEach((inp) => {
          const r = parseInt(inp.dataset.rowIdx, 10);
          const c = parseInt(inp.dataset.colIdx, 10);
          if (elem.rows && elem.rows[r]) {
            elem.rows[r][c] = inp.value;
          }
        });
      }
    });
  }

  async saveCorrections() {
    if (!this.activeDoc) return;
    this.collectPageCorrections();

    try {
      const updated = await StudioAPI.updateDocumentContent(this.activeDoc.document_id, this.activeDoc.pages);
      this.activeDoc = updated;
      this.renderDocumentUI();
      this.showToast('OCR and content corrections saved to server!');
    } catch (e) {
      this.showError(`Failed to save corrections: ${e.message}`);
    }
  }

  exportIntermediateJson() {
    if (!this.activeDoc) return;
    const jsonStr = JSON.stringify(this.activeDoc, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${this.activeDoc.document_id}_intermediate.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // --- Plotter Studio Engine Logic ---

  async loadInitialConfig() {
    if (this.textInput) {
      this.textInput.value = PRESETS.welcome;
    }
    try {
      const config = await StudioAPI.getCNCConfig();
      this.machineConfig = config.machine;
      this.fluidncConfig = config.fluidnc;
      this.populateSettingsForm();
    } catch (e) {
      console.warn('Using default machine settings:', e);
    }
    await this.pollFluidNCStatus();
    this.triggerPipelineDebounced();
  }

  // --- Stage 2: Image Vectorizer UI & Execution Handlers ---

  switchSourceMode(mode) {
    this.currentSourceMode = mode;
    this.sourceTextBtn?.classList.toggle('active', mode === 'text');
    this.sourceImageBtn?.classList.toggle('active', mode === 'image');
    this.sourceDocBtn?.classList.toggle('active', mode === 'document');

    if (this.textModeContainer) this.textModeContainer.style.display = mode === 'text' ? 'block' : 'none';
    if (this.imageModeContainer) this.imageModeContainer.style.display = mode === 'image' ? 'block' : 'none';
    if (this.docModeContainer) this.docModeContainer.style.display = mode === 'document' ? 'block' : 'none';

    if (mode === 'text') {
      this.triggerPipelineDebounced();
    } else if (mode === 'image') {
      if (this.pipelineData && this.vectorizationResult) {
        this.updatePlotterUI();
      this.toggleRasterComparisonOverlay();
      }
    } else if (mode === 'document') {
      if (this.pipelineData) {
        this.updatePlotterUI();
      this.toggleRasterComparisonOverlay();
      } else if (this.activeDoc) {
        this.sendActiveDocumentToPlotter();
      }
    }
  }

  async sendActiveDocumentToPlotter(targetPageNumber = null) {
    if (!this.activeDoc) {
      alert('Please upload or load a document in Document Engine first.');
      return;
    }

    const pageNum = targetPageNumber || (this.currentPageIndex + 1);

    try {
      this.showToast(`Converting document page ${pageNum} to plotter strokes...`);

      const marginL = parseFloat(this.docMarginLeftInput?.value || '15.0');
      const marginR = parseFloat(this.docMarginRightInput?.value || '15.0');
      const marginT = parseFloat(this.docMarginTopInput?.value || '15.0');
      const marginB = parseFloat(this.docMarginBottomInput?.value || '15.0');

      const options = {
        font_family: this.docFontFamilySelect?.value || 'hershey_sans',
        diagram_vector_mode: this.docDiagramModeSelect?.value || 'centerline',
        image_vector_mode: 'outline',
        auto_fit_bed: true,
        target_layout: {
          page_width_mm: 210.0,
          page_height_mm: 297.0,
          margin_left_mm: marginL,
          margin_right_mm: marginR,
          margin_top_mm: marginT,
          margin_bottom_mm: marginB,
        },
        machine: this.machineConfig || undefined,
      };

      const res = await StudioAPI.convertDocumentToPlotter(
        this.activeDoc.document_id,
        pageNum,
        options
      );

      this.pipelineData = res;

      // Update Document Plotter UI Panel
      if (this.plotterDocTitle) this.plotterDocTitle.textContent = res.filename;
      if (this.plotterDocBadge) {
        this.plotterDocBadge.className = `source-badge ${res.source_type}`;
        this.plotterDocBadge.textContent = res.source_type.toUpperCase();
      }
      if (this.plotterDocId) this.plotterDocId.textContent = `ID: ${res.document_id}`;

      // Update page selector dropdown
      if (this.plotterPageSelect) {
        this.plotterPageSelect.innerHTML = '';
        for (let p = 1; p <= res.total_pages; p++) {
          const opt = document.createElement('option');
          opt.value = p;
          opt.textContent = `Page ${p} of ${res.total_pages}`;
          if (p === res.page_number) opt.selected = true;
          this.plotterPageSelect.appendChild(opt);
        }
      }
      if (this.plotterPrevPageBtn) this.plotterPrevPageBtn.disabled = (res.page_number <= 1);
      if (this.plotterNextPageBtn) this.plotterNextPageBtn.disabled = (res.page_number >= res.total_pages);

      // Update Element breakdown stats
      if (this.statPlotHeadings) this.statPlotHeadings.textContent = res.element_counts.headings || 0;
      if (this.statPlotParagraphs) this.statPlotParagraphs.textContent = res.element_counts.paragraphs || 0;
      if (this.statPlotTables) this.statPlotTables.textContent = res.element_counts.tables || 0;
      if (this.statPlotGraphics) this.statPlotGraphics.textContent = (res.element_counts.diagrams || 0) + (res.element_counts.images || 0);

      // Update bed safety badge
      if (this.plotterBedSafetyBadge) {
        if (res.warnings && res.warnings.some(w => w.includes('scaled'))) {
          this.plotterBedSafetyBadge.textContent = 'Auto-Scaled to Fit Bed (300 × 220 mm)';
        } else {
          this.plotterBedSafetyBadge.textContent = 'Plotter Bed Safe (Within 300 × 220 mm)';
        }
      }

      // Switch view and tab
      this.switchMode('plotter_studio');
      this.switchSourceMode('document');
      this.updatePlotterUI();
      this.toggleRasterComparisonOverlay();
      this.showToast(`Document page ${res.page_number} converted and loaded into Plotter!`);

    } catch (err) {
      console.error('Failed to convert document to plotter:', err);
      alert(`Error converting document to plotter: ${err.message}`);
    }
  }

  changePlotterDocPage(delta) {
    if (!this.plotterPageSelect) return;
    const current = parseInt(this.plotterPageSelect.value, 10) || 1;
    const target = current + delta;
    if (target >= 1 && target <= (this.activeDoc?.pages?.length || 1)) {
      this.sendActiveDocumentToPlotter(target);
    }
  }

  handleImageFileSelect(file) {
    if (!file) return;

    // Validate image format (PNG, JPG/JPEG, WEBP)
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
    const validExts = ['.png', '.jpg', '.jpeg', '.webp'];
    const hasValidExt = validExts.some(ext => file.name.toLowerCase().endsWith(ext));

    if (!validTypes.includes(file.type) && !hasValidExt) {
      this.showVecStatus('Invalid file format. Please upload a PNG, JPG, or WEBP image.', 'error');
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      const dataUrl = e.target.result;
      const base64 = dataUrl.split(',')[1];
      const img = new Image();
      img.onload = () => {
        this.vectorizerImage = {
          file,
          dataUrl,
          base64,
          filename: file.name,
          width: img.naturalWidth,
          height: img.naturalHeight,
        };

        if (this.vecPreviewImg) this.vecPreviewImg.src = dataUrl;
        if (this.vecImageFilename) this.vecImageFilename.textContent = file.name;
        if (this.vecImageDimensions) this.vecImageDimensions.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
        if (this.vecPreviewContainer) this.vecPreviewContainer.style.display = 'block';
        if (this.vecImageDropzone) this.vecImageDropzone.style.display = 'none';
        this.hideVecStatus();
      };
      img.onerror = () => {
        this.showVecStatus('Failed to decode image data.', 'error');
      };
      img.src = dataUrl;
    };
    reader.onerror = () => {
      this.showVecStatus('Failed to read image file from disk.', 'error');
    };
    reader.readAsDataURL(file);
  }

  clearSelectedImage() {
    this.vectorizerImage = null;
    this.vectorizationResult = null;
    if (this.vecPreviewContainer) this.vecPreviewContainer.style.display = 'none';
    if (this.vecImageDropzone) this.vecImageDropzone.style.display = 'flex';
    if (this.vecFileInput) this.vecFileInput.value = '';
    if (this.vecStatsCard) this.vecStatsCard.style.display = 'none';
    this.hideVecStatus();
  }

  showVecStatus(msg, type = 'info') {
    if (!this.vecStatusAlert) return;
    this.vecStatusAlert.textContent = msg;
    this.vecStatusAlert.style.display = 'block';
    if (type === 'error') {
      this.vecStatusAlert.style.background = 'rgba(244, 63, 94, 0.15)';
      this.vecStatusAlert.style.color = 'var(--accent-rose)';
      this.vecStatusAlert.style.border = '1px solid rgba(244, 63, 94, 0.3)';
    } else if (type === 'success') {
      this.vecStatusAlert.style.background = 'rgba(16, 185, 129, 0.15)';
      this.vecStatusAlert.style.color = 'var(--accent-emerald)';
      this.vecStatusAlert.style.border = '1px solid rgba(16, 185, 129, 0.3)';
    } else {
      this.vecStatusAlert.style.background = 'rgba(6, 182, 212, 0.15)';
      this.vecStatusAlert.style.color = 'var(--accent-cyan)';
      this.vecStatusAlert.style.border = '1px solid rgba(6, 182, 212, 0.3)';
    }
  }

  hideVecStatus() {
    if (this.vecStatusAlert) this.vecStatusAlert.style.display = 'none';
  }

  async executeVectorization() {
    if (!this.vectorizerImage) {
      this.showVecStatus('Please select or drop a PNG or JPG image first.', 'error');
      return;
    }

    const mode = this.vecModeSelect?.value || 'centerline';
    const dpi = parseFloat(this.vecDpiInput?.value || '96');
    const maxSpur = parseFloat(this.vecSpurInput?.value || '0.20');
    const rdpEps = parseFloat(this.vecRdpInput?.value || '0.05');
    const fitMode = this.vecFitModeSelect?.value || 'contain';
    const optimizeTravel = this.vecOptimizeTravelCheck?.checked ?? true;

    // Loading State
    if (this.vectorizeBtn) {
      this.vectorizeBtn.disabled = true;
      this.vectorizeBtn.innerHTML = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin">
          <line x1="12" y1="2" x2="12" y2="6"></line>
          <line x1="12" y1="18" x2="12" y2="22"></line>
          <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line>
          <line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line>
          <line x1="2" y1="12" x2="6" y2="12"></line>
          <line x1="18" y1="12" x2="22" y2="12"></line>
          <line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line>
          <line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line>
        </svg>
        Vectorizing ${mode === 'centerline' ? 'Centerline' : 'Outline'}...`;
    }
    this.showVecStatus('Vectorizing raster image into physical CNC stroke paths...', 'info');

    try {
      const machineSettings = this.machineConfig || {
        profile_name: 'Standard Drawing Plotter',
        work_area_x_max: 300.0,
        work_area_y_max: 220.0,
        feed_rate_draw: 1800.0,
        feed_rate_travel: 3500.0,
        feed_rate_z: 600.0,
        feed_rate_z_rapid: 600.0,
        pen_mechanism: 'z_axis',
        pen_up_z: 5.0,
        pen_down_z: 0.0,
        pen_up_command: 'M5',
        pen_down_command: 'M3 S1000',
        pen_delay_ms: 50,
        origin_corner: 'top_left',
        optimize_travel: true,
        safe_park_x: 0.0,
        safe_park_y: 0.0,
      };
      const bedW = machineSettings.work_area_x_max || 300.0;
      const bedH = machineSettings.work_area_y_max || 220.0;
      const targetPageW = fitMode === 'raw_mm' ? 210.0 : Math.min(210.0, bedW);
      const targetPageH = fitMode === 'raw_mm' ? 297.0 : Math.min(297.0, bedH);

      const payload = {
        image_base64: this.vectorizerImage.base64,
        config: {
          mode,
          dpi,
          thinning_algorithm: this.vecThinningSelect?.value || 'rosenfeld',
          curve_fit_mode: this.vecCurveFitSelect?.value || 'bezier',
          bezier_epsilon_mm: parseFloat(this.vecBezierEpsInput?.value || '0.05'),
          curve_smoothness: parseFloat(this.vecSmoothnessInput?.value ?? '0.45'),
          snap_primitives: this.vecSnapPrimitivesCheck?.checked ?? true,
          subpixel_refine: this.vecSubpixelCheck?.checked ?? true,
          max_spur_length_mm: maxSpur,
          rdp_epsilon_mm: rdpEps,
          fit_mode: fitMode,
          optimize_travel: optimizeTravel,
          bed_width_mm: bedW,
          bed_height_mm: bedH,
          target_layout: {
            page_width_mm: targetPageW,
            page_height_mm: targetPageH,
            margin_top_mm: 15.0,
            margin_bottom_mm: 15.0,
            margin_left_mm: 15.0,
            margin_right_mm: 15.0,
          },
        },
      };

      // 1. Vectorize raster image via backend API
      const vecResponse = await StudioAPI.vectorizeImage(payload);
      const { result, rendered_strokes } = vecResponse;
      this.vectorizationResult = result;

      // Update vectorization statistics
      if (this.statVecStrokes) this.statVecStrokes.textContent = result.stroke_count;
      if (this.statVecPoints) this.statVecPoints.textContent = result.point_count;
      if (this.statVecSize) this.statVecSize.textContent = `${result.width_mm} × ${result.height_mm} mm`;
      if (this.vecStatsCard) this.vecStatsCard.style.display = 'flex';

      // 2. Generate Physical SVG Preview
      const svgOptions = {
        stroke_color: '#0284c7',
        stroke_width_mm: 0.35,
        show_page_bounds: true,
        show_margins: true,
        show_rapid_travel: this.showRapidToggle?.checked ?? false,
      };
      const svgOutput = await StudioAPI.generateSVG(rendered_strokes, svgOptions);

      // 3. Generate Validated G-code
      const gcodeOutput = await StudioAPI.generateGCode(rendered_strokes, machineSettings);

      // 4. Run Kinematic Toolpath Simulator
      const simResult = await StudioAPI.simulateToolpath(gcodeOutput.gcode, {
        pen_up_z: machineSettings.pen_up_z,
        rapid_feed_z: machineSettings.feed_rate_z_rapid || 600.0,
        rapid_feed_xy: machineSettings.feed_rate_travel || 3500.0,
      });

      // 5. Update UI Viewports & Telemetry
      this.pipelineData = {
        svg: svgOutput,
        gcode: gcodeOutput,
        simulation: simResult,
        rendered: rendered_strokes,
      };
      this.updatePlotterUI();
      this.toggleRasterComparisonOverlay();

      this.showVecStatus(
        `✓ Vectorization complete: ${result.stroke_count} strokes (${result.point_count} points) mapped to ${result.width_mm} × ${result.height_mm} mm`,
        'success'
      );
      this.showToast(`Vectorized ${result.stroke_count} strokes!`);
    } catch (err) {
      console.error('Vectorization error:', err);
      this.showVecStatus(`Vectorization failed: ${err.message}`, 'error');
    } finally {
      if (this.vectorizeBtn) {
        this.vectorizeBtn.disabled = false;
        this.vectorizeBtn.innerHTML = `
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polygon points="5 3 19 12 5 21 5 3"></polygon>
          </svg>
          Vectorize Image`;
      }
    }
  }

  async reRenderImageSVG() {
    if (!this.pipelineData?.rendered) return;
    try {
      const svgOptions = {
        stroke_color: '#0284c7',
        stroke_width_mm: 0.35,
        show_page_bounds: true,
        show_margins: true,
        show_rapid_travel: this.showRapidToggle?.checked ?? false,
      };
      const svgOutput = await StudioAPI.generateSVG(this.pipelineData.rendered, svgOptions);
      this.pipelineData.svg = svgOutput;
      this.svgMountPoint.innerHTML = svgOutput.svg_content;
    } catch (err) {
      console.error('Failed to re-render SVG:', err);
    }
  }

  triggerPipelineDebounced() {
    clearTimeout(this.debounceTimer);
    this.debounceTimer = setTimeout(() => this.triggerPipeline(), 300);
  }

  async triggerPipeline() {
    if (!this.textInput || this.currentSourceMode !== 'text') return;
    const machineSettings = this.machineConfig || {
      profile_name: 'Standard Plotter',
      work_area_x_max: 300.0,
      work_area_y_max: 220.0,
      feed_rate_draw: 1800.0,
      feed_rate_travel: 3500.0,
      feed_rate_z: 600.0,
      pen_mechanism: 'z_axis',
      pen_up_z: 5.0,
      pen_down_z: 0.0,
      pen_up_command: 'M5',
      pen_down_command: 'M3 S1000',
      pen_delay_ms: 50,
      origin_corner: 'top_left',
      optimize_travel: true,
      safe_park_x: 0.0,
      safe_park_y: 0.0,
    };
    const textLayout = {
      page_width_mm: Math.min(210.0, machineSettings.work_area_x_max || 300.0),
      page_height_mm: Math.min(297.0, machineSettings.work_area_y_max || 220.0),
      margin_top_mm: 20.0,
      margin_bottom_mm: 20.0,
      margin_left_mm: 20.0,
      margin_right_mm: 20.0,
    };
    const payload = {
      document: {
        text: this.textInput.value || ' ',
        format: 'raw',
        layout: textLayout,
      },
      rendering: {
        layout: textLayout,
        style: {
          font_family: this.fontFamilySelect.value,
          font_size_mm: parseFloat(this.fontSizeInput.value),
          line_spacing_mm: parseFloat(this.lineSpacingInput.value),
          letter_spacing_mm: parseFloat(this.letterSpacingInput.value),
          word_spacing_mm: parseFloat(this.wordSpacingInput?.value || '2.5'),
        },
        humanize: {
          enabled: this.humanizeEnabled.checked,
          baseline_jitter_mm: parseFloat(this.baselineJitterInput.value),
          character_slant_deg: parseFloat(this.slantInput.value),
          slant_jitter_deg: parseFloat(this.slantJitterInput.value),
          spacing_jitter_mm: parseFloat(this.spacingJitterInput?.value || '0.1'),
          random_seed: this.humanizeSeedInput?.value ? parseInt(this.humanizeSeedInput.value, 10) : 42,
        },
      },
      svg: {
        stroke_color: '#0284c7',
        stroke_width_mm: 0.35,
        show_page_bounds: true,
        show_margins: true,
        show_rapid_travel: this.showRapidToggle.checked,
      },
      machine: machineSettings,
    };

    try {
      this.pipelineData = await StudioAPI.executeFullPipeline(payload);
      this.updatePlotterUI();
      this.toggleRasterComparisonOverlay();
    } catch (e) {
      console.error('Pipeline error:', e);
    }
  }

  updatePlotterUI() {
    if (!this.pipelineData) return;
    const { svg, gcode } = this.pipelineData;
    this.svgMountPoint.innerHTML = svg.svg_content;

    const val = gcode.validation;
    if (this.validationPill) {
      if (val.is_valid) {
        this.validationPill.innerHTML = `<span class="status-dot"></span> Validated`;
        this.validationPill.title = 'G-code validated within CNC bed limits';
      } else {
        const errCount = val.errors ? val.errors.length : 0;
        this.validationPill.innerHTML = `<span class="status-dot offline"></span> Aborted (${errCount} errors)`;
        this.validationPill.title = (val.errors || []).slice(0, 3).join('\n');
      }
    }
    this.metricDrawDist.textContent = `${val.total_draw_distance_mm} mm`;
    this.metricRapidDist.textContent = `${val.total_rapid_distance_mm} mm`;
    this.metricEstTime.textContent = `${val.estimated_draw_time_seconds} s`;
    this.metricPenLifts.textContent = `${val.pen_lift_count}`;
    this.gcodeViewer.textContent = gcode.gcode;

    this.resetSim();
    if (this.activeTab === 'sim') {
      this.renderSimFrame();
    }
  }

  switchTab(tab) {
    this.activeTab = tab;
    if (tab === 'svg') {
      this.tabSvgBtn.classList.add('active');
      this.tabSimBtn.classList.remove('active');
      this.svgContainerWrapper.style.display = 'flex';
      this.simulatorCanvas.style.display = 'none';
      this.simulatorControlsBar.style.display = 'none';
      this.pauseSim();
    } else {
      this.tabSimBtn.classList.add('active');
      this.tabSvgBtn.classList.remove('active');
      this.svgContainerWrapper.style.display = 'none';
      this.simulatorCanvas.style.display = 'block';
      this.simulatorControlsBar.style.display = 'flex';
      this.resizeCanvas();
      this.renderSimFrame();
    }
  }

  resizeCanvas() {
    if (!this.simulatorCanvas) return;
    const rect = this.simulatorCanvas.parentElement.getBoundingClientRect();
    this.simulatorCanvas.width = rect.width;
    this.simulatorCanvas.height = rect.height;
    this.renderSimFrame();
  }

  toggleSimPlay() {
    if (this.simState.isPlaying) this.pauseSim();
    else this.playSim();
  }

  playSim() {
    if (!this.pipelineData?.simulation?.segments?.length) return;
    this.simState.isPlaying = true;
    this.simPlayPauseBtn.textContent = 'Pause';
    this.simLoop();
  }

  pauseSim() {
    this.simState.isPlaying = false;
    this.simPlayPauseBtn.textContent = 'Play';
    if (this.simState.animationFrameId) {
      cancelAnimationFrame(this.simState.animationFrameId);
      this.simState.animationFrameId = null;
    }
  }

  resetSim() {
    this.pauseSim();
    this.simState.currentSegmentIndex = 0;
    this.simState.currentSubProgress = 0.0;
    if (this.simScrubber) this.simScrubber.value = 0;
    this.renderSimFrame();
  }

  scrubSim(pct) {
    if (!this.pipelineData?.simulation?.segments?.length) return;
    const totalSegs = this.pipelineData.simulation.segments.length;
    this.simState.currentSegmentIndex = Math.min(totalSegs - 1, Math.floor((pct / 100) * totalSegs));
    this.simState.currentSubProgress = 0.0;
    this.renderSimFrame();
  }

  simLoop() {
    if (!this.simState.isPlaying) return;
    const segments = this.pipelineData?.simulation?.segments;
    if (!segments || this.simState.currentSegmentIndex >= segments.length) {
      this.pauseSim();
      return;
    }

    const step = Math.max(1, Math.floor(segments.length / 400));
    this.simState.currentSubProgress += 0.08 * (this.simState.playbackSpeed / 2.0);
    if (this.simState.currentSubProgress >= 1.0) {
      this.simState.currentSubProgress = 0.0;
      this.simState.currentSegmentIndex = Math.min(segments.length, this.simState.currentSegmentIndex + step);
    }

    const pct = Math.min(100, (this.simState.currentSegmentIndex / segments.length) * 100);
    if (this.simScrubber) this.simScrubber.value = pct;
    this.renderSimFrame();
    this.simState.animationFrameId = requestAnimationFrame(() => this.simLoop());
  }

  renderSimFrame() {
    if (!this.simulatorCanvas) return;
    const canvas = this.simulatorCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;

    ctx.clearRect(0, 0, w, h);

    const segments = this.pipelineData?.simulation?.segments;
    if (!segments || !segments.length) {
      ctx.fillStyle = '#64748b';
      ctx.font = '14px JetBrains Mono';
      ctx.textAlign = 'center';
      ctx.fillText('No toolpath simulation available.', w / 2, h / 2);
      return;
    }

    // Update progress time and segment counters (SIM-ISSUE-02, SIM-ISSUE-03)
    const curIdx = Math.min(this.simState.currentSegmentIndex, segments.length);
    if (this.simSegmentCount) {
      this.simSegmentCount.textContent = `${curIdx} / ${segments.length} segs`;
    }
    if (this.simProgressTime && this.pipelineData?.simulation) {
      const totalTime = this.pipelineData.simulation.total_time_seconds || 0.0;
      const progressFraction = segments.length > 0 ? (curIdx / segments.length) : 0;
      const currentTime = progressFraction * totalTime;
      this.simProgressTime.textContent = `${currentTime.toFixed(1)}s / ${totalTime.toFixed(1)}s`;
    }

    const layoutObj = this.pipelineData?.rendered?.layout || this.pipelineData?.svg;
    const pageWidth = layoutObj?.page_width_mm || layoutObj?.width_mm || 210.0;
    const pageHeight = layoutObj?.page_height_mm || layoutObj?.height_mm || 220.0;
    const isBottomLeft = (this.machineConfig?.origin_corner || 'top_left') === 'bottom_left';
    const bedYMax = this.machineConfig?.work_area_y_max || pageHeight;
    const flipRefY = isBottomLeft ? Math.min(bedYMax, pageHeight) : pageHeight;

    const scale = Math.min((w * 0.8) / pageWidth, (h * 0.85) / pageHeight);
    const offsetX = (w - pageWidth * scale) / 2;
    const offsetY = (h - pageHeight * scale) / 2;

    const toCanvasX = (mmX) => offsetX + mmX * scale;
    const toCanvasY = (mmY) => isBottomLeft ? (offsetY + (flipRefY - mmY) * scale) : (offsetY + mmY * scale);

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(toCanvasX(0), offsetY, pageWidth * scale, pageHeight * scale);

    let headX = toCanvasX(0);
    let headY = toCanvasY(0);

    // Batched path rendering to prevent canvas overhead on large files (SIM-ISSUE-01)
    const drawPaths = [];
    const rapidPaths = [];

    for (let i = 0; i <= this.simState.currentSegmentIndex && i < segments.length; i++) {
      const seg = segments[i];
      const isCurrent = i === this.simState.currentSegmentIndex;
      const progress = isCurrent ? this.simState.currentSubProgress : 1.0;

      const p1x = toCanvasX(seg.start_point[0]);
      const p1y = toCanvasY(seg.start_point[1]);
      const p2x = toCanvasX(seg.start_point[0] + (seg.end_point[0] - seg.start_point[0]) * progress);
      const p2y = toCanvasY(seg.start_point[1] + (seg.end_point[1] - seg.start_point[1]) * progress);

      headX = p2x;
      headY = p2y;

      if (seg.type === 'DRAW') {
        drawPaths.push([p1x, p1y, p2x, p2y]);
      } else if (seg.type === 'RAPID') {
        rapidPaths.push([p1x, p1y, p2x, p2y]);
      }
    }

    // 1. Draw all RAPID travel lines in a single batched stroke
    if (rapidPaths.length > 0) {
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.45)';
      ctx.lineWidth = 0.8;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      for (let i = 0; i < rapidPaths.length; i++) {
        const [x1, y1, x2, y2] = rapidPaths[i];
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 2. Draw all DRAW strokes in a single batched stroke
    if (drawPaths.length > 0) {
      ctx.strokeStyle = '#0284c7';
      ctx.lineWidth = 1.8;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < drawPaths.length; i++) {
        const [x1, y1, x2, y2] = drawPaths[i];
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
    }

    // 3. Draw active pen head cursor
    ctx.fillStyle = '#06b6d4';
    ctx.beginPath();
    ctx.arc(headX, headY, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  async pollFluidNCStatus() {
    try {
      const status = await StudioAPI.getFluidNCStatus();
      if (status.connected) {
        this.statusDot.className = status.is_mock ? 'status-dot mock' : 'status-dot';
        const label = status.is_mock ? `${status.state} (Simulated)` : `${status.state}`;
        const x = Array.isArray(status.mpos) ? status.mpos[0].toFixed(1) : '0.0';
        const y = Array.isArray(status.mpos) ? status.mpos[1].toFixed(1) : '0.0';
        this.statusText.textContent = `FluidNC: ${label} | Pos: (${x}, ${y})`;
      } else {
        this.statusDot.className = 'status-dot offline';
        this.statusText.textContent = `FluidNC: Offline (${status.message || 'Check IP in Settings'})`;
      }
    } catch {
      this.statusDot.className = 'status-dot offline';
      this.statusText.textContent = 'FluidNC: Offline (Connecting...)';
    }
  }

  async jog(cmd) {
    try {
      await StudioAPI.sendCNCCommand(cmd);
      await this.pollFluidNCStatus();
    } catch (e) {
      alert('Jog failed: ' + e.message);
    }
  }

  async streamJob() {
    if (!this.pipelineData?.gcode?.gcode) {
      alert('Please generate G-code first.');
      return;
    }
    try {
      await StudioAPI.streamJob(this.pipelineData.gcode.gcode);
      this.showToast('Job streamed to FluidNC!');
    } catch (e) {
      alert('Streaming error: ' + e.message);
    }
  }

  openSettings() {
    this.settingsModal.classList.add('active');
  }

  closeSettings() {
    this.settingsModal.classList.remove('active');
  }

  populateSettingsForm() {
    if (!this.machineConfig) return;
    document.getElementById('cfgProfileName').value = this.machineConfig.profile_name;
    document.getElementById('cfgWorkX').value = this.machineConfig.work_area_x_max;
    document.getElementById('cfgWorkY').value = this.machineConfig.work_area_y_max;
    document.getElementById('cfgFeedDraw').value = this.machineConfig.feed_rate_draw;
    document.getElementById('cfgFeedTravel').value = this.machineConfig.feed_rate_travel;
    document.getElementById('cfgPenMechanism').value = this.machineConfig.pen_mechanism;
    const cfgOriginEl = document.getElementById('cfgOriginCorner');
    if (cfgOriginEl) cfgOriginEl.value = this.machineConfig.origin_corner || 'top_left';
    document.getElementById('cfgPenUpZ').value = this.machineConfig.pen_up_z;
    document.getElementById('cfgPenDownZ').value = this.machineConfig.pen_down_z;
    document.getElementById('cfgPenUpCmd').value = this.machineConfig.pen_up_command;
    document.getElementById('cfgPenDownCmd').value = this.machineConfig.pen_down_command;
    document.getElementById('cfgPenDelay').value = this.machineConfig.pen_delay_ms;
    document.getElementById('cfgOptimizeTravel').checked = this.machineConfig.optimize_travel;
    const cfgEnableArcsEl = document.getElementById('cfgEnableArcs');
    if (cfgEnableArcsEl) cfgEnableArcsEl.checked = Boolean(this.machineConfig.enable_arcs);
    const cfgAutoClampBedEl = document.getElementById('cfgAutoClampBed');
    if (cfgAutoClampBedEl) cfgAutoClampBedEl.checked = Boolean(this.machineConfig.auto_clamp_bed);
  }

  async saveSettings() {
    const updatedMachine = {
      profile_name: document.getElementById('cfgProfileName').value,
      work_area_x_max: parseFloat(document.getElementById('cfgWorkX').value),
      work_area_y_max: parseFloat(document.getElementById('cfgWorkY').value),
      feed_rate_draw: parseFloat(document.getElementById('cfgFeedDraw').value),
      feed_rate_travel: parseFloat(document.getElementById('cfgFeedTravel').value),
      feed_rate_z: 600.0,
      feed_rate_z_rapid: this.machineConfig?.feed_rate_z_rapid || 600.0,
      pen_mechanism: document.getElementById('cfgPenMechanism').value,
      pen_up_z: parseFloat(document.getElementById('cfgPenUpZ').value),
      pen_down_z: parseFloat(document.getElementById('cfgPenDownZ').value),
      pen_up_command: document.getElementById('cfgPenUpCmd').value,
      pen_down_command: document.getElementById('cfgPenDownCmd').value,
      pen_delay_ms: parseInt(document.getElementById('cfgPenDelay').value, 10),
      origin_corner: document.getElementById('cfgOriginCorner')?.value || this.machineConfig?.origin_corner || 'top_left',
      optimize_travel: document.getElementById('cfgOptimizeTravel').checked,
      enable_arcs: document.getElementById('cfgEnableArcs')?.checked ?? Boolean(this.machineConfig?.enable_arcs),
      arc_tolerance_mm: this.machineConfig?.arc_tolerance_mm ?? 0.002,
      auto_clamp_bed: document.getElementById('cfgAutoClampBed')?.checked ?? Boolean(this.machineConfig?.auto_clamp_bed),
      safe_park_x: 0.0,
      safe_park_y: 0.0,
    };

    const updatedFluid = {
      ip_address: this.fluidncIpInput.value,
      port: 80,
      connection_type: 'http',
      use_mock: this.mockToggle.checked,
    };

    try {
      const res = await StudioAPI.updateCNCConfig(updatedMachine, updatedFluid);
      this.machineConfig = res.machine;
      this.fluidncConfig = res.fluidnc;
      this.closeSettings();
      this.showToast('Machine settings updated!');
      if (this.currentMode === 'plotter_studio') {
        if (this.currentSourceMode === 'text') this.triggerPipeline();
        else if (this.currentSourceMode === 'image' && this.vectorizerImage) this.executeVectorization();
        else if (this.currentSourceMode === 'document' && this.activeDoc) this.sendActiveDocumentToPlotter();
      }
    } catch (e) {
      alert('Save failed: ' + e.message);
    }
  }

  adjustZoom(factor) {
    this.zoomLevel = Math.max(0.2, Math.min(5.0, this.zoomLevel * factor));
    this.applyCanvasTransform();
  }

  resetZoomFit() {
    this.zoomLevel = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.applyCanvasTransform();
  }

  resetZoom100() {
    this.zoomLevel = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.applyCanvasTransform();
  }

  applyCanvasTransform() {
    if (this.svgContainerWrapper) {
      this.svgContainerWrapper.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoomLevel})`;
    }
  }

  async downloadRasterPNG() {
    if (!this.pipelineData?.rendered?.length) {
      this.showToast('No stroke geometry available to export.');
      return;
    }
    const dpi = parseInt(this.exportDpiSelect?.value || '600', 10);
    try {
      this.showToast(`Rendering ${dpi} DPI raster PNG...`);
      const blob = await StudioAPI.exportRasterPNG(this.pipelineData.rendered, dpi, 0.35, '#0284c7');
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `plotter_${dpi}dpi.png`;
      a.click();
      URL.revokeObjectURL(url);
      this.showToast(`Exported ${dpi} DPI PNG successfully.`);
    } catch (err) {
      console.error('Raster export error:', err);
      alert('PNG export failed: ' + err.message);
    }
  }

  toggleRasterComparisonOverlay() {
    const existing = document.getElementById('vecRasterOverlay');
    if (existing) existing.remove();

    if (!this.vecCompareToggle?.checked || !this.vectorizerImage?.dataUrl) return;

    if (this.svgMountPoint) {
      this.svgMountPoint.style.position = 'relative';
      const img = document.createElement('img');
      img.id = 'vecRasterOverlay';
      img.src = this.vectorizerImage.dataUrl;
      img.style.position = 'absolute';
      img.style.top = '0';
      img.style.left = '0';
      img.style.width = '100%';
      img.style.height = '100%';
      img.style.objectFit = 'contain';
      img.style.opacity = '0.40';
      img.style.pointerEvents = 'none';
      img.style.zIndex = '10';
      this.svgMountPoint.appendChild(img);
    }
  }

  stepSim(delta) {
    if (!this.pipelineData?.simulation?.segments?.length) return;
    this.pauseSim();
    const segments = this.pipelineData.simulation.segments;
    this.simState.currentSegmentIndex = Math.max(0, Math.min(segments.length - 1, this.simState.currentSegmentIndex + delta));
    this.simState.currentSubProgress = 1.0;
    const pct = Math.min(100, (this.simState.currentSegmentIndex / segments.length) * 100);
    if (this.simScrubber) this.simScrubber.value = pct;
    this.renderSimFrame();
  }

  async emergencyStop() {
    this.pauseSim();
    try {
      await StudioAPI.sendCNCCommand('M112');
      this.showToast('EMERGENCY STOP (M112) ACTIVATED!');
    } catch (e) {
      this.showToast('Emergency Stop Signal Sent (M112)');
    }
  }

  updateDocViewMode() {
    const mode = this.docViewModeSelect?.value || 'extracted';
    this.docViewMode = mode;
    if (mode === 'split' && this.activeDoc) {
      if (this.docOriginalPreviewPane) {
        this.docOriginalPreviewPane.style.display = 'block';
        if (this.docOriginalPreviewImg) {
          this.docOriginalPreviewImg.src = `/api/v1/documents/${this.activeDoc.document_id}/raw`;
        }
      }
      if (this.elementsStreamContainer) {
        this.elementsStreamContainer.style.display = 'block';
      }
    } else {
      if (this.docOriginalPreviewPane) this.docOriginalPreviewPane.style.display = 'none';
      if (this.elementsStreamContainer) this.elementsStreamContainer.style.display = 'block';
    }
  }
}

// Bootstrap on DOM Ready
function bootstrapStudioApp() {
  if (!window.studioApp) {
    try {
      window.studioApp = new StudioApp();
      console.log('CNC Handwriting Studio initialized successfully.');
    } catch (err) {
      console.error('Failed to instantiate StudioApp:', err);
    }
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrapStudioApp);
} else {
  bootstrapStudioApp();
}
