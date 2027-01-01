const API_BASE = (() => {
  if (typeof window !== 'undefined') {
    const configured = window.__CNC_CONFIG__?.API_BASE_URL?.trim();
    if (configured) {
      return `${configured.replace(/\/+$/, '')}/api`;
    }
    const hostname = window.location.hostname || 'localhost';
    const port = window.location.port;
    const isSeparateDevServer = ['3000', '4173', '5173', '5500'].includes(port);
    if (!isSeparateDevServer) {
      return `${window.location.origin}/api`;
    }
    // Forward API calls to backend on 8000 when frontend runs on a separate static dev server
    return `http://${hostname}:8000/api`;
  }
  return 'http://localhost:8000/api';
})();

export class StudioAPI {
  // --- Pipeline APIs ---
  static async executeFullPipeline(payload) {
    const res = await fetch(`${API_BASE}/pipeline/end-to-end`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to process pipeline');
    }
    return await res.json();
  }

  static async getCNCConfig() {
    const res = await fetch(`${API_BASE}/cnc/config`);
    if (!res.ok) throw new Error('Failed to fetch CNC settings');
    return await res.json();
  }

  static async updateCNCConfig(machine, fluidnc) {
    const res = await fetch(`${API_BASE}/cnc/config`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ machine, fluidnc }),
    });
    if (!res.ok) throw new Error('Failed to update CNC settings');
    return await res.json();
  }

  static async getFluidNCStatus() {
    const res = await fetch(`${API_BASE}/cnc/status`);
    if (!res.ok) throw new Error('Failed to fetch FluidNC status');
    return await res.json();
  }

  static async sendCNCCommand(command) {
    const res = await fetch(`${API_BASE}/cnc/command`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command }),
    });
    if (!res.ok) throw new Error('Failed to send CNC command');
    return await res.json();
  }

  static async streamJob(gcode) {
    const res = await fetch(`${API_BASE}/cnc/stream-job`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gcode }),
    });
    if (!res.ok) throw new Error('Failed to stream G-code job');
    return await res.json();
  }

  // --- Stage 2: Image Vectorization & Toolpath Pipeline APIs ---
  static async vectorizeImage(payload) {
    const res = await fetch(`${API_BASE}/pipeline/vectorize-image`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Image vectorization failed');
    }
    return await res.json();
  }

  static async generateSVG(strokes, options = {}) {
    const res = await fetch(`${API_BASE}/pipeline/generate-svg`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strokes, options }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'SVG generation failed');
    }
    return await res.json();
  }

  static async exportRasterPNG(strokes, dpi = 600, strokeWidthMm = 0.35, strokeColor = '#0284c7') {
    const res = await fetch(`${API_BASE}/pipeline/export-raster-png`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        strokes,
        dpi,
        stroke_width_mm: strokeWidthMm,
        stroke_color: strokeColor,
        show_page_bounds: true,
        show_margins: true,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Raster PNG export failed');
    }
    return await res.blob();
  }

  static async generateGCode(strokes, machine) {
    const res = await fetch(`${API_BASE}/pipeline/generate-gcode`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strokes, machine }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'G-code generation failed');
    }
    return await res.json();
  }

  static async simulateToolpath(gcode, params = {}) {
    const res = await fetch(`${API_BASE}/pipeline/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        gcode,
        pen_up_z: params.pen_up_z != null ? params.pen_up_z : 5.0,
        rapid_feed_z: params.rapid_feed_z != null ? params.rapid_feed_z : 600.0,
        rapid_feed_xy: params.rapid_feed_xy != null ? params.rapid_feed_xy : 3500.0,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Toolpath simulation failed');
    }
    return await res.json();
  }

  // --- Document Processing Engine APIs (v1) ---

  static uploadDocument(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append('file', file);

      xhr.open('POST', `${API_BASE}/v1/documents/upload`);

      if (onProgress && xhr.upload) {
        xhr.upload.onprogress = (evt) => {
          if (evt.lengthComputable) {
            const percent = Math.round((evt.loaded / evt.total) * 100);
            onProgress(percent);
          }
        };
      }

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch (e) {
            resolve(xhr.responseText);
          }
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err.detail || 'Upload failed'));
          } catch {
            reject(new Error(`Upload failed with status ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error('Network error during upload'));
      xhr.send(formData);
    });
  }

  static async uploadPastedText(text, title = 'Pasted_Text') {
    const formData = new FormData();
    formData.append('pasted_text', text);
    formData.append('title', title);

    const res = await fetch(`${API_BASE}/v1/documents/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to submit pasted text');
    }
    return await res.json();
  }

  static async getDocument(docId) {
    const res = await fetch(`${API_BASE}/v1/documents/${docId}`);
    if (!res.ok) throw new Error('Failed to fetch document metadata');
    return await res.json();
  }

  static async extractDocument(docId, options = {}) {
    const res = await fetch(`${API_BASE}/v1/documents/${docId}/extract`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(options),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Extraction failed');
    }
    return await res.json();
  }

  static async getDocumentContent(docId) {
    const res = await fetch(`${API_BASE}/v1/documents/${docId}/content`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to fetch document content');
    }
    return await res.json();
  }

  static async updateDocumentContent(docId, pages) {
    const res = await fetch(`${API_BASE}/v1/documents/${docId}/content`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pages }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to update document content');
    }
    return await res.json();
  }

  static async deleteDocument(docId) {
    const res = await fetch(`${API_BASE}/v1/documents/${docId}`, {
      method: 'DELETE',
    });
    if (!res.ok) throw new Error('Failed to delete document');
    return await res.json();
  }

  static async loadSampleDocument(sampleName) {
    const res = await fetch(`${API_BASE}/v1/documents/load-sample/${sampleName}`, {
      method: 'POST',
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to load sample');
    }
    return await res.json();
  }

  static async listDocuments() {
    const res = await fetch(`${API_BASE}/v1/documents`);
    if (!res.ok) throw new Error('Failed to list documents');
    return await res.json();
  }

  // --- Document-to-Plotter Unified Integration API ---
  static async convertDocumentToPlotter(documentId, pageNumber = 1, options = {}) {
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
  }
}

if (typeof window !== 'undefined') {
  window.StudioAPI = StudioAPI;
}
