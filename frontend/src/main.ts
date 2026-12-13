import {
  downloadExcel,
  fetchHealth,
  getDefaultApiBaseUrl,
  recognizeImage,
  submitActiveLearningFeedback,
} from "./api";
import type {
  CellResult,
  FeedbackBatchResponse,
  HealthResponse,
  RecognitionMode,
  RecognitionResponse,
} from "./types";
import "./styles.css";

const ALLOWED_REGEX = /^[0-9.,-]*$/;
const SAMPLE_MATRIX = [
  ["12.45", "-0.38", "1,024.5", "0.0042"],
  ["15.80", "-1.12", "980.0", "0.0051"],
  ["18.22", "-2.05", "1,150.25", "0.0039"],
  ["21.90", "0.00", "1,290.8", "0.0047"],
];

interface AppState {
  apiBaseUrl: string;
  health: HealthResponse | null;
  healthError: string | null;
  selectedFile: File | null;
  previewUrl: string | null;
  mode: RecognitionMode;
  confidenceThreshold: number;
  loading: boolean;
  exporting: boolean;
  submittingAl: boolean;
  onlyReviewFocus: boolean;
  error: string | null;
  result: RecognitionResponse | null;
  cells: CellResult[];
  selectedCellId: string | null;
  lastFeedback: FeedbackBatchResponse | null;
}

function resolveInitialApiUrl(): string {
  const saved = localStorage.getItem("lab_ocr_api_url");
  const isRemoteHost = location.hostname !== "localhost" && location.hostname !== "127.0.0.1";
  if (saved && !(isRemoteHost && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(saved))) {
    return saved;
  }
  return getDefaultApiBaseUrl();
}

const state: AppState = {
  apiBaseUrl: resolveInitialApiUrl(),
  health: null,
  healthError: null,
  selectedFile: null,
  previewUrl: null,
  mode: "table",
  confidenceThreshold: 0.95,
  loading: false,
  exporting: false,
  submittingAl: false,
  onlyReviewFocus: false,
  error: null,
  result: null,
  cells: [],
  selectedCellId: null,
  lastFeedback: null,
};

function esc(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function buildSampleLabSheetFile(): Promise<File> {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement("canvas");
    canvas.width = 880;
    canvas.height = 460;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      reject(new Error("Canvas context unavailable"));
      return;
    }

    ctx.fillStyle = "#fafaf9";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const mx = 48;
    const my = 44;
    const rows = SAMPLE_MATRIX.length;
    const cols = SAMPLE_MATRIX[0].length;
    const cw = (canvas.width - mx * 2) / cols;
    const ch = (canvas.height - my * 2) / rows;

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 2.5;
    for (let r = 0; r <= rows; r++) {
      const y = my + r * ch;
      ctx.beginPath();
      ctx.moveTo(mx, y);
      ctx.lineTo(canvas.width - mx, y);
      ctx.stroke();
    }
    for (let c = 0; c <= cols; c++) {
      const x = mx + c * cw;
      ctx.beginPath();
      ctx.moveTo(x, my);
      ctx.lineTo(x, canvas.height - my);
      ctx.stroke();
    }

    ctx.fillStyle = "#0f172a";
    ctx.font = "600 28px 'Segoe Print', 'Comic Sans MS', sans-serif";
    ctx.textBaseline = "middle";
    SAMPLE_MATRIX.forEach((rowVals, r) => {
      rowVals.forEach((val, c) => {
        ctx.fillText(val, mx + c * cw + 24, my + r * ch + ch / 2);
      });
    });

    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Failed to create sample image"));
        return;
      }
      resolve(new File([blob], "sample_lab_measurement_sheet.png", { type: "image/png" }));
    }, "image/png");
  });
}

async function refreshHealth(): Promise<void> {
  try {
    state.healthError = null;
    state.health = await fetchHealth(state.apiBaseUrl);
  } catch (err) {
    state.health = null;
    state.healthError = err instanceof Error ? err.message : "백엔드 연결 실패";
  }
  render();
}

function selectFile(file: File): void {
  if (!file.type.startsWith("image/")) {
    state.error = "PNG, JPG, WebP 형식의 이미지 파일만 업로드할 수 있습니다.";
    render();
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    state.error = "이미지 크기는 최대 10MB 이하만 지원합니다.";
    render();
    return;
  }
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.selectedFile = file;
  state.previewUrl = URL.createObjectURL(file);
  state.result = null;
  state.cells = [];
  state.selectedCellId = null;
  state.error = null;
  state.lastFeedback = null;
  render();
}

async function runRecognition(): Promise<void> {
  if (!state.selectedFile || state.loading) return;
  state.loading = true;
  state.error = null;
  state.lastFeedback = null;
  render();
  try {
    const res = await recognizeImage(
      state.apiBaseUrl,
      state.selectedFile,
      state.mode,
      state.confidenceThreshold
    );
    state.result = res;
    state.cells = res.cells;
    const firstWarn = res.cells.find((c) => c.needs_review);
    state.selectedCellId = firstWarn?.cell_id ?? res.cells[0]?.cell_id ?? null;
  } catch (err) {
    state.error = err instanceof Error ? err.message : "숫자 인식 요청에 실패했습니다.";
  } finally {
    state.loading = false;
    render();
  }
}

async function handleDownloadExcel(): Promise<void> {
  if (!state.result || state.exporting) return;
  state.exporting = true;
  state.error = null;
  render();
  try {
    const stem = (state.selectedFile?.name || "lab_handwriting").replace(/\.[^.]+$/, "");
    await downloadExcel(state.apiBaseUrl, {
      filename: `${stem}_result.xlsx`,
      rows: state.result.rows,
      cols: state.result.cols,
      confidenceThreshold: state.result.confidence_threshold,
      cells: state.cells,
    });
  } catch (err) {
    state.error = err instanceof Error ? err.message : "엑셀 생성에 실패했습니다.";
  } finally {
    state.exporting = false;
    render();
  }
}

function getFeedbackTargets(): { targets: CellResult[]; editedCount: number; candidates: CellResult[] } {
  const candidates = state.cells.filter((c) => (c.edited || c.needs_review) && Boolean(c.crop_base64));
  const edited = state.cells.filter((c) => c.edited && Boolean(c.crop_base64));
  return {
    targets: edited.length > 0 ? edited : candidates,
    editedCount: edited.length,
    candidates,
  };
}

function handleDownloadLocalBundle(): void {
  const { targets } = getFeedbackTargets();
  if (targets.length === 0) return;
  const bundle = {
    exported_at: new Date().toISOString(),
    source_filename: state.selectedFile?.name || "lab_sheet.png",
    samples: targets.map((c) => ({
      cell_id: c.cell_id,
      row: c.row,
      col: c.col,
      original_text: c.original_text ?? c.text,
      corrected_text: c.text.trim(),
      confidence: c.confidence,
      crop_base64: c.crop_base64,
    })),
  };
  const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `active_learning_${Date.now()}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function handleSubmitFeedback(): Promise<void> {
  const { targets } = getFeedbackTargets();
  if (targets.length === 0 || state.submittingAl) return;
  state.submittingAl = true;
  state.error = null;
  render();
  try {
    state.lastFeedback = await submitActiveLearningFeedback(
      state.apiBaseUrl,
      state.selectedFile?.name || "lab_sheet.png",
      targets
    );
    await refreshHealth();
  } catch (err) {
    state.error = err instanceof Error ? err.message : "Active Learning 피드백 저장 실패";
  } finally {
    state.submittingAl = false;
    render();
  }
}

function renderStatusPills(): string {
  if (!state.health) {
    return `<span class="pill pill-err">${esc(state.healthError || "API 미연결")}</span>`;
  }
  const ok = state.health.status === "ok";
  return `
    <span class="pill ${ok ? "pill-ok" : "pill-warn"}">${ok ? "ONNX 준비완료" : "ONNX 모델 미배치"}</span>
    <span class="pill pill-neutral">탐지: ${state.health.detector_loaded ? "YOLO11 ONNX" : "격자 폴백"}</span>
    <span class="pill pill-neutral">문자집합: <code>${esc(state.health.allowed_chars)}</code></span>
  `;
}

function renderResults(): string {
  const res = state.result;
  if (!res) return "";

  const cellMap = new Map<string, CellResult>();
  for (const c of state.cells) cellMap.set(`${c.row}:${c.col}`, c);

  const selectedCell = state.cells.find((c) => c.cell_id === state.selectedCellId) ?? null;
  const lowConfCount = state.cells.filter((c) => c.needs_review && !c.edited).length;
  const editedCount = state.cells.filter((c) => c.edited).length;

  const overlayBoxes = state.cells
    .map((cell) => {
      const [x1, y1, x2, y2] = cell.bbox;
      const left = (x1 / res.image_width) * 100;
      const top = (y1 / res.image_height) * 100;
      const width = ((x2 - x1) / res.image_width) * 100;
      const height = ((y2 - y1) / res.image_height) * 100;
      const statusCls = cell.edited ? "box-edited" : cell.needs_review ? "box-warn" : "box-ok";
      const selCls = state.selectedCellId === cell.cell_id ? "box-selected" : "";
      return `
        <button type="button" class="bbox ${statusCls} ${selCls}" data-select-cell="${esc(cell.cell_id)}"
          style="left:${left}%;top:${top}%;width:${width}%;height:${height}%"
          title="R${cell.row + 1}C${cell.col + 1}: ${esc(cell.text)} (${(cell.confidence * 100).toFixed(1)}%)">
          <span class="bbox-tag">${esc(cell.text || "?")} (${Math.round(cell.confidence * 100)}%)</span>
        </button>`;
    })
    .join("");

  const headerCols = Array.from({ length: res.cols }, (_, c) => `<th>Col ${c + 1}</th>`).join("");
  const tableRows = Array.from({ length: res.rows }, (_, r) => {
    const tds = Array.from({ length: res.cols }, (_, c) => {
      const cell = cellMap.get(`${r}:${c}`);
      if (!cell) return `<td class="cell-empty">—</td>`;
      const isInvalid = !ALLOWED_REGEX.test(cell.text);
      const isWarn = cell.needs_review && !cell.edited;
      const dimmed = state.onlyReviewFocus && !isWarn && !cell.edited;
      const cls = [
        "cell-box",
        isWarn ? "cell-warn" : "",
        cell.edited ? "cell-edited" : "",
        isInvalid ? "cell-invalid" : "",
        state.selectedCellId === cell.cell_id ? "cell-selected" : "",
        dimmed ? "cell-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const pillCls = isWarn ? "pill-warn" : cell.edited ? "pill-edit" : "pill-ok";
      const pillTxt = cell.edited ? "수정됨" : `${(cell.confidence * 100).toFixed(1)}%`;
      return `
        <td class="${cls}" data-select-cell="${esc(cell.cell_id)}">
          <input type="text" class="cell-input mono" data-edit-cell="${esc(cell.cell_id)}"
            value="${esc(cell.text)}" aria-label="Row ${r + 1} Col ${c + 1}" />
          <div class="cell-footer">
            <span class="conf-pill ${pillCls}">${pillTxt}</span>
            ${isInvalid ? `<span class="invalid-hint">숫자·기호만 허용</span>` : ""}
          </div>
        </td>`;
    }).join("");
    return `<tr><th class="row-hdr">Row ${r + 1}</th>${tds}</tr>`;
  }).join("");

  const inspectorHtml = selectedCell
    ? `<div class="inspector-bar">
        <div class="inspector-meta">
          <strong>선택 셀: Row ${selectedCell.row + 1}, Col ${selectedCell.col + 1}</strong>
          <span class="mono">신뢰도: ${(selectedCell.confidence * 100).toFixed(1)}%${
            selectedCell.review_reason ? ` · 사유: ${esc(selectedCell.review_reason)}` : " · 정상"
          }</span>
        </div>
        ${
          selectedCell.crop_base64
            ? `<img src="${selectedCell.crop_base64}" alt="원본 크롭" class="crop-thumb" />`
            : ""
        }
      </div>`
    : "";

  const { targets, editedCount: alEdited, candidates } = getFeedbackTargets();
  const accumulated = state.lastFeedback?.total_accumulated ?? state.health?.active_learning_samples ?? 0;
  const progressPct = Math.min(100, Math.round((accumulated / 100) * 100));
  const localBtnLabel =
    alEdited > 0
      ? `수정 오답(.json) 로컬 저장 (${alEdited}건)`
      : `저신뢰도 후보(.json) 로컬 저장 (${candidates.length}건)`;

  const alCards =
    candidates.length > 0
      ? `<div class="al-grid">${candidates
          .slice(0, 12)
          .map(
            (c) => `
          <div class="al-item">
            ${c.crop_base64 ? `<img src="${c.crop_base64}" alt="${esc(c.cell_id)}" class="al-thumb" />` : ""}
            <div class="al-item-info">
              <div class="al-loc">R${c.row + 1}C${c.col + 1} · ${(c.confidence * 100).toFixed(1)}%</div>
              <div class="mono al-diff">${
                c.edited
                  ? `<span class="strike">${esc(c.original_text || "(공백)")}</span> → <strong>${esc(c.text)}</strong>`
                  : `<span>예측: ${esc(c.text || "(공백)")}</span>`
              }</div>
            </div>
          </div>`
          )
          .join("")}</div>`
      : `<p class="muted">현재 이미지에서 수집할 저신뢰도·수정 셀이 없습니다.</p>`;

  return `
    <div class="meta-banner">
      <span>탐지 엔진: <strong>${esc(res.detector_used)}</strong></span>
      <span>인식 모델: <strong>${esc(res.recognizer_architecture)}</strong></span>
      <span>표 크기: <strong class="mono">${res.rows} × ${res.cols}</strong></span>
      <span>평균 신뢰도: <strong class="mono">${(res.average_confidence * 100).toFixed(1)}%</strong></span>
      <span>CPU 추론 시간: <strong class="mono">${res.inference_ms.toFixed(0)} ms</strong></span>
    </div>

    <div class="workspace-split">
      <section class="card">
        <div class="card-header">
          <div>
            <h2>2. 영역 탐지 및 신뢰도 오버레이</h2>
            <p class="muted">박스를 클릭하면 우측 엑셀 셀과 연동됩니다. 주황색 테두리는 신뢰도 기준 미만 검수 대상입니다.</p>
          </div>
          <div class="legend">
            <span class="badge badge-ok">≥ 95% 정상</span>
            <span class="badge badge-warn">&lt; 95% 검수필요</span>
            <span class="badge badge-edit">사용자 수정</span>
          </div>
        </div>
        <div class="overlay-stage">
          <img src="${state.previewUrl || ""}" alt="업로드된 연구실 필기체 이미지" class="overlay-img" />
          <div class="overlay-boxes">${overlayBoxes}</div>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2>3. 인식 결과 미리보기 &amp; 엑셀(.xlsx) 내보내기</h2>
            <p class="muted">신뢰도 ${Math.round(res.confidence_threshold * 100)}% 미만 셀은 노란색으로 강조됩니다. 셀을 직접 클릭해 수정 후 엑셀로 내려받을 수 있습니다.</p>
          </div>
          <div class="header-actions">
            <label class="checkbox-toggle">
              <input type="checkbox" id="toggle-review-focus" ${state.onlyReviewFocus ? "checked" : ""} />
              <span>검수 필요 셀만 집중 강조</span>
            </label>
            <button type="button" class="btn btn-success" id="btn-export-xlsx" ${
              state.cells.length === 0 || state.exporting ? "disabled" : ""
            }>${state.exporting ? "엑셀 생성 중..." : "엑셀 (.xlsx) 다운로드"}</button>
          </div>
        </div>

        <div class="summary-strip">
          <div class="kpi"><span class="kpi-label">전체 셀</span><strong class="mono">${state.cells.length}</strong></div>
          <div class="kpi kpi-warn"><span class="kpi-label">미검수 저신뢰도</span><strong class="mono">${lowConfCount}</strong></div>
          <div class="kpi kpi-edit"><span class="kpi-label">사용자 수정 완료</span><strong class="mono">${editedCount}</strong></div>
        </div>

        ${inspectorHtml}

        <div class="table-scroll">
          <table class="result-table">
            <thead><tr><th class="row-hdr">행 \\ 열</th>${headerCols}</tr></thead>
            <tbody>${tableRows}</tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-header">
        <div>
          <h2>4. 정확도 지속 개선 (Active Learning 오답 수집)</h2>
          <p class="muted">신뢰도 95% 미만 또는 수정한 셀의 크롭 이미지를 수집해 <strong>100~200장</strong>이 모이면 로컬/Colab에서 재학습 후 <code>recognizer.onnx</code>만 교체해 재배포합니다.</p>
        </div>
        <div class="header-actions">
          <button type="button" class="btn btn-secondary" id="btn-al-local" ${targets.length === 0 ? "disabled" : ""}>${localBtnLabel}</button>
          <button type="button" class="btn btn-primary" id="btn-al-submit" ${
            targets.length === 0 || state.submittingAl ? "disabled" : ""
          }>${state.submittingAl ? "전송 중..." : "서버 원장에 저장"}</button>
        </div>
      </div>

      <div class="al-progress">
        <div class="al-progress-meta">
          <span>누적 오답 데이터: <strong class="mono">${accumulated}</strong> / 100~200장 (재학습 권장 구간)</span>
          <span class="mono">${progressPct}%</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${progressPct}%"></div></div>
      </div>

      ${
        state.lastFeedback
          ? `<div class="notice notice-ok">저장 완료: ${state.lastFeedback.saved_count}건 반영 (거부 ${
              state.lastFeedback.rejected_count
            }건) · 총 누적 <strong>${state.lastFeedback.total_accumulated}건</strong>${
              state.lastFeedback.retrain_recommended ? " — 100건 이상 누적되었습니다! 로컬/Colab 재학습을 진행하세요." : ""
            }</div>`
          : ""
      }
      ${alCards}
    </section>
  `;
}

function render(): void {
  const root = document.getElementById("root");
  if (!root) return;

  const activeEl = document.activeElement as HTMLInputElement | null;
  const focusedCellId = activeEl?.dataset?.editCell ?? null;
  const selStart = activeEl?.selectionStart ?? null;
  const selEnd = activeEl?.selectionEnd ?? null;

  root.innerHTML = `
    <div class="page">
      <header class="topbar">
        <div class="topbar-inner">
          <div>
            <h1>연구실 필기체 숫자 인식 &amp; 엑셀 변환기</h1>
            <p class="subtitle">초경량 CPU 전용 ONNX 추론 (YOLO11 + PARSeq/DigitCRNN) · 월 유지비 0원 서버리스 아키텍처</p>
          </div>
          <div class="status-cluster">
            <div class="api-input-group">
              <label for="api-url">Cloud Run API</label>
              <input id="api-url" type="url" value="${esc(state.apiBaseUrl)}" placeholder="https://lab-digit-ocr-api-xxx.a.run.app" />
              <button type="button" class="btn btn-sm" id="btn-check-health">확인</button>
            </div>
            <div class="status-pills">${renderStatusPills()}</div>
          </div>
        </div>
      </header>

      <main class="container">
        ${
          state.health && state.health.status === "models_missing"
            ? `<div class="notice notice-warn"><strong>모델 파일 안내:</strong> 백엔드 <code>backend/models/recognizer.onnx</code>가 아직 배치되지 않았습니다.</div>`
            : ""
        }
        ${state.error ? `<div class="notice notice-err">${esc(state.error)}</div>` : ""}

        <section class="card">
          <div class="card-header">
            <div>
              <h2>1. 손글씨 숫자 이미지 업로드</h2>
              <p class="muted">연구실 측정표·실험노트 사진 또는 스캔 이미지 (최대 10MB, 출력 문자집합: <code>0123456789.,-</code>)</p>
            </div>
            <button type="button" class="btn btn-secondary" id="btn-gen-sample" ${state.loading ? "disabled" : ""}>샘플 측정표 생성</button>
          </div>

          <div class="dropzone" id="dropzone" role="button" tabindex="0">
            <input id="file-input" type="file" accept="image/png,image/jpeg,image/webp" hidden />
            <div class="dropzone-content">
              <div class="dropzone-title">${
                state.selectedFile ? esc(state.selectedFile.name) : "여기로 이미지를 드래그하거나 클릭하여 선택"
              }</div>
              <div class="dropzone-sub">${
                state.selectedFile
                  ? `${(state.selectedFile.size / 1024).toFixed(1)} KB · 다른 이미지를 선택하려면 클릭하세요`
                  : "PNG / JPG / WebP 지원 · CPU 전용 ONNX 추론 (Cloud Run 서버리스)"
              }</div>
            </div>
          </div>

          <div class="controls-grid">
            <label class="field">
              <span>양식 탐지 모드</span>
              <select id="mode-select" ${state.loading ? "disabled" : ""}>
                <option value="table" ${state.mode === "table" ? "selected" : ""}>표/서식 자동 탐지 (YOLO11 ONNX 우선 + 격자 폴백)</option>
                <option value="grid" ${state.mode === "grid" ? "selected" : ""}>규칙 격자표 분할 (선 기반 셀 자동 분리)</option>
                <option value="single_sequence" ${state.mode === "single_sequence" ? "selected" : ""}>단일 숫자열 (한 줄 전체 인식)</option>
              </select>
            </label>

            <label class="field">
              <span>저신뢰도 검수 기준 (${Math.round(state.confidenceThreshold * 100)}%)</span>
              <div class="range-row">
                <input id="threshold-range" type="range" min="0.80" max="0.99" step="0.01" value="${state.confidenceThreshold.toFixed(2)}" ${
                  state.loading ? "disabled" : ""
                } />
                <span class="mono">${Math.round(state.confidenceThreshold * 100)}%</span>
              </div>
            </label>

            <div class="field action-field">
              <button type="button" class="btn btn-primary btn-lg" id="btn-recognize" ${
                !state.selectedFile || state.loading ? "disabled" : ""
              }>${state.loading ? "ONNX 숫자 인식 중..." : "숫자 인식 실행"}</button>
            </div>
          </div>
        </section>

        ${renderResults()}
      </main>
    </div>
  `;

  bindEvents();

  if (focusedCellId) {
    const input = root.querySelector<HTMLInputElement>(`input[data-edit-cell="${CSS.escape(focusedCellId)}"]`);
    if (input) {
      input.focus();
      if (selStart !== null && selEnd !== null) input.setSelectionRange(selStart, selEnd);
    }
  }
}

function bindEvents(): void {
  const apiInput = document.getElementById("api-url") as HTMLInputElement | null;
  apiInput?.addEventListener("input", () => {
    state.apiBaseUrl = apiInput.value;
    localStorage.setItem("lab_ocr_api_url", state.apiBaseUrl);
  });

  document.getElementById("btn-check-health")?.addEventListener("click", () => void refreshHealth());

  const fileInput = document.getElementById("file-input") as HTMLInputElement | null;
  fileInput?.addEventListener("change", () => {
    const first = fileInput.files?.[0];
    if (first) selectFile(first);
  });

  const dropzone = document.getElementById("dropzone");
  dropzone?.addEventListener("click", () => fileInput?.click());
  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  });
  dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragging");
    const first = e.dataTransfer?.files?.[0];
    if (first) selectFile(first);
  });

  document.getElementById("btn-gen-sample")?.addEventListener("click", async () => {
    const file = await buildSampleLabSheetFile();
    selectFile(file);
  });

  const modeSelect = document.getElementById("mode-select") as HTMLSelectElement | null;
  modeSelect?.addEventListener("change", () => {
    state.mode = modeSelect.value as RecognitionMode;
  });

  const range = document.getElementById("threshold-range") as HTMLInputElement | null;
  range?.addEventListener("input", () => {
    state.confidenceThreshold = parseFloat(range.value);
    render();
  });

  document.getElementById("btn-recognize")?.addEventListener("click", () => void runRecognition());

  document.querySelectorAll<HTMLElement>("[data-select-cell]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.selectCell || null;
      if (id && state.selectedCellId !== id) {
        state.selectedCellId = id;
        render();
      }
    });
  });

  document.querySelectorAll<HTMLInputElement>("input[data-edit-cell]").forEach((inp) => {
    inp.addEventListener("focus", () => {
      const id = inp.dataset.editCell || null;
      if (id && state.selectedCellId !== id) {
        state.selectedCellId = id;
        render();
      }
    });
    inp.addEventListener("input", () => {
      const id = inp.dataset.editCell;
      if (!id) return;
      state.cells = state.cells.map((c) => {
        if (c.cell_id !== id) return c;
        const orig = c.original_text ?? c.text;
        return { ...c, text: inp.value, edited: inp.value !== orig };
      });
      render();
    });
  });

  const focusToggle = document.getElementById("toggle-review-focus") as HTMLInputElement | null;
  focusToggle?.addEventListener("change", () => {
    state.onlyReviewFocus = focusToggle.checked;
    render();
  });

  document.getElementById("btn-export-xlsx")?.addEventListener("click", () => void handleDownloadExcel());
  document.getElementById("btn-al-local")?.addEventListener("click", () => handleDownloadLocalBundle());
  document.getElementById("btn-al-submit")?.addEventListener("click", () => void handleSubmitFeedback());
}

render();
void refreshHealth();
