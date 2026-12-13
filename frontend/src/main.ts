import {
  downloadExcel,
  fetchHealth,
  getDefaultApiBaseUrl,
  recognizeImage,
  submitActiveLearningFeedback,
} from "./api";
import type {
  CellResult,
  HealthResponse,
  RecognitionMode,
  RecognitionResponse,
} from "./types";
import "./styles.css";

const ALLOWED_REGEX = /^[0-9.,-]*$/;
const LOCAL_BANK_KEY = "lab_ocr_learning_bank_v1";
const SAMPLE_MATRIX = [
  ["12.45", "-0.38", "1,024.5", "0.0042"],
  ["15.80", "-1.12", "980.0", "0.0051"],
  ["18.22", "-2.05", "1,150.25", "0.0039"],
  ["21.90", "0.00", "1,290.8", "0.0047"],
];

interface SavedCorrection {
  id: string;
  saved_at: string;
  source_filename: string;
  original_text: string;
  corrected_text: string;
  confidence: number;
  crop_base64: string;
}

interface AppState {
  apiBaseUrl: string;
  health: HealthResponse | null;
  healthLoading: boolean;
  showSettings: boolean;
  selectedFile: File | null;
  previewUrl: string | null;
  mode: RecognitionMode;
  confidenceThreshold: number;
  loading: boolean;
  exporting: boolean;
  savingAl: boolean;
  onlyReviewFocus: boolean;
  toast: { type: "ok" | "err"; text: string } | null;
  result: RecognitionResponse | null;
  cells: CellResult[];
  selectedCellId: string | null;
  learningBank: SavedCorrection[];
}

function resolveInitialApiUrl(): string {
  const saved = localStorage.getItem("lab_ocr_api_url");
  const isRemoteHost = location.hostname !== "localhost" && location.hostname !== "127.0.0.1";
  if (saved && !(isRemoteHost && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(saved))) {
    return saved;
  }
  return getDefaultApiBaseUrl();
}

function loadLearningBank(): SavedCorrection[] {
  try {
    const raw = localStorage.getItem(LOCAL_BANK_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function persistLearningBank(items: SavedCorrection[]): void {
  try {
    localStorage.setItem(LOCAL_BANK_KEY, JSON.stringify(items.slice(-250)));
  } catch {
    // ignore storage quota overflow
  }
}

const state: AppState = {
  apiBaseUrl: resolveInitialApiUrl(),
  health: null,
  healthLoading: true,
  showSettings: false,
  selectedFile: null,
  previewUrl: null,
  mode: "table",
  confidenceThreshold: 0.95,
  loading: false,
  exporting: false,
  savingAl: false,
  onlyReviewFocus: false,
  toast: null,
  result: null,
  cells: [],
  selectedCellId: null,
  learningBank: loadLearningBank(),
};

function esc(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setToast(type: "ok" | "err", text: string): void {
  state.toast = { type, text };
  render();
}

function buildSampleLabSheetFile(): Promise<File> {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement("canvas");
    canvas.width = 880;
    canvas.height = 460;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      reject(new Error("Canvas unavailable"));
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
        reject(new Error("샘플 생성 실패"));
        return;
      }
      resolve(new File([blob], "sample_lab_sheet.png", { type: "image/png" }));
    }, "image/png");
  });
}

async function refreshHealth(): Promise<void> {
  state.healthLoading = true;
  render();
  try {
    state.health = await fetchHealth(state.apiBaseUrl);
  } catch {
    state.health = null;
  } finally {
    state.healthLoading = false;
    render();
  }
}

async function acceptFileAndRecognize(file: File): Promise<void> {
  if (!file.type.startsWith("image/")) {
    setToast("err", "PNG, JPG, WebP 이미지 파일만 올릴 수 있습니다.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    setToast("err", "이미지 크기는 10MB 이하만 지원합니다.");
    return;
  }
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.selectedFile = file;
  state.previewUrl = URL.createObjectURL(file);
  state.toast = null;
  await runRecognition();
}

async function runRecognition(): Promise<void> {
  if (!state.selectedFile || state.loading) return;
  state.loading = true;
  state.toast = null;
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
    state.result = null;
    state.cells = [];
    state.toast = {
      type: "err",
      text: err instanceof Error ? err.message : "인식에 실패했습니다. 잠시 후 다시 시도해 주세요.",
    };
  } finally {
    state.loading = false;
    render();
  }
}

function resetToUpload(): void {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.selectedFile = null;
  state.previewUrl = null;
  state.result = null;
  state.cells = [];
  state.selectedCellId = null;
  state.onlyReviewFocus = false;
  state.toast = null;
  render();
}

function jumpToNextReviewCell(): void {
  const reviewCells = state.cells.filter((c) => c.needs_review && !c.edited);
  if (reviewCells.length === 0) return;
  const curIdx = reviewCells.findIndex((c) => c.cell_id === state.selectedCellId);
  const next = reviewCells[(curIdx + 1) % reviewCells.length];
  selectCell(next.cell_id, true);
}

function selectCell(cellId: string, focusInput = false): void {
  state.selectedCellId = cellId;
  // Lightweight DOM sync without wiping table inputs
  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.classList.toggle("box-selected", el.dataset.bboxId === cellId);
  });
  document.querySelectorAll<HTMLElement>("[data-cell-td]").forEach((td) => {
    td.classList.toggle("is-selected", td.dataset.cellTd === cellId);
  });
  updateFocusStrip();
  if (focusInput) {
    const inp = document.querySelector<HTMLInputElement>(`input[data-edit-cell="${CSS.escape(cellId)}"]`);
    if (inp) {
      inp.focus();
      inp.select();
    }
  }
}

function updateFocusStrip(): void {
  const strip = document.getElementById("focus-strip");
  if (!strip) return;
  const sel = state.cells.find((c) => c.cell_id === state.selectedCellId);
  if (!sel) {
    strip.innerHTML = "";
    return;
  }
  const statusText = sel.edited
    ? "수정됨"
    : sel.needs_review
      ? `확인 필요 (${(sel.confidence * 100).toFixed(1)}%)`
      : `신뢰도 ${(sel.confidence * 100).toFixed(1)}%`;
  strip.innerHTML = `
    <div class="focus-info">
      <span class="focus-coord mono">${sel.row + 1}행 ${sel.col + 1}열</span>
      <span class="focus-conf">${statusText}</span>
    </div>
    ${sel.crop_base64 ? `<img src="${sel.crop_base64}" alt="선택 셀 원본" class="crop-thumb" />` : ""}
  `;
}

function syncCellVisual(cell: CellResult): void {
  const td = document.querySelector<HTMLElement>(`[data-cell-td="${CSS.escape(cell.cell_id)}"]`);
  const bbox = document.querySelector<HTMLElement>(`[data-bbox-id="${CSS.escape(cell.cell_id)}"]`);
  const invalid = !ALLOWED_REGEX.test(cell.text);
  const warn = cell.needs_review && !cell.edited;

  if (td) {
    td.classList.toggle("is-warn", warn);
    td.classList.toggle("is-edited", cell.edited);
    td.classList.toggle("is-invalid", invalid);
    const sub = td.querySelector(".cell-sub");
    if (sub) {
      sub.innerHTML = invalid
        ? `<span class="tag-err">숫자·기호만</span>`
        : cell.edited
          ? `<span class="tag-edit">수정됨</span>`
          : warn
            ? `<span class="tag-warn">${(cell.confidence * 100).toFixed(0)}%</span>`
            : `<span class="tag-ok">${(cell.confidence * 100).toFixed(0)}%</span>`;
    }
  }
  if (bbox) {
    bbox.classList.toggle("box-warn", warn);
    bbox.classList.toggle("box-edited", cell.edited);
    bbox.title = `${cell.row + 1}행 ${cell.col + 1}열: ${cell.text}`;
  }
  updateSummaryChips();
  updateFocusStrip();
}

function updateSummaryChips(): void {
  const lowN = state.cells.filter((c) => c.needs_review && !c.edited).length;
  const edN = state.cells.filter((c) => c.edited).length;
  const lowEl = document.getElementById("stat-low");
  const edEl = document.getElementById("stat-edited");
  const jumpBtn = document.getElementById("btn-jump-review") as HTMLButtonElement | null;
  const saveBtn = document.getElementById("btn-save-learning") as HTMLButtonElement | null;
  if (lowEl) lowEl.textContent = String(lowN);
  if (edEl) edEl.textContent = String(edN);
  if (jumpBtn) {
    jumpBtn.disabled = lowN === 0;
    jumpBtn.textContent = lowN > 0 ? `다음 확인 셀 (${lowN})` : "모두 확인됨";
  }
  if (saveBtn) {
    saveBtn.disabled = edN === 0 || state.savingAl;
    saveBtn.textContent = state.savingAl ? "저장 중..." : `수정 ${edN}건 오답 저장`;
  }
}

async function copyTableToClipboard(): Promise<void> {
  if (!state.result) return;
  const map = new Map<string, string>();
  for (const c of state.cells) map.set(`${c.row}:${c.col}`, c.text);
  const lines: string[] = [];
  for (let r = 0; r < state.result.rows; r++) {
    const rowVals: string[] = [];
    for (let c = 0; c < state.result.cols; c++) {
      rowVals.push(map.get(`${r}:${c}`) ?? "");
    }
    lines.push(rowVals.join("\t"));
  }
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    setToast("ok", "표가 복사되었습니다. 엑셀이나 스프레드시트에 바로 붙여넣기(Ctrl+V)하세요.");
  } catch {
    setToast("err", "클립보드 복사에 실패했습니다.");
  }
}

async function handleDownloadExcel(): Promise<void> {
  if (!state.result || state.exporting) return;
  state.exporting = true;
  render();
  try {
    const stem = (state.selectedFile?.name || "lab_digits").replace(/\.[^.]+$/, "");
    await downloadExcel(state.apiBaseUrl, {
      filename: `${stem}_result.xlsx`,
      rows: state.result.rows,
      cols: state.result.cols,
      confidenceThreshold: state.result.confidence_threshold,
      cells: state.cells,
    });
    state.toast = { type: "ok", text: "엑셀(.xlsx) 파일을 다운로드했습니다." };
  } catch (err) {
    state.toast = {
      type: "err",
      text: err instanceof Error ? err.message : "엑셀 생성에 실패했습니다.",
    };
  } finally {
    state.exporting = false;
    render();
  }
}

async function handleSaveCorrections(): Promise<void> {
  const edited = state.cells.filter((c) => c.edited && Boolean(c.crop_base64) && ALLOWED_REGEX.test(c.text) && c.text.trim().length > 0);
  if (edited.length === 0 || state.savingAl) return;

  state.savingAl = true;
  render();

  const srcName = state.selectedFile?.name || "lab_sheet.png";
  const now = new Date().toISOString();
  const existingIds = new Set(state.learningBank.map((x) => `${x.source_filename}:${x.id}`));
  const nextBank = [...state.learningBank];

  for (const c of edited) {
    const key = `${srcName}:${c.cell_id}`;
    const entry: SavedCorrection = {
      id: c.cell_id,
      saved_at: now,
      source_filename: srcName,
      original_text: c.original_text ?? "",
      corrected_text: c.text.trim(),
      confidence: c.confidence,
      crop_base64: c.crop_base64 as string,
    };
    if (existingIds.has(key)) {
      const idx = nextBank.findIndex((x) => `${x.source_filename}:${x.id}` === key);
      if (idx >= 0) nextBank[idx] = entry;
    } else {
      nextBank.push(entry);
      existingIds.add(key);
    }
  }
  state.learningBank = nextBank;
  persistLearningBank(nextBank);

  // Best-effort sync to backend ledger as well
  try {
    await submitActiveLearningFeedback(state.apiBaseUrl, srcName, edited);
  } catch {
    // local accumulator already saved safely
  }

  state.savingAl = false;
  state.toast = {
    type: "ok",
    text: `수정 오답 ${edited.length}건을 저장했습니다 (누적 ${state.learningBank.length} / 100건).`,
  };
  render();
}

function handleExportLearningJson(): void {
  if (state.learningBank.length === 0) return;
  const payload = {
    exported_at: new Date().toISOString(),
    count: state.learningBank.length,
    samples: state.learningBank,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `lab_ocr_corrections_${state.learningBank.length}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function handleCellKeyNav(e: KeyboardEvent, row: number, col: number): void {
  if (!state.result) return;
  let nextR = row;
  let nextC = col;
  if (e.key === "Enter") {
    e.preventDefault();
    nextR = row + 1 < state.result.rows ? row + 1 : 0;
    if (nextR === 0 && col + 1 < state.result.cols) nextC = col + 1;
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    nextR = Math.min(state.result.rows - 1, row + 1);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    nextR = Math.max(0, row - 1);
  } else {
    return;
  }
  const target = state.cells.find((c) => c.row === nextR && c.col === nextC);
  if (target) selectCell(target.cell_id, true);
}

function renderStatusDot(): string {
  if (state.healthLoading) {
    return `<span class="status-dot-pill"><span class="dot dot-warn"></span>연결 중</span>`;
  }
  if (state.health?.status === "ok") {
    return `<span class="status-dot-pill"><span class="dot dot-ok"></span>준비됨</span>`;
  }
  return `<span class="status-dot-pill"><span class="dot dot-err"></span>오프라인</span>`;
}

function renderSettingsDrawer(): string {
  if (!state.showSettings) return "";
  return `
    <div class="settings-drawer">
      <label class="setting-field">
        <span>API 서버 주소</span>
        <input id="api-url" type="url" value="${esc(state.apiBaseUrl)}" />
      </label>
      <label class="setting-field">
        <span>확인 필요 기준 (${Math.round(state.confidenceThreshold * 100)}% 미만 강조)</span>
        <div class="range-inline">
          <input id="threshold-range" type="range" min="0.80" max="0.99" step="0.01" value="${state.confidenceThreshold.toFixed(2)}" />
          <span class="mono">${Math.round(state.confidenceThreshold * 100)}%</span>
        </div>
      </label>
      <div style="display:flex;gap:6px">
        <button type="button" class="btn btn-primary btn-sm" id="btn-apply-settings">적용</button>
        <button type="button" class="btn btn-ghost btn-sm" id="btn-close-settings">닫기</button>
      </div>
    </div>
  `;
}

function renderUploadHero(): string {
  return `
    <div class="upload-hero">
      <div class="dropzone" id="dropzone" role="button" tabindex="0">
        <input id="file-input" type="file" accept="image/png,image/jpeg,image/webp" hidden />
        <div class="drop-icon" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
        </div>
        <p class="drop-title">손글씨 숫자 사진을 올려주세요</p>
        <p class="drop-hint">드래그 · 클릭 · <span class="mono">Ctrl+V</span> 붙여넣기 즉시 자동 인식</p>
        <div class="drop-actions">
          <button type="button" class="btn btn-primary" id="btn-pick-file">사진 선택</button>
          <button type="button" class="btn btn-ghost" id="btn-sample">샘플 표로 체험</button>
        </div>
      </div>
    </div>
  `;
}

function renderLoading(): string {
  return `
    <div class="loading-card">
      <div class="spinner"></div>
      <p class="loading-title">숫자를 읽고 있습니다...</p>
      <p class="loading-sub">${esc(state.selectedFile?.name || "")}</p>
    </div>
  `;
}

function renderWorkspace(): string {
  const res = state.result!;
  const map = new Map<string, CellResult>();
  for (const c of state.cells) map.set(`${c.row}:${c.col}`, c);

  const lowN = state.cells.filter((c) => c.needs_review && !c.edited).length;
  const edN = state.cells.filter((c) => c.edited).length;

  const boxes = state.cells
    .map((c) => {
      const [x1, y1, x2, y2] = c.bbox;
      const left = (x1 / res.image_width) * 100;
      const top = (y1 / res.image_height) * 100;
      const width = ((x2 - x1) / res.image_width) * 100;
      const height = ((y2 - y1) / res.image_height) * 100;
      const cls = [
        "bbox",
        c.edited ? "box-edited" : c.needs_review ? "box-warn" : "",
        state.selectedCellId === c.cell_id ? "box-selected" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return `<button type="button" class="${cls}" data-bbox-id="${esc(c.cell_id)}"
        style="left:${left}%;top:${top}%;width:${width}%;height:${height}%"
        title="${c.row + 1}행 ${c.col + 1}열: ${esc(c.text)}"></button>`;
    })
    .join("");

  const hdrs = Array.from({ length: res.cols }, (_, c) => `<th>${c + 1}열</th>`).join("");
  const rowsHtml = Array.from({ length: res.rows }, (_, r) => {
    const tds = Array.from({ length: res.cols }, (_, c) => {
      const cell = map.get(`${r}:${c}`);
      if (!cell) return `<td class="cell-empty">—</td>`;
      const inv = !ALLOWED_REGEX.test(cell.text);
      const warn = cell.needs_review && !cell.edited;
      const dim = state.onlyReviewFocus && !warn && !cell.edited;
      const cls = [
        "cell-td",
        warn ? "is-warn" : "",
        cell.edited ? "is-edited" : "",
        inv ? "is-invalid" : "",
        state.selectedCellId === cell.cell_id ? "is-selected" : "",
        dim ? "is-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const sub = inv
        ? `<span class="tag-err">숫자·기호만</span>`
        : cell.edited
          ? `<span class="tag-edit">수정됨</span>`
          : warn
            ? `<span class="tag-warn">${(cell.confidence * 100).toFixed(0)}%</span>`
            : `<span class="tag-ok">${(cell.confidence * 100).toFixed(0)}%</span>`;
      return `
        <td class="${cls}" data-cell-td="${esc(cell.cell_id)}">
          <input type="text" class="cell-input mono" data-edit-cell="${esc(cell.cell_id)}"
            data-row="${r}" data-col="${c}" value="${esc(cell.text)}" aria-label="${r + 1}행 ${c + 1}열" />
          <div class="cell-sub">${sub}</div>
        </td>`;
    }).join("");
    return `<tr><th class="row-hdr">${r + 1}</th>${tds}</tr>`;
  }).join("");

  const editedList = state.cells.filter((c) => c.edited);
  const bankN = state.learningBank.length;
  const bankPct = Math.min(100, Math.round((bankN / 100) * 100));

  return `
    <div class="action-bar">
      <div class="action-left">
        <span class="stat-chip mono">${res.rows}×${res.cols} (${state.cells.length}칸)</span>
        <span class="stat-chip ${lowN > 0 ? "stat-chip-warn" : "stat-chip-ok"}">
          확인 필요 <strong id="stat-low" class="mono">${lowN}</strong>
        </span>
        <span class="stat-chip stat-chip-edit">
          수정 <strong id="stat-edited" class="mono">${edN}</strong>
        </span>
        <button type="button" class="btn btn-warn-soft btn-sm" id="btn-jump-review" ${lowN === 0 ? "disabled" : ""}>
          ${lowN > 0 ? `다음 확인 셀 (${lowN})` : "모두 확인됨"}
        </button>
        <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-focus">
          ${state.onlyReviewFocus ? "전체 보기" : "확인 셀만 보기"}
        </button>
      </div>
      <div class="action-right">
        <button type="button" class="btn btn-ghost btn-sm" id="btn-new-photo">다른 사진</button>
        <button type="button" class="btn btn-ghost btn-sm" id="btn-copy-tsv">표 복사</button>
        <button type="button" class="btn btn-success btn-sm" id="btn-export-xlsx" ${state.exporting ? "disabled" : ""}>
          ${state.exporting ? "생성 중..." : "엑셀(.xlsx) 다운로드"}
        </button>
      </div>
    </div>

    <div class="workspace">
      <section class="panel">
        <div class="panel-head">
          <span>원본 이미지</span>
          <span class="mono" style="font-size:0.75rem;color:var(--muted)">${esc(state.selectedFile?.name || "")}</span>
        </div>
        <div class="panel-body">
          <div class="overlay-stage">
            <img src="${state.previewUrl || ""}" alt="원본 이미지" class="overlay-img" />
            <div class="overlay-boxes">${boxes}</div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <span>인식 결과 (클릭해 바로 수정)</span>
          <span class="mono" style="font-size:0.75rem;color:var(--muted)">평균 ${(res.average_confidence * 100).toFixed(1)}%</span>
        </div>
        <div class="panel-body">
          <div id="focus-strip" class="focus-strip"></div>
          <div class="table-wrap">
            <table class="sheet-table">
              <thead><tr><th class="row-hdr"></th>${hdrs}</tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
          <div class="kbd-hint">
            <span>Enter · ↑↓ 셀 이동</span>
            <span>노란 칸 = 확인 필요 · 파란 칸 = 수정됨</span>
          </div>
        </div>
      </section>
    </div>

    <section class="learning-bar">
      <div class="learning-top">
        <div class="learning-meta">
          <strong>오답 학습 누적</strong>
          <div class="mini-progress"><div class="mini-progress-fill" style="width:${bankPct}%"></div></div>
          <span class="mono">${bankN} / 100건</span>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button type="button" class="btn btn-primary btn-sm" id="btn-save-learning" ${
            edN === 0 || state.savingAl ? "disabled" : ""
          }>${state.savingAl ? "저장 중..." : `수정 ${edN}건 오답 저장`}</button>
          <button type="button" class="btn btn-ghost btn-sm" id="btn-export-learning" ${bankN === 0 ? "disabled" : ""}>
            학습 JSON 받기 (${bankN})
          </button>
          ${
            bankN > 0
              ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-clear-learning">비우기</button>`
              : ""
          }
        </div>
      </div>
      ${
        editedList.length > 0
          ? `<div class="al-chips">${editedList
              .slice(0, 8)
              .map(
                (c) => `
              <span class="al-chip">
                ${c.crop_base64 ? `<img src="${c.crop_base64}" alt="" />` : ""}
                <span class="mono"><span class="strike">${esc(c.original_text || "")}</span> → <strong>${esc(c.text)}</strong></span>
              </span>`
              )
              .join("")}</div>`
          : ""
      }
    </section>
  `;
}

function render(): void {
  const root = document.getElementById("root");
  if (!root) return;

  root.innerHTML = `
    <header class="header">
      <div class="header-inner">
        <div class="brand">
          <div class="brand-mark" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4">
              <rect x="3" y="3" width="18" height="18" rx="3"/>
              <line x1="3" y1="9" x2="21" y2="9"/>
              <line x1="3" y1="15" x2="21" y2="15"/>
              <line x1="10" y1="3" x2="10" y2="21"/>
            </svg>
          </div>
          <h1 class="brand-title">필기체 숫자 → 엑셀</h1>
        </div>

        <div class="header-right">
          <div class="segmented" role="group" aria-label="인식 모드">
            <button type="button" class="seg-btn ${state.mode === "table" ? "active" : ""}" data-mode="table">표</button>
            <button type="button" class="seg-btn ${state.mode === "single_sequence" ? "active" : ""}" data-mode="single_sequence">단일 숫자</button>
          </div>
          ${renderStatusDot()}
          <button type="button" class="btn btn-icon" id="btn-settings" title="설정" aria-label="설정">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="3"/>
              <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
            </svg>
          </button>
        </div>
      </div>
    </header>

    <main class="main">
      ${renderSettingsDrawer()}
      ${
        state.toast
          ? `<div class="toast ${state.toast.type === "ok" ? "toast-ok" : "toast-err"}">
              <span>${esc(state.toast.text)}</span>
              <button type="button" class="btn btn-sm" style="background:transparent;color:inherit;padding:2px 6px" id="btn-dismiss-toast">✕</button>
            </div>`
          : ""
      }
      ${state.loading ? renderLoading() : state.result ? renderWorkspace() : renderUploadHero()}
    </main>
  `;

  if (state.result) updateFocusStrip();
  bindEvents();
}

function bindEvents(): void {
  document.getElementById("btn-settings")?.addEventListener("click", () => {
    state.showSettings = !state.showSettings;
    render();
  });

  document.getElementById("btn-close-settings")?.addEventListener("click", () => {
    state.showSettings = false;
    render();
  });

  document.getElementById("btn-apply-settings")?.addEventListener("click", async () => {
    const apiIn = document.getElementById("api-url") as HTMLInputElement | null;
    const rangeIn = document.getElementById("threshold-range") as HTMLInputElement | null;
    if (apiIn) {
      state.apiBaseUrl = apiIn.value.trim() || getDefaultApiBaseUrl();
      localStorage.setItem("lab_ocr_api_url", state.apiBaseUrl);
    }
    if (rangeIn) state.confidenceThreshold = parseFloat(rangeIn.value);
    state.showSettings = false;
    await refreshHealth();
    if (state.selectedFile) await runRecognition();
  });

  document.getElementById("threshold-range")?.addEventListener("input", (e) => {
    const val = parseFloat((e.target as HTMLInputElement).value);
    state.confidenceThreshold = val;
    const labelSpan = (e.target as HTMLInputElement).nextElementSibling;
    if (labelSpan) labelSpan.textContent = `${Math.round(val * 100)}%`;
  });

  document.getElementById("btn-dismiss-toast")?.addEventListener("click", () => {
    state.toast = null;
    render();
  });

  document.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const next = btn.dataset.mode as RecognitionMode;
      if (state.mode === next) return;
      state.mode = next;
      if (state.selectedFile) {
        await runRecognition();
      } else {
        render();
      }
    });
  });

  // Upload hero bindings
  const fileInput = document.getElementById("file-input") as HTMLInputElement | null;
  fileInput?.addEventListener("change", () => {
    const f = fileInput.files?.[0];
    if (f) void acceptFileAndRecognize(f);
  });

  const dropzone = document.getElementById("dropzone");
  dropzone?.addEventListener("click", (e) => {
    if ((e.target as HTMLElement).closest("button")) return;
    fileInput?.click();
  });
  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  });
  dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragging");
    const f = e.dataTransfer?.files?.[0];
    if (f) void acceptFileAndRecognize(f);
  });

  document.getElementById("btn-pick-file")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("btn-sample")?.addEventListener("click", async () => {
    const f = await buildSampleLabSheetFile();
    await acceptFileAndRecognize(f);
  });

  // Workspace bindings
  document.getElementById("btn-new-photo")?.addEventListener("click", resetToUpload);
  document.getElementById("btn-jump-review")?.addEventListener("click", jumpToNextReviewCell);
  document.getElementById("btn-toggle-focus")?.addEventListener("click", () => {
    state.onlyReviewFocus = !state.onlyReviewFocus;
    render();
  });
  document.getElementById("btn-copy-tsv")?.addEventListener("click", () => void copyTableToClipboard());
  document.getElementById("btn-export-xlsx")?.addEventListener("click", () => void handleDownloadExcel());

  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.bboxId;
      if (id) selectCell(id, true);
    });
  });

  document.querySelectorAll<HTMLInputElement>("input[data-edit-cell]").forEach((inp) => {
    const id = inp.dataset.editCell!;
    const r = Number(inp.dataset.row);
    const c = Number(inp.dataset.col);
    inp.addEventListener("focus", () => selectCell(id, false));
    inp.addEventListener("keydown", (e) => handleCellKeyNav(e, r, c));
    inp.addEventListener("input", () => {
      const cell = state.cells.find((x) => x.cell_id === id);
      if (!cell) return;
      const orig = cell.original_text ?? cell.text;
      cell.text = inp.value;
      cell.edited = inp.value !== orig;
      syncCellVisual(cell);
    });
  });

  document.getElementById("btn-save-learning")?.addEventListener("click", () => void handleSaveCorrections());
  document.getElementById("btn-export-learning")?.addEventListener("click", handleExportLearningJson);
  document.getElementById("btn-clear-learning")?.addEventListener("click", () => {
    state.learningBank = [];
    persistLearningBank([]);
    setToast("ok", "누적 오답 목록을 비웠습니다.");
  });
}

// Global clipboard paste (Ctrl+V) support for instant screenshot-to-Excel workflow
window.addEventListener("paste", (e) => {
  if (document.activeElement?.tagName === "INPUT") return;
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of Array.from(items)) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        e.preventDefault();
        void acceptFileAndRecognize(file);
        return;
      }
    }
  }
});

render();
void refreshHealth();
