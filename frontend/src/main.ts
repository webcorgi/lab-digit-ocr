import {
  downloadBatchExcel,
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
  RotationOption,
} from "./types";
import "./styles.css";

const ALLOWED_REGEX = /^[0-9.,-]*$/;
const LOCAL_BANK_KEY = "lab_ocr_learning_bank_v1";

interface SampleSheetSpec {
  name: string;
  title: string;
  dateLine: string;
  rotateCw90?: boolean;
  rows: string[][];
}

const SAMPLE_SHEETS: SampleSheetSpec[] = [
  {
    name: "apple_goldenball_01.png",
    title: "품종: 골든볼 (C06-2)",
    dateLine: "실험일자: 2026. 12. 10.",
    rotateCw90: true,
    rows: [
      ["번호", "과중(g)", "당도(Brix)", "산도(mL)"],
      ["1", "325.9", "12.5", "2.35"],
      ["2", "291.0", "13.3", "2.85"],
      ["3", "289.1", "13.6", "1.89"],
      ["4", "320.4", "13.2", "1.70"],
    ],
  },
  {
    name: "apple_arisoo_02.png",
    title: "품종: 아리수 (A02-1)",
    dateLine: "실험일자: 2026. 12. 11.",
    rotateCw90: false,
    rows: [
      ["번호", "과중(g)", "당도(Brix)", "산도(mL)"],
      ["1", "278.4", "14.1", "1.95"],
      ["2", "284.2", "13.8", "2.04"],
      ["3", "269.5", "14.5", "1.88"],
      ["4", "295.0", "13.9", "2.11"],
    ],
  },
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

interface BatchItem {
  id: string;
  file: File;
  previewUrl: string;
  rotationOverride: RotationOption;
  sheetTitle: string;
  metadataLines: string[];
  status: "queued" | "processing" | "done" | "error";
  error: string | null;
  result: RecognitionResponse | null;
  cells: CellResult[];
  selectedCellId: string | null;
}

interface AppState {
  apiBaseUrl: string;
  health: HealthResponse | null;
  healthLoading: boolean;
  showSettings: boolean;
  mode: RecognitionMode;
  confidenceThreshold: number;
  items: BatchItem[];
  activeItemId: string | null;
  queueRunning: boolean;
  exporting: boolean;
  savingAl: boolean;
  onlyReviewFocus: boolean;
  toast: { type: "ok" | "err"; text: string } | null;
  learningBank: SavedCorrection[];
}

let itemSeq = 1;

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
  mode: "table",
  confidenceThreshold: 0.95,
  items: [],
  activeItemId: null,
  queueRunning: false,
  exporting: false,
  savingAl: false,
  onlyReviewFocus: false,
  toast: null,
  learningBank: loadLearningBank(),
};

function getActiveItem(): BatchItem | null {
  if (!state.items.length) return null;
  return state.items.find((x) => x.id === state.activeItemId) ?? state.items[0];
}

function isStrictNumericMode(): boolean {
  return state.mode === "digits_only" || state.mode === "single_sequence";
}

function esc(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fileStem(name: string): string {
  return name.replace(/\.[^.]+$/, "") || "Sheet";
}

function setToast(type: "ok" | "err", text: string): void {
  state.toast = { type, text };
  render();
}

function buildSampleFile(spec: SampleSheetSpec): Promise<File> {
  return new Promise((resolve, reject) => {
    const base = document.createElement("canvas");
    base.width = 960;
    base.height = 540;
    const ctx = base.getContext("2d");
    if (!ctx) {
      reject(new Error("Canvas unavailable"));
      return;
    }
    ctx.fillStyle = "#fafaf9";
    ctx.fillRect(0, 0, base.width, base.height);

    // Top metadata banner (title + date)
    ctx.fillStyle = "#0f172a";
    ctx.font = "700 24px 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif";
    ctx.textBaseline = "middle";
    ctx.fillText(spec.title, 52, 42);
    ctx.textAlign = "right";
    ctx.fillText(spec.dateLine, base.width - 52, 42);
    ctx.textAlign = "left";

    const mx = 48;
    const my = 78;
    const rows = spec.rows.length;
    const cols = spec.rows[0].length;
    const cw = (base.width - mx * 2) / cols;
    const ch = (base.height - my - 38) / rows;

    // Header row subtle gray fill
    ctx.fillStyle = "#e5e7eb";
    ctx.fillRect(mx, my, base.width - mx * 2, ch);

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 2.5;
    for (let r = 0; r <= rows; r++) {
      const y = my + r * ch;
      ctx.beginPath();
      ctx.moveTo(mx, y);
      ctx.lineTo(base.width - mx, y);
      ctx.stroke();
    }
    for (let c = 0; c <= cols; c++) {
      const x = mx + c * cw;
      ctx.beginPath();
      ctx.moveTo(x, my);
      ctx.lineTo(x, my + rows * ch);
      ctx.stroke();
    }

    ctx.fillStyle = "#0f172a";
    spec.rows.forEach((rowVals, r) => {
      ctx.font =
        r === 0
          ? "700 24px 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif"
          : "600 27px 'Segoe Print', 'Comic Sans MS', sans-serif";
      rowVals.forEach((val, c) => {
        ctx.fillText(val, mx + c * cw + 22, my + r * ch + ch / 2);
      });
    });

    let outCanvas = base;
    if (spec.rotateCw90) {
      const rot = document.createElement("canvas");
      rot.width = base.height;
      rot.height = base.width;
      const rctx = rot.getContext("2d");
      if (rctx) {
        rctx.translate(rot.width / 2, rot.height / 2);
        rctx.rotate(Math.PI / 2);
        rctx.drawImage(base, -base.width / 2, -base.height / 2);
        outCanvas = rot;
      }
    }

    outCanvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("샘플 생성 실패"));
        return;
      }
      resolve(new File([blob], spec.name, { type: "image/png" }));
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

async function enqueueFiles(fileList: File[] | FileList): Promise<void> {
  const incoming = Array.from(fileList);
  if (!incoming.length) return;

  const valid: File[] = [];
  let rejected = 0;
  for (const f of incoming) {
    if (!f.type.startsWith("image/") || f.size > 10 * 1024 * 1024) {
      rejected++;
      continue;
    }
    valid.push(f);
  }

  if (rejected > 0 && valid.length === 0) {
    setToast("err", "PNG, JPG, WebP 형식(각 10MB 이하)의 이미지만 올릴 수 있습니다.");
    return;
  }

  const maxTotal = 50;
  const available = Math.max(0, maxTotal - state.items.length);
  const toAdd = valid.slice(0, available);
  if (toAdd.length === 0) {
    setToast("err", `한 번에 최대 ${maxTotal}장까지 올릴 수 있습니다.`);
    return;
  }

  const newItems: BatchItem[] = toAdd.map((file) => ({
    id: `img_${itemSeq++}`,
    file,
    previewUrl: URL.createObjectURL(file),
    rotationOverride: "auto",
    sheetTitle: fileStem(file.name),
    metadataLines: [],
    status: "queued",
    error: null,
    result: null,
    cells: [],
    selectedCellId: null,
  }));

  const wasEmpty = state.items.length === 0;
  state.items = [...state.items, ...newItems];
  if (wasEmpty || !state.activeItemId) {
    state.activeItemId = newItems[0].id;
  }
  state.toast = rejected > 0 ? { type: "err", text: `지원 형식/용량 초과 파일 ${rejected}장은 제외되었습니다.` } : null;
  render();
  await processQueue();
}

async function processQueue(): Promise<void> {
  if (state.queueRunning) return;
  state.queueRunning = true;
  try {
    while (true) {
      const next = state.items.find((x) => x.status === "queued");
      if (!next) break;
      next.status = "processing";
      next.error = null;
      render();

      try {
        const res = await recognizeImage(
          state.apiBaseUrl,
          next.file,
          state.mode,
          state.confidenceThreshold,
          next.rotationOverride
        );
        if (!state.items.some((x) => x.id === next.id)) continue;
        next.result = res;
        next.cells = res.cells.map((c) => ({
          ...c,
          row_span: c.row_span ?? 1,
          col_span: c.col_span ?? 1,
          cell_type: c.cell_type ?? "text",
        }));
        next.metadataLines = [...(res.metadata_lines ?? [])];
        if (res.sheet_title_suggestion) {
          next.sheetTitle = res.sheet_title_suggestion;
        }
        const firstWarn = next.cells.find((c) => c.needs_review);
        const firstNonEmpty = next.cells.find((c) => c.cell_type !== "empty");
        next.selectedCellId = firstWarn?.cell_id ?? firstNonEmpty?.cell_id ?? next.cells[0]?.cell_id ?? null;
        next.status = "done";
      } catch (err) {
        if (!state.items.some((x) => x.id === next.id)) continue;
        next.status = "error";
        next.error = err instanceof Error ? err.message : "인식 실패";
      }
      render();
    }
  } finally {
    state.queueRunning = false;
    render();
  }
}

async function rotateActiveItem(deltaCcwDeg: number): Promise<void> {
  const active = getActiveItem();
  if (!active || active.status === "processing") return;
  const currentDeg =
    active.rotationOverride === "auto"
      ? (active.result?.applied_rotation ?? 0)
      : Number(active.rotationOverride);
  const nextDeg = (((currentDeg + deltaCcwDeg) % 360) + 360) % 360;
  active.rotationOverride = String(nextDeg) as RotationOption;
  active.status = "queued";
  active.error = null;
  render();
  await processQueue();
}

async function rerunAllItems(): Promise<void> {
  for (const item of state.items) {
    item.status = "queued";
    item.error = null;
    item.result = null;
    item.cells = [];
    item.selectedCellId = null;
  }
  render();
  await processQueue();
}

function removeItem(itemId: string): void {
  const idx = state.items.findIndex((x) => x.id === itemId);
  if (idx < 0) return;
  const [removed] = state.items.splice(idx, 1);
  URL.revokeObjectURL(removed.previewUrl);
  if (state.activeItemId === itemId) {
    state.activeItemId = state.items[Math.max(0, idx - 1)]?.id ?? state.items[0]?.id ?? null;
  }
  render();
}

function resetAll(): void {
  for (const item of state.items) URL.revokeObjectURL(item.previewUrl);
  state.items = [];
  state.activeItemId = null;
  state.onlyReviewFocus = false;
  state.toast = null;
  render();
}

function selectCell(cellId: string, focusInput = false): void {
  const active = getActiveItem();
  if (!active) return;
  active.selectedCellId = cellId;
  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.classList.toggle("box-selected", el.dataset.bboxId === cellId);
  });
  document.querySelectorAll<HTMLElement>("[data-cell-td]").forEach((td) => {
    td.classList.toggle("is-selected", td.dataset.cellTd === cellId);
  });
  updateFocusStrip();
  if (focusInput) {
    const inp = document.querySelector<HTMLInputElement | HTMLTextAreaElement>(
      `[data-edit-cell="${CSS.escape(cellId)}"]`
    );
    if (inp) {
      inp.focus();
      if ("select" in inp) inp.select();
    }
  }
}

function jumpToNextReviewCell(): void {
  const active = getActiveItem();
  if (!active) return;
  const reviewCells = active.cells.filter((c) => c.needs_review && !c.edited);
  if (reviewCells.length === 0) return;
  const curIdx = reviewCells.findIndex((c) => c.cell_id === active.selectedCellId);
  const next = reviewCells[(curIdx + 1) % reviewCells.length];
  selectCell(next.cell_id, true);
}

function updateFocusStrip(): void {
  const strip = document.getElementById("focus-strip");
  const active = getActiveItem();
  if (!strip || !active) return;
  const sel = active.cells.find((c) => c.cell_id === active.selectedCellId);
  if (!sel) {
    strip.innerHTML = "";
    return;
  }
  const typeLabel: Record<string, string> = {
    header: "헤더",
    metadata: "표 정보",
    date: "날짜",
    number: "숫자",
    text: "텍스트",
    empty: "빈 칸",
  };
  const statusText = sel.edited
    ? "수정됨"
    : sel.cell_type === "empty"
      ? "빈 칸"
      : sel.needs_review
        ? `확인 필요 (${(sel.confidence * 100).toFixed(1)}%)`
        : `${typeLabel[sel.cell_type] ?? ""} · ${(sel.confidence * 100).toFixed(1)}%`;
  const spanLabel =
    sel.row_span > 1 || sel.col_span > 1 ? ` (${sel.row_span}×${sel.col_span} 병합)` : "";

  strip.innerHTML = `
    <div class="focus-info">
      <span class="focus-coord mono">${sel.row + 1}행 ${sel.col + 1}열${spanLabel}</span>
      <span class="focus-conf">${statusText}</span>
    </div>
    ${sel.crop_base64 ? `<img src="${sel.crop_base64}" alt="선택 셀 원본" class="crop-thumb" />` : ""}
  `;
}

function getAllEditedEntries(): Array<{ item: BatchItem; cell: CellResult }> {
  const out: Array<{ item: BatchItem; cell: CellResult }> = [];
  for (const item of state.items) {
    for (const cell of item.cells) {
      if (cell.edited) out.push({ item, cell });
    }
  }
  return out;
}

function updateSummaryChips(): void {
  const active = getActiveItem();
  const lowN = active ? active.cells.filter((c) => c.needs_review && !c.edited).length : 0;
  const edN = active ? active.cells.filter((c) => c.edited).length : 0;
  const totalEdN = getAllEditedEntries().length;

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
    saveBtn.disabled = totalEdN === 0 || state.savingAl;
    saveBtn.textContent = state.savingAl ? "저장 중..." : `수정 ${totalEdN}건 오답 저장`;
  }
  if (active) {
    const qBadge = document.querySelector<HTMLElement>(`[data-qbadge="${CSS.escape(active.id)}"]`);
    if (qBadge) {
      qBadge.className = `queue-badge ${lowN > 0 ? "qb-warn" : "qb-ok"}`;
      qBadge.textContent = lowN > 0 ? `확인 ${lowN}` : "완료";
    }
  }
}

function syncCellVisual(cell: CellResult): void {
  const td = document.querySelector<HTMLElement>(`[data-cell-td="${CSS.escape(cell.cell_id)}"]`);
  const bbox = document.querySelector<HTMLElement>(`[data-bbox-id="${CSS.escape(cell.cell_id)}"]`);
  const invalid = isStrictNumericMode() && !ALLOWED_REGEX.test(cell.text);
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
          : cell.cell_type === "empty" && !cell.text
            ? ""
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

async function copyCurrentTable(): Promise<void> {
  const active = getActiveItem();
  if (!active?.result) return;
  const map = new Map<string, string>();
  for (const c of active.cells) map.set(`${c.row}:${c.col}`, c.text.replace(/\n+/g, " "));
  const lines: string[] = [];
  for (const meta of active.metadataLines) {
    if (meta.trim()) lines.push(meta.trim());
  }
  for (let r = 0; r < active.result.rows; r++) {
    const rv: string[] = [];
    for (let c = 0; c < active.result.cols; c++) rv.push(map.get(`${r}:${c}`) ?? "");
    lines.push(rv.join("\t"));
  }
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    setToast("ok", "현재 표를 복사했습니다. 엑셀에서 Ctrl+V로 붙여넣으세요.");
  } catch {
    setToast("err", "클립보드 복사에 실패했습니다.");
  }
}

async function handleDownloadSingleExcel(): Promise<void> {
  const active = getActiveItem();
  if (!active?.result || state.exporting) return;
  state.exporting = true;
  render();
  try {
    const stem = active.sheetTitle.trim() || fileStem(active.file.name);
    await downloadExcel(state.apiBaseUrl, {
      filename: `${stem}_result.xlsx`,
      sheetTitle: stem,
      rows: active.result.rows,
      cols: active.result.cols,
      confidenceThreshold: active.result.confidence_threshold,
      metadataLines: active.metadataLines,
      detectedDate: active.result.detected_date,
      includeAxisHeaders: isStrictNumericMode() ? true : false,
      cells: active.cells,
    });
    state.toast = { type: "ok", text: `${stem}_result.xlsx 파일을 다운로드했습니다.` };
  } catch (err) {
    state.toast = { type: "err", text: err instanceof Error ? err.message : "엑셀 생성에 실패했습니다." };
  } finally {
    state.exporting = false;
    render();
  }
}

async function handleDownloadBatchExcel(): Promise<void> {
  const doneItems = state.items.filter((x) => x.status === "done" && x.result);
  if (!doneItems.length || state.exporting) return;
  if (doneItems.length === 1) {
    await handleDownloadSingleExcel();
    return;
  }

  state.exporting = true;
  render();
  try {
    const fname = `lab_sheets_${doneItems.length}장.xlsx`;
    await downloadBatchExcel(state.apiBaseUrl, {
      filename: fname,
      sheets: doneItems.map((item) => ({
        sheetTitle: item.sheetTitle.trim() || fileStem(item.file.name),
        sourceFilename: item.file.name,
        rows: item.result!.rows,
        cols: item.result!.cols,
        confidenceThreshold: item.result!.confidence_threshold,
        metadataLines: item.metadataLines,
        detectedDate: item.result!.detected_date,
        includeAxisHeaders: isStrictNumericMode() ? true : false,
        cells: item.cells,
      })),
    });
    state.toast = {
      type: "ok",
      text: `${doneItems.length}장 통합 엑셀(${fname}, 시트 ${doneItems.length}개)을 다운로드했습니다.`,
    };
  } catch (err) {
    state.toast = { type: "err", text: err instanceof Error ? err.message : "통합 엑셀 생성에 실패했습니다." };
  } finally {
    state.exporting = false;
    render();
  }
}

async function handleSaveCorrections(): Promise<void> {
  const allEdits = getAllEditedEntries().filter(
    ({ cell }) => Boolean(cell.crop_base64) && cell.text.trim().length > 0
  );
  if (!allEdits.length || state.savingAl) return;

  state.savingAl = true;
  render();

  const now = new Date().toISOString();
  const existingKeys = new Set(state.learningBank.map((x) => `${x.source_filename}:${x.id}`));
  const nextBank = [...state.learningBank];
  const numericByFile = new Map<string, CellResult[]>();

  for (const { item, cell } of allEdits) {
    const srcName = item.file.name;
    const key = `${srcName}:${cell.cell_id}`;
    const entry: SavedCorrection = {
      id: cell.cell_id,
      saved_at: now,
      source_filename: srcName,
      original_text: cell.original_text ?? "",
      corrected_text: cell.text.trim(),
      confidence: cell.confidence,
      crop_base64: cell.crop_base64 as string,
    };
    if (existingKeys.has(key)) {
      const idx = nextBank.findIndex((x) => `${x.source_filename}:${x.id}` === key);
      if (idx >= 0) nextBank[idx] = entry;
    } else {
      nextBank.push(entry);
      existingKeys.add(key);
    }
    if (ALLOWED_REGEX.test(cell.text.trim())) {
      const bucket = numericByFile.get(srcName) ?? [];
      bucket.push(cell);
      numericByFile.set(srcName, bucket);
    }
  }

  state.learningBank = nextBank;
  persistLearningBank(nextBank);

  for (const [srcName, cells] of numericByFile.entries()) {
    try {
      await submitActiveLearningFeedback(state.apiBaseUrl, srcName, cells);
    } catch {
      // local accumulator already saved safely
    }
  }

  state.savingAl = false;
  state.toast = {
    type: "ok",
    text: `수정 오답 ${allEdits.length}건을 저장했습니다 (누적 ${state.learningBank.length} / 100건).`,
  };
  render();
}

function handleExportLearningJson(): void {
  if (!state.learningBank.length) return;
  const blob = new Blob(
    [JSON.stringify({ exported_at: new Date().toISOString(), count: state.learningBank.length, samples: state.learningBank }, null, 2)],
    { type: "application/json" }
  );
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
  const active = getActiveItem();
  if (!active?.result) return;
  if (e.target instanceof HTMLTextAreaElement && e.key === "Enter" && e.shiftKey) return;

  let nextR = row;
  let nextC = col;
  if (e.key === "Enter") {
    e.preventDefault();
    nextR = row + 1 < active.result.rows ? row + 1 : 0;
    if (nextR === 0 && col + 1 < active.result.cols) nextC = col + 1;
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    nextR = Math.min(active.result.rows - 1, row + 1);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    nextR = Math.max(0, row - 1);
  } else {
    return;
  }
  const target =
    active.cells.find((c) => c.row === nextR && c.col === nextC) ??
    active.cells.find(
      (c) => nextR >= c.row && nextR < c.row + c.row_span && nextC >= c.col && nextC < c.col + c.col_span
    );
  if (target) selectCell(target.cell_id, true);
}

function renderStatusDot(): string {
  if (state.healthLoading) return `<span class="status-dot-pill"><span class="dot dot-warn"></span>연결 중</span>`;
  if (state.health?.status === "ok") return `<span class="status-dot-pill"><span class="dot dot-ok"></span>준비됨</span>`;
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
        <div class="drop-icon" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
        </div>
        <p class="drop-title">실험지 사진을 올려주세요 (회전 자동 보정)</p>
        <p class="drop-hint">한글 · 날짜 · 숫자 · 병합 표 그대로 인식 · 여러 장 올리면 시트별로 엑셀 1개에 저장 (최대 50장 · Ctrl+V)</p>
        <div class="drop-actions">
          <button type="button" class="btn btn-primary" id="btn-pick-file">사진 선택 (여러 장 가능)</button>
          <button type="button" class="btn btn-ghost" id="btn-sample-batch">샘플 2장 체험 (회전 포함)</button>
        </div>
      </div>
    </div>
  `;
}

function renderQueueBar(): string {
  const doneCount = state.items.filter((x) => x.status === "done").length;
  const totalCount = state.items.length;
  const pendingCount = state.items.filter((x) => x.status === "queued" || x.status === "processing").length;

  const pills = state.items
    .map((item) => {
      const isAct = item.id === getActiveItem()?.id;
      let badgeHtml = "";
      if (item.status === "processing") {
        badgeHtml = `<span class="queue-badge qb-run"><span class="mini-spin"></span></span>`;
      } else if (item.status === "queued") {
        badgeHtml = `<span class="queue-badge qb-run">대기</span>`;
      } else if (item.status === "error") {
        badgeHtml = `<span class="queue-badge qb-err">오류</span>`;
      } else {
        const lowN = item.cells.filter((c) => c.needs_review && !c.edited).length;
        badgeHtml = `<span class="queue-badge ${lowN > 0 ? "qb-warn" : "qb-ok"}" data-qbadge="${esc(item.id)}">${
          lowN > 0 ? `확인 ${lowN}` : "완료"
        }</span>`;
      }
      const thumbSrc = item.result?.upright_image_base64 || item.previewUrl;
      return `
        <div class="queue-item ${isAct ? "active" : ""}" data-select-item="${esc(item.id)}" role="button" tabindex="0">
          <img src="${thumbSrc}" alt="" class="queue-thumb" />
          <span class="queue-name" title="${esc(item.sheetTitle)}">${esc(item.sheetTitle)}</span>
          ${badgeHtml}
          <button type="button" class="queue-remove" data-remove-item="${esc(item.id)}" aria-label="삭제">✕</button>
        </div>`;
    })
    .join("");

  return `
    <div class="queue-bar">
      <div class="queue-strip">${pills}</div>
      <div class="queue-actions">
        ${
          pendingCount > 0
            ? `<span class="stat-chip mono">${doneCount}/${totalCount} 완료</span>`
            : `<span class="stat-chip mono">총 ${totalCount}장</span>`
        }
        <button type="button" class="btn btn-primary btn-sm" id="btn-add-more">+ 사진 추가</button>
        <button type="button" class="btn btn-ghost btn-sm" id="btn-reset-all">전체 비우기</button>
      </div>
    </div>
  `;
}

function renderActiveItemBody(item: BatchItem): string {
  if (item.status === "queued" || item.status === "processing") {
    return `
      <div class="loading-card">
        <div class="spinner"></div>
        <p class="loading-title">${item.status === "processing" ? "회전 보정 및 표·글자·숫자를 읽고 있습니다..." : "인식 대기 중..."}</p>
        <p class="loading-sub">${esc(item.file.name)}</p>
      </div>
    `;
  }

  if (item.status === "error" || !item.result) {
    return `
      <div class="loading-card">
        <p class="loading-title" style="color:var(--err-text)">인식에 실패했습니다</p>
        <p class="loading-sub">${esc(item.error || "알 수 없는 오류")}</p>
        <div style="margin-top:16px">
          <button type="button" class="btn btn-primary btn-sm" id="btn-retry-item">다시 인식</button>
        </div>
      </div>
    `;
  }

  const res = item.result;
  const map = new Map<string, CellResult>();
  for (const c of item.cells) map.set(`${c.row}:${c.col}`, c);

  const lowN = item.cells.filter((c) => c.needs_review && !c.edited).length;
  const edN = item.cells.filter((c) => c.edited).length;
  const doneCount = state.items.filter((x) => x.status === "done" && x.result).length;
  const totalEdN = getAllEditedEntries().length;

  const boxes = item.cells
    .map((c) => {
      const [x1, y1, x2, y2] = c.bbox;
      const left = (x1 / res.image_width) * 100;
      const top = (y1 / res.image_height) * 100;
      const width = ((x2 - x1) / res.image_width) * 100;
      const height = ((y2 - y1) / res.image_height) * 100;
      const cls = [
        "bbox",
        c.edited
          ? "box-edited"
          : c.cell_type === "empty"
            ? "box-empty"
            : c.cell_type === "header" || c.cell_type === "metadata"
              ? "box-header"
              : c.needs_review
                ? "box-warn"
                : "",
        item.selectedCellId === c.cell_id ? "box-selected" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return `<button type="button" class="${cls}" data-bbox-id="${esc(c.cell_id)}"
        style="left:${left}%;top:${top}%;width:${width}%;height:${height}%"
        title="${c.row + 1}행 ${c.col + 1}열: ${esc(c.text.replace(/\n/g, " "))}"></button>`;
    })
    .join("");

  // Render true rowspan/colspan merged HTML table using occupancy matrix
  const covered = new Set<string>();
  const hdrs = Array.from({ length: res.cols }, (_, c) => `<th>${c + 1}열</th>`).join("");
  const rowsHtml = Array.from({ length: res.rows }, (_, r) => {
    const tds: string[] = [];
    for (let c = 0; c < res.cols; c++) {
      if (covered.has(`${r}:${c}`)) continue;
      const cell = map.get(`${r}:${c}`);
      if (!cell) {
        tds.push(`<td class="cell-empty">—</td>`);
        continue;
      }
      const rSpan = Math.max(1, cell.row_span ?? 1);
      const cSpan = Math.max(1, cell.col_span ?? 1);
      for (let rr = r; rr < r + rSpan; rr++) {
        for (let cc = c; cc < c + cSpan; cc++) {
          if (rr !== r || cc !== c) covered.add(`${rr}:${cc}`);
        }
      }

      const inv = isStrictNumericMode() && !ALLOWED_REGEX.test(cell.text);
      const warn = cell.needs_review && !cell.edited;
      const dim = state.onlyReviewFocus && !warn && !cell.edited;
      const isHeader = cell.cell_type === "header";
      const isMeta = cell.cell_type === "metadata";
      const isEmpty = cell.cell_type === "empty";
      const isNum = cell.cell_type === "number";

      const cls = [
        "cell-td",
        isHeader ? "is-header" : "",
        isMeta ? "is-meta" : "",
        isEmpty ? "is-empty-cell" : "",
        warn ? "is-warn" : "",
        cell.edited ? "is-edited" : "",
        inv ? "is-invalid" : "",
        item.selectedCellId === cell.cell_id ? "is-selected" : "",
        dim ? "is-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");

      const sub = inv
        ? `<span class="tag-err">숫자·기호만</span>`
        : cell.edited
          ? `<span class="tag-edit">수정됨</span>`
          : isEmpty && !cell.text
            ? ""
            : warn
              ? `<span class="tag-warn">${(cell.confidence * 100).toFixed(0)}%</span>`
              : `<span class="tag-ok">${(cell.confidence * 100).toFixed(0)}%</span>`;

      const spanAttr = `${rSpan > 1 ? ` rowspan="${rSpan}"` : ""}${cSpan > 1 ? ` colspan="${cSpan}"` : ""}`;
      const useTextarea = cell.text.includes("\n") || cSpan >= 3;
      const inputCls = isNum
        ? "cell-input mono"
        : isMeta || cSpan >= 3
          ? "cell-input is-left-align"
          : "cell-input is-text-align";

      const editorHtml = useTextarea
        ? `<textarea class="cell-textarea" rows="${Math.min(4, Math.max(2, cell.text.split("\n").length))}"
            data-edit-cell="${esc(cell.cell_id)}" data-row="${r}" data-col="${c}"
            aria-label="${r + 1}행 ${c + 1}열">${esc(cell.text)}</textarea>`
        : `<input type="text" class="${inputCls}" data-edit-cell="${esc(cell.cell_id)}"
            data-row="${r}" data-col="${c}" value="${esc(cell.text)}" aria-label="${r + 1}행 ${c + 1}열" />`;

      tds.push(`<td class="${cls}"${spanAttr} data-cell-td="${esc(cell.cell_id)}">${editorHtml}<div class="cell-sub">${sub}</div></td>`);
    }
    return `<tr><th class="row-hdr">${r + 1}</th>${tds.join("")}</tr>`;
  }).join("");

  const allEdited = getAllEditedEntries();
  const bankN = state.learningBank.length;
  const bankPct = Math.min(100, Math.round((bankN / 100) * 100));
  const stageImgSrc = res.upright_image_base64 || item.previewUrl;
  const rotTag =
    res.applied_rotation !== 0
      ? `<span class="rot-badge">${item.rotationOverride === "auto" ? "자동" : "수동"} ${res.applied_rotation}° 보정</span>`
      : "";

  const metaLinesHtml = item.metadataLines
    .map(
      (line, idx) =>
        `<input type="text" class="meta-line-input" data-meta-idx="${idx}" value="${esc(line)}" aria-label="표 상단 정보 ${idx + 1}" />`
    )
    .join("");

  return `
    <div class="action-bar">
      <div class="action-left">
        <span class="stat-chip mono">${res.rows}×${res.cols} (${item.cells.length}칸)</span>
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
        <button type="button" class="btn btn-ghost btn-sm" id="btn-copy-tsv">표 복사</button>
        ${
          doneCount > 1
            ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-export-single" ${state.exporting ? "disabled" : ""}>현재 시트만</button>
               <button type="button" class="btn btn-success btn-sm" id="btn-export-batch" ${state.exporting ? "disabled" : ""}>
                 ${state.exporting ? "생성 중..." : `통합 엑셀(.xlsx) 다운로드 (${doneCount}시트)`}
               </button>`
            : `<button type="button" class="btn btn-success btn-sm" id="btn-export-single" ${state.exporting ? "disabled" : ""}>
                 ${state.exporting ? "생성 중..." : "엑셀(.xlsx) 다운로드"}
               </button>`
        }
      </div>
    </div>

    <div class="workspace">
      <section class="panel">
        <div class="panel-head">
          <span>원본 이미지</span>
          <div class="panel-head-tools">
            ${rotTag}
            <button type="button" class="btn btn-ghost btn-sm" id="btn-rot-ccw" title="왼쪽 90° 회전 후 다시 인식">↺ 90°</button>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-rot-cw" title="오른쪽 90° 회전 후 다시 인식">↻ 90°</button>
          </div>
        </div>
        <div class="panel-body">
          <div class="overlay-stage">
            <img src="${stageImgSrc}" alt="보정된 원본 이미지" class="overlay-img" />
            <div class="overlay-boxes">${boxes}</div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <span>인식 결과 (클릭해 바로 수정)</span>
          <span class="mono" style="font-size:0.75rem;color:var(--muted)">평균 ${(res.average_confidence * 100).toFixed(1)}% · ${(res.inference_ms / 1000).toFixed(1)}초</span>
        </div>
        <div class="panel-body">
          <div class="meta-strip">
            <div class="meta-row">
              <span class="meta-label">엑셀 시트명</span>
              <input type="text" id="sheet-title-input" class="sheet-title-input" maxlength="31" value="${esc(item.sheetTitle)}" />
              ${res.detected_date ? `<span class="date-chip mono">날짜 ${esc(res.detected_date)}</span>` : ""}
            </div>
            ${metaLinesHtml}
          </div>
          <div id="focus-strip" class="focus-strip"></div>
          <div class="table-wrap">
            <table class="sheet-table">
              <thead><tr><th class="row-hdr"></th>${hdrs}</tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
          <div class="kbd-hint">
            <span>Enter · ↑↓ 셀 이동</span>
            <span>노란 칸 = 확인 필요 · 파란 칸 = 수정됨 · 병합 표 그대로 엑셀 저장</span>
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
            totalEdN === 0 || state.savingAl ? "disabled" : ""
          }>${state.savingAl ? "저장 중..." : `수정 ${totalEdN}건 오답 저장`}</button>
          <button type="button" class="btn btn-ghost btn-sm" id="btn-export-learning" ${bankN === 0 ? "disabled" : ""}>
            학습 JSON 받기 (${bankN})
          </button>
          ${bankN > 0 ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-clear-learning">비우기</button>` : ""}
        </div>
      </div>
      ${
        allEdited.length > 0
          ? `<div class="al-chips">${allEdited
              .slice(0, 8)
              .map(
                ({ cell }) => `
              <span class="al-chip">
                ${cell.crop_base64 ? `<img src="${cell.crop_base64}" alt="" />` : ""}
                <span class="mono"><span class="strike">${esc(cell.original_text || "")}</span> → <strong>${esc(cell.text)}</strong></span>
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

  const active = getActiveItem();

  root.innerHTML = `
    <input id="file-input" type="file" accept="image/png,image/jpeg,image/webp" multiple hidden />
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
          <h1 class="brand-title">실험지 표 → 엑셀</h1>
        </div>

        <div class="header-right">
          <div class="segmented" role="group" aria-label="인식 모드">
            <button type="button" class="seg-btn ${state.mode === "table" ? "active" : ""}" data-mode="table">표 (글자·숫자)</button>
            <button type="button" class="seg-btn ${state.mode === "digits_only" ? "active" : ""}" data-mode="digits_only">숫자만</button>
            <button type="button" class="seg-btn ${state.mode === "single_sequence" ? "active" : ""}" data-mode="single_sequence">단일 줄</button>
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

    <main class="main" id="drop-surface">
      ${renderSettingsDrawer()}
      ${
        state.toast
          ? `<div class="toast ${state.toast.type === "ok" ? "toast-ok" : "toast-err"}">
              <span>${esc(state.toast.text)}</span>
              <button type="button" class="btn btn-sm" style="background:transparent;color:inherit;padding:2px 6px" id="btn-dismiss-toast">✕</button>
            </div>`
          : ""
      }
      ${active ? `${renderQueueBar()}${renderActiveItemBody(active)}` : renderUploadHero()}
    </main>
  `;

  if (active?.result) updateFocusStrip();
  bindEvents();
}

function bindEvents(): void {
  const fileInput = document.getElementById("file-input") as HTMLInputElement | null;
  fileInput?.addEventListener("change", () => {
    if (fileInput.files?.length) {
      void enqueueFiles(fileInput.files);
      fileInput.value = "";
    }
  });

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
    if (state.items.length) await rerunAllItems();
  });

  document.getElementById("threshold-range")?.addEventListener("input", (e) => {
    const val = parseFloat((e.target as HTMLInputElement).value);
    state.confidenceThreshold = val;
    const lbl = (e.target as HTMLInputElement).nextElementSibling;
    if (lbl) lbl.textContent = `${Math.round(val * 100)}%`;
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
      if (state.items.length) await rerunAllItems();
      else render();
    });
  });

  const dropzone = document.getElementById("dropzone");
  dropzone?.addEventListener("click", (e) => {
    if ((e.target as HTMLElement).closest("button")) return;
    fileInput?.click();
  });

  const dropSurface = document.getElementById("drop-surface");
  dropSurface?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone?.classList.add("dragging");
  });
  dropSurface?.addEventListener("dragleave", (e) => {
    if (e.target === dropSurface) dropzone?.classList.remove("dragging");
  });
  dropSurface?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone?.classList.remove("dragging");
    if (e.dataTransfer?.files?.length) void enqueueFiles(e.dataTransfer.files);
  });

  document.getElementById("btn-pick-file")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("btn-add-more")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("btn-reset-all")?.addEventListener("click", resetAll);

  document.getElementById("btn-sample-batch")?.addEventListener("click", async () => {
    const files = await Promise.all(SAMPLE_SHEETS.map((s) => buildSampleFile(s)));
    await enqueueFiles(files);
  });

  document.querySelectorAll<HTMLElement>("[data-select-item]").forEach((el) => {
    el.addEventListener("click", (e) => {
      if ((e.target as HTMLElement).closest("[data-remove-item]")) return;
      const id = el.dataset.selectItem;
      if (id && state.activeItemId !== id) {
        state.activeItemId = id;
        render();
      }
    });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-remove-item]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const id = btn.dataset.removeItem;
      if (id) removeItem(id);
    });
  });

  document.getElementById("btn-retry-item")?.addEventListener("click", async () => {
    const active = getActiveItem();
    if (!active) return;
    active.status = "queued";
    active.error = null;
    render();
    await processQueue();
  });

  document.getElementById("btn-rot-ccw")?.addEventListener("click", () => void rotateActiveItem(90));
  document.getElementById("btn-rot-cw")?.addEventListener("click", () => void rotateActiveItem(-90));

  document.getElementById("sheet-title-input")?.addEventListener("input", (e) => {
    const active = getActiveItem();
    if (!active) return;
    active.sheetTitle = (e.target as HTMLInputElement).value;
    const nameEl = document.querySelector<HTMLElement>(
      `[data-select-item="${CSS.escape(active.id)}"] .queue-name`
    );
    if (nameEl) nameEl.textContent = active.sheetTitle || fileStem(active.file.name);
  });

  document.querySelectorAll<HTMLInputElement>("[data-meta-idx]").forEach((inp) => {
    const idx = Number(inp.dataset.metaIdx);
    inp.addEventListener("input", () => {
      const active = getActiveItem();
      if (!active) return;
      active.metadataLines[idx] = inp.value;
    });
  });

  document.getElementById("btn-jump-review")?.addEventListener("click", jumpToNextReviewCell);
  document.getElementById("btn-toggle-focus")?.addEventListener("click", () => {
    state.onlyReviewFocus = !state.onlyReviewFocus;
    render();
  });
  document.getElementById("btn-copy-tsv")?.addEventListener("click", () => void copyCurrentTable());
  document.getElementById("btn-export-single")?.addEventListener("click", () => void handleDownloadSingleExcel());
  document.getElementById("btn-export-batch")?.addEventListener("click", () => void handleDownloadBatchExcel());

  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.bboxId;
      if (id) selectCell(id, true);
    });
  });

  document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("[data-edit-cell]").forEach((inp) => {
    const id = inp.dataset.editCell!;
    const r = Number(inp.dataset.row);
    const c = Number(inp.dataset.col);
    inp.addEventListener("focus", () => selectCell(id, false));
    inp.addEventListener("keydown", (e) => handleCellKeyNav(e as KeyboardEvent, r, c));
    inp.addEventListener("input", () => {
      const active = getActiveItem();
      const cell = active?.cells.find((x) => x.cell_id === id);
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

// Global Ctrl+V image paste appends directly to the batch
window.addEventListener("paste", (e) => {
  if (document.activeElement?.tagName === "INPUT" || document.activeElement?.tagName === "TEXTAREA") return;
  const items = e.clipboardData?.items;
  if (!items) return;
  const files: File[] = [];
  for (const item of Array.from(items)) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) files.push(f);
    }
  }
  if (files.length) {
    e.preventDefault();
    void enqueueFiles(files);
  }
});

render();
void refreshHealth();
