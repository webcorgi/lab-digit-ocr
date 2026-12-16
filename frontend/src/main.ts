import {
  clearStoredSessionToken,
  downloadBatchExcel,
  downloadExcel,
  fetchActiveLearningStats,
  fetchHealth,
  flushKeepaliveFeedback,
  getDefaultApiBaseUrl,
  getStoredSessionToken,
  loginWithPasscode,
  recognizeImage,
  setAuthExpiredHandler,
  syncFeedbackToCloud,
  verifyStoredSession,
} from "./api";
import { initAnalytics, trackEvent } from "./analytics";
import { isTutorialDismissed, tutorial } from "./tutorial";
import { LATEST_VERSION, SERVICE_CREATED_DATE, VERSION_HISTORY } from "./versionHistory";
import type {
  ActiveLearningStats,
  CellResult,
  CellType,
  HealthResponse,
  RecognitionMode,
  RecognitionResponse,
  RotationOption,
} from "./types";
import "./styles.css";

const ALLOWED_REGEX = /^[0-9.,-]*$/;
const LOCAL_BANK_KEY = "lab_ocr_learning_bank_v1";
const LAYOUT_PREFS_KEY = "lab_ocr_layout_prefs_v2";
const HEADER_TEMPLATES_KEY = "lab_ocr_header_templates_v1";
const MAX_UNDO_HISTORY = 50;
const MOBILE_BP = 900;

function isMobileViewport(): boolean {
  return window.innerWidth <= MOBILE_BP;
}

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

interface GridRect {
  r1: number;
  c1: number;
  r2: number;
  c2: number;
}

interface TableSnapshot {
  rows: number;
  cols: number;
  cells: CellResult[];
  selectedCellId: string | null;
  label: string;
}

interface HeaderTemplateCell {
  row: number;
  col: number;
  row_span: number;
  col_span: number;
  text: string;
}

interface HeaderTemplate {
  id: string;
  name: string;
  headerRows: number;
  cols: number;
  cells: HeaderTemplateCell[];
  createdAt: string;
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
  selectedRange: GridRect | null;
  mergePickMode: boolean;
  undoStack: TableSnapshot[];
  redoStack: TableSnapshot[];
}

interface LayoutPrefs {
  headerOpen: boolean;
  leftOpen: boolean;
  rightOpen: boolean;
  topPanePct: number;
  imageZoomPct: number;
  imageFitMode: "width" | "contain";
  includeSummaryRows: boolean;
}

interface AppState {
  authenticated: boolean;
  loginLoading: boolean;
  loginError: string | null;
  showPasscode: boolean;
  apiBaseUrl: string;
  health: HealthResponse | null;
  healthLoading: boolean;
  showSettings: boolean;
  showVersionModal: boolean;
  mode: RecognitionMode;
  confidenceThreshold: number;
  items: BatchItem[];
  activeItemId: string | null;
  queueRunning: boolean;
  exporting: boolean;
  savingAl: boolean;
  alStats: ActiveLearningStats | null;
  alSyncStatus: "idle" | "queued" | "syncing" | "synced" | "error";
  onlyReviewFocus: boolean;
  toast: { type: "ok" | "err"; text: string } | null;
  learningBank: SavedCorrection[];
  headerTemplates: HeaderTemplate[];
  selectedTemplateId: string;
  showTemplateSaveBox: boolean;
  layout: LayoutPrefs;
}

let itemSeq = 1;
let manualCellSeq = 1;
let tutorialAutoShownThisSession = false;
let cellDragState: { origin: GridRect; activated: boolean } | null = null;
let mergeHoverRect: GridRect | null = null;
let suppressCellClickUntil = 0;
let lastTypedUndoCellId: string | null = null;
let lastTypedUndoAt = 0;

function isTrustedRemoteApiUrl(url: string): boolean {
  try {
    const u = new URL(url);
    if (u.protocol !== "https:") return false;
    return (
      u.hostname === "lab-digit-ocr-api-5f4ry3kloq-de.a.run.app" ||
      u.hostname === "lab-digit-ocr-api-612684318117.asia-east1.run.app" ||
      u.hostname.endsWith(".corg.app")
    );
  } catch {
    return false;
  }
}

function resolveInitialApiUrl(): string {
  const saved = localStorage.getItem("lab_ocr_api_url");
  const isRemoteHost = location.hostname !== "localhost" && location.hostname !== "127.0.0.1";
  if (saved) {
    if (!isRemoteHost) return saved;
    if (isTrustedRemoteApiUrl(saved)) return saved;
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

function loadHeaderTemplates(): HeaderTemplate[] {
  try {
    const raw = localStorage.getItem(HEADER_TEMPLATES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (t): t is HeaderTemplate =>
        t &&
        typeof t.id === "string" &&
        typeof t.name === "string" &&
        typeof t.headerRows === "number" &&
        typeof t.cols === "number" &&
        Array.isArray(t.cells)
    );
  } catch {
    return [];
  }
}

function persistHeaderTemplates(templates: HeaderTemplate[]): void {
  try {
    localStorage.setItem(HEADER_TEMPLATES_KEY, JSON.stringify(templates.slice(-30)));
  } catch {
    // ignore storage quota overflow
  }
}

function loadLayoutPrefs(): LayoutPrefs {
  const mobile = isMobileViewport();
  const defaults: LayoutPrefs = {
    headerOpen: true,
    leftOpen: !mobile && window.innerWidth >= 960,
    rightOpen: !mobile && window.innerWidth >= 1160,
    topPanePct: mobile ? 36 : 42,
    imageZoomPct: 100,
    imageFitMode: "width",
    includeSummaryRows: false,
  };
  try {
    const raw = localStorage.getItem(LAYOUT_PREFS_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw);
    return {
      headerOpen: mobile ? true : typeof parsed.headerOpen === "boolean" ? parsed.headerOpen : defaults.headerOpen,
      leftOpen: mobile ? false : typeof parsed.leftOpen === "boolean" ? parsed.leftOpen : defaults.leftOpen,
      rightOpen: mobile ? false : typeof parsed.rightOpen === "boolean" ? parsed.rightOpen : defaults.rightOpen,
      topPanePct:
        typeof parsed.topPanePct === "number"
          ? Math.max(12, Math.min(82, parsed.topPanePct))
          : defaults.topPanePct,
      imageZoomPct:
        typeof parsed.imageZoomPct === "number"
          ? Math.max(40, Math.min(240, parsed.imageZoomPct))
          : defaults.imageZoomPct,
      imageFitMode: parsed.imageFitMode === "contain" ? "contain" : "width",
      includeSummaryRows:
        typeof parsed.includeSummaryRows === "boolean"
          ? parsed.includeSummaryRows
          : defaults.includeSummaryRows,
    };
  } catch {
    return defaults;
  }
}

function persistLayoutPrefs(): void {
  try {
    if (isMobileViewport()) {
      // Preserve desktop drawer open states while saving shared workspace prefs
      let prev: Partial<LayoutPrefs> = {};
      try {
        const raw = localStorage.getItem(LAYOUT_PREFS_KEY);
        if (raw) prev = JSON.parse(raw) as Partial<LayoutPrefs>;
      } catch {
        // ignore
      }
      localStorage.setItem(
        LAYOUT_PREFS_KEY,
        JSON.stringify({
          ...state.layout,
          headerOpen: typeof prev.headerOpen === "boolean" ? prev.headerOpen : true,
          leftOpen: typeof prev.leftOpen === "boolean" ? prev.leftOpen : true,
          rightOpen: typeof prev.rightOpen === "boolean" ? prev.rightOpen : true,
        })
      );
      return;
    }
    localStorage.setItem(LAYOUT_PREFS_KEY, JSON.stringify(state.layout));
  } catch {
    // ignore storage quota overflow
  }
}

function setMobileDrawer(panel: "left" | "right" | null): void {
  state.layout.leftOpen = panel === "left";
  state.layout.rightOpen = panel === "right";
  applyLayoutClasses();
}

function closeMobileDrawersIfNeeded(): void {
  if (isMobileViewport() && (state.layout.leftOpen || state.layout.rightOpen)) {
    setMobileDrawer(null);
  }
}

const initialTemplates = loadHeaderTemplates();

const state: AppState = {
  authenticated: Boolean(getStoredSessionToken()),
  loginLoading: false,
  loginError: null,
  showPasscode: false,
  apiBaseUrl: resolveInitialApiUrl(),
  health: null,
  healthLoading: true,
  showSettings: false,
  showVersionModal: false,
  mode: "table",
  confidenceThreshold: 0.95,
  items: [],
  activeItemId: null,
  queueRunning: false,
  exporting: false,
  savingAl: false,
  alStats: null,
  alSyncStatus: "idle",
  onlyReviewFocus: false,
  toast: null,
  learningBank: loadLearningBank(),
  headerTemplates: initialTemplates,
  selectedTemplateId: initialTemplates[0]?.id ?? "",
  showTemplateSaveBox: false,
  layout: loadLayoutPrefs(),
};

function getActiveItem(): BatchItem | null {
  if (!state.items.length) return null;
  return state.items.find((x) => x.id === state.activeItemId) ?? state.items[0];
}

function isStrictNumericMode(): boolean {
  return state.mode === "digits_only" || state.mode === "single_sequence";
}

function isCellPendingReview(c: CellResult): boolean {
  return Boolean(c.needs_review && !c.edited && !c.confirmed);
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

function applyLayoutClasses(): void {
  const mobile = isMobileViewport();
  const drawerOpen = mobile && (state.layout.leftOpen || state.layout.rightOpen);
  const shell = document.getElementById("app-shell");
  if (shell) {
    shell.classList.toggle("is-header-collapsed", !mobile && !state.layout.headerOpen);
    shell.classList.toggle("is-left-collapsed", !state.layout.leftOpen);
    shell.classList.toggle("is-right-collapsed", !state.layout.rightOpen);
    shell.classList.toggle("has-mobile-drawer", drawerOpen);
  }
  const topPane = document.getElementById("top-image-pane");
  if (topPane) {
    topPane.style.height = `${state.layout.topPanePct.toFixed(2)}%`;
  }
  const hBtn = document.getElementById("btn-toggle-header");
  if (hBtn) {
    hBtn.setAttribute("aria-expanded", String(state.layout.headerOpen));
    hBtn.title = state.layout.headerOpen ? "헤더 접기" : "헤더 열기";
  }
  const hPull = document.getElementById("btn-pull-header");
  if (hPull) {
    hPull.setAttribute("aria-expanded", String(state.layout.headerOpen));
  }
  const lBtn = document.getElementById("btn-toggle-left");
  if (lBtn) {
    lBtn.setAttribute("aria-expanded", String(state.layout.leftOpen));
    lBtn.title = state.layout.leftOpen ? "왼쪽 도구 사이드바 접기" : "왼쪽 도구 사이드바 열기";
    lBtn.innerHTML = state.layout.leftOpen ? "◀" : "▶";
  }
  const rBtn = document.getElementById("btn-toggle-right");
  if (rBtn) {
    rBtn.setAttribute("aria-expanded", String(state.layout.rightOpen));
    rBtn.title = state.layout.rightOpen ? "오른쪽 인식 결과 접기" : "오른쪽 인식 결과 열기";
    rBtn.innerHTML = state.layout.rightOpen ? "▶" : "◀";
  }
  document.getElementById("btn-mob-nav-left")?.classList.toggle("is-active", mobile && state.layout.leftOpen);
  document.getElementById("btn-mob-nav-right")?.classList.toggle("is-active", mobile && state.layout.rightOpen);
  document.getElementById("btn-mob-hdr-menu")?.setAttribute("aria-expanded", String(mobile && state.layout.leftOpen));
  const mobPaneBtn = document.getElementById("btn-mob-pane-toggle");
  if (mobPaneBtn) {
    mobPaneBtn.textContent = state.layout.topPanePct <= 24 ? "사진 확대" : "표 크게";
  }
  const stage = document.getElementById("overlay-stage");
  if (stage) {
    if (state.layout.imageFitMode === "contain") {
      stage.classList.add("fit-contain");
      stage.style.width = "";
    } else {
      stage.classList.remove("fit-contain");
      stage.style.width = `${state.layout.imageZoomPct}%`;
    }
  }
  const zLbl = document.getElementById("zoom-label");
  if (zLbl) {
    zLbl.textContent = state.layout.imageFitMode === "contain" ? "전체" : `${state.layout.imageZoomPct}%`;
  }
  const fitBtn = document.getElementById("btn-zoom-fit");
  if (fitBtn) {
    fitBtn.textContent = state.layout.imageFitMode === "contain" ? "폭맞춤" : "전체맞춤";
  }
  persistLayoutPrefs();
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

let autoSyncTimer: number | null = null;
const syncedFingerprints = new Map<string, string>();
const AUTO_SYNC_DEBOUNCE_MS = 3_000;

function isCellExcludedFromTraining(c: CellResult): boolean {
  const orig = (c.original_text ?? "").trim();
  const reason = c.review_reason ?? "";
  return Boolean(
    c.trainable === false ||
      c.is_ditto ||
      c.is_manual ||
      c.exclude_from_training ||
      orig === "↓" ||
      orig === "|" ||
      reason.includes("ditto") ||
      reason.includes("vertical_arrow") ||
      reason.includes("manual")
  );
}

function cellSyncFingerprint(c: CellResult): string {
  return `${c.text.trim()}|${c.edited ? 1 : 0}|${c.confirmed ? 1 : 0}|${isCellExcludedFromTraining(c) ? 1 : 0}`;
}

function getDirtyNumericFeedbackEntries(): Array<{ item: BatchItem; cell: CellResult; fpKey: string; fpVal: string }> {
  const candidates: Array<{ item: BatchItem; cell: CellResult; fpKey: string; fpVal: string }> = [];
  // Detect manual ditto-column edits (>=3 cells in same column with orig '1'/'↓' all changed to same non-'1' value)
  const dittoGroupCounts = new Map<string, number>();
  for (const item of state.items) {
    for (const cell of item.cells) {
      if (!cell.edited || isCellExcludedFromTraining(cell)) continue;
      const orig = (cell.original_text ?? "").trim();
      const trimmed = cell.text.trim();
      if ((orig === "1" || orig === "↓" || orig === "|") && trimmed && trimmed !== "1" && (orig !== "1" || cell.confidence >= 0.88)) {
        const gk = `${item.id}:${cell.col}:${trimmed}`;
        dittoGroupCounts.set(gk, (dittoGroupCounts.get(gk) ?? 0) + 1);
      }
    }
  }

  for (const item of state.items) {
    for (const cell of item.cells) {
      if (!(cell.edited || (cell.confirmed && cell.needs_review))) continue;
      if (isCellExcludedFromTraining(cell)) continue;
      const trimmed = cell.text.trim();
      if (!cell.crop_base64 || !trimmed || !ALLOWED_REGEX.test(trimmed) || trimmed.length > 12) continue;
      const orig = (cell.original_text ?? "").trim();
      if (
        cell.edited &&
        (orig === "1" || orig === "↓" || orig === "|") &&
        trimmed !== "1" &&
        (orig !== "1" || cell.confidence >= 0.88) &&
        (dittoGroupCounts.get(`${item.id}:${cell.col}:${trimmed}`) ?? 0) >= 3
      ) {
        cell.exclude_from_training = true;
        continue;
      }
      const fpKey = `${item.id}:${cell.cell_id}`;
      const fpVal = cellSyncFingerprint(cell);
      if (syncedFingerprints.get(fpKey) !== fpVal) {
        candidates.push({ item, cell, fpKey, fpVal });
      }
    }
  }
  return candidates;
}

function updateAutoSyncIndicator(): void {
  const dirtyN = getDirtyNumericFeedbackEntries().length;
  const stEl = document.getElementById("al-sync-status");
  if (stEl) {
    if (state.alSyncStatus === "syncing") {
      stEl.textContent = "자동 저장 중...";
      stEl.className = "al-sync-pill is-syncing";
    } else if (dirtyN > 0) {
      stEl.textContent = `미전송 ${dirtyN}건 · 3초 뒤 자동저장`;
      stEl.className = "al-sync-pill is-queued";
    } else if (state.alSyncStatus === "error") {
      stEl.textContent = "저장 재시도 대기";
      stEl.className = "al-sync-pill is-err";
    } else {
      stEl.textContent = "✓ 자동 누적 활성";
      stEl.className = "al-sync-pill is-ok";
    }
  }
  const pendEl = document.getElementById("al-stat-pending");
  if (pendEl) pendEl.textContent = String(state.alStats?.pending_count ?? 0);
  const trainEl = document.getElementById("al-stat-trained");
  if (trainEl) trainEl.textContent = String(state.alStats?.trained_count ?? 0);
  const saveBtn = document.getElementById("btn-save-learning") as HTMLButtonElement | null;
  if (saveBtn) {
    saveBtn.disabled = dirtyN === 0 || state.savingAl;
    saveBtn.textContent = state.savingAl
      ? "저장 중..."
      : dirtyN > 0
        ? `지금 저장 (${dirtyN}건)`
        : "모두 자동 저장됨";
  }
}

function scheduleAutoSync(): void {
  const dirty = getDirtyNumericFeedbackEntries();
  if (dirty.length === 0) {
    updateAutoSyncIndicator();
    return;
  }
  state.alSyncStatus = "queued";
  updateAutoSyncIndicator();
  if (autoSyncTimer !== null) {
    window.clearTimeout(autoSyncTimer);
  }
  autoSyncTimer = window.setTimeout(() => {
    autoSyncTimer = null;
    void flushAutoSync(false);
  }, AUTO_SYNC_DEBOUNCE_MS);
}

async function refreshActiveLearningStats(): Promise<void> {
  try {
    state.alStats = await fetchActiveLearningStats();
    updateAutoSyncIndicator();
  } catch {
    // ignore transient offline fetch
  }
}

async function flushAutoSync(showToast = false): Promise<void> {
  if (autoSyncTimer !== null) {
    window.clearTimeout(autoSyncTimer);
    autoSyncTimer = null;
  }
  const dirty = getDirtyNumericFeedbackEntries();
  if (dirty.length === 0 || state.savingAl) {
    updateAutoSyncIndicator();
    return;
  }

  state.savingAl = true;
  state.alSyncStatus = "syncing";
  updateAutoSyncIndicator();

  // Group dirty cells by source image filename (1 compact batch POST per sheet)
  const byFile = new Map<string, Array<{ cell: CellResult; fpKey: string; fpVal: string }>>();
  const now = new Date().toISOString();
  const nextBank = [...state.learningBank];
  const existingKeys = new Set(nextBank.map((x) => `${x.source_filename}:${x.id}`));

  for (const entry of dirty) {
    const srcName = entry.item.file.name;
    const list = byFile.get(srcName) ?? [];
    list.push({ cell: entry.cell, fpKey: entry.fpKey, fpVal: entry.fpVal });
    byFile.set(srcName, list);

    const localRec: SavedCorrection = {
      id: entry.cell.cell_id,
      saved_at: now,
      source_filename: srcName,
      original_text: entry.cell.original_text ?? "",
      corrected_text: entry.cell.text.trim(),
      confidence: entry.cell.confidence,
      crop_base64: entry.cell.crop_base64 as string,
    };
    const k = `${srcName}:${entry.cell.cell_id}`;
    if (existingKeys.has(k)) {
      const idx = nextBank.findIndex((x) => `${x.source_filename}:${x.id}` === k);
      if (idx >= 0) nextBank[idx] = localRec;
    } else {
      nextBank.push(localRec);
      existingKeys.add(k);
    }
  }
  state.learningBank = nextBank;
  persistLearningBank(nextBank);

  let syncedCount = 0;
  let hadError = false;
  for (const [srcName, entries] of byFile.entries()) {
    try {
      const resp = await syncFeedbackToCloud(
        srcName,
        entries.map((e) => e.cell)
      );
      state.alStats = resp;
      for (const e of entries) {
        syncedFingerprints.set(e.fpKey, e.fpVal);
      }
      syncedCount += resp.saved_count;
    } catch {
      hadError = true;
    }
  }

  state.savingAl = false;
  state.alSyncStatus = hadError ? "error" : "synced";
  updateAutoSyncIndicator();

  if (showToast && syncedCount > 0) {
    setToast(
      "ok",
      `검수 ${syncedCount}건 자동 저장 완료 (야간 학습 대기 ${state.alStats?.pending_count ?? syncedCount}건 · 매일 03:00 실행)`
    );
  }
}

function beaconFlushUnsynced(): void {
  if (!state.authenticated) return;
  const dirty = getDirtyNumericFeedbackEntries();
  if (!dirty.length) return;
  const byFile = new Map<string, CellResult[]>();
  for (const e of dirty) {
    const arr = byFile.get(e.item.file.name) ?? [];
    arr.push(e.cell);
    byFile.set(e.item.file.name, arr);
  }
  for (const [srcName, cells] of byFile.entries()) {
    flushKeepaliveFeedback(srcName, cells);
  }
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
    selectedRange: null,
    mergePickMode: false,
    undoStack: [],
    redoStack: [],
  }));

  const wasEmpty = state.items.length === 0;
  state.items = [...state.items, ...newItems];
  if (wasEmpty || !state.activeItemId) {
    state.activeItemId = newItems[0].id;
  }
  state.toast = rejected > 0 ? { type: "err", text: `지원 형식/용량 초과 파일 ${rejected}장은 제외되었습니다.` } : null;
  trackEvent("ocr_upload", { file_count: toAdd.length, mode: state.mode });
  render();
  await processQueue();
}

function maybeAutoOpenTutorialAfterRecognition(): void {
  if (tutorialAutoShownThisSession || isTutorialDismissed() || tutorial.isOpen()) return;
  const hasDone = state.items.some((x) => x.status === "done" && x.result);
  if (!hasDone || !state.authenticated) return;
  tutorialAutoShownThisSession = true;
  window.setTimeout(() => {
    const stillHasDone = state.items.some((x) => x.status === "done" && x.result);
    if (state.authenticated && stillHasDone && !isTutorialDismissed() && !tutorial.isOpen()) {
      openTutorial(0);
    }
  }, 260);
}

async function processQueue(): Promise<void> {
  if (state.queueRunning) return;
  state.queueRunning = true;
  const CONCURRENCY = 2;

  const runWorker = async (): Promise<void> => {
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
          confirmed: false,
        }));
        next.metadataLines = [...(res.metadata_lines ?? [])];
        if (res.sheet_title_suggestion) {
          next.sheetTitle = res.sheet_title_suggestion;
        }
        const firstWarn = next.cells.find((c) => isCellPendingReview(c));
        const firstNonEmpty = next.cells.find((c) => c.cell_type !== "empty");
        next.selectedCellId = firstWarn?.cell_id ?? firstNonEmpty?.cell_id ?? next.cells[0]?.cell_id ?? null;
        next.selectedRange = null;
        next.mergePickMode = false;
        next.undoStack = [];
        next.redoStack = [];
        next.status = "done";
        trackEvent("ocr_complete", {
          mode: res.mode_used,
          rows: res.rows,
          cols: res.cols,
          low_conf_count: res.low_confidence_count,
        });
        const curActive = getActiveItem();
        if (!curActive || curActive.status !== "done") {
          state.activeItemId = next.id;
        }
      } catch (err) {
        if (!state.items.some((x) => x.id === next.id)) continue;
        next.status = "error";
        next.error = err instanceof Error ? err.message : "인식 실패";
      }
      render();
      if (next.status === "done") {
        maybeAutoOpenTutorialAfterRecognition();
      }
    }
  };

  try {
    await Promise.all(Array.from({ length: CONCURRENCY }, () => runWorker()));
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
    item.selectedRange = null;
    item.mergePickMode = false;
    item.undoStack = [];
    item.redoStack = [];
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

function scrollSelectedBboxIntoView(cellId: string): void {
  const scroller = document.getElementById("image-scroller");
  const bbox = document.querySelector<HTMLElement>(`[data-bbox-id="${CSS.escape(cellId)}"]`);
  if (!scroller || !bbox) return;
  const sRect = scroller.getBoundingClientRect();
  const bRect = bbox.getBoundingClientRect();
  const padY = 24;
  const padX = 24;
  if (bRect.top < sRect.top + padY || bRect.bottom > sRect.bottom - padY) {
    const targetTop =
      scroller.scrollTop + (bRect.top - sRect.top) - (scroller.clientHeight - bRect.height) / 2;
    scroller.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
  }
  if (bRect.left < sRect.left + padX || bRect.right > sRect.right - padX) {
    const targetLeft =
      scroller.scrollLeft + (bRect.left - sRect.left) - (scroller.clientWidth - bRect.width) / 2;
    scroller.scrollTo({ left: Math.max(0, targetLeft), behavior: "smooth" });
  }
}

function selectCell(cellId: string, focusInput = false, scrollImage = true, preserveRange = false): void {
  const active = getActiveItem();
  if (!active) return;
  active.selectedCellId = cellId;
  if (!preserveRange) {
    active.selectedRange = null;
    active.mergePickMode = false;
    mergeHoverRect = null;
  }
  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.classList.toggle("box-selected", el.dataset.bboxId === cellId);
  });
  document.querySelectorAll<HTMLElement>("[data-cell-td]").forEach((td) => {
    td.classList.toggle("is-selected", td.dataset.cellTd === cellId);
  });
  updateRangeSelectionVisual();
  updateFocusStrip();
  const confirmSelBtn = document.getElementById("btn-confirm-active-cell") as HTMLButtonElement | null;
  const sel = active.cells.find((c) => c.cell_id === cellId);
  if (confirmSelBtn) {
    confirmSelBtn.disabled = !(sel && isCellPendingReview(sel));
  }
  const splitBtn = document.getElementById("btn-split-cell") as HTMLButtonElement | null;
  if (splitBtn) {
    const rSpan = Math.max(1, sel?.row_span ?? 1);
    const cSpan = Math.max(1, sel?.col_span ?? 1);
    const canSplit = Boolean(sel && (rSpan > 1 || cSpan > 1));
    splitBtn.disabled = !canSplit;
    splitBtn.textContent = canSplit ? `⊞ 나누기 (${rSpan}×${cSpan})` : "⊞ 나누기";
    splitBtn.classList.toggle("is-accent", canSplit);
  }
  if (scrollImage) {
    scrollSelectedBboxIntoView(cellId);
  }
  if (focusInput) {
    const inp = document.querySelector<HTMLInputElement | HTMLTextAreaElement>(
      `[data-edit-cell="${CSS.escape(cellId)}"]`
    );
    if (inp) {
      inp.focus();
      inp.scrollIntoView({ block: "nearest", inline: "nearest" });
      if ("select" in inp) inp.select();
    }
  }
}

function jumpToNextReviewCell(): void {
  const active = getActiveItem();
  if (!active) return;
  const reviewCells = active.cells.filter((c) => isCellPendingReview(c));
  if (reviewCells.length === 0) return;
  const curIdx = reviewCells.findIndex((c) => c.cell_id === active.selectedCellId);
  const next = reviewCells[(curIdx + 1) % reviewCells.length];
  selectCell(next.cell_id, true, true);
}

function confirmCell(cellId: string, jumpNext = true): void {
  const active = getActiveItem();
  if (!active) return;
  const cell = active.cells.find((c) => c.cell_id === cellId);
  if (!cell || cell.edited) return;
  pushUndoSnapshot(active, "맞음 확인");
  const remainingBefore = active.cells.filter((c) => isCellPendingReview(c));
  const curIdx = remainingBefore.findIndex((c) => c.cell_id === cellId);
  cell.confirmed = true;
  syncCellVisual(cell);
  syncUndoRedoButtons();
  if (jumpNext) {
    const remainingAfter = active.cells.filter((c) => isCellPendingReview(c));
    if (remainingAfter.length > 0) {
      const next = remainingAfter[curIdx >= 0 ? curIdx % remainingAfter.length : 0];
      selectCell(next.cell_id, true, true);
    } else if (remainingBefore.length > 0) {
      setToast("ok", "모든 '확인 필요' 셀 검수를 완료했습니다.");
    }
  }
}

function unconfirmCell(cellId: string): void {
  const active = getActiveItem();
  if (!active) return;
  const cell = active.cells.find((c) => c.cell_id === cellId);
  if (!cell) return;
  pushUndoSnapshot(active, "확인 취소");
  cell.confirmed = false;
  syncCellVisual(cell);
  syncUndoRedoButtons();
}

function clearCellValue(cellId: string): void {
  const active = getActiveItem();
  if (!active) return;
  const cell = active.cells.find((c) => c.cell_id === cellId);
  if (!cell) return;
  pushUndoSnapshot(active, "셀 비우기");
  const orig = cell.original_text ?? "";
  cell.text = "";
  cell.edited = orig !== "";
  cell.confirmed = false;
  const inp = document.querySelector<HTMLInputElement | HTMLTextAreaElement>(
    `[data-edit-cell="${CSS.escape(cellId)}"]`
  );
  if (inp) inp.value = "";
  syncCellVisual(cell);
  syncUndoRedoButtons();
}

function renderPreservingScroll(focusCellId?: string, scrollToEdge?: "bottom" | "right"): void {
  const tw = document.getElementById("table-wrap");
  const imgS = document.getElementById("image-scroller");
  const savedTableTop = tw?.scrollTop ?? 0;
  const savedTableLeft = tw?.scrollLeft ?? 0;
  const savedImgTop = imgS?.scrollTop ?? 0;
  const savedImgLeft = imgS?.scrollLeft ?? 0;

  render();

  const nextTw = document.getElementById("table-wrap");
  if (nextTw) {
    nextTw.scrollTop = scrollToEdge === "bottom" ? nextTw.scrollHeight : savedTableTop;
    nextTw.scrollLeft = scrollToEdge === "right" ? nextTw.scrollWidth : savedTableLeft;
  }
  const nextImgS = document.getElementById("image-scroller");
  if (nextImgS) {
    nextImgS.scrollTop = savedImgTop;
    nextImgS.scrollLeft = savedImgLeft;
  }
  if (focusCellId) {
    selectCell(focusCellId, true, false);
  }
}

function buildCoveredSlotSet(cells: CellResult[]): Set<string> {
  const covered = new Set<string>();
  for (const c of cells) {
    const rSpan = Math.max(1, c.row_span ?? 1);
    const cSpan = Math.max(1, c.col_span ?? 1);
    for (let rr = c.row; rr < c.row + rSpan; rr++) {
      for (let cc = c.col; cc < c.col + cSpan; cc++) {
        covered.add(`${rr}:${cc}`);
      }
    }
  }
  return covered;
}

function countMissingSlots(active: BatchItem): number {
  if (!active.result) return 0;
  const covered = buildCoveredSlotSet(active.cells);
  let missing = 0;
  for (let r = 0; r < active.result.rows; r++) {
    for (let c = 0; c < active.result.cols; c++) {
      if (!covered.has(`${r}:${c}`)) missing++;
    }
  }
  return missing;
}

function makeManualCell(r: number, c: number, cellType: CellType = "number"): CellResult {
  return {
    cell_id: `manual_r${r}_c${c}_${manualCellSeq++}`,
    row: r,
    col: c,
    row_span: 1,
    col_span: 1,
    cell_type: cellType,
    bbox: [0, 0, 0, 0],
    text: "",
    numeric_value: null,
    confidence: 1.0,
    char_confidences: [],
    needs_review: false,
    review_reason: "manual_cell",
    crop_base64: null,
    edited: false,
    confirmed: false,
    original_text: "",
    is_ditto: false,
    is_manual: true,
    trainable: false,
    exclude_from_training: true,
  };
}

function sortActiveCells(active: BatchItem): void {
  active.cells.sort((a, b) => (a.row !== b.row ? a.row - b.row : a.col - b.col));
  if (active.result) {
    active.result.total_cells = active.cells.length;
  }
}

function createManualCellAt(r: number, c: number, focusInput = true): CellResult | null {
  const active = getActiveItem();
  if (!active?.result) return null;
  if (r < 0 || c < 0 || r >= active.result.rows || c >= active.result.cols) return null;
  const covered = buildCoveredSlotSet(active.cells);
  if (covered.has(`${r}:${c}`)) {
    const existing = active.cells.find(
      (cell) =>
        r >= cell.row &&
        r < cell.row + Math.max(1, cell.row_span ?? 1) &&
        c >= cell.col &&
        c < cell.col + Math.max(1, cell.col_span ?? 1)
    );
    if (existing && focusInput) selectCell(existing.cell_id, true, false);
    return existing ?? null;
  }
  const sameRowHeader = active.cells.some((cell) => cell.row === r && cell.cell_type === "header");
  pushUndoSnapshot(active, "새 칸 생성");
  const created = makeManualCell(r, c, sameRowHeader ? "header" : "number");
  active.cells.push(created);
  sortActiveCells(active);
  active.selectedCellId = created.cell_id;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  renderPreservingScroll(focusInput ? created.cell_id : undefined);
  return created;
}

function fillAllMissingSlots(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const covered = buildCoveredSlotSet(active.cells);
  let missing = 0;
  for (let r = 0; r < active.result.rows; r++) {
    for (let c = 0; c < active.result.cols; c++) {
      if (!covered.has(`${r}:${c}`)) missing++;
    }
  }
  if (missing === 0) return;
  pushUndoSnapshot(active, "누락 칸 생성");
  let firstCreatedId: string | null = null;
  let added = 0;
  for (let r = 0; r < active.result.rows; r++) {
    const sameRowHeader = active.cells.some((cell) => cell.row === r && cell.cell_type === "header");
    for (let c = 0; c < active.result.cols; c++) {
      if (covered.has(`${r}:${c}`)) continue;
      const cell = makeManualCell(r, c, sameRowHeader ? "header" : "number");
      active.cells.push(cell);
      if (!firstCreatedId) firstCreatedId = cell.cell_id;
      added++;
    }
  }
  if (added === 0) return;
  sortActiveCells(active);
  if (firstCreatedId) active.selectedCellId = firstCreatedId;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text: `인식 누락 빈 칸 ${added}개를 입력 가능한 칸으로 생성했습니다. (엑셀 반영 · AI 학습 제외)`,
  };
  renderPreservingScroll(firstCreatedId ?? undefined);
}

function getCellRect(cell: CellResult): GridRect {
  const rSpan = Math.max(1, cell.row_span ?? 1);
  const cSpan = Math.max(1, cell.col_span ?? 1);
  return {
    r1: cell.row,
    c1: cell.col,
    r2: cell.row + rSpan - 1,
    c2: cell.col + cSpan - 1,
  };
}

function getTdRect(td: HTMLElement | null): GridRect | null {
  if (!td) return null;
  const r1 = Number(td.dataset.r1);
  const c1 = Number(td.dataset.c1);
  const r2 = Number(td.dataset.r2);
  const c2 = Number(td.dataset.c2);
  if (!Number.isFinite(r1) || !Number.isFinite(c1) || !Number.isFinite(r2) || !Number.isFinite(c2)) {
    return null;
  }
  return { r1, c1, r2, c2 };
}

function unionRects(a: GridRect, b: GridRect): GridRect {
  return {
    r1: Math.min(a.r1, b.r1),
    c1: Math.min(a.c1, b.c1),
    r2: Math.max(a.r2, b.r2),
    c2: Math.max(a.c2, b.c2),
  };
}

function expandRectToFullCells(
  cells: CellResult[],
  raw: GridRect,
  maxRows: number,
  maxCols: number
): GridRect {
  let r1 = Math.max(0, Math.min(raw.r1, raw.r2));
  let r2 = Math.min(maxRows - 1, Math.max(raw.r1, raw.r2));
  let c1 = Math.max(0, Math.min(raw.c1, raw.c2));
  let c2 = Math.min(maxCols - 1, Math.max(raw.c1, raw.c2));
  let changed = true;
  while (changed) {
    changed = false;
    for (const cell of cells) {
      const cr = getCellRect(cell);
      const overlaps = !(cr.r2 < r1 || cr.r1 > r2 || cr.c2 < c1 || cr.c1 > c2);
      if (overlaps) {
        if (cr.r1 < r1) {
          r1 = cr.r1;
          changed = true;
        }
        if (cr.r2 > r2) {
          r2 = cr.r2;
          changed = true;
        }
        if (cr.c1 < c1) {
          c1 = cr.c1;
          changed = true;
        }
        if (cr.c2 > c2) {
          c2 = cr.c2;
          changed = true;
        }
      }
    }
  }
  return { r1, c1, r2, c2 };
}

function isMergeableRect(active: BatchItem, rect: GridRect | null): boolean {
  if (!active.result || !rect) return false;
  const exp = expandRectToFullCells(active.cells, rect, active.result.rows, active.result.cols);
  const rSpan = exp.r2 - exp.r1 + 1;
  const cSpan = exp.c2 - exp.c1 + 1;
  if (rSpan * cSpan < 2) return false;
  const exactSingle = active.cells.find(
    (c) =>
      c.row === exp.r1 &&
      c.col === exp.c1 &&
      Math.max(1, c.row_span ?? 1) === rSpan &&
      Math.max(1, c.col_span ?? 1) === cSpan
  );
  return !exactSingle;
}

function getActiveAnchorRect(active: BatchItem): GridRect | null {
  const sel = active.cells.find((c) => c.cell_id === active.selectedCellId);
  if (sel) return getCellRect(sel);
  if (active.selectedRange) return active.selectedRange;
  return null;
}

function updateRangeSelectionVisual(): void {
  const active = getActiveItem();
  const range = active?.selectedRange ?? null;
  const preview = active?.mergePickMode ? mergeHoverRect : null;

  document.querySelectorAll<HTMLElement>(".sheet-table td[data-r1]").forEach((td) => {
    const tr = getTdRect(td);
    const inRange = Boolean(
      tr && range && tr.r1 >= range.r1 && tr.r2 <= range.r2 && tr.c1 >= range.c1 && tr.c2 <= range.c2
    );
    const inPreview = Boolean(
      tr && preview && tr.r1 >= preview.r1 && tr.r2 <= preview.r2 && tr.c1 >= preview.c1 && tr.c2 <= preview.c2
    );
    td.classList.toggle("is-in-range", inRange);
    td.classList.toggle("is-merge-preview", inPreview);
  });

  const tableEl = document.querySelector<HTMLElement>(".sheet-table");
  if (tableEl) {
    tableEl.classList.toggle("is-merge-picking", Boolean(active?.mergePickMode));
  }

  const editBar = document.getElementById("table-edit-bar");
  if (editBar) {
    editBar.classList.toggle("is-merge-picking", Boolean(active?.mergePickMode));
  }

  const mergeBtn = document.getElementById("btn-merge-cell") as HTMLButtonElement | null;
  const tipEl = document.getElementById("table-edit-tip");
  if (!active || !active.result) return;

  const mergeable = isMergeableRect(active, range);
  const canPick = Boolean(getActiveAnchorRect(active));
  if (mergeBtn) {
    if (active.mergePickMode) {
      mergeBtn.disabled = false;
      mergeBtn.textContent = "✕ 합치기 취소";
      mergeBtn.classList.remove("is-accent");
      mergeBtn.classList.add("is-merge-active");
    } else if (mergeable && range) {
      const rSpan = range.r2 - range.r1 + 1;
      const cSpan = range.c2 - range.c1 + 1;
      mergeBtn.disabled = false;
      mergeBtn.textContent = `⊟ 합치기 (${rSpan}×${cSpan})`;
      mergeBtn.classList.add("is-accent");
      mergeBtn.classList.remove("is-merge-active");
    } else {
      mergeBtn.disabled = !canPick;
      mergeBtn.textContent = "⊟ 합치기";
      mergeBtn.classList.remove("is-accent", "is-merge-active");
    }
  }

  if (tipEl) {
    if (active.mergePickMode) {
      if (preview && isMergeableRect(active, preview)) {
        const pr = preview.r2 - preview.r1 + 1;
        const pc = preview.c2 - preview.c1 + 1;
        tipEl.textContent = `클릭 시 ${pr}×${pc} (${pr * pc}칸)을 하나로 합칩니다 · 취소(Esc)`;
      } else {
        tipEl.textContent = "합칠 마지막 칸을 클릭하세요 · 드래그·Shift+클릭도 가능 (Esc 취소)";
      }
      tipEl.classList.add("is-highlight");
    } else if (mergeable && range) {
      const rSpan = range.r2 - range.r1 + 1;
      const cSpan = range.c2 - range.c1 + 1;
      tipEl.textContent = `${rSpan}×${cSpan} 선택 · 합치기 / Del 비우기 / Ctrl+D 채우기`;
      tipEl.classList.add("is-highlight");
    } else {
      tipEl.textContent = "Ctrl+Z 되돌리기 · Ctrl+D 채우기 · Ctrl+V 붙여넣기 · 우클릭 메뉴";
      tipEl.classList.remove("is-highlight");
    }
  }
}

function mergeCellRange(rawRect: GridRect): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const rect = expandRectToFullCells(active.cells, rawRect, active.result.rows, active.result.cols);
  if (!isMergeableRect(active, rect)) {
    active.mergePickMode = false;
    active.selectedRange = null;
    mergeHoverRect = null;
    updateRangeSelectionVisual();
    return;
  }

  const rSpan = rect.r2 - rect.r1 + 1;
  const cSpan = rect.c2 - rect.c1 + 1;
  pushUndoSnapshot(active, `칸 합치기 (${rSpan}×${cSpan})`);
  const inside: CellResult[] = [];
  const outside: CellResult[] = [];
  for (const cell of active.cells) {
    const cr = getCellRect(cell);
    const isInside = cr.r1 >= rect.r1 && cr.r2 <= rect.r2 && cr.c1 >= rect.c1 && cr.c2 <= rect.c2;
    if (isInside) inside.push(cell);
    else outside.push(cell);
  }
  inside.sort((a, b) => (a.row !== b.row ? a.row - b.row : a.col - b.col));

  const rowTexts = new Map<number, string[]>();
  for (const c of inside) {
    const t = c.text.trim();
    if (!t) continue;
    const arr = rowTexts.get(c.row) ?? [];
    arr.push(t);
    rowTexts.set(c.row, arr);
  }
  const mergedText = Array.from(rowTexts.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, parts]) => parts.join(" "))
    .join("\n");

  let mergedType: CellType = "number";
  if (inside.some((c) => c.cell_type === "header")) mergedType = "header";
  else if (inside.some((c) => c.cell_type === "metadata")) mergedType = "metadata";
  else if (inside.some((c) => c.cell_type === "date")) mergedType = "date";
  else if (inside.some((c) => c.cell_type === "text")) mergedType = "text";
  else if (inside.length === 0) {
    const sameRowHeader = active.cells.some((c) => c.row === rect.r1 && c.cell_type === "header");
    mergedType = sameRowHeader ? "header" : "number";
  }

  let bx1 = Infinity;
  let by1 = Infinity;
  let bx2 = -Infinity;
  let by2 = -Infinity;
  for (const c of inside) {
    const [x1, y1, x2, y2] = c.bbox;
    if (x2 > x1 && y2 > y1) {
      if (x1 < bx1) bx1 = x1;
      if (y1 < by1) by1 = y1;
      if (x2 > bx2) bx2 = x2;
      if (y2 > by2) by2 = y2;
    }
  }
  const mergedBbox: [number, number, number, number] =
    Number.isFinite(bx1) && bx2 > bx1 && by2 > by1 ? [bx1, by1, bx2, by2] : [0, 0, 0, 0];

  const mergedCell: CellResult = {
    ...makeManualCell(rect.r1, rect.c1, mergedType),
    row_span: rSpan,
    col_span: cSpan,
    bbox: mergedBbox,
    text: mergedText,
    original_text: mergedText,
    review_reason: "manual_merge",
  };

  active.cells = [...outside, mergedCell];
  sortActiveCells(active);
  active.selectedCellId = mergedCell.cell_id;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text: `${rSpan}×${cSpan} (${rSpan * cSpan}칸)을 하나로 합쳤습니다.`,
  };
  renderPreservingScroll(mergedCell.cell_id);
}

function mergeCellWithNeighbor(cellId: string, dir: "right" | "down"): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const cell = active.cells.find((x) => x.cell_id === cellId);
  if (!cell) return;
  const cr = getCellRect(cell);
  if (dir === "right") {
    if (cr.c2 + 1 >= active.result.cols) return;
    mergeCellRange({ r1: cr.r1, c1: cr.c1, r2: cr.r2, c2: cr.c2 + 1 });
  } else {
    if (cr.r2 + 1 >= active.result.rows) return;
    mergeCellRange({ r1: cr.r1, c1: cr.c1, r2: cr.r2 + 1, c2: cr.c2 });
  }
}

function handleMergeToolbarClick(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  if (active.mergePickMode) {
    active.mergePickMode = false;
    mergeHoverRect = null;
    updateRangeSelectionVisual();
    return;
  }
  if (active.selectedRange && isMergeableRect(active, active.selectedRange)) {
    mergeCellRange(active.selectedRange);
    return;
  }
  const anchor = getActiveAnchorRect(active);
  if (!anchor) {
    setToast("err", "먼저 합칠 시작 칸을 클릭해 선택해 주세요.");
    return;
  }
  active.mergePickMode = true;
  mergeHoverRect = anchor;
  updateRangeSelectionVisual();
}

function splitMergedCell(cellId: string): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const cell = active.cells.find((x) => x.cell_id === cellId);
  if (!cell) return;
  const rSpan = Math.max(1, cell.row_span ?? 1);
  const cSpan = Math.max(1, cell.col_span ?? 1);
  if (rSpan <= 1 && cSpan <= 1) return;

  const r0 = cell.row;
  const c0 = cell.col;
  const childType: CellType = cell.cell_type === "header" ? "header" : "number";
  pushUndoSnapshot(active, `칸 나누기 (${rSpan}×${cSpan})`);

  cell.row_span = 1;
  cell.col_span = 1;
  cell.is_manual = true;
  cell.trainable = false;
  cell.exclude_from_training = true;
  cell.crop_base64 = null;
  cell.needs_review = false;
  cell.review_reason = "manual_split";

  for (let rr = r0; rr < r0 + rSpan; rr++) {
    for (let cc = c0; cc < c0 + cSpan; cc++) {
      if (rr === r0 && cc === c0) continue;
      active.cells.push(makeManualCell(rr, cc, childType));
    }
  }
  sortActiveCells(active);
  active.selectedCellId = cell.cell_id;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text: `병합된 ${rSpan}×${cSpan} 칸을 ${rSpan * cSpan}개 개별 칸으로 나누었습니다.`,
  };
  renderPreservingScroll(cell.cell_id);
}

function insertRowAt(rawRow: number): void {
  const active = getActiveItem();
  if (!active?.result) return;
  if (active.result.rows >= 500) {
    setToast("err", "최대 500행까지 추가할 수 있습니다.");
    return;
  }
  const prevRows = active.result.rows;
  const targetRow = Math.max(0, Math.min(prevRows, Math.floor(rawRow)));
  pushUndoSnapshot(active, `${targetRow + 1}행 추가`);
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const preferredCol = Math.min(anchor?.c1 ?? 0, Math.max(0, active.result.cols - 1));

  active.result.rows += 1;
  const coveredCols = new Set<number>();
  for (const cell of active.cells) {
    const rSpan = Math.max(1, cell.row_span ?? 1);
    const cSpan = Math.max(1, cell.col_span ?? 1);
    const r1 = cell.row;
    const r2 = r1 + rSpan - 1;
    if (r1 >= targetRow) {
      cell.row += 1;
    } else if (r1 < targetRow && r2 >= targetRow) {
      cell.row_span = rSpan + 1;
      for (let cc = cell.col; cc < cell.col + cSpan; cc++) {
        coveredCols.add(cc);
      }
    }
  }

  const aboveHeader = targetRow > 0 && active.cells.some((c) => c.row === targetRow - 1 && c.cell_type === "header");
  const belowHeader = active.cells.some((c) => c.row === targetRow + 1 && c.cell_type === "header");
  const newRowType: CellType = (targetRow === 0 && belowHeader) || (aboveHeader && belowHeader) ? "header" : "number";

  let focusId: string | null = null;
  let firstCreatedId: string | null = null;
  for (let c = 0; c < active.result.cols; c++) {
    if (coveredCols.has(c)) continue;
    const cell = makeManualCell(targetRow, c, newRowType);
    active.cells.push(cell);
    if (!firstCreatedId) firstCreatedId = cell.cell_id;
    if (c === preferredCol) focusId = cell.cell_id;
  }
  const targetFocus = focusId ?? firstCreatedId;

  sortActiveCells(active);
  if (targetFocus) active.selectedCellId = targetFocus;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text:
      targetRow === prevRows
        ? `${targetRow + 1}행을 맨 아래에 추가했습니다.`
        : `${targetRow + 1}행 위치에 새 행을 삽입했습니다.`,
  };
  renderPreservingScroll(targetFocus ?? undefined, targetRow === prevRows ? "bottom" : undefined);
}

function insertColAt(rawCol: number): void {
  const active = getActiveItem();
  if (!active?.result) return;
  if (active.result.cols >= 100) {
    setToast("err", "최대 100열까지 추가할 수 있습니다.");
    return;
  }
  const prevCols = active.result.cols;
  const targetCol = Math.max(0, Math.min(prevCols, Math.floor(rawCol)));
  pushUndoSnapshot(active, `${targetCol + 1}열 추가`);
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const preferredRow = Math.min(anchor?.r1 ?? 0, Math.max(0, active.result.rows - 1));

  active.result.cols += 1;
  const coveredRows = new Set<number>();
  for (const cell of active.cells) {
    const rSpan = Math.max(1, cell.row_span ?? 1);
    const cSpan = Math.max(1, cell.col_span ?? 1);
    const c1 = cell.col;
    const c2 = c1 + cSpan - 1;
    if (c1 >= targetCol) {
      cell.col += 1;
    } else if (c1 < targetCol && c2 >= targetCol) {
      cell.col_span = cSpan + 1;
      for (let rr = cell.row; rr < cell.row + rSpan; rr++) {
        coveredRows.add(rr);
      }
    }
  }

  let focusId: string | null = null;
  let firstCreatedId: string | null = null;
  for (let r = 0; r < active.result.rows; r++) {
    if (coveredRows.has(r)) continue;
    const sameRowHeader = active.cells.some((cell) => cell.row === r && cell.cell_type === "header");
    const cell = makeManualCell(r, targetCol, sameRowHeader ? "header" : "number");
    active.cells.push(cell);
    if (!firstCreatedId) firstCreatedId = cell.cell_id;
    if (r === preferredRow) focusId = cell.cell_id;
  }
  const targetFocus = focusId ?? firstCreatedId;

  sortActiveCells(active);
  if (targetFocus) active.selectedCellId = targetFocus;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text:
      targetCol === prevCols
        ? `${targetCol + 1}열을 맨 오른쪽에 추가했습니다.`
        : `${targetCol + 1}열 위치에 새 열을 삽입했습니다.`,
  };
  renderPreservingScroll(targetFocus ?? undefined, targetCol === prevCols ? "right" : undefined);
}

function insertRowRelative(pos: "above" | "below"): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const targetRow = anchor
    ? pos === "above"
      ? anchor.r1
      : anchor.r2 + 1
    : pos === "above"
      ? 0
      : active.result.rows;
  insertRowAt(targetRow);
}

function insertColRelative(pos: "left" | "right"): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const targetCol = anchor
    ? pos === "left"
      ? anchor.c1
      : anchor.c2 + 1
    : pos === "left"
      ? 0
      : active.result.cols;
  insertColAt(targetCol);
}

// ============================================================================
// UNDO / REDO, ROW & COL DELETION, BULK OPS (DELETE / CTRL+D), EXCEL PASTE, HEADER TEMPLATES
// ============================================================================

function cloneCellsForSnapshot(cells: CellResult[]): CellResult[] {
  return cells.map((c) => ({
    ...c,
    bbox: [...c.bbox] as [number, number, number, number],
    char_confidences: [...c.char_confidences],
  }));
}

function syncUndoRedoButtons(): void {
  const active = getActiveItem();
  const undoBtn = document.getElementById("btn-undo") as HTMLButtonElement | null;
  const redoBtn = document.getElementById("btn-redo") as HTMLButtonElement | null;
  if (undoBtn) {
    const n = active?.undoStack.length ?? 0;
    undoBtn.disabled = n === 0;
    const last = n > 0 && active ? active.undoStack[n - 1].label : "";
    undoBtn.title = n > 0 ? `실행 취소: ${last} (Ctrl+Z)` : "실행 취소 (Ctrl+Z)";
  }
  if (redoBtn) {
    const n = active?.redoStack.length ?? 0;
    redoBtn.disabled = n === 0;
    const last = n > 0 && active ? active.redoStack[n - 1].label : "";
    redoBtn.title = n > 0 ? `다시 실행: ${last} (Ctrl+Y)` : "다시 실행 (Ctrl+Y)";
  }
}

function pushUndoSnapshot(active: BatchItem, label: string, resetTypingCoalesce = true): void {
  if (!active.result) return;
  active.undoStack.push({
    rows: active.result.rows,
    cols: active.result.cols,
    cells: cloneCellsForSnapshot(active.cells),
    selectedCellId: active.selectedCellId,
    label,
  });
  if (active.undoStack.length > MAX_UNDO_HISTORY) {
    active.undoStack.shift();
  }
  active.redoStack = [];
  if (resetTypingCoalesce) {
    lastTypedUndoCellId = null;
    lastTypedUndoAt = 0;
  }
}

function undoTableChange(): void {
  const active = getActiveItem();
  if (!active?.result || active.undoStack.length === 0) return;
  const snap = active.undoStack.pop()!;
  active.redoStack.push({
    rows: active.result.rows,
    cols: active.result.cols,
    cells: cloneCellsForSnapshot(active.cells),
    selectedCellId: active.selectedCellId,
    label: snap.label,
  });
  active.result.rows = snap.rows;
  active.result.cols = snap.cols;
  active.cells = cloneCellsForSnapshot(snap.cells);
  sortActiveCells(active);
  active.selectedCellId =
    active.cells.find((c) => c.cell_id === snap.selectedCellId)?.cell_id ?? active.cells[0]?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  lastTypedUndoCellId = null;
  lastTypedUndoAt = 0;
  state.toast = { type: "ok", text: `실행 취소: ${snap.label}` };
  scheduleAutoSync();
  renderPreservingScroll(active.selectedCellId ?? undefined);
}

function redoTableChange(): void {
  const active = getActiveItem();
  if (!active?.result || active.redoStack.length === 0) return;
  const snap = active.redoStack.pop()!;
  active.undoStack.push({
    rows: active.result.rows,
    cols: active.result.cols,
    cells: cloneCellsForSnapshot(active.cells),
    selectedCellId: active.selectedCellId,
    label: snap.label,
  });
  active.result.rows = snap.rows;
  active.result.cols = snap.cols;
  active.cells = cloneCellsForSnapshot(snap.cells);
  sortActiveCells(active);
  active.selectedCellId =
    active.cells.find((c) => c.cell_id === snap.selectedCellId)?.cell_id ?? active.cells[0]?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  lastTypedUndoCellId = null;
  lastTypedUndoAt = 0;
  state.toast = { type: "ok", text: `다시 실행: ${snap.label}` };
  scheduleAutoSync();
  renderPreservingScroll(active.selectedCellId ?? undefined);
}

function applyDeleteSingleRow(active: BatchItem, targetRow: number): void {
  if (!active.result) return;
  active.result.rows -= 1;
  const nextCells: CellResult[] = [];
  for (const cell of active.cells) {
    const rSpan = Math.max(1, cell.row_span ?? 1);
    const r1 = cell.row;
    const r2 = r1 + rSpan - 1;
    if (r2 < targetRow) {
      nextCells.push(cell);
    } else if (r1 > targetRow) {
      cell.row -= 1;
      nextCells.push(cell);
    } else if (r1 === targetRow && rSpan === 1) {
      // Drop cell completely contained in deleted row
    } else {
      // Merged cell starting on or straddling targetRow shrinks vertically by 1
      cell.row_span = Math.max(1, rSpan - 1);
      nextCells.push(cell);
    }
  }
  active.cells = nextCells;
}

function deleteRowRange(rawStart: number, rawEnd: number): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const rStart = Math.max(0, Math.min(rawStart, rawEnd));
  const rEnd = Math.min(active.result.rows - 1, Math.max(rawStart, rawEnd));
  if (rStart > rEnd) return;
  const count = rEnd - rStart + 1;
  if (active.result.rows - count < 1) {
    setToast("err", "최소 1행은 남겨야 합니다.");
    return;
  }
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const preferredCol = Math.min(anchor?.c1 ?? 0, Math.max(0, active.result.cols - 1));
  const label = count > 1 ? `${rStart + 1}~${rEnd + 1}행 삭제` : `${rStart + 1}행 삭제`;
  pushUndoSnapshot(active, label);

  for (let i = 0; i < count; i++) {
    applyDeleteSingleRow(active, rStart);
  }
  sortActiveCells(active);
  const nextRow = Math.min(rStart, active.result.rows - 1);
  const nextFocus =
    active.cells.find(
      (c) =>
        nextRow >= c.row &&
        nextRow < c.row + Math.max(1, c.row_span ?? 1) &&
        preferredCol >= c.col &&
        preferredCol < c.col + Math.max(1, c.col_span ?? 1)
    ) ?? active.cells.find((c) => c.row === nextRow) ?? active.cells[0] ?? null;

  active.selectedCellId = nextFocus?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = { type: "ok", text: `${label} 완료 (Ctrl+Z로 되돌리기 가능)` };
  renderPreservingScroll(active.selectedCellId ?? undefined);
}

function applyDeleteSingleCol(active: BatchItem, targetCol: number): void {
  if (!active.result) return;
  active.result.cols -= 1;
  const nextCells: CellResult[] = [];
  for (const cell of active.cells) {
    const cSpan = Math.max(1, cell.col_span ?? 1);
    const c1 = cell.col;
    const c2 = c1 + cSpan - 1;
    if (c2 < targetCol) {
      nextCells.push(cell);
    } else if (c1 > targetCol) {
      cell.col -= 1;
      nextCells.push(cell);
    } else if (c1 === targetCol && cSpan === 1) {
      // Drop cell completely contained in deleted column
    } else {
      // Merged cell starting on or straddling targetCol shrinks horizontally by 1
      cell.col_span = Math.max(1, cSpan - 1);
      nextCells.push(cell);
    }
  }
  active.cells = nextCells;
}

function deleteColRange(rawStart: number, rawEnd: number): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const cStart = Math.max(0, Math.min(rawStart, rawEnd));
  const cEnd = Math.min(active.result.cols - 1, Math.max(rawStart, rawEnd));
  if (cStart > cEnd) return;
  const count = cEnd - cStart + 1;
  if (active.result.cols - count < 1) {
    setToast("err", "최소 1열은 남겨야 합니다.");
    return;
  }
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  const preferredRow = Math.min(anchor?.r1 ?? 0, Math.max(0, active.result.rows - 1));
  const label = count > 1 ? `${cStart + 1}~${cEnd + 1}열 삭제` : `${cStart + 1}열 삭제`;
  pushUndoSnapshot(active, label);

  for (let i = 0; i < count; i++) {
    applyDeleteSingleCol(active, cStart);
  }
  sortActiveCells(active);
  const nextCol = Math.min(cStart, active.result.cols - 1);
  const nextFocus =
    active.cells.find(
      (c) =>
        preferredRow >= c.row &&
        preferredRow < c.row + Math.max(1, c.row_span ?? 1) &&
        nextCol >= c.col &&
        nextCol < c.col + Math.max(1, c.col_span ?? 1)
    ) ?? active.cells.find((c) => c.col === nextCol) ?? active.cells[0] ?? null;

  active.selectedCellId = nextFocus?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = { type: "ok", text: `${label} 완료 (Ctrl+Z로 되돌리기 가능)` };
  renderPreservingScroll(active.selectedCellId ?? undefined);
}

function deleteSelectedRows(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  if (!anchor) return;
  deleteRowRange(anchor.r1, anchor.r2);
}

function deleteSelectedCols(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const anchor = active.selectedRange ?? getActiveAnchorRect(active);
  if (!anchor) return;
  deleteColRange(anchor.c1, anchor.c2);
}

function findCellCovering(cells: CellResult[], r: number, c: number): CellResult | undefined {
  return cells.find(
    (cell) =>
      r >= cell.row &&
      r < cell.row + Math.max(1, cell.row_span ?? 1) &&
      c >= cell.col &&
      c < cell.col + Math.max(1, cell.col_span ?? 1)
  );
}

function clearSelectedRange(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const range = active.selectedRange;
  if (!range || !isMergeableRect(active, range)) {
    if (active.selectedCellId) clearCellValue(active.selectedCellId);
    return;
  }
  const targets = active.cells.filter((cell) => {
    const cr = getCellRect(cell);
    return !(cr.r2 < range.r1 || cr.r1 > range.r2 || cr.c2 < range.c1 || cr.c1 > range.c2);
  });
  if (targets.length === 0) return;

  pushUndoSnapshot(active, `선택 영역 비우기 (${targets.length}칸)`);
  for (const cell of targets) {
    const orig = cell.original_text ?? "";
    cell.text = "";
    cell.edited = orig !== "";
    cell.confirmed = false;
    cell.needs_review = false;
  }
  state.toast = { type: "ok", text: `선택한 ${targets.length}칸의 값을 비웠습니다.` };
  scheduleAutoSync();
  renderPreservingScroll();
}

function fillDownSelection(): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const rect = active.selectedRange ?? getActiveAnchorRect(active);
  if (!rect) return;

  const isMultiRow = rect.r2 > rect.r1;
  if (!isMultiRow && rect.r1 === 0) {
    setToast("err", "1행 위에는 복사할 칸이 없습니다. 여러 행을 드래그한 뒤 Ctrl+D를 누르세요.");
    return;
  }

  pushUndoSnapshot(active, isMultiRow ? "아래로 채우기 (Ctrl+D)" : "위 칸 값 채우기 (Ctrl+D)");
  let filled = 0;

  if (isMultiRow) {
    for (let c = rect.c1; c <= rect.c2; c++) {
      const srcCell = findCellCovering(active.cells, rect.r1, c);
      const srcText = srcCell?.text ?? "";
      for (let r = rect.r1 + 1; r <= rect.r2; r++) {
        const existing = findCellCovering(active.cells, r, c);
        if (existing) {
          if (existing.row === r && existing.col === c) {
            existing.text = srcText;
            existing.edited = srcText !== (existing.original_text ?? "");
            existing.confirmed = false;
            existing.needs_review = false;
            existing.exclude_from_training = true;
            filled++;
          }
        } else {
          const sameRowHeader = active.cells.some((x) => x.row === r && x.cell_type === "header");
          const created = makeManualCell(r, c, sameRowHeader ? "header" : "number");
          created.text = srcText;
          created.edited = srcText !== "";
          active.cells.push(created);
          filled++;
        }
      }
    }
  } else {
    for (let c = rect.c1; c <= rect.c2; c++) {
      const srcCell = findCellCovering(active.cells, rect.r1 - 1, c);
      const srcText = srcCell?.text ?? "";
      const existing = findCellCovering(active.cells, rect.r1, c);
      if (existing) {
        if (existing.row === rect.r1 && existing.col === c) {
          existing.text = srcText;
          existing.edited = srcText !== (existing.original_text ?? "");
          existing.confirmed = false;
          existing.needs_review = false;
          existing.exclude_from_training = true;
          filled++;
        }
      } else {
        const sameRowHeader = active.cells.some((x) => x.row === rect.r1 && x.cell_type === "header");
        const created = makeManualCell(rect.r1, c, sameRowHeader ? "header" : "number");
        created.text = srcText;
        created.edited = srcText !== "";
        active.cells.push(created);
        filled++;
      }
    }
  }

  sortActiveCells(active);
  state.toast = { type: "ok", text: `아래로 채우기 완료 (${filled}칸 · AI 학습 자동 제외)` };
  scheduleAutoSync();
  const keepRange = Boolean(active.selectedRange && isMergeableRect(active, active.selectedRange));
  renderPreservingScroll(keepRange ? undefined : (active.selectedCellId ?? undefined));
}

function parseClipboardGrid(raw: string): string[][] {
  const normalized = raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const rows: string[][] = [];
  let row: string[] = [];
  let cur = "";
  let inQuotes = false;

  for (let i = 0; i < normalized.length; i++) {
    const ch = normalized[i];
    if (inQuotes) {
      if (ch === '"') {
        if (normalized[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"' && cur.length === 0) {
      inQuotes = true;
    } else if (ch === "\t") {
      row.push(cur);
      cur = "";
    } else if (ch === "\n") {
      row.push(cur);
      rows.push(row);
      row = [];
      cur = "";
    } else {
      cur += ch;
    }
  }
  row.push(cur);
  rows.push(row);

  // Strip Excel's single trailing newline row
  if (rows.length > 1) {
    const last = rows[rows.length - 1];
    if (last.length === 1 && last[0] === "") {
      rows.pop();
    }
  }
  return rows;
}

function pasteGridAtSelection(rawText: string): boolean {
  const active = getActiveItem();
  if (!active?.result) return false;
  const matrix = parseClipboardGrid(rawText);
  if (matrix.length === 0) return false;
  const pasteRows = matrix.length;
  const pasteCols = Math.max(...matrix.map((r) => r.length));
  if (pasteCols === 0) return false;

  const selRange = active.selectedRange;
  const hasMultiRange = Boolean(selRange && isMergeableRect(active, selRange));

  // Single-value paste across a multi-cell range fills every selected cell
  if (pasteRows === 1 && pasteCols === 1 && hasMultiRange && selRange) {
    const val = matrix[0][0];
    pushUndoSnapshot(active, "선택 영역 일괄 붙여넣기");
    let applied = 0;
    for (let r = selRange.r1; r <= selRange.r2; r++) {
      for (let c = selRange.c1; c <= selRange.c2; c++) {
        const existing = findCellCovering(active.cells, r, c);
        if (existing) {
          if (existing.row === r && existing.col === c) {
            existing.text = val;
            existing.edited = val !== (existing.original_text ?? "");
            existing.confirmed = false;
            existing.needs_review = false;
            existing.exclude_from_training = true;
            applied++;
          }
        } else {
          const sameRowHeader = active.cells.some((x) => x.row === r && x.cell_type === "header");
          const created = makeManualCell(r, c, sameRowHeader ? "header" : "number");
          created.text = val;
          created.edited = val !== "";
          active.cells.push(created);
          applied++;
        }
      }
    }
    sortActiveCells(active);
    state.toast = { type: "ok", text: `선택한 ${applied}칸에 붙여넣었습니다. (AI 학습 제외)` };
    scheduleAutoSync();
    renderPreservingScroll();
    return true;
  }

  const anchor = selRange ?? getActiveAnchorRect(active);
  const startR = anchor?.r1 ?? 0;
  const startC = anchor?.c1 ?? 0;
  const maxR = Math.min(500, startR + pasteRows);
  const maxC = Math.min(100, startC + pasteCols);

  pushUndoSnapshot(active, `엑셀 붙여넣기 (${pasteRows}×${pasteCols})`);
  if (maxR > active.result.rows) active.result.rows = maxR;
  if (maxC > active.result.cols) active.result.cols = maxC;

  let applied = 0;
  for (let dr = 0; dr < pasteRows; dr++) {
    const tr = startR + dr;
    if (tr >= 500) break;
    const line = matrix[dr];
    for (let dc = 0; dc < line.length; dc++) {
      const tc = startC + dc;
      if (tc >= 100) break;
      const val = line[dc];
      const existing = findCellCovering(active.cells, tr, tc);
      if (existing) {
        if (existing.row === tr && existing.col === tc) {
          existing.text = val;
          existing.edited = val !== (existing.original_text ?? "");
          existing.confirmed = false;
          existing.needs_review = false;
          existing.exclude_from_training = true;
          applied++;
        }
      } else {
        const sameRowHeader = active.cells.some((x) => x.row === tr && x.cell_type === "header");
        const created = makeManualCell(tr, tc, sameRowHeader ? "header" : "number");
        created.text = val;
        created.edited = val !== "";
        active.cells.push(created);
        applied++;
      }
    }
  }

  sortActiveCells(active);
  const topLeftCell = findCellCovering(active.cells, startR, startC);
  if (topLeftCell) active.selectedCellId = topLeftCell.cell_id;
  const pastedRect = expandRectToFullCells(
    active.cells,
    { r1: startR, c1: startC, r2: Math.max(startR, maxR - 1), c2: Math.max(startC, maxC - 1) },
    active.result.rows,
    active.result.cols
  );
  active.selectedRange = isMergeableRect(active, pastedRect) ? pastedRect : null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text: `엑셀 범위 ${pasteRows}×${pasteCols} (${applied}칸)을 붙여넣었습니다. (AI 학습 제외)`,
  };
  scheduleAutoSync();
  renderPreservingScroll();
  return true;
}

function detectHeaderRowCount(active: BatchItem): number {
  if (!active.result || active.result.rows === 0) return 0;
  let count = 0;
  const limit = Math.min(4, active.result.rows);
  for (let r = 0; r < limit; r++) {
    const rowCells = active.cells.filter((c) => c.row <= r && c.row + Math.max(1, c.row_span ?? 1) > r);
    const nonEmpty = rowCells.filter((c) => c.text.trim() !== "");
    if (nonEmpty.length === 0) break;
    const headerTyped = nonEmpty.filter((c) => c.cell_type === "header" || c.cell_type === "metadata").length;
    const hasDecimalMeasurement = nonEmpty.some((c) => /^-?\d+\.\d*$/.test(c.text.trim()));
    const numericLike = nonEmpty.filter((c) => /^-?\d+(?:\.\d*)?$/.test(c.text.trim())).length;
    const isHdrRow =
      r === 0
        ? headerTyped > 0 || numericLike < nonEmpty.length / 2
        : !hasDecimalMeasurement && headerTyped >= Math.ceil(nonEmpty.length / 2) && numericLike < nonEmpty.length;
    if (isHdrRow) {
      count = r + 1;
    } else {
      break;
    }
  }
  return count;
}

function saveCurrentHeaderTemplate(rawName: string, rawHeaderRows: number): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const name = rawName.trim() || `${active.sheetTitle || "연구실"} 양식 (${active.result.cols}열)`;
  const headerRows = Math.max(1, Math.min(active.result.rows, Math.min(5, Math.floor(rawHeaderRows))));
  const headerCells: HeaderTemplateCell[] = active.cells
    .filter((c) => c.row < headerRows)
    .map((c) => ({
      row: c.row,
      col: c.col,
      row_span: Math.max(1, Math.min(headerRows - c.row, c.row_span ?? 1)),
      col_span: Math.max(1, c.col_span ?? 1),
      text: c.text,
    }));

  const tpl: HeaderTemplate = {
    id: `tpl_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    name,
    headerRows,
    cols: active.result.cols,
    cells: headerCells,
    createdAt: new Date().toISOString(),
  };

  state.headerTemplates = [tpl, ...state.headerTemplates].slice(0, 30);
  state.selectedTemplateId = tpl.id;
  state.showTemplateSaveBox = false;
  persistHeaderTemplates(state.headerTemplates);
  setToast("ok", `헤더 양식 '${name}' (${headerRows}행 × ${tpl.cols}열)을 저장했습니다.`);
}

function applyHeaderTemplate(templateId: string): void {
  const active = getActiveItem();
  const tpl = state.headerTemplates.find((t) => t.id === templateId);
  if (!active?.result || !tpl) return;

  let oldHeaderRows = detectHeaderRowCount(active);
  if (oldHeaderRows === 0 && active.result.rows > 0) {
    // Replace row 0 if it looks like non-numeric header text; otherwise insert above numeric data
    const row0Cells = active.cells.filter((c) => c.row === 0 && c.text.trim() !== "");
    const nonNumeric = row0Cells.filter((c) => !ALLOWED_REGEX.test(c.text.trim())).length;
    if (row0Cells.length > 0 && nonNumeric >= Math.ceil(row0Cells.length / 2)) {
      oldHeaderRows = 1;
    }
  }

  pushUndoSnapshot(active, `헤더 양식 적용: ${tpl.name}`);
  const rowDelta = tpl.headerRows - oldHeaderRows;
  const keptDataCells: CellResult[] = [];
  for (const cell of active.cells) {
    if (cell.row >= oldHeaderRows) {
      cell.row += rowDelta;
      keptDataCells.push(cell);
    }
  }

  const newHeaderCells: CellResult[] = tpl.cells.map((tc) => ({
    ...makeManualCell(tc.row, tc.col, "header"),
    row_span: Math.max(1, tc.row_span),
    col_span: Math.max(1, tc.col_span),
    text: tc.text,
    original_text: tc.text,
    review_reason: "header_template",
  }));

  active.result.rows = Math.max(tpl.headerRows, active.result.rows + rowDelta);
  active.result.cols = Math.max(active.result.cols, tpl.cols);
  active.cells = [...newHeaderCells, ...keptDataCells];
  sortActiveCells(active);
  const firstData = active.cells.find((c) => c.row >= tpl.headerRows) ?? active.cells[0] ?? null;
  active.selectedCellId = firstData?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  state.toast = {
    type: "ok",
    text: `양식 '${tpl.name}' (${tpl.headerRows}행 × ${tpl.cols}열)을 헤더에 적용했습니다.`,
  };
  renderPreservingScroll(active.selectedCellId ?? undefined);
}

function deleteHeaderTemplate(templateId: string): void {
  const idx = state.headerTemplates.findIndex((t) => t.id === templateId);
  if (idx < 0) return;
  const removed = state.headerTemplates[idx];
  state.headerTemplates = state.headerTemplates.filter((t) => t.id !== templateId);
  state.selectedTemplateId = state.headerTemplates[0]?.id ?? "";
  persistHeaderTemplates(state.headerTemplates);
  setToast("ok", `헤더 양식 '${removed.name}'을(를) 삭제했습니다.`);
}

function closeTableContextMenu(): void {
  document.getElementById("table-ctx-menu")?.remove();
  document.getElementById("table-ctx-backdrop")?.remove();
}

function openTableContextMenu(
  clientX: number,
  clientY: number,
  items: Array<{ label: string; disabled?: boolean; danger?: boolean; action?: () => void; divider?: boolean }>,
  mobileTitle?: string
): void {
  closeTableContextMenu();
  const mobile = isMobileViewport();
  if (mobile) {
    const backdrop = document.createElement("div");
    backdrop.id = "table-ctx-backdrop";
    backdrop.className = "table-ctx-backdrop";
    backdrop.addEventListener("click", closeTableContextMenu);
    document.body.appendChild(backdrop);
  }

  const menu = document.createElement("div");
  menu.id = "table-ctx-menu";
  menu.className = `table-ctx-menu${mobile ? " is-mobile-sheet" : ""}`;
  menu.setAttribute("role", "menu");

  if (mobile && mobileTitle) {
    const titleEl = document.createElement("div");
    titleEl.className = "table-ctx-title";
    titleEl.textContent = mobileTitle;
    menu.appendChild(titleEl);
  }

  for (const item of items) {
    if (item.divider) {
      const sep = document.createElement("div");
      sep.className = "table-ctx-sep";
      menu.appendChild(sep);
      continue;
    }
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `table-ctx-item${item.danger ? " is-danger" : ""}`;
    btn.setAttribute("role", "menuitem");
    btn.textContent = item.label;
    if (item.disabled) {
      btn.disabled = true;
    } else if (item.action) {
      btn.addEventListener("click", () => {
        closeTableContextMenu();
        item.action?.();
      });
    }
    menu.appendChild(btn);
  }

  if (mobile) {
    const sep = document.createElement("div");
    sep.className = "table-ctx-sep";
    menu.appendChild(sep);
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "table-ctx-item is-cancel";
    cancelBtn.textContent = "닫기";
    cancelBtn.addEventListener("click", closeTableContextMenu);
    menu.appendChild(cancelBtn);
  }

  document.body.appendChild(menu);
  if (!mobile) {
    const rect = menu.getBoundingClientRect();
    const left = Math.max(8, Math.min(clientX, window.innerWidth - rect.width - 8));
    const top = Math.max(8, Math.min(clientY, window.innerHeight - rect.height - 8));
    menu.style.left = `${left}px`;
    menu.style.top = `${top}px`;
  }
}

function deleteManualCell(cellId: string): void {
  const active = getActiveItem();
  if (!active?.result) return;
  const idx = active.cells.findIndex((x) => x.cell_id === cellId);
  if (idx < 0 || !active.cells[idx].is_manual) return;
  pushUndoSnapshot(active, "직접 만든 칸 삭제");
  active.cells.splice(idx, 1);
  sortActiveCells(active);
  active.selectedCellId = active.cells[Math.max(0, idx - 1)]?.cell_id ?? null;
  active.selectedRange = null;
  active.mergePickMode = false;
  mergeHoverRect = null;
  renderPreservingScroll();
}

function confirmAllRemainingReviewCells(): void {
  const active = getActiveItem();
  if (!active) return;
  const pending = active.cells.filter((c) => isCellPendingReview(c));
  if (pending.length === 0) return;
  pushUndoSnapshot(active, `남은 셀 모두 맞음 (${pending.length}건)`);
  for (const c of pending) c.confirmed = true;
  scheduleAutoSync();
  setToast("ok", `남은 ${pending.length}건의 셀을 모두 '맞음'으로 확인했습니다.`);
}

function updateFocusStrip(): void {
  const strip = document.getElementById("focus-strip");
  const active = getActiveItem();
  if (!strip || !active) return;
  const sel = active.cells.find((c) => c.cell_id === active.selectedCellId);
  if (!sel) {
    strip.innerHTML = `<div class="empty-hint">표의 셀이나 이미지 칸을 클릭하세요.</div>`;
    const mobBarEmpty = document.getElementById("mobile-cell-bar");
    if (mobBarEmpty) {
      mobBarEmpty.innerHTML = `<span class="mob-cell-empty">표에서 숫자를 탭해 수정하거나 행·열 번호를 탭해 편집하세요</span>`;
    }
    return;
  }
  const pending = isCellPendingReview(sel);
  const confirmed = Boolean(sel.confirmed && !sel.edited);
  const typeLabel: Record<string, string> = {
    header: "헤더",
    metadata: "표 정보",
    date: "날짜",
    number: "숫자",
    text: "텍스트",
    empty: "빈 칸",
  };
  const isDitto = Boolean(sel.is_ditto);
  const isManual = Boolean(sel.is_manual);
  const isExcluded = isCellExcludedFromTraining(sel);
  const rSpan = Math.max(1, sel.row_span ?? 1);
  const cSpan = Math.max(1, sel.col_span ?? 1);
  const isMerged = rSpan > 1 || cSpan > 1;
  const statusText = isManual
    ? sel.edited
      ? "✎ 직접 입력됨 (학습 제외)"
      : "✎ 직접 만든 칸"
    : sel.edited
      ? isExcluded
        ? "수정됨 (학습 제외)"
        : "수정됨"
      : isDitto
        ? "↓ 화살표 자동 채움"
        : confirmed
          ? `✓ 맞음 확인됨 · ${(sel.confidence * 100).toFixed(1)}%`
          : sel.cell_type === "empty"
            ? "빈 칸"
            : pending
              ? `확인 필요 · ${(sel.confidence * 100).toFixed(1)}%`
              : `${typeLabel[sel.cell_type] ?? ""} · ${(sel.confidence * 100).toFixed(1)}%`;
  const statusCls = pending
    ? "is-warn-txt"
    : isDitto
      ? "is-ditto-txt"
      : sel.edited || isManual
        ? "is-edit-txt"
        : confirmed
          ? "is-ok-txt"
          : "";
  const spanLabel = isMerged ? ` (${rSpan}×${cSpan})` : "";

  const res = active.result;
  const selRange = active.selectedRange;
  const canMergeSelectedRange = Boolean(selRange && isMergeableRect(active, selRange));
  const canMergeRight = Boolean(res && sel.col + cSpan < res.cols);
  const canMergeDown = Boolean(res && sel.row + rSpan < res.rows);

  const rangeMergeHtml =
    canMergeSelectedRange && selRange
      ? `<div class="focus-actions">
           <button type="button" class="btn btn-primary btn-xs w-full" id="btn-focus-merge-range" title="선택한 영역을 하나의 칸으로 합치기">⊟ 선택 영역 합치기 (${selRange.r2 - selRange.r1 + 1}×${selRange.c2 - selRange.c1 + 1})</button>
         </div>
         <div class="focus-actions">
           <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-focus-fill-down" title="첫 행 값으로 아래 선택 칸 모두 채우기 (Ctrl+D)">↓ 아래로 채우기</button>
           <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-focus-clear-range" title="선택 영역 값 한 번에 비우기 (Delete)">⌫ 영역 비우기</button>
         </div>`
      : "";

  const quickMergeHtml =
    !canMergeSelectedRange && (canMergeRight || canMergeDown)
      ? `<div class="focus-actions">
           ${canMergeRight ? `<button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-focus-merge-right" title="오른쪽 인접 칸과 하나로 합치기">⊟ 오른쪽 합치기</button>` : ""}
           ${canMergeDown ? `<button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-focus-merge-down" title="아래쪽 인접 칸과 하나로 합치기">⊟ 아래 합치기</button>` : ""}
         </div>`
      : "";

  const splitActionHtml = isMerged
    ? `<div class="focus-actions">
         <button type="button" class="btn btn-primary btn-xs w-full" id="btn-focus-split-cell" title="병합된 셀을 개별 칸으로 분리해 각각 입력">⊞ 병합 칸 나누기 (${rSpan}×${cSpan} → ${rSpan * cSpan}칸)</button>
       </div>`
    : "";

  let actionsHtml = "";
  if (pending) {
    actionsHtml = `
      <div class="focus-actions">
        <button type="button" class="btn btn-success btn-xs flex-1" id="btn-confirm-cell" title="현재 숫자가 맞으면 클릭 (Ctrl+Enter)">✓ 맞음 확인</button>
        <button type="button" class="btn btn-ghost btn-xs" id="btn-clear-cell" title="빈칸인데 잘못 읽혔을 때 비우기">빈칸 비우기</button>
      </div>
      <div class="focus-shortcut-hint mono">단축키: Ctrl+Enter 맞음 확인</div>
    `;
  } else if (confirmed) {
    actionsHtml = `
      <div class="focus-actions">
        <span class="confirmed-pill flex-1">✓ 맞음으로 확인됨</span>
        <button type="button" class="btn btn-ghost btn-xs" id="btn-unconfirm-cell" title="확인 표시 되돌리기">↺ 취소</button>
      </div>
    `;
  } else if (isManual) {
    actionsHtml = `
      <div class="focus-actions">
        ${sel.text.trim() !== "" ? `<button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-clear-cell">비우기</button>` : ""}
        <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-delete-manual-cell" title="직접 추가한 이 칸 삭제">이 칸 삭제</button>
      </div>
    `;
  } else if (sel.text.trim() !== "") {
    actionsHtml = `
      <div class="focus-actions">
        <button type="button" class="btn btn-ghost btn-xs w-full" id="btn-clear-cell" title="이 칸 값을 빈칸으로 비우기">빈칸으로 비우기</button>
      </div>
    `;
  }

  const trainGuardHtml = isManual
    ? `<div class="focus-manual-note">✎ 직접 만든 칸 · 엑셀에 그대로 반영 (AI 학습 제외)</div>`
    : isDitto || sel.trainable === false
      ? `<div class="focus-ditto-note">↓ 위 칸 화살표(동일값) · AI 숫자 학습 자동 제외</div>`
      : sel.edited || (sel.confirmed && sel.needs_review)
        ? `<label class="al-exclude-toggle" title="화살표(↓)·동일기호(〃) 등 실제 숫자가 아닌 기호일 때 체크하면 AI 학습에서 제외됩니다">
             <input type="checkbox" id="chk-exclude-training" ${sel.exclude_from_training ? "checked" : ""} />
             <span>화살표·동일기호 칸 (AI 학습 제외)</span>
           </label>`
        : "";

  strip.innerHTML = `
    <div class="focus-head">
      <span class="focus-coord mono">${sel.row + 1}행 ${sel.col + 1}열${spanLabel}</span>
      <span class="focus-conf ${statusCls}">${statusText}</span>
    </div>
    ${sel.crop_base64 ? `<div class="crop-box"><img src="${sel.crop_base64}" alt="선택 셀 원본" class="crop-thumb" /></div>` : ""}
    <div class="focus-val-row">
      <span class="focus-val-lbl">현재값</span>
      <span class="focus-val mono">${esc(sel.text || "(빈 칸)")}</span>
      ${sel.edited && sel.original_text ? `<span class="focus-orig mono">원본 ${esc(sel.original_text)}</span>` : ""}
    </div>
    ${trainGuardHtml}
    ${rangeMergeHtml}
    ${quickMergeHtml}
    ${splitActionHtml}
    ${actionsHtml}
  `;

  document.getElementById("btn-confirm-cell")?.addEventListener("click", () => confirmCell(sel.cell_id, true));
  document.getElementById("btn-unconfirm-cell")?.addEventListener("click", () => unconfirmCell(sel.cell_id));
  document.getElementById("btn-clear-cell")?.addEventListener("click", () => clearCellValue(sel.cell_id));
  document.getElementById("btn-focus-merge-range")?.addEventListener("click", () => {
    if (active.selectedRange) mergeCellRange(active.selectedRange);
  });
  document.getElementById("btn-focus-fill-down")?.addEventListener("click", fillDownSelection);
  document.getElementById("btn-focus-clear-range")?.addEventListener("click", clearSelectedRange);
  document.getElementById("btn-focus-merge-right")?.addEventListener("click", () => mergeCellWithNeighbor(sel.cell_id, "right"));
  document.getElementById("btn-focus-merge-down")?.addEventListener("click", () => mergeCellWithNeighbor(sel.cell_id, "down"));
  document.getElementById("btn-focus-split-cell")?.addEventListener("click", () => splitMergedCell(sel.cell_id));
  document.getElementById("btn-delete-manual-cell")?.addEventListener("click", () => deleteManualCell(sel.cell_id));
  document.getElementById("chk-exclude-training")?.addEventListener("change", (ev) => {
    sel.exclude_from_training = (ev.target as HTMLInputElement).checked;
    syncCellVisual(sel);
  });

  // Sync mobile inline selected-cell bar (crop preview + 1-tap confirm/clear/detail)
  const mobBar = document.getElementById("mobile-cell-bar");
  if (mobBar) {
    const mobCrop = sel.crop_base64
      ? `<button type="button" class="mob-cell-crop-btn" id="btn-mob-cell-crop" title="원본 크게 보기"><img src="${sel.crop_base64}" alt="선택 칸 원본" class="mob-cell-crop-img" /></button>`
      : "";
    const mobPrimaryAct = pending
      ? `<button type="button" class="btn btn-success btn-xs mob-act-pill" id="btn-mob-cell-confirm">✓ 맞음</button>
         <button type="button" class="btn btn-ghost btn-xs mob-act-pill" id="btn-mob-cell-clear">비우기</button>`
      : confirmed
        ? `<span class="mob-ok-tag">✓ 확인</span>
           <button type="button" class="btn btn-ghost btn-xs mob-act-pill" id="btn-mob-cell-unconfirm">취소</button>`
        : isMerged
          ? `<button type="button" class="btn btn-primary btn-xs mob-act-pill" id="btn-mob-cell-split">⊞ 나누기</button>`
          : sel.text.trim() !== ""
            ? `<button type="button" class="btn btn-ghost btn-xs mob-act-pill" id="btn-mob-cell-clear">비우기</button>`
            : "";
    mobBar.innerHTML = `
      <div class="mob-cell-left">
        <span class="focus-coord mono">${sel.row + 1}행 ${sel.col + 1}열${spanLabel}</span>
        ${mobCrop}
        <span class="mob-cell-status ${statusCls}">${pending ? `${Math.round(sel.confidence * 100)}% 확인` : esc(sel.text || "빈 칸")}</span>
      </div>
      <div class="mob-cell-right">
        ${mobPrimaryAct}
        <button type="button" class="btn btn-ghost btn-xs mob-act-pill" id="btn-mob-cell-detail" aria-label="선택 셀 상세 열기">상세</button>
      </div>
    `;
    document.getElementById("btn-mob-cell-confirm")?.addEventListener("click", () => confirmCell(sel.cell_id, true));
    document.getElementById("btn-mob-cell-unconfirm")?.addEventListener("click", () => unconfirmCell(sel.cell_id));
    document.getElementById("btn-mob-cell-clear")?.addEventListener("click", () => clearCellValue(sel.cell_id));
    document.getElementById("btn-mob-cell-split")?.addEventListener("click", () => splitMergedCell(sel.cell_id));
    const openDetail = () => setMobileDrawer("right");
    document.getElementById("btn-mob-cell-detail")?.addEventListener("click", openDetail);
    document.getElementById("btn-mob-cell-crop")?.addEventListener("click", openDetail);
  }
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
  const lowN = active ? active.cells.filter((c) => isCellPendingReview(c)).length : 0;
  const edN = active ? active.cells.filter((c) => c.edited).length : 0;
  const sel = active?.cells.find((c) => c.cell_id === active.selectedCellId) ?? null;

  document.querySelectorAll<HTMLElement>("[data-stat-low]").forEach((el) => {
    el.textContent = String(lowN);
  });
  document.querySelectorAll<HTMLElement>("[data-stat-edited]").forEach((el) => {
    el.textContent = String(edN);
  });
  const jumpBtn = document.getElementById("btn-jump-review") as HTMLButtonElement | null;
  const confirmSelBtn = document.getElementById("btn-confirm-active-cell") as HTMLButtonElement | null;
  const confirmAllBtn = document.getElementById("btn-confirm-all-review") as HTMLButtonElement | null;
  if (jumpBtn) {
    jumpBtn.disabled = lowN === 0;
    jumpBtn.textContent = lowN > 0 ? `다음 확인 셀 (${lowN})` : "모두 확인됨";
  }
  if (confirmSelBtn) {
    confirmSelBtn.disabled = !(sel && isCellPendingReview(sel));
  }
  if (confirmAllBtn) {
    confirmAllBtn.disabled = lowN === 0;
  }
  const mobNextBtn = document.getElementById("btn-mob-nav-next") as HTMLButtonElement | null;
  if (mobNextBtn) {
    mobNextBtn.disabled = lowN === 0;
    mobNextBtn.classList.toggle("is-warn", lowN > 0);
  }
  document.querySelectorAll<HTMLElement>("[data-mob-low]").forEach((el) => {
    el.textContent = lowN > 0 ? String(lowN) : "";
    el.hidden = lowN === 0;
  });
  const mobNextLbl = document.getElementById("mob-nav-next-lbl");
  if (mobNextLbl) {
    mobNextLbl.textContent = lowN > 0 ? "다음 확인" : "확인 완료";
  }
  const mobConfirmBtn = document.getElementById("btn-mob-nav-confirm") as HTMLButtonElement | null;
  if (mobConfirmBtn) {
    const canConfirm = Boolean(sel && isCellPendingReview(sel));
    mobConfirmBtn.disabled = !canConfirm;
    mobConfirmBtn.classList.toggle("is-ready", canConfirm);
  }
  updateAutoSyncIndicator();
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
  const warn = isCellPendingReview(cell);
  const confirmed = Boolean(cell.confirmed && !cell.edited);

  if (td) {
    td.classList.toggle("is-warn", warn);
    td.classList.toggle("is-edited", cell.edited);
    td.classList.toggle("is-confirmed", confirmed);
    td.classList.toggle("is-ditto", Boolean(cell.is_ditto));
    td.classList.toggle("is-invalid", invalid);
    const suffix = cell.is_ditto
      ? " (화살표 자동 채움 · 학습 제외)"
      : cell.edited
        ? cell.exclude_from_training
          ? " (수정됨 · 학습 제외)"
          : " (수정됨)"
        : confirmed
          ? " (맞음 확인)"
          : "";
    td.title = `${cell.row + 1}행 ${cell.col + 1}열 · ${(cell.confidence * 100).toFixed(0)}%${suffix}`;
    const dot = td.querySelector<HTMLElement>(".cell-flag");
    if (dot) {
      if (invalid) {
        dot.className = "cell-flag flag-err";
        dot.textContent = "!";
      } else if (cell.edited) {
        dot.className = "cell-flag flag-edit";
        dot.textContent = "";
      } else if (cell.is_ditto && !warn) {
        dot.className = "cell-flag flag-ditto";
        dot.textContent = "↓";
      } else if (cell.is_manual) {
        dot.className = "cell-flag flag-manual";
        dot.textContent = "+";
      } else if (confirmed) {
        dot.className = "cell-flag flag-ok";
        dot.textContent = "✓";
      } else if (warn) {
        dot.className = "cell-flag flag-warn";
        dot.textContent = `${Math.round(cell.confidence * 100)}`;
      } else {
        dot.className = "cell-flag";
        dot.textContent = "";
      }
    }
  }
  if (bbox) {
    bbox.classList.toggle("box-warn", warn);
    bbox.classList.toggle("box-edited", cell.edited);
    bbox.classList.toggle("box-confirmed", confirmed);
    bbox.title = `${cell.row + 1}행 ${cell.col + 1}열: ${cell.text}`;
  }
  updateSummaryChips();
  updateFocusStrip();
  scheduleAutoSync();
}

async function copyCurrentTable(): Promise<void> {
  const active = getActiveItem();
  if (!active?.result) return;
  void flushAutoSync(false);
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
    trackEvent("excel_export", { export_type: "copy", sheet_count: 1 });
    setToast("ok", "현재 표를 복사했습니다. 엑셀에서 Ctrl+V로 붙여넣으세요.");
  } catch {
    setToast("err", "클립보드 복사에 실패했습니다.");
  }
}

async function handleDownloadSingleExcel(): Promise<void> {
  const active = getActiveItem();
  if (!active?.result || state.exporting) return;
  void flushAutoSync(false);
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
      includeSummaryRows: state.layout.includeSummaryRows,
      cells: active.cells,
    });
    trackEvent("excel_export", {
      export_type: "single",
      sheet_count: 1,
      include_summary_rows: state.layout.includeSummaryRows,
    });
    state.toast = {
      type: "ok",
      text: `${stem}_result.xlsx 파일을 다운로드했습니다.${state.layout.includeSummaryRows ? " (평균·표준편차 포함)" : ""}`,
    };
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
  void flushAutoSync(false);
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
        includeSummaryRows: state.layout.includeSummaryRows,
        cells: item.cells,
      })),
    });
    trackEvent("excel_export", {
      export_type: "batch",
      sheet_count: doneItems.length,
      include_summary_rows: state.layout.includeSummaryRows,
    });
    state.toast = {
      type: "ok",
      text: `${doneItems.length}장 통합 엑셀(${fname}, 시트 ${doneItems.length}개)을 다운로드했습니다.${state.layout.includeSummaryRows ? " (평균·표준편차 포함)" : ""}`,
    };
  } catch (err) {
    state.toast = { type: "err", text: err instanceof Error ? err.message : "통합 엑셀 생성에 실패했습니다." };
  } finally {
    state.exporting = false;
    render();
  }
}

async function handleSaveCorrections(): Promise<void> {
  await flushAutoSync(true);
}

function handleExportLearningJson(): void {
  if (!state.learningBank.length) return;
  const blob = new Blob(
    [
      JSON.stringify(
        { exported_at: new Date().toISOString(), count: state.learningBank.length, samples: state.learningBank },
        null,
        2
      ),
    ],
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

function handleCellKeyNav(e: KeyboardEvent, row: number, col: number, cellId: string): void {
  const active = getActiveItem();
  if (!active?.result) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    confirmCell(cellId, true);
    return;
  }
  if (e.target instanceof HTMLTextAreaElement && e.key === "Enter" && e.shiftKey) return;

  const curCell = active.cells.find((c) => c.cell_id === cellId);
  const rSpan = Math.max(1, curCell?.row_span ?? 1);
  const cSpan = Math.max(1, curCell?.col_span ?? 1);

  let nextR = row;
  let nextC = col;
  let allowCreateSlot = false;
  if (e.key === "Enter") {
    e.preventDefault();
    allowCreateSlot = true;
    nextR = row + rSpan < active.result.rows ? row + rSpan : 0;
    if (nextR === 0 && col + cSpan < active.result.cols) nextC = col + cSpan;
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    nextR = Math.min(active.result.rows - 1, row + rSpan);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    nextR = Math.max(0, row - 1);
  } else if (e.key === "Tab") {
    e.preventDefault();
    allowCreateSlot = true;
    if (e.shiftKey) {
      nextC = col - 1 >= 0 ? col - 1 : active.result.cols - 1;
      if (col === 0 && row > 0) nextR = row - 1;
    } else {
      nextC = col + cSpan < active.result.cols ? col + cSpan : 0;
      if (col + cSpan >= active.result.cols && row + 1 < active.result.rows) nextR = row + 1;
    }
  } else {
    return;
  }

  const target =
    active.cells.find((c) => c.row === nextR && c.col === nextC) ??
    active.cells.find(
      (c) => nextR >= c.row && nextR < c.row + c.row_span && nextC >= c.col && nextC < c.col + c.col_span
    );
  if (target) {
    selectCell(target.cell_id, true, true);
  } else if (allowCreateSlot) {
    createManualCellAt(nextR, nextC, true);
  }
}

function renderStatusDot(): string {
  if (state.healthLoading) return `<span class="status-dot-pill"><span class="dot dot-warn"></span>연결 중</span>`;
  if (state.health?.status === "ok") return `<span class="status-dot-pill"><span class="dot dot-ok"></span>준비됨</span>`;
  return `<span class="status-dot-pill"><span class="dot dot-err"></span>오프라인</span>`;
}

function renderLeftSidebar(active: BatchItem | null): string {
  const doneCount = state.items.filter((x) => x.status === "done" && x.result).length;
  const totalCount = state.items.length;
  const pendingCount = state.items.filter((x) => x.status === "queued" || x.status === "processing").length;
  const lowN = active?.result ? active.cells.filter((c) => isCellPendingReview(c)).length : 0;
  const edN = active?.result ? active.cells.filter((c) => c.edited).length : 0;
  const dirtyN = getDirtyNumericFeedbackEntries().length;
  const selCell = active?.cells.find((c) => c.cell_id === active.selectedCellId) ?? null;
  const selPending = Boolean(selCell && isCellPendingReview(selCell));
  const bankN = state.learningBank.length;
  const pendingCloudN = state.alStats?.pending_count ?? 0;
  const trainedCloudN = state.alStats?.trained_count ?? 0;
  const syncLabel =
    state.alSyncStatus === "syncing"
      ? "자동 저장 중..."
      : dirtyN > 0
        ? `미전송 ${dirtyN}건 · 3초 뒤 자동저장`
        : state.alSyncStatus === "error"
          ? "저장 재시도 대기"
          : "✓ 자동 누적 활성";
  const syncCls =
    state.alSyncStatus === "syncing"
      ? "is-syncing"
      : dirtyN > 0
        ? "is-queued"
        : state.alSyncStatus === "error"
          ? "is-err"
          : "is-ok";
  const rotTag =
    active?.result && active.result.applied_rotation !== 0
      ? `<span class="rot-badge">${active.rotationOverride === "auto" ? "자동" : "수동"} ${active.result.applied_rotation}°</span>`
      : "";

  const queueItemsHtml = state.items
    .map((item) => {
      const isAct = item.id === active?.id;
      let badgeHtml = "";
      if (item.status === "processing") {
        badgeHtml = `<span class="queue-badge qb-run"><span class="mini-spin"></span></span>`;
      } else if (item.status === "queued") {
        badgeHtml = `<span class="queue-badge qb-run">대기</span>`;
      } else if (item.status === "error") {
        badgeHtml = `<span class="queue-badge qb-err">오류</span>`;
      } else {
        const lN = item.cells.filter((c) => isCellPendingReview(c)).length;
        badgeHtml = `<span class="queue-badge ${lN > 0 ? "qb-warn" : "qb-ok"}" data-qbadge="${esc(item.id)}">${
          lN > 0 ? `확인 ${lN}` : "완료"
        }</span>`;
      }
      const thumbSrc = item.result?.upright_image_base64 || item.previewUrl;
      return `
        <div class="sb-queue-item ${isAct ? "active" : ""}" data-select-item="${esc(item.id)}" role="button" tabindex="0">
          <img src="${thumbSrc}" alt="" class="queue-thumb" />
          <span class="queue-name" title="${esc(item.sheetTitle)}">${esc(item.sheetTitle)}</span>
          ${badgeHtml}
          <button type="button" class="queue-remove" data-remove-item="${esc(item.id)}" aria-label="삭제">✕</button>
        </div>`;
    })
    .join("");

  const settingsHtml = state.showSettings
    ? `
      <div class="sb-section sb-settings">
        <div class="sb-sec-title">API · 판정 설정</div>
        <label class="setting-field">
          <span>API 주소</span>
          <input id="api-url" type="url" value="${esc(state.apiBaseUrl)}" />
        </label>
        <label class="setting-field">
          <span>확인 기준 (<span class="mono" id="threshold-val-lbl">${Math.round(state.confidenceThreshold * 100)}%</span> 미만)</span>
          <input id="threshold-range" type="range" min="0.80" max="0.99" step="0.01" value="${state.confidenceThreshold.toFixed(2)}" />
        </label>
        <div class="sb-btn-row">
          <button type="button" class="btn btn-primary btn-xs flex-1" id="btn-apply-settings">적용</button>
          <button type="button" class="btn btn-ghost btn-xs" id="btn-close-settings">닫기</button>
        </div>
      </div>
    `
    : "";

  return `
    <aside class="sidebar sidebar-left" id="left-sidebar" aria-label="도구 사이드바">
      <div class="mobile-drawer-head">
        <span class="mobile-drawer-title">도구 · 사진 목록</span>
        <button type="button" class="mobile-drawer-close" id="btn-close-left-drawer" aria-label="도구 메뉴 닫기">✕</button>
      </div>
      <div class="sb-inner">
        ${settingsHtml}

        <div class="sb-section mobile-only-section">
          <div class="sb-sec-title">인식 모드</div>
          <div class="segmented mobile-seg" role="group" aria-label="모바일 인식 모드">
            <button type="button" class="seg-btn ${state.mode === "table" ? "active" : ""}" data-mode="table">표 (글자·숫자)</button>
            <button type="button" class="seg-btn ${state.mode === "digits_only" ? "active" : ""}" data-mode="digits_only">숫자만</button>
            <button type="button" class="seg-btn ${state.mode === "single_sequence" ? "active" : ""}" data-mode="single_sequence">단일 줄</button>
          </div>
        </div>

        <div class="sb-section">
          <div class="sb-sec-head">
            <span class="sb-sec-title">사진 목록 ${
              totalCount > 0
                ? `<strong class="mono">${pendingCount > 0 ? `${doneCount}/${totalCount}` : `${totalCount}장`}</strong>`
                : ""
            }</span>
            ${totalCount > 0 ? `<button type="button" class="link-btn" id="btn-reset-all">전체 비우기</button>` : ""}
          </div>
          <div class="sb-btn-row">
            <button type="button" class="btn btn-primary btn-xs flex-1" id="btn-add-more">+ 사진 추가</button>
            <button type="button" class="btn btn-ghost btn-xs mobile-camera-btn" id="btn-camera-sb">📷 촬영</button>
            ${totalCount === 0 ? `<button type="button" class="btn btn-ghost btn-xs" id="btn-sample-batch-sb">샘플 2장</button>` : ""}
          </div>
          ${
            totalCount > 0
              ? `<div class="sb-queue-list">${queueItemsHtml}</div>`
              : `<div class="empty-hint">사진을 올리거나 Ctrl+V로 붙여넣으세요.</div>`
          }
        </div>

        ${
          active?.result
            ? `
          <div class="sb-section">
            <div class="sb-sec-title">빠른 검수</div>
            <div class="sb-stat-grid">
              <div class="stat-chip ${lowN > 0 ? "stat-chip-warn" : "stat-chip-ok"}">
                확인 <strong data-stat-low class="mono">${lowN}</strong>
              </div>
              <div class="stat-chip stat-chip-edit">
                수정 <strong data-stat-edited class="mono">${edN}</strong>
              </div>
            </div>
            <button type="button" class="btn btn-warn-soft btn-xs w-full" id="btn-jump-review" ${lowN === 0 ? "disabled" : ""}>
              ${lowN > 0 ? `다음 확인 셀 (${lowN})` : "모두 확인됨"}
            </button>
            <div class="sb-btn-row">
              <button type="button" class="btn btn-success btn-xs flex-1" id="btn-confirm-active-cell" ${!selPending ? "disabled" : ""} title="선택한 확인 필요 셀을 맞음 처리 (Ctrl+Enter)">✓ 맞음 확인</button>
              <button type="button" class="btn btn-ghost btn-xs" id="btn-confirm-all-review" ${lowN === 0 ? "disabled" : ""} title="남은 확인 필요 셀을 한 번에 모두 맞음 처리">모두 맞음</button>
            </div>
            <button type="button" class="btn btn-ghost btn-xs w-full" id="btn-toggle-focus">
              ${state.onlyReviewFocus ? "전체 셀 보기" : "확인 셀만 강조"}
            </button>
          </div>

          <div class="sb-section">
            <div class="sb-sec-head">
              <span class="sb-sec-title">원본 회전 · 보기</span>
              ${rotTag}
            </div>
            <div class="sb-btn-row">
              <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-rot-ccw" title="왼쪽 90° 회전 후 다시 인식">↺ 90°</button>
              <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-rot-cw" title="오른쪽 90° 회전 후 다시 인식">↻ 90°</button>
            </div>
          </div>

          <div class="sb-section">
            <div class="sb-sec-title">엑셀 내보내기</div>
            <label class="export-opt-toggle" title="각 시트 맨 아래에 숫자 열별 평균(=AVERAGE)·표준편차(=STDEV) 엑셀 수식 행을 자동 추가합니다">
              <input type="checkbox" id="chk-excel-summary" ${state.layout.includeSummaryRows ? "checked" : ""} />
              <span>요약 행 추가 (평균·표준편차)</span>
            </label>
            ${
              doneCount > 1
                ? `<button type="button" class="btn btn-success btn-xs w-full" id="btn-export-batch" ${state.exporting ? "disabled" : ""}>
                     ${state.exporting ? "생성 중..." : `통합 엑셀 다운로드 (${doneCount}시트)`}
                   </button>
                   <div class="sb-btn-row">
                     <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-export-single" ${state.exporting ? "disabled" : ""}>현재 시트만</button>
                     <button type="button" class="btn btn-ghost btn-xs flex-1" id="btn-copy-tsv">표 복사</button>
                   </div>`
                : `<button type="button" class="btn btn-success btn-xs w-full" id="btn-export-single" ${state.exporting ? "disabled" : ""}>
                     ${state.exporting ? "생성 중..." : "엑셀(.xlsx) 다운로드"}
                   </button>
                   <button type="button" class="btn btn-ghost btn-xs w-full" id="btn-copy-tsv">표 복사 (Ctrl+V용)</button>`
            }
          </div>

          <div class="sb-section">
            <div class="sb-sec-head">
              <span class="sb-sec-title">자동 학습 (D1)</span>
              <span id="al-sync-status" class="al-sync-pill ${syncCls}">${syncLabel}</span>
            </div>
            <div class="sb-stat-grid">
              <div class="stat-chip stat-chip-edit">
                대기 <strong id="al-stat-pending" class="mono">${pendingCloudN}</strong>
              </div>
              <div class="stat-chip stat-chip-ok">
                학습됨 <strong id="al-stat-trained" class="mono">${trainedCloudN}</strong>
              </div>
            </div>
            <div class="sb-micro">수정·확인 시 자동 누적 · 매일 새벽 3시 자동 재학습 (1건↑)</div>
            <div class="sb-btn-row">
              <button type="button" class="btn btn-primary btn-xs flex-1" id="btn-save-learning" ${
                dirtyN === 0 || state.savingAl ? "disabled" : ""
              }>${state.savingAl ? "저장 중..." : dirtyN > 0 ? `지금 저장 (${dirtyN}건)` : "모두 자동 저장됨"}</button>
              <button type="button" class="btn btn-ghost btn-xs" id="btn-export-learning" ${bankN === 0 ? "disabled" : ""} title="로컬 백업 JSON 다운로드">
                JSON
              </button>
            </div>
          </div>
        `
            : ""
        }
      </div>
    </aside>
  `;
}

function renderRightSidebar(active: BatchItem | null): string {
  const res = active?.result ?? null;
  const lowN = res && active ? active.cells.filter((c) => isCellPendingReview(c)).length : 0;
  const edN = res && active ? active.cells.filter((c) => c.edited).length : 0;
  const metaLinesHtml =
    active?.metadataLines
      .map(
        (line, idx) =>
          `<input type="text" class="meta-line-input" data-meta-idx="${idx}" value="${esc(line)}" aria-label="표 상단 정보 ${idx + 1}" />`
      )
      .join("") ?? "";

  const allEdited = getAllEditedEntries();

  return `
    <aside class="sidebar sidebar-right" id="right-sidebar" aria-label="인식 결과 사이드바">
      <div class="mobile-drawer-head">
        <span class="mobile-drawer-title">인식 결과 · 상세</span>
        <button type="button" class="mobile-drawer-close" id="btn-close-right-drawer" aria-label="결과 패널 닫기">✕</button>
      </div>
      <div class="sb-inner">
        <div class="sb-section">
          <div class="sb-sec-title">인식 결과 요약</div>
          ${
            res && active
              ? `
            <div class="res-metrics">
              <div class="metric-box">
                <span class="metric-lbl">평균 신뢰도</span>
                <strong class="metric-val mono">${(res.average_confidence * 100).toFixed(1)}%</strong>
              </div>
              <div class="metric-box">
                <span class="metric-lbl">소요 시간</span>
                <strong class="metric-val mono">${(res.inference_ms / 1000).toFixed(1)}초</strong>
              </div>
              <div class="metric-box">
                <span class="metric-lbl">표 크기</span>
                <strong class="metric-val mono">${res.rows}×${res.cols}</strong>
              </div>
              <div class="metric-box">
                <span class="metric-lbl">확인 / 수정</span>
                <strong class="metric-val mono"><span data-stat-low>${lowN}</span> / <span data-stat-edited>${edN}</span></strong>
              </div>
            </div>
          `
              : `<div class="empty-hint">이미지를 인식하면 결과 요약과 셀 확대 크롭이 표시됩니다.</div>`
          }
        </div>

        ${
          res && active
            ? `
          <div class="sb-section">
            <div class="sb-sec-title">선택 셀 확대</div>
            <div id="focus-strip" class="focus-card"></div>
          </div>

          <div class="sb-section">
            <div class="sb-sec-head">
              <span class="sb-sec-title">시트 · 표 정보</span>
              ${res.detected_date ? `<span class="date-chip mono">${esc(res.detected_date)}</span>` : ""}
            </div>
            <label class="setting-field">
              <span>엑셀 시트명</span>
              <input type="text" id="sheet-title-input" class="sheet-title-input" maxlength="31" value="${esc(active.sheetTitle)}" />
            </label>
            ${
              metaLinesHtml
                ? `<div class="meta-stack"><span class="meta-sub-lbl">상단 추출 정보</span>${metaLinesHtml}</div>`
                : ""
            }
          </div>

          <div class="sb-section" id="header-template-section">
            <div class="sb-sec-head">
              <span class="sb-sec-title">헤더 양식 템플릿</span>
              <button type="button" class="link-btn" id="btn-open-save-tpl">${state.showTemplateSaveBox ? "닫기" : "+ 현재 저장"}</button>
            </div>
            ${
              state.showTemplateSaveBox
                ? (() => {
                    const detectedHdr = Math.max(1, detectHeaderRowCount(active));
                    const defaultName = `${active.sheetTitle || "연구실"} (${res.cols}열)`;
                    return `
                    <div class="tpl-save-box">
                      <input type="text" id="tpl-name-input" class="sheet-title-input" maxlength="40" placeholder="양식 이름 (예: 사과 품질조사)" value="${esc(defaultName)}" />
                      <div class="sb-btn-row">
                        <select id="tpl-rows-select" class="tpl-select" aria-label="저장할 상단 헤더 행 수">
                          ${[1, 2, 3, 4]
                            .filter((n) => n <= res.rows)
                            .map((n) => `<option value="${n}" ${n === detectedHdr ? "selected" : ""}>상단 ${n}행</option>`)
                            .join("")}
                        </select>
                        <button type="button" class="btn btn-primary btn-xs" id="btn-confirm-save-tpl">저장</button>
                        <button type="button" class="btn btn-ghost btn-xs" id="btn-cancel-save-tpl">취소</button>
                      </div>
                    </div>`;
                  })()
                : ""
            }
            ${
              state.headerTemplates.length > 0
                ? `<div class="tpl-apply-row">
                     <select id="tpl-select" class="tpl-select flex-1" aria-label="저장된 헤더 양식 선택">
                       ${state.headerTemplates
                         .map(
                           (t) =>
                             `<option value="${esc(t.id)}" ${t.id === state.selectedTemplateId ? "selected" : ""}>${esc(t.name)} (${t.headerRows}×${t.cols})</option>`
                         )
                         .join("")}
                     </select>
                   </div>
                   <div class="sb-btn-row">
                     <button type="button" class="btn btn-primary btn-xs flex-1" id="btn-apply-tpl" title="선택한 양식의 헤더 행을 현재 표 상단에 덮어씌웁니다">양식 적용</button>
                     <button type="button" class="btn btn-ghost btn-xs" id="btn-delete-tpl" title="선택한 헤더 양식 삭제">삭제</button>
                   </div>`
                : !state.showTemplateSaveBox
                  ? `<div class="empty-hint">자주 쓰는 표의 1~2행 헤더를 저장해 다른 사진에 1클릭으로 덮어쓸 수 있습니다.</div>`
                  : ""
            }
          </div>

          ${
            allEdited.length > 0
              ? `
            <div class="sb-section">
              <div class="sb-sec-title">최근 수정 (${allEdited.length}건)</div>
              <div class="al-chips">
                ${allEdited
                  .slice(-6)
                  .reverse()
                  .map(
                    ({ cell }) => `
                  <div class="al-chip">
                    <span class="mono">${cell.row + 1}행${cell.col + 1}열</span>
                    <span class="mono"><span class="strike">${esc(cell.original_text || "")}</span> → <strong>${esc(cell.text)}</strong></span>
                  </div>`
                  )
                  .join("")}
              </div>
            </div>`
              : ""
          }

          <div class="sb-section sb-legend">
            <div><span class="lg-dot lg-warn"></span> 노란 칸 = 확인 필요</div>
            <div><span class="lg-dot lg-ok"></span> 초록 칸 = 맞음 확인됨</div>
            <div><span class="lg-dot lg-edit"></span> 파란 칸 = 수정됨</div>
            <div><span class="lg-dot lg-ditto"></span> 보라 ↓ = 화살표 자동 채움 (학습 제외)</div>
            <div class="mono" style="margin-top:4px;color:var(--muted)">Ctrl+Z/Y 되돌리기 · Ctrl+D 채우기 · Ctrl+V 붙여넣기</div>
            <div class="mono" style="color:var(--muted)">Enter 이동 · Ctrl+Enter 맞음 · Del 범위 비우기</div>
          </div>
        `
            : ""
        }
      </div>
    </aside>
  `;
}

function renderCenterStage(active: BatchItem | null): string {
  if (!active) {
    return `
      <div class="center-empty">
        <div class="dropzone" id="dropzone" role="button" tabindex="0">
          <div class="drop-icon" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
          </div>
          <p class="drop-title">실험지 사진을 올려주세요 (회전 자동 보정)</p>
          <p class="drop-hint">위쪽 원본 이미지와 아래쪽 숫자 수정 표를 한 화면에서 보며 바로 수정할 수 있습니다 (최대 50장 · Ctrl+V)</p>
          <div class="drop-actions">
            <button type="button" class="btn btn-primary btn-sm mobile-camera-btn" id="btn-pick-camera">📷 카메라 촬영</button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-pick-file">사진 선택 (여러 장 가능)</button>
            <button type="button" class="btn btn-ghost btn-sm" id="btn-sample-batch">샘플 2장 체험</button>
          </div>
        </div>
      </div>
    `;
  }

  if (active.status === "queued" || active.status === "processing") {
    return `
      <div class="center-empty">
        <div class="loading-card">
          <div class="spinner"></div>
          <p class="loading-title">${active.status === "processing" ? "회전 보정 및 표·글자·숫자를 읽고 있습니다..." : "인식 대기 중..."}</p>
          <p class="loading-sub">${esc(active.file.name)}</p>
        </div>
      </div>
    `;
  }

  if (active.status === "error" || !active.result) {
    return `
      <div class="center-empty">
        <div class="loading-card">
          <p class="loading-title" style="color:var(--err-text)">인식에 실패했습니다</p>
          <p class="loading-sub">${esc(active.error || "알 수 없는 오류")}</p>
          <div style="margin-top:12px">
            <button type="button" class="btn btn-primary btn-sm" id="btn-retry-item">다시 인식</button>
          </div>
        </div>
      </div>
    `;
  }

  const res = active.result;
  const map = new Map<string, CellResult>();
  for (const c of active.cells) map.set(`${c.row}:${c.col}`, c);

  const boxes = active.cells
    .filter((c) => {
      const [x1, y1, x2, y2] = c.bbox;
      return x2 > x1 && y2 > y1;
    })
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
          : c.is_ditto
            ? "box-ditto"
            : c.confirmed
              ? "box-confirmed"
            : c.cell_type === "empty"
              ? "box-empty"
              : c.cell_type === "header" || c.cell_type === "metadata"
                ? "box-header"
                : isCellPendingReview(c)
                  ? "box-warn"
                  : "",
        active.selectedCellId === c.cell_id ? "box-selected" : "",
      ]
        .filter(Boolean)
        .join(" ");
      return `<button type="button" class="${cls}" data-bbox-id="${esc(c.cell_id)}"
        style="left:${left}%;top:${top}%;width:${width}%;height:${height}%"
        title="${c.row + 1}행 ${c.col + 1}열: ${esc(c.text.replace(/\n/g, " "))}"></button>`;
    })
    .join("");

  // Ultra-compact spreadsheet table with true rowspan/colspan merges + Excel-style between-row/col insertion
  const covered = new Set<string>();
  const hdrs = Array.from({ length: res.cols }, (_, c) => {
    const isLast = c === res.cols - 1;
    const startBtn =
      c === 0
        ? `<button type="button" class="hdr-ins-btn hdr-ins-col-start" data-insert-col="0" title="1열 왼쪽에 새 열 추가" aria-label="1열 왼쪽에 열 추가">+</button>`
        : "";
    const endTitle = isLast ? "맨 오른쪽에 새 열 추가" : `${c + 1}열과 ${c + 2}열 사이에 새 열 추가`;
    const endBtn = `<button type="button" class="hdr-ins-btn hdr-ins-col-end" data-insert-col="${c + 1}" title="${endTitle}" aria-label="${endTitle}">+</button>`;
    return `<th class="col-hdr ${isLast ? "is-last-col" : ""}" data-col-hdr="${c}" title="${c + 1}열 · 경계(+) 클릭 또는 우클릭으로 열 추가">${startBtn}<span class="hdr-num">${c + 1}</span>${endBtn}</th>`;
  }).join("");
  const rowsHtml = Array.from({ length: res.rows }, (_, r) => {
    const tds: string[] = [];
    for (let c = 0; c < res.cols; c++) {
      if (covered.has(`${r}:${c}`)) continue;
      const cell = map.get(`${r}:${c}`);
      if (!cell) {
        const inRange = Boolean(
          active.selectedRange &&
            r >= active.selectedRange.r1 &&
            r <= active.selectedRange.r2 &&
            c >= active.selectedRange.c1 &&
            c <= active.selectedRange.c2
        );
        tds.push(
          `<td class="cell-empty cell-slot-addable ${inRange ? "is-in-range" : ""}" data-create-slot="${r}:${c}" data-r1="${r}" data-c1="${c}" data-r2="${r}" data-c2="${c}" title="${r + 1}행 ${c + 1}열 · 인식 안 된 빈 칸 (클릭해 새 칸 만들기 · Shift+클릭/드래그로 합치기 선택)">` +
            `<button type="button" class="slot-add-btn" data-create-slot="${r}:${c}" aria-label="${r + 1}행 ${c + 1}열 새 칸 만들기">+</button>` +
          `</td>`
        );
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
      const warn = isCellPendingReview(cell);
      const confirmed = Boolean(cell.confirmed && !cell.edited);
      const dim = state.onlyReviewFocus && !warn && !cell.edited && !confirmed;
      const isHeader = cell.cell_type === "header";
      const isMeta = cell.cell_type === "metadata";
      const isEmpty = cell.cell_type === "empty";
      const isNum = cell.cell_type === "number";

      const inRange = Boolean(
        active.selectedRange &&
          r >= active.selectedRange.r1 &&
          r + rSpan - 1 <= active.selectedRange.r2 &&
          c >= active.selectedRange.c1 &&
          c + cSpan - 1 <= active.selectedRange.c2
      );

      const cls = [
        "cell-td",
        isHeader ? "is-header" : "",
        isMeta ? "is-meta" : "",
        isEmpty ? "is-empty-cell" : "",
        cell.is_ditto ? "is-ditto" : "",
        cell.is_manual ? "is-manual" : "",
        warn ? "is-warn" : "",
        confirmed ? "is-confirmed" : "",
        cell.edited ? "is-edited" : "",
        inv ? "is-invalid" : "",
        active.selectedCellId === cell.cell_id ? "is-selected" : "",
        inRange ? "is-in-range" : "",
        dim ? "is-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");

      const flagHtml = inv
        ? `<span class="cell-flag flag-err">!</span>`
        : cell.edited
          ? `<span class="cell-flag flag-edit"></span>`
          : cell.is_ditto && !warn
            ? `<span class="cell-flag flag-ditto">↓</span>`
            : cell.is_manual
              ? `<span class="cell-flag flag-manual">+</span>`
              : confirmed
                ? `<span class="cell-flag flag-ok">✓</span>`
                : warn
                  ? `<span class="cell-flag flag-warn">${Math.round(cell.confidence * 100)}</span>`
                  : `<span class="cell-flag"></span>`;

      const spanAttr = `${rSpan > 1 ? ` rowspan="${rSpan}"` : ""}${cSpan > 1 ? ` colspan="${cSpan}"` : ""}`;
      const useTextarea = cell.text.includes("\n");
      const inputCls = isNum
        ? "cell-input mono"
        : isMeta || cSpan >= 3
          ? "cell-input is-left-align"
          : "cell-input is-text-align";

      const useDecimalKeypad =
        isNum ||
        (r >= 1 && !isMeta && (isEmpty || /^-?\d+(?:\.\d*)?$/.test(cell.text.trim())));
      const editorHtml = useTextarea
        ? `<textarea class="cell-textarea" rows="${Math.min(2, Math.max(1, cell.text.split("\n").length))}"
            data-edit-cell="${esc(cell.cell_id)}" data-row="${r}" data-col="${c}"
            enterkeyhint="next" autocomplete="off"
            aria-label="${r + 1}행 ${c + 1}열">${esc(cell.text)}</textarea>`
        : `<input type="text" class="${inputCls}" data-edit-cell="${esc(cell.cell_id)}"
            data-row="${r}" data-col="${c}" value="${esc(cell.text)}"
            inputmode="${useDecimalKeypad ? "decimal" : "text"}" enterkeyhint="next" autocomplete="off"
            aria-label="${r + 1}행 ${c + 1}열" />`;

      const tip = `${r + 1}행 ${c + 1}열 · ${(cell.confidence * 100).toFixed(0)}%${
        cell.is_ditto
          ? " (화살표 자동 채움 · 학습 제외)"
          : cell.edited
            ? " (수정됨)"
            : confirmed
              ? " (맞음 확인)"
              : ""
      }`;
      tds.push(`<td class="${cls}"${spanAttr} data-cell-td="${esc(cell.cell_id)}" data-r1="${r}" data-c1="${c}" data-r2="${r + rSpan - 1}" data-c2="${c + cSpan - 1}" title="${esc(tip)}">${editorHtml}${flagHtml}</td>`);
    }
    const isLastRow = r === res.rows - 1;
    const rowStartBtn =
      r === 0
        ? `<button type="button" class="hdr-ins-btn hdr-ins-row-start" data-insert-row="0" title="1행 위에 새 행 추가" aria-label="1행 위에 행 추가">+</button>`
        : "";
    const rowEndTitle = isLastRow ? "맨 아래에 새 행 추가" : `${r + 1}행과 ${r + 2}행 사이에 새 행 추가`;
    const rowEndBtn = `<button type="button" class="hdr-ins-btn hdr-ins-row-end" data-insert-row="${r + 1}" title="${rowEndTitle}" aria-label="${rowEndTitle}">+</button>`;
    return `<tr><th class="row-hdr ${isLastRow ? "is-last-row" : ""}" data-row-hdr="${r}" title="${r + 1}행 · 경계(+) 클릭 또는 우클릭으로 행 추가">${rowStartBtn}<span class="hdr-num">${r + 1}</span>${rowEndBtn}</th>${tds.join("")}</tr>`;
  }).join("");

  const stageImgSrc = res.upright_image_base64 || active.previewUrl;
  const stageStyle = state.layout.imageFitMode === "contain" ? "" : `width:${state.layout.imageZoomPct}%`;
  const missingSlotCount = countMissingSlots(active);
  const selCell = active.cells.find((x) => x.cell_id === active.selectedCellId) ?? null;
  const selRSpan = Math.max(1, selCell?.row_span ?? 1);
  const selCSpan = Math.max(1, selCell?.col_span ?? 1);
  const canSplitSelected = Boolean(selCell && (selRSpan > 1 || selCSpan > 1));
  const mergeableRange = isMergeableRect(active, active.selectedRange) ? active.selectedRange : null;
  const mergeRangeRSpan = mergeableRange ? mergeableRange.r2 - mergeableRange.r1 + 1 : 0;
  const mergeRangeCSpan = mergeableRange ? mergeableRange.c2 - mergeableRange.c1 + 1 : 0;
  const canStartMerge = Boolean(selCell || active.selectedRange);
  const mergeBtnCls = active.mergePickMode
    ? "is-merge-active"
    : mergeableRange
      ? "is-accent"
      : "";
  const mergeBtnLabel = active.mergePickMode
    ? "✕ 취소"
    : mergeableRange
      ? `⊟ 합치기 (${mergeRangeRSpan}×${mergeRangeCSpan})`
      : "⊟ 합치기";
  const editTipText = active.mergePickMode
    ? "합칠 마지막 칸을 클릭하세요 · 드래그·Shift+클릭도 가능 (Esc 취소)"
    : mergeableRange
      ? `${mergeRangeRSpan}×${mergeRangeCSpan} 선택 · 합치기 / Del 비우기 / Ctrl+D 채우기`
      : "Ctrl+Z 되돌리기 · Ctrl+D 채우기 · Ctrl+V 붙여넣기 · 우클릭 메뉴";
  const canUndo = active.undoStack.length > 0;
  const canRedo = active.redoStack.length > 0;
  const canDelRow = res.rows > 1;
  const canDelCol = res.cols > 1;
  const lastUndoLbl = canUndo ? active.undoStack[active.undoStack.length - 1].label : "";
  const lastRedoLbl = canRedo ? active.redoStack[active.redoStack.length - 1].label : "";

  return `
    <div class="split-workspace" id="split-workspace">
      <section class="top-image-pane" id="top-image-pane" style="height:${state.layout.topPanePct.toFixed(2)}%">
        <div class="img-floating-tools">
          <button type="button" class="micro-tool-btn" id="btn-zoom-out" title="이미지 축소">−</button>
          <span class="micro-tool-lbl mono" id="zoom-label">${state.layout.imageFitMode === "contain" ? "전체" : `${state.layout.imageZoomPct}%`}</span>
          <button type="button" class="micro-tool-btn" id="btn-zoom-in" title="이미지 확대">+</button>
          <button type="button" class="micro-tool-btn" id="btn-zoom-fit" title="화면 맞춤 전환">${state.layout.imageFitMode === "contain" ? "폭맞춤" : "전체맞춤"}</button>
          <button type="button" class="micro-tool-btn mobile-only-tool" id="btn-mob-pane-toggle" title="사진·표 비율 빠르게 전환">${state.layout.topPanePct <= 24 ? "사진 확대" : "표 크게"}</button>
        </div>
        <div class="image-scroller" id="image-scroller">
          <div class="overlay-stage ${state.layout.imageFitMode === "contain" ? "fit-contain" : ""}" id="overlay-stage" style="${stageStyle}">
            <img src="${stageImgSrc}" alt="보정된 원본 이미지" class="overlay-img" draggable="false" />
            <div class="overlay-boxes">${boxes}</div>
          </div>
        </div>
      </section>

      <div
        class="split-handle"
        id="split-handle"
        role="separator"
        aria-orientation="horizontal"
        aria-label="상단 원본 이미지 높이 드래그 조절 (더블클릭 초기화)"
        title="드래그하여 원본 이미지 / 표 높이 조절 (더블클릭 시 초기화)"
      >
        <div class="split-grip"></div>
      </div>

      <section class="bottom-table-pane" id="bottom-table-pane">
        <div class="mobile-cell-bar" id="mobile-cell-bar"></div>
        <div class="table-edit-bar ${active.mergePickMode ? "is-merge-picking" : ""}" id="table-edit-bar">
          <div class="table-edit-tools">
            <button type="button" class="tbl-tool-btn tbl-tool-icon" id="btn-undo" ${canUndo ? "" : "disabled"} title="${canUndo ? `실행 취소: ${esc(lastUndoLbl)} (Ctrl+Z)` : "실행 취소 (Ctrl+Z)"}" aria-label="실행 취소">↶</button>
            <button type="button" class="tbl-tool-btn tbl-tool-icon" id="btn-redo" ${canRedo ? "" : "disabled"} title="${canRedo ? `다시 실행: ${esc(lastRedoLbl)} (Ctrl+Y)` : "다시 실행 (Ctrl+Y)"}" aria-label="다시 실행">↷</button>
            <span class="tbl-tool-sep" aria-hidden="true"></span>
            ${
              missingSlotCount > 0
                ? `<button type="button" class="tbl-tool-btn is-accent" id="btn-fill-missing-slots" title="인식이 누락된 빈 칸들을 한 번에 모두 입력 가능하게 생성">+ 누락칸 (${missingSlotCount})</button>`
                : ""
            }
            <button type="button" class="tbl-tool-btn ${mergeBtnCls}" id="btn-merge-cell" ${active.mergePickMode || mergeableRange || canStartMerge ? "" : "disabled"} title="여러 칸을 드래그하거나 Shift+클릭해 합치기 (1칸 선택 후 누르면 합칠 끝 칸 선택)">${mergeBtnLabel}</button>
            <button type="button" class="tbl-tool-btn ${canSplitSelected ? "is-accent" : ""}" id="btn-split-cell" ${canSplitSelected ? "" : "disabled"} title="잘못 합쳐진 칸을 개별 칸으로 분리">${canSplitSelected ? `⊞ 나누기 (${selRSpan}×${selCSpan})` : "⊞ 나누기"}</button>
            <span class="tbl-tool-sep" aria-hidden="true"></span>
            <button type="button" class="tbl-tool-btn" id="btn-ins-row-above" title="선택 칸 바로 위에 새 행 추가">+ 위 행 추가</button>
            <button type="button" class="tbl-tool-btn" id="btn-ins-row-below" title="선택 칸 바로 아래에 새 행 추가">+ 아래 행 추가</button>
            <button type="button" class="tbl-tool-btn is-danger-hover" id="btn-del-row" ${canDelRow ? "" : "disabled"} title="선택한 행 통째 삭제">− 행 삭제</button>
            <span class="tbl-tool-sep" aria-hidden="true"></span>
            <button type="button" class="tbl-tool-btn" id="btn-ins-col-left" title="선택 칸 바로 왼쪽에 새 열 추가">+ 왼쪽 열 추가</button>
            <button type="button" class="tbl-tool-btn" id="btn-ins-col-right" title="선택 칸 바로 오른쪽에 새 열 추가">+ 오른쪽 열 추가</button>
            <button type="button" class="tbl-tool-btn is-danger-hover" id="btn-del-col" ${canDelCol ? "" : "disabled"} title="선택한 열 통째 삭제">− 열 삭제</button>
            <span class="tbl-tool-sep" aria-hidden="true"></span>
            <button type="button" class="tbl-tool-btn" id="btn-fill-down" title="선택 영역의 첫 행 값(또는 위 칸 값)으로 아래로 채우기 (Ctrl+D)">↓ 아래 채우기</button>
            <button type="button" class="tbl-tool-btn" id="btn-clear-sel" title="선택한 칸(또는 영역) 비우기 (Delete)">⌫ 비우기</button>
          </div>
          <span class="table-edit-tip ${active.mergePickMode || mergeableRange ? "is-highlight" : ""}" id="table-edit-tip">${editTipText}</span>
        </div>
        <div class="table-wrap" id="table-wrap">
          <table class="sheet-table ${active.mergePickMode ? "is-merge-picking" : ""}">
            <thead><tr><th class="row-hdr">#</th>${hdrs}</tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </section>
    </div>
  `;
}

function renderLoginGate(): string {
  return `
    <div class="auth-gate-shell">
      <div class="auth-card">
        <div class="auth-head">
          <div class="auth-bot-badge" aria-hidden="true">
            <div class="apple-mascot apple-mascot-sm">
              <div class="apple-stem"></div>
              <div class="apple-leaf"></div>
              <div class="apple-body">
                <div class="apple-lobe apple-lobe-l"></div>
                <div class="apple-lobe apple-lobe-r"></div>
                <div class="apple-shine"></div>
                <div class="apple-face">
                  <div class="apple-eyes">
                    <div class="apple-eye" data-apple-eye><div class="apple-pupil" data-apple-pupil></div></div>
                    <div class="apple-eye" data-apple-eye><div class="apple-pupil" data-apple-pupil></div></div>
                  </div>
                  <div class="apple-cheek apple-cheek-l"></div>
                  <div class="apple-cheek apple-cheek-r"></div>
                  <div class="apple-mouth"></div>
                </div>
              </div>
            </div>
          </div>
          <div>
            <h1 class="auth-title">실험지 표 → 엑셀</h1>
            <div class="auth-credit">made by 김규일</div>
          </div>
        </div>
        <p class="auth-desc">연구실 전용 도구입니다. 입장 비밀번호를 입력해 주세요.</p>
        <form id="auth-login-form" class="auth-form" autocomplete="on" data-clarity-mask="true">
          <div class="auth-input-wrap" data-clarity-mask="true">
            <input
              id="auth-passcode-input"
              type="${state.showPasscode ? "text" : "password"}"
              class="auth-input"
              placeholder="비밀번호 입력"
              autocomplete="current-password"
              maxlength="64"
              data-clarity-mask="true"
              required
              ${state.loginLoading ? "disabled" : ""}
            />
            <button
              type="button"
              id="btn-toggle-passcode"
              class="auth-eye-btn"
              title="${state.showPasscode ? "비밀번호 숨기기" : "비밀번호 보기"}"
              aria-label="비밀번호 표시 전환"
            >${state.showPasscode ? "숨김" : "보기"}</button>
          </div>
          ${state.loginError ? `<div class="auth-error" role="alert">${esc(state.loginError)}</div>` : ""}
          <button type="submit" class="auth-submit-btn" ${state.loginLoading ? "disabled" : ""}>
            ${state.loginLoading ? "확인 중..." : "입장하기"}
          </button>
        </form>
        <p class="auth-hint">이 브라우저에서는 한 번 로그인하면 자동으로 유지됩니다.</p>
      </div>
    </div>
  `;
}

function openTutorial(startIndex = 0): void {
  if (!state.authenticated) return;
  tutorial.start(
    {
      ensurePanelOpen: (panel) => {
        if (isMobileViewport()) {
          if (panel === "left") setMobileDrawer("left");
          else if (panel === "right") setMobileDrawer("right");
          else if (panel === "header") {
            state.layout.headerOpen = true;
            setMobileDrawer(null);
          }
          return;
        }
        if (panel === "header" && !state.layout.headerOpen) {
          state.layout.headerOpen = true;
          applyLayoutClasses();
        } else if (panel === "left" && !state.layout.leftOpen) {
          state.layout.leftOpen = true;
          applyLayoutClasses();
        } else if (panel === "right" && !state.layout.rightOpen) {
          state.layout.rightOpen = true;
          applyLayoutClasses();
        }
      },
      onClose: () => {
        closeMobileDrawersIfNeeded();
      },
    },
    startIndex
  );
}

function renderMobileBottomBar(active: BatchItem | null): string {
  const doneCount = state.items.filter((x) => x.status === "done" && x.result).length;
  const totalCount = state.items.length;

  if (!active?.result) {
    return `
      <nav class="mobile-bottom-bar" id="mobile-bottom-bar" aria-label="모바일 빠른 메뉴">
        <button type="button" class="mob-nav-btn is-primary" id="btn-mob-cam">
          <span class="mob-nav-ico">📷</span>
          <span class="mob-nav-lbl">사진 찍기</span>
        </button>
        <button type="button" class="mob-nav-btn" id="btn-mob-pick">
          <span class="mob-nav-ico">🖼️</span>
          <span class="mob-nav-lbl">앨범 선택</span>
        </button>
        <button type="button" class="mob-nav-btn" id="btn-mob-sample">
          <span class="mob-nav-ico">✨</span>
          <span class="mob-nav-lbl">샘플 2장</span>
        </button>
        <button type="button" class="mob-nav-btn ${state.layout.leftOpen ? "is-active" : ""}" id="btn-mob-nav-left">
          <span class="mob-nav-ico">☰</span>
          <span class="mob-nav-lbl">도구</span>
          ${totalCount > 0 ? `<span class="mob-nav-badge">${totalCount}</span>` : ""}
        </button>
      </nav>
    `;
  }

  const lowN = active.cells.filter((c) => isCellPendingReview(c)).length;
  const selCell = active.cells.find((c) => c.cell_id === active.selectedCellId) ?? null;
  const selPending = Boolean(selCell && isCellPendingReview(selCell));

  return `
    <nav class="mobile-bottom-bar" id="mobile-bottom-bar" aria-label="모바일 빠른 작업 바">
      <button type="button" class="mob-nav-btn ${state.layout.leftOpen ? "is-active" : ""}" id="btn-mob-nav-left">
        <span class="mob-nav-ico">☰</span>
        <span class="mob-nav-lbl">사진·도구</span>
        ${totalCount > 0 ? `<span class="mob-nav-badge">${totalCount}</span>` : ""}
      </button>
      <button type="button" class="mob-nav-btn ${lowN > 0 ? "is-warn" : ""}" id="btn-mob-nav-next" ${lowN === 0 ? "disabled" : ""}>
        <span class="mob-nav-ico">🔎</span>
        <span class="mob-nav-lbl" id="mob-nav-next-lbl">${lowN > 0 ? "다음 확인" : "확인 완료"}</span>
        <span class="mob-nav-badge is-warn-badge" data-mob-low ${lowN === 0 ? "hidden" : ""}>${lowN > 0 ? lowN : ""}</span>
      </button>
      <button type="button" class="mob-nav-btn ${selPending ? "is-ready" : ""}" id="btn-mob-nav-confirm" ${selPending ? "" : "disabled"}>
        <span class="mob-nav-ico">✓</span>
        <span class="mob-nav-lbl">맞음 확인</span>
      </button>
      <button type="button" class="mob-nav-btn ${state.layout.rightOpen ? "is-active" : ""}" id="btn-mob-nav-right">
        <span class="mob-nav-ico">📊</span>
        <span class="mob-nav-lbl">상세·양식</span>
      </button>
      <button type="button" class="mob-nav-btn is-success" id="btn-mob-nav-export" ${state.exporting ? "disabled" : ""}>
        <span class="mob-nav-ico">⬇</span>
        <span class="mob-nav-lbl">${state.exporting ? "생성 중" : doneCount > 1 ? `엑셀(${doneCount})` : "엑셀 저장"}</span>
      </button>
    </nav>
  `;
}

function renderVersionModalMarkup(): string {
  if (!state.showVersionModal) return "";
  const itemsHtml = VERSION_HISTORY.map((entry) => {
    const badgeHtml =
      entry.tag === "latest"
        ? `<span class="ver-badge ver-badge-latest">최신</span>`
        : entry.tag === "initial"
          ? `<span class="ver-badge ver-badge-init">최초 제작</span>`
          : "";
    const changesHtml = entry.changes.map((c) => `<li>${esc(c)}</li>`).join("");
    return `
      <article class="ver-item ${entry.tag === "latest" ? "is-latest" : ""}">
        <div class="ver-item-head">
          <div class="ver-item-left">
            <span class="ver-pill">${esc(entry.version)}</span>
            ${badgeHtml}
            <strong class="ver-item-title">${esc(entry.title)}</strong>
          </div>
          <time class="ver-item-date">${esc(entry.date)}</time>
        </div>
        <ul class="ver-change-list">${changesHtml}</ul>
      </article>
    `;
  }).join("");

  return `
    <div class="ver-modal-backdrop" id="version-modal-backdrop">
      <div class="ver-modal" id="version-modal" role="dialog" aria-modal="true" aria-labelledby="ver-modal-title">
        <div class="ver-modal-head">
          <div class="ver-modal-head-title">
            <h2 id="ver-modal-title">버전관리</h2>
            <span class="ver-head-pill">현재 ${esc(LATEST_VERSION.version)}</span>
          </div>
          <button type="button" class="ver-close-x" id="btn-close-version-modal" aria-label="버전관리 창 닫기">✕</button>
        </div>
        <div class="ver-summary-grid">
          <div class="ver-sum-box">
            <span class="ver-sum-lbl">최초 제작일</span>
            <strong class="ver-sum-val">${esc(SERVICE_CREATED_DATE)}</strong>
          </div>
          <div class="ver-sum-box">
            <span class="ver-sum-lbl">최근 업데이트</span>
            <strong class="ver-sum-val">${esc(LATEST_VERSION.date)}</strong>
          </div>
          <div class="ver-sum-box">
            <span class="ver-sum-lbl">누적 버전</span>
            <strong class="ver-sum-val">${VERSION_HISTORY.length}개</strong>
          </div>
        </div>
        <div class="ver-modal-body">
          ${itemsHtml}
        </div>
        <div class="ver-modal-foot">
          <span class="ver-foot-credit">실험지 표 → 엑셀 · made by 김규일</span>
          <button type="button" class="btn btn-primary btn-xs" id="btn-close-version-footer">닫기</button>
        </div>
      </div>
    </div>
  `;
}

function bindVersionModalEvents(): void {
  const backdrop = document.getElementById("version-modal-backdrop");
  backdrop?.addEventListener("click", (e) => {
    if (e.target === backdrop) closeVersionModal();
  });
  document.getElementById("btn-close-version-modal")?.addEventListener("click", closeVersionModal);
  document.getElementById("btn-close-version-footer")?.addEventListener("click", closeVersionModal);
}

function syncVersionModal(): void {
  const host = document.getElementById("version-modal-host");
  if (host) {
    host.innerHTML = renderVersionModalMarkup();
    if (state.showVersionModal) {
      bindVersionModalEvents();
      document.getElementById("btn-close-version-modal")?.focus();
    }
  }
  const fab = document.getElementById("btn-version-history");
  if (fab) fab.setAttribute("aria-expanded", String(state.showVersionModal));
}

function openVersionModal(): void {
  if (!state.authenticated) return;
  closeTableContextMenu();
  closeMobileDrawersIfNeeded();
  state.showVersionModal = true;
  trackEvent("version_modal_open", { version: LATEST_VERSION.version });
  syncVersionModal();
}

function closeVersionModal(): void {
  if (!state.showVersionModal) return;
  state.showVersionModal = false;
  syncVersionModal();
}

function render(): void {
  closeTableContextMenu();
  const root = document.getElementById("root");
  if (!root) return;

  if (!state.authenticated) {
    if (tutorial.isOpen()) tutorial.close(false);
    root.innerHTML = renderLoginGate();
    bindLoginEvents();
    return;
  }

  const active = getActiveItem();
  const mobile = isMobileViewport();
  const drawerOpen = mobile && (state.layout.leftOpen || state.layout.rightOpen);
  const shellCls = [
    "app-shell",
    !mobile && !state.layout.headerOpen ? "is-header-collapsed" : "",
    !state.layout.leftOpen ? "is-left-collapsed" : "",
    !state.layout.rightOpen ? "is-right-collapsed" : "",
    drawerOpen ? "has-mobile-drawer" : "",
  ]
    .filter(Boolean)
    .join(" ");

  root.innerHTML = `
    <input id="file-input" type="file" accept="image/*" multiple hidden />
    <input id="camera-input" type="file" accept="image/*" capture="environment" hidden />
    <div class="${shellCls}" id="app-shell">
      <header class="header" id="app-header">
        <div class="header-inner">
          <div class="brand">
            <button
              type="button"
              class="btn btn-icon-xs mobile-only-btn"
              id="btn-mob-hdr-menu"
              title="사진 목록 및 도구 열기"
              aria-label="메뉴 열기"
              aria-expanded="${mobile && state.layout.leftOpen}"
            >☰</button>
            <div class="brand-mark" aria-hidden="true">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4">
                <rect x="3" y="3" width="18" height="18" rx="3"/>
                <line x1="3" y1="9" x2="21" y2="9"/>
                <line x1="3" y1="15" x2="21" y2="15"/>
                <line x1="10" y1="3" x2="10" y2="21"/>
              </svg>
            </div>
            <div class="brand-text">
              <h1 class="brand-title">실험지 표 → 엑셀</h1>
              <span class="brand-credit">made by 김규일</span>
            </div>
          </div>

          <div class="header-right">
            <div class="segmented header-seg-desktop" role="group" aria-label="인식 모드">
              <button type="button" class="seg-btn ${state.mode === "table" ? "active" : ""}" data-mode="table">표 (글자·숫자)</button>
              <button type="button" class="seg-btn ${state.mode === "digits_only" ? "active" : ""}" data-mode="digits_only">숫자만</button>
              <button type="button" class="seg-btn ${state.mode === "single_sequence" ? "active" : ""}" data-mode="single_sequence">단일 줄</button>
            </div>
            ${renderStatusDot()}
            <button type="button" class="btn btn-icon-xs btn-help-dot" id="btn-help-tutorial" title="사용 방법 튜토리얼 보기" aria-label="사용 방법 튜토리얼">?</button>
            <button type="button" class="btn btn-icon-xs" id="btn-settings" title="API 및 판정 기준 설정" aria-label="설정">⚙</button>
            <button type="button" class="btn btn-icon-xs desktop-only-btn" id="btn-toggle-header" title="헤더 접기" aria-label="헤더 접기" aria-expanded="${state.layout.headerOpen}">▲</button>
          </div>
        </div>
      </header>

      <button type="button" class="header-pull-tab" id="btn-pull-header" title="헤더 열기" aria-label="헤더 열기" aria-expanded="${state.layout.headerOpen}">
        ▼ 헤더
      </button>

      ${
        state.toast
          ? `<div class="toast-floating ${state.toast.type === "ok" ? "toast-ok" : "toast-err"}">
              <span>${esc(state.toast.text)}</span>
              <button type="button" class="toast-close" id="btn-dismiss-toast" aria-label="닫기">✕</button>
            </div>`
          : ""
      }

      <div class="body-frame" id="drop-surface">
        <div class="mobile-drawer-backdrop" id="mobile-drawer-backdrop" aria-hidden="true"></div>
        ${renderLeftSidebar(active)}

        <main class="center-column">
          <button
            type="button"
            class="edge-tab edge-tab-left"
            id="btn-toggle-left"
            title="${state.layout.leftOpen ? "왼쪽 도구 사이드바 접기" : "왼쪽 도구 사이드바 열기"}"
            aria-label="왼쪽 사이드바 토글"
            aria-expanded="${state.layout.leftOpen}"
          >${state.layout.leftOpen ? "◀" : "▶"}</button>

          ${renderCenterStage(active)}

          <button
            type="button"
            class="edge-tab edge-tab-right"
            id="btn-toggle-right"
            title="${state.layout.rightOpen ? "오른쪽 인식 결과 접기" : "오른쪽 인식 결과 열기"}"
            aria-label="오른쪽 인식 결과 사이드바 토글"
            aria-expanded="${state.layout.rightOpen}"
          >${state.layout.rightOpen ? "▶" : "◀"}</button>
        </main>

        ${renderRightSidebar(active)}
      </div>

      <button
        type="button"
        class="version-fab"
        id="btn-version-history"
        title="버전별 업데이트 기록 보기"
        aria-haspopup="dialog"
        aria-expanded="${state.showVersionModal}"
      >
        <span class="version-fab-dot" aria-hidden="true"></span>
        <span class="version-fab-label">버전관리</span>
        <span class="version-fab-ver">${esc(LATEST_VERSION.version)}</span>
      </button>

      ${renderMobileBottomBar(active)}
      <div id="version-modal-host">${renderVersionModalMarkup()}</div>
    </div>
  `;

  if (active?.result) updateFocusStrip();
  bindEvents();
  if (state.showVersionModal) bindVersionModalEvents();
}

function bindSplitResizer(): void {
  const handle = document.getElementById("split-handle");
  const workspace = document.getElementById("split-workspace");
  const topPane = document.getElementById("top-image-pane");
  if (!handle || !workspace || !topPane) return;

  const onPointerDown = (e: PointerEvent) => {
    if (!e.isPrimary || (e.pointerType === "mouse" && e.button !== 0)) return;
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    handle.classList.add("is-dragging");
    document.body.classList.add("is-resizing-v");

    const wsRect = workspace.getBoundingClientRect();
    const minPx = isMobileViewport() ? 68 : 88;
    const maxPx = Math.max(minPx + 40, wsRect.height - (isMobileViewport() ? 140 : 110));

    const onPointerMove = (ev: PointerEvent) => {
      const relY = Math.max(minPx, Math.min(maxPx, ev.clientY - wsRect.top));
      const pct = (relY / wsRect.height) * 100;
      state.layout.topPanePct = Math.max(12, Math.min(82, pct));
      topPane.style.height = `${state.layout.topPanePct.toFixed(2)}%`;
    };

    const onPointerUp = (ev: PointerEvent) => {
      try {
        handle.releasePointerCapture(ev.pointerId);
      } catch {
        // ignore if already released
      }
      handle.classList.remove("is-dragging");
      document.body.classList.remove("is-resizing-v");
      handle.removeEventListener("pointermove", onPointerMove);
      handle.removeEventListener("pointerup", onPointerUp);
      handle.removeEventListener("pointercancel", onPointerUp);
      applyLayoutClasses();
    };

    handle.addEventListener("pointermove", onPointerMove);
    handle.addEventListener("pointerup", onPointerUp);
    handle.addEventListener("pointercancel", onPointerUp);
  };

  handle.addEventListener("pointerdown", onPointerDown);
  handle.addEventListener("dblclick", () => {
    state.layout.topPanePct = isMobileViewport() ? 36 : 42;
    applyLayoutClasses();
  });
}

function bindEvents(): void {
  const fileInput = document.getElementById("file-input") as HTMLInputElement | null;
  fileInput?.addEventListener("change", () => {
    if (fileInput.files?.length) {
      closeMobileDrawersIfNeeded();
      void enqueueFiles(fileInput.files);
      fileInput.value = "";
    }
  });
  const cameraInput = document.getElementById("camera-input") as HTMLInputElement | null;
  cameraInput?.addEventListener("change", () => {
    if (cameraInput.files?.length) {
      closeMobileDrawersIfNeeded();
      void enqueueFiles(cameraInput.files);
      cameraInput.value = "";
    }
  });

  // Collapsible Header / Left Sidebar / Right Sidebar (instant CSS class toggle — zero DOM re-render!)
  document.getElementById("btn-toggle-header")?.addEventListener("click", () => {
    state.layout.headerOpen = !state.layout.headerOpen;
    applyLayoutClasses();
  });
  document.getElementById("btn-pull-header")?.addEventListener("click", () => {
    state.layout.headerOpen = true;
    applyLayoutClasses();
  });
  const toggleLeftSidebar = () => {
    if (isMobileViewport()) {
      setMobileDrawer(state.layout.leftOpen ? null : "left");
    } else {
      state.layout.leftOpen = !state.layout.leftOpen;
      applyLayoutClasses();
    }
  };
  const toggleRightSidebar = () => {
    if (isMobileViewport()) {
      setMobileDrawer(state.layout.rightOpen ? null : "right");
    } else {
      state.layout.rightOpen = !state.layout.rightOpen;
      applyLayoutClasses();
    }
  };
  document.getElementById("btn-toggle-left")?.addEventListener("click", toggleLeftSidebar);
  document.getElementById("btn-toggle-right")?.addEventListener("click", toggleRightSidebar);
  document.getElementById("btn-mob-hdr-menu")?.addEventListener("click", toggleLeftSidebar);
  document.getElementById("btn-mob-nav-left")?.addEventListener("click", toggleLeftSidebar);
  document.getElementById("btn-mob-nav-right")?.addEventListener("click", toggleRightSidebar);
  document.getElementById("btn-close-left-drawer")?.addEventListener("click", () => setMobileDrawer(null));
  document.getElementById("btn-close-right-drawer")?.addEventListener("click", () => setMobileDrawer(null));
  document.getElementById("mobile-drawer-backdrop")?.addEventListener("click", () => setMobileDrawer(null));

  // Image zoom / fit / mobile pane preset controls
  document.getElementById("btn-zoom-in")?.addEventListener("click", () => {
    state.layout.imageFitMode = "width";
    state.layout.imageZoomPct = Math.min(240, state.layout.imageZoomPct + 20);
    applyLayoutClasses();
  });
  document.getElementById("btn-zoom-out")?.addEventListener("click", () => {
    state.layout.imageFitMode = "width";
    state.layout.imageZoomPct = Math.max(40, state.layout.imageZoomPct - 20);
    applyLayoutClasses();
  });
  document.getElementById("btn-zoom-fit")?.addEventListener("click", () => {
    state.layout.imageFitMode = state.layout.imageFitMode === "contain" ? "width" : "contain";
    if (state.layout.imageFitMode === "width") state.layout.imageZoomPct = 100;
    applyLayoutClasses();
  });
  document.getElementById("btn-mob-pane-toggle")?.addEventListener("click", () => {
    state.layout.topPanePct = state.layout.topPanePct <= 24 ? 42 : 20;
    applyLayoutClasses();
  });

  bindSplitResizer();

  document.getElementById("btn-help-tutorial")?.addEventListener("click", () => openTutorial(0));
  document.getElementById("btn-version-history")?.addEventListener("click", () => {
    if (state.showVersionModal) closeVersionModal();
    else openVersionModal();
  });

  document.getElementById("btn-settings")?.addEventListener("click", () => {
    state.showSettings = !state.showSettings;
    if (state.showSettings) {
      if (isMobileViewport()) {
        state.layout.leftOpen = true;
        state.layout.rightOpen = false;
      } else if (!state.layout.leftOpen) {
        state.layout.leftOpen = true;
        persistLayoutPrefs();
      }
    }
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
      const candidate = apiIn.value.trim() || getDefaultApiBaseUrl();
      const isRemoteHost = location.hostname !== "localhost" && location.hostname !== "127.0.0.1";
      if (isRemoteHost && !isTrustedRemoteApiUrl(candidate)) {
        state.toast = { type: "err", text: "보안상 허용된 공식 API 주소만 설정할 수 있습니다." };
      } else {
        state.apiBaseUrl = candidate;
        localStorage.setItem("lab_ocr_api_url", state.apiBaseUrl);
      }
    }
    if (rangeIn) state.confidenceThreshold = parseFloat(rangeIn.value);
    state.showSettings = false;
    await refreshHealth();
    if (state.items.length) await rerunAllItems();
  });

  document.getElementById("threshold-range")?.addEventListener("input", (e) => {
    const val = parseFloat((e.target as HTMLInputElement).value);
    state.confidenceThreshold = val;
    const lbl = document.getElementById("threshold-val-lbl");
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
      closeMobileDrawersIfNeeded();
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
  document.getElementById("btn-pick-camera")?.addEventListener("click", () => cameraInput?.click());
  document.getElementById("btn-add-more")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("btn-camera-sb")?.addEventListener("click", () => cameraInput?.click());
  document.getElementById("btn-mob-cam")?.addEventListener("click", () => cameraInput?.click());
  document.getElementById("btn-mob-pick")?.addEventListener("click", () => fileInput?.click());
  document.getElementById("btn-reset-all")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    resetAll();
  });

  const runSampleBatch = async () => {
    closeMobileDrawersIfNeeded();
    const files = await Promise.all(SAMPLE_SHEETS.map((s) => buildSampleFile(s)));
    await enqueueFiles(files);
  };
  document.getElementById("btn-sample-batch")?.addEventListener("click", () => void runSampleBatch());
  document.getElementById("btn-sample-batch-sb")?.addEventListener("click", () => void runSampleBatch());
  document.getElementById("btn-mob-sample")?.addEventListener("click", () => void runSampleBatch());

  document.querySelectorAll<HTMLElement>("[data-select-item]").forEach((el) => {
    el.addEventListener("click", (e) => {
      if ((e.target as HTMLElement).closest("[data-remove-item]")) return;
      const id = el.dataset.selectItem;
      if (id && state.activeItemId !== id) {
        const prev = getActiveItem();
        if (prev) prev.mergePickMode = false;
        mergeHoverRect = null;
        state.activeItemId = id;
        closeMobileDrawersIfNeeded();
        render();
      } else {
        closeMobileDrawersIfNeeded();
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

  document.getElementById("btn-rot-ccw")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    void rotateActiveItem(90);
  });
  document.getElementById("btn-rot-cw")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    void rotateActiveItem(-90);
  });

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

  document.getElementById("btn-jump-review")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    jumpToNextReviewCell();
  });
  document.getElementById("btn-mob-nav-next")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    jumpToNextReviewCell();
  });
  document.getElementById("btn-confirm-active-cell")?.addEventListener("click", () => {
    const active = getActiveItem();
    if (active?.selectedCellId) confirmCell(active.selectedCellId, true);
  });
  document.getElementById("btn-mob-nav-confirm")?.addEventListener("click", () => {
    const active = getActiveItem();
    if (active?.selectedCellId) confirmCell(active.selectedCellId, true);
  });
  document.getElementById("btn-confirm-all-review")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    confirmAllRemainingReviewCells();
  });
  document.getElementById("btn-toggle-focus")?.addEventListener("click", () => {
    state.onlyReviewFocus = !state.onlyReviewFocus;
    closeMobileDrawersIfNeeded();
    render();
  });
  document.getElementById("btn-copy-tsv")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    void copyCurrentTable();
  });
  document.getElementById("btn-export-single")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    void handleDownloadSingleExcel();
  });
  document.getElementById("btn-export-batch")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    void handleDownloadBatchExcel();
  });
  document.getElementById("btn-mob-nav-export")?.addEventListener("click", () => {
    closeMobileDrawersIfNeeded();
    const doneN = state.items.filter((x) => x.status === "done" && x.result).length;
    if (doneN > 1) void handleDownloadBatchExcel();
    else void handleDownloadSingleExcel();
  });
  document.getElementById("chk-excel-summary")?.addEventListener("change", (e) => {
    state.layout.includeSummaryRows = (e.target as HTMLInputElement).checked;
    persistLayoutPrefs();
  });

  document.getElementById("btn-open-save-tpl")?.addEventListener("click", () => {
    state.showTemplateSaveBox = !state.showTemplateSaveBox;
    render();
    if (state.showTemplateSaveBox) {
      const nameIn = document.getElementById("tpl-name-input") as HTMLInputElement | null;
      nameIn?.focus();
      nameIn?.select();
    }
  });
  document.getElementById("btn-cancel-save-tpl")?.addEventListener("click", () => {
    state.showTemplateSaveBox = false;
    render();
  });
  const submitTemplateSave = () => {
    const nameIn = document.getElementById("tpl-name-input") as HTMLInputElement | null;
    const rowsSel = document.getElementById("tpl-rows-select") as HTMLSelectElement | null;
    saveCurrentHeaderTemplate(nameIn?.value ?? "", Number(rowsSel?.value ?? 1));
  };
  document.getElementById("btn-confirm-save-tpl")?.addEventListener("click", submitTemplateSave);
  document.getElementById("tpl-name-input")?.addEventListener("keydown", (e) => {
    if ((e as KeyboardEvent).key === "Enter") {
      e.preventDefault();
      submitTemplateSave();
    }
  });
  document.getElementById("tpl-select")?.addEventListener("change", (e) => {
    state.selectedTemplateId = (e.target as HTMLSelectElement).value;
  });
  document.getElementById("btn-apply-tpl")?.addEventListener("click", () => {
    const sel = (document.getElementById("tpl-select") as HTMLSelectElement | null)?.value || state.selectedTemplateId;
    if (sel) {
      closeMobileDrawersIfNeeded();
      applyHeaderTemplate(sel);
    }
  });
  document.getElementById("btn-delete-tpl")?.addEventListener("click", () => {
    const sel = (document.getElementById("tpl-select") as HTMLSelectElement | null)?.value || state.selectedTemplateId;
    if (sel) deleteHeaderTemplate(sel);
  });

  document.getElementById("btn-undo")?.addEventListener("click", undoTableChange);
  document.getElementById("btn-redo")?.addEventListener("click", redoTableChange);
  document.getElementById("btn-fill-missing-slots")?.addEventListener("click", fillAllMissingSlots);
  document.getElementById("btn-merge-cell")?.addEventListener("click", handleMergeToolbarClick);
  document.getElementById("btn-split-cell")?.addEventListener("click", () => {
    const active = getActiveItem();
    if (active?.selectedCellId) splitMergedCell(active.selectedCellId);
  });
  document.getElementById("btn-ins-row-above")?.addEventListener("click", () => insertRowRelative("above"));
  document.getElementById("btn-ins-row-below")?.addEventListener("click", () => insertRowRelative("below"));
  document.getElementById("btn-del-row")?.addEventListener("click", deleteSelectedRows);
  document.getElementById("btn-ins-col-left")?.addEventListener("click", () => insertColRelative("left"));
  document.getElementById("btn-ins-col-right")?.addEventListener("click", () => insertColRelative("right"));
  document.getElementById("btn-del-col")?.addEventListener("click", deleteSelectedCols);
  document.getElementById("btn-fill-down")?.addEventListener("click", fillDownSelection);
  document.getElementById("btn-clear-sel")?.addEventListener("click", clearSelectedRange);

  document.querySelectorAll<HTMLButtonElement>("[data-insert-row]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const idx = Number(btn.dataset.insertRow);
      if (Number.isFinite(idx)) insertRowAt(idx);
    });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-insert-col]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const idx = Number(btn.dataset.insertCol);
      if (Number.isFinite(idx)) insertColAt(idx);
    });
  });

  document.getElementById("table-wrap")?.addEventListener("scroll", closeTableContextMenu, { passive: true });

  const sheetTable = document.querySelector<HTMLElement>(".sheet-table");
  if (sheetTable) {
    const openRowHdrMenu = (r: number, clientX: number, clientY: number) => {
      const active = getActiveItem();
      if (!active?.result) return;
      openTableContextMenu(
        clientX,
        clientY,
        [
          { label: `+ ${r + 1}행 위에 행 추가`, action: () => insertRowAt(r) },
          { label: `+ ${r + 1}행 아래에 행 추가`, action: () => insertRowAt(r + 1) },
          { label: "", divider: true },
          {
            label: `✕ ${r + 1}행 삭제`,
            danger: true,
            disabled: active.result.rows <= 1,
            action: () => deleteRowRange(r, r),
          },
        ],
        `${r + 1}행 편집`
      );
    };
    const openColHdrMenu = (c: number, clientX: number, clientY: number) => {
      const active = getActiveItem();
      if (!active?.result) return;
      openTableContextMenu(
        clientX,
        clientY,
        [
          { label: `+ ${c + 1}열 왼쪽에 열 추가`, action: () => insertColAt(c) },
          { label: `+ ${c + 1}열 오른쪽에 열 추가`, action: () => insertColAt(c + 1) },
          { label: "", divider: true },
          {
            label: `✕ ${c + 1}열 삭제`,
            danger: true,
            disabled: active.result.cols <= 1,
            action: () => deleteColRange(c, c),
          },
        ],
        `${c + 1}열 편집`
      );
    };

    // Touch-friendly tap on row/col header opens mobile action sheet (replaces right-click on touchscreens)
    sheetTable.addEventListener("click", (e) => {
      if (!isMobileViewport()) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest(".hdr-ins-btn")) return;
      const rowHdr = target?.closest<HTMLElement>("th[data-row-hdr]");
      if (rowHdr) {
        const r = Number(rowHdr.dataset.rowHdr);
        if (Number.isFinite(r)) {
          e.preventDefault();
          openRowHdrMenu(r, e.clientX, e.clientY);
        }
        return;
      }
      const colHdr = target?.closest<HTMLElement>("th[data-col-hdr]");
      if (colHdr) {
        const c = Number(colHdr.dataset.colHdr);
        if (Number.isFinite(c)) {
          e.preventDefault();
          openColHdrMenu(c, e.clientX, e.clientY);
        }
      }
    });

    // Pointer-level merge-pick handling so both touch taps & mouse clicks merge cleanly
    sheetTable.addEventListener("pointerdown", (e) => {
      if (!e.isPrimary || (e.pointerType === "mouse" && e.button !== 0)) return;
      const active = getActiveItem();
      if (!active?.result || !active.mergePickMode) return;
      const td = (e.target as HTMLElement | null)?.closest<HTMLElement>("td[data-r1]");
      const tr = getTdRect(td ?? null);
      if (!td || !tr) return;
      e.preventDefault();
      suppressCellClickUntil = Date.now() + 300;
      const anchor = getActiveAnchorRect(active);
      if (!anchor) {
        active.mergePickMode = false;
        mergeHoverRect = null;
        updateRangeSelectionVisual();
        return;
      }
      const combined = expandRectToFullCells(
        active.cells,
        unionRects(anchor, tr),
        active.result.rows,
        active.result.cols
      );
      if (isMergeableRect(active, combined)) {
        mergeCellRange(combined);
      } else {
        active.mergePickMode = false;
        mergeHoverRect = null;
        updateRangeSelectionVisual();
      }
    });

    sheetTable.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const td = (e.target as HTMLElement | null)?.closest<HTMLElement>("td[data-r1]");
      const tr = getTdRect(td ?? null);
      const active = getActiveItem();
      if (!td || !tr || !active?.result || active.mergePickMode) return;
      if (Date.now() < suppressCellClickUntil) return;

      // 2) Shift + Click: Excel-style rectangular range selection (allow normal Shift+click inside same input)
      if (e.shiftKey) {
        const anchor = getActiveAnchorRect(active);
        const sameSingleCell =
          anchor &&
          !active.selectedRange &&
          anchor.r1 === tr.r1 &&
          anchor.c1 === tr.c1 &&
          anchor.r2 === tr.r2 &&
          anchor.c2 === tr.c2;
        if (anchor && !sameSingleCell) {
          e.preventDefault();
          suppressCellClickUntil = Date.now() + 250;
          const expanded = expandRectToFullCells(
            active.cells,
            unionRects(anchor, tr),
            active.result.rows,
            active.result.cols
          );
          active.selectedRange = isMergeableRect(active, expanded) ? expanded : null;
          window.getSelection()?.removeAllRanges();
          if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
          updateRangeSelectionVisual();
          updateFocusStrip();
          return;
        }
      }

      // 3) Begin potential multi-cell drag (desktop mouse only; avoid interfering with touch scroll)
      if (!isMobileViewport()) {
        cellDragState = { origin: tr, activated: false };
      }
    });

    sheetTable.addEventListener("mouseover", (e) => {
      const td = (e.target as HTMLElement | null)?.closest<HTMLElement>("td[data-r1]");
      const tr = getTdRect(td ?? null);
      const active = getActiveItem();
      if (!td || !tr || !active?.result) return;

      if (active.mergePickMode) {
        const anchor = getActiveAnchorRect(active);
        if (anchor) {
          mergeHoverRect = expandRectToFullCells(
            active.cells,
            unionRects(anchor, tr),
            active.result.rows,
            active.result.cols
          );
          updateRangeSelectionVisual();
        }
        return;
      }

      if (cellDragState) {
        const o = cellDragState.origin;
        const leftOrigin = tr.r1 !== o.r1 || tr.c1 !== o.c1 || tr.r2 !== o.r2 || tr.c2 !== o.c2;
        if (leftOrigin && !cellDragState.activated) {
          cellDragState.activated = true;
          sheetTable.classList.add("is-selecting-cells");
          window.getSelection()?.removeAllRanges();
          if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        }
        if (cellDragState.activated) {
          const expanded = expandRectToFullCells(
            active.cells,
            unionRects(o, tr),
            active.result.rows,
            active.result.cols
          );
          active.selectedRange = isMergeableRect(active, expanded) ? expanded : null;
          updateRangeSelectionVisual();
          updateFocusStrip();
        }
      }
    });

    sheetTable.addEventListener("mouseleave", () => {
      const active = getActiveItem();
      if (active?.mergePickMode) {
        mergeHoverRect = getActiveAnchorRect(active);
        updateRangeSelectionVisual();
      }
    });

    sheetTable.addEventListener("contextmenu", (e) => {
      const active = getActiveItem();
      if (!active?.result) return;
      const target = e.target as HTMLElement | null;
      const rowHdr = target?.closest<HTMLElement>("th[data-row-hdr]");
      if (rowHdr) {
        const r = Number(rowHdr.dataset.rowHdr);
        if (!Number.isFinite(r)) return;
        e.preventDefault();
        openTableContextMenu(e.clientX, e.clientY, [
          { label: `+ ${r + 1}행 위에 행 추가`, action: () => insertRowAt(r) },
          { label: `+ ${r + 1}행 아래에 행 추가`, action: () => insertRowAt(r + 1) },
          { label: "", divider: true },
          {
            label: `✕ ${r + 1}행 삭제`,
            danger: true,
            disabled: active.result.rows <= 1,
            action: () => deleteRowRange(r, r),
          },
        ]);
        return;
      }

      const colHdr = target?.closest<HTMLElement>("th[data-col-hdr]");
      if (colHdr) {
        const c = Number(colHdr.dataset.colHdr);
        if (!Number.isFinite(c)) return;
        e.preventDefault();
        openTableContextMenu(e.clientX, e.clientY, [
          { label: `+ ${c + 1}열 왼쪽에 열 추가`, action: () => insertColAt(c) },
          { label: `+ ${c + 1}열 오른쪽에 열 추가`, action: () => insertColAt(c + 1) },
          { label: "", divider: true },
          {
            label: `✕ ${c + 1}열 삭제`,
            danger: true,
            disabled: active.result.cols <= 1,
            action: () => deleteColRange(c, c),
          },
        ]);
        return;
      }

      const td = target?.closest<HTMLElement>("td[data-r1]");
      const tr = getTdRect(td ?? null);
      if (!td || !tr) return;
      e.preventDefault();

      const curRange = active.selectedRange;
      const insideCurRange = Boolean(
        curRange &&
          tr.r1 >= curRange.r1 &&
          tr.r2 <= curRange.r2 &&
          tr.c1 >= curRange.c1 &&
          tr.c2 <= curRange.c2
      );
      const cellId = td.dataset.cellTd;
      if (!insideCurRange && cellId) {
        selectCell(cellId, false, false);
      }

      const effectiveRect = insideCurRange && curRange ? curRange : tr;
      const rangeMergeable = Boolean(active.selectedRange && isMergeableRect(active, active.selectedRange));
      const clickedCell = cellId ? active.cells.find((x) => x.cell_id === cellId) ?? null : null;
      const rSpan = Math.max(1, clickedCell?.row_span ?? 1);
      const cSpan = Math.max(1, clickedCell?.col_span ?? 1);
      const canSplit = Boolean(clickedCell && (rSpan > 1 || cSpan > 1));
      const rowDelCount = effectiveRect.r2 - effectiveRect.r1 + 1;
      const colDelCount = effectiveRect.c2 - effectiveRect.c1 + 1;
      const rowDelLabel =
        rowDelCount > 1
          ? `✕ ${effectiveRect.r1 + 1}~${effectiveRect.r2 + 1}행 삭제 (${rowDelCount}행)`
          : `✕ ${effectiveRect.r1 + 1}행 삭제`;
      const colDelLabel =
        colDelCount > 1
          ? `✕ ${effectiveRect.c1 + 1}~${effectiveRect.c2 + 1}열 삭제 (${colDelCount}열)`
          : `✕ ${effectiveRect.c1 + 1}열 삭제`;

      openTableContextMenu(e.clientX, e.clientY, [
        { label: `+ ${effectiveRect.r1 + 1}행 위에 행 추가`, action: () => insertRowAt(effectiveRect.r1) },
        { label: `+ ${effectiveRect.r2 + 1}행 아래에 행 추가`, action: () => insertRowAt(effectiveRect.r2 + 1) },
        { label: `+ ${effectiveRect.c1 + 1}열 왼쪽에 열 추가`, action: () => insertColAt(effectiveRect.c1) },
        { label: `+ ${effectiveRect.c2 + 1}열 오른쪽에 열 추가`, action: () => insertColAt(effectiveRect.c2 + 1) },
        { label: "", divider: true },
        {
          label: "↓ 아래로 채우기 (Ctrl+D)",
          disabled: effectiveRect.r2 === effectiveRect.r1 && effectiveRect.r1 === 0,
          action: fillDownSelection,
        },
        {
          label: rangeMergeable ? "⌫ 선택 영역 비우기 (Del)" : "⌫ 이 칸 비우기",
          action: clearSelectedRange,
        },
        { label: "", divider: true },
        rangeMergeable && active.selectedRange
          ? {
              label: `⊟ 선택 영역 합치기 (${active.selectedRange.r2 - active.selectedRange.r1 + 1}×${active.selectedRange.c2 - active.selectedRange.c1 + 1})`,
              action: () => {
                if (active.selectedRange) mergeCellRange(active.selectedRange);
              },
            }
          : {
              label: "⊟ 칸 합치기 (끝 칸 선택)",
              disabled: !cellId,
              action: () => {
                if (cellId) {
                  selectCell(cellId, false, false);
                  handleMergeToolbarClick();
                }
              },
            },
        {
          label: canSplit ? `⊞ 칸 나누기 (${rSpan}×${cSpan})` : "⊞ 칸 나누기",
          disabled: !canSplit,
          action: () => {
            if (clickedCell) splitMergedCell(clickedCell.cell_id);
          },
        },
        { label: "", divider: true },
        {
          label: rowDelLabel,
          danger: true,
          disabled: active.result.rows - rowDelCount < 1,
          action: () => deleteRowRange(effectiveRect.r1, effectiveRect.r2),
        },
        {
          label: colDelLabel,
          danger: true,
          disabled: active.result.cols - colDelCount < 1,
          action: () => deleteColRange(effectiveRect.c1, effectiveRect.c2),
        },
      ]);
    });
  }

  document.querySelectorAll<HTMLElement>("td[data-create-slot]").forEach((td) => {
    td.addEventListener("click", (e) => {
      if (Date.now() < suppressCellClickUntil || e.shiftKey) return;
      const active = getActiveItem();
      if (active?.mergePickMode) return;
      const coord = td.dataset.createSlot;
      if (!coord) return;
      const [rStr, cStr] = coord.split(":");
      const r = Number(rStr);
      const c = Number(cStr);
      if (Number.isFinite(r) && Number.isFinite(c)) {
        createManualCellAt(r, c, true);
      }
    });
  });

  document.querySelectorAll<HTMLElement>("[data-bbox-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.bboxId;
      if (id) selectCell(id, true, false);
    });
  });

  document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("[data-edit-cell]").forEach((inp) => {
    const id = inp.dataset.editCell!;
    const r = Number(inp.dataset.row);
    const c = Number(inp.dataset.col);
    inp.addEventListener("focus", () => {
      if (cellDragState?.activated || Date.now() < suppressCellClickUntil) return;
      selectCell(id, false, true);
    });
    inp.addEventListener("keydown", (e) => handleCellKeyNav(e as KeyboardEvent, r, c, id));
    inp.addEventListener("input", () => {
      const active = getActiveItem();
      const cell = active?.cells.find((x) => x.cell_id === id);
      if (!cell || !active) return;
      const now = Date.now();
      if (lastTypedUndoCellId !== id || now - lastTypedUndoAt > 1800) {
        pushUndoSnapshot(active, `${cell.row + 1}행 ${cell.col + 1}열 수정`, false);
        lastTypedUndoCellId = id;
      }
      lastTypedUndoAt = now;
      const orig = cell.original_text ?? cell.text;
      cell.text = inp.value;
      cell.edited = inp.value !== orig;
      if (cell.edited) cell.confirmed = false;
      // If user edits an anchor cell directly above a ditto-arrow run, propagate to unmodified ditto children
      if (!cell.is_ditto) {
        let nextRow = cell.row + 1;
        while (true) {
          const child = active.cells.find((x) => x.col === cell.col && x.row === nextRow);
          if (!child || !child.is_ditto || child.edited) break;
          child.text = inp.value;
          const childInp = document.querySelector<HTMLInputElement | HTMLTextAreaElement>(
            `[data-edit-cell="${CSS.escape(child.cell_id)}"]`
          );
          if (childInp) childInp.value = inp.value;
          nextRow += 1;
        }
      }
      syncCellVisual(cell);
      syncUndoRedoButtons();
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

function bindLoginEvents(): void {
  const input = document.getElementById("auth-passcode-input") as HTMLInputElement | null;
  if (input) {
    input.focus();
  }
  document.getElementById("btn-toggle-passcode")?.addEventListener("click", () => {
    const val = input?.value ?? "";
    state.showPasscode = !state.showPasscode;
    render();
    const nextIn = document.getElementById("auth-passcode-input") as HTMLInputElement | null;
    if (nextIn) {
      nextIn.value = val;
      nextIn.focus();
    }
  });
  document.getElementById("auth-login-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.loginLoading) return;
    const pw = (document.getElementById("auth-passcode-input") as HTMLInputElement | null)?.value.trim() ?? "";
    if (!pw) {
      state.loginError = "비밀번호를 입력해 주세요.";
      render();
      return;
    }
    state.loginLoading = true;
    state.loginError = null;
    render();
    try {
      await loginWithPasscode(pw, state.apiBaseUrl);
      state.authenticated = true;
      state.loginLoading = false;
      state.loginError = null;
      trackEvent("lab_login_success");
      render();
      void refreshHealth();
      void refreshActiveLearningStats();
    } catch (err) {
      state.loginLoading = false;
      state.loginError = err instanceof Error ? err.message : "비밀번호가 올바르지 않습니다.";
      render();
    }
  });
}

setAuthExpiredHandler(() => {
  clearStoredSessionToken();
  state.authenticated = false;
  state.loginError = "세션이 만료되었습니다. 비밀번호를 다시 입력해 주세요.";
  render();
});

function isNonTableFormControl(el: Element | null): boolean {
  if (!el) return false;
  if (el.hasAttribute("data-edit-cell")) return false;
  return (
    el.tagName === "INPUT" ||
    el.tagName === "TEXTAREA" ||
    el.tagName === "SELECT" ||
    (el as HTMLElement).isContentEditable
  );
}

// Global Ctrl+V: multi-cell Excel TSV paste into table OR image paste into batch
window.addEventListener("paste", (e) => {
  if (!state.authenticated) return;
  const activeEl = document.activeElement;
  if (isNonTableFormControl(activeEl)) return;

  const active = getActiveItem();
  const plainText = e.clipboardData?.getData("text/plain") ?? "";
  const hasMultiCellText = plainText.includes("\t") || plainText.includes("\n");
  const hasMultiRange = Boolean(active?.selectedRange && isMergeableRect(active, active.selectedRange));
  const inTableContext = Boolean(
    active?.result &&
      (activeEl?.hasAttribute("data-edit-cell") ||
        activeEl?.closest("#bottom-table-pane") ||
        activeEl === document.body ||
        hasMultiRange)
  );

  if (inTableContext && plainText.length > 0 && (hasMultiCellText || hasMultiRange)) {
    e.preventDefault();
    pasteGridAtSelection(plainText);
    return;
  }

  if (activeEl?.tagName === "INPUT" || activeEl?.tagName === "TEXTAREA") return;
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

window.addEventListener("mouseup", () => {
  if (!cellDragState) return;
  const wasActivated = cellDragState.activated;
  cellDragState = null;
  document.querySelector(".sheet-table")?.classList.remove("is-selecting-cells");
  if (wasActivated) {
    suppressCellClickUntil = Date.now() + 250;
    window.getSelection()?.removeAllRanges();
    updateRangeSelectionVisual();
    updateFocusStrip();
  }
});

window.addEventListener("mousedown", (e) => {
  const menu = document.getElementById("table-ctx-menu");
  if (menu && !(e.target as HTMLElement | null)?.closest("#table-ctx-menu")) {
    closeTableContextMenu();
  }
});

window.addEventListener("resize", () => {
  closeTableContextMenu();
  const shell = document.getElementById("app-shell");
  if (shell) {
    const mobile = isMobileViewport();
    shell.classList.toggle("has-mobile-drawer", mobile && (state.layout.leftOpen || state.layout.rightOpen));
    shell.classList.toggle("is-header-collapsed", !mobile && !state.layout.headerOpen);
  }
});
window.addEventListener("blur", closeTableContextMenu);

// Mobile virtual keyboard handler: shrink image cap & hide bottom bar so active cell stays unobstructed
if (window.visualViewport) {
  const syncMobileKeyboardState = () => {
    const shell = document.getElementById("app-shell");
    if (!shell) return;
    const vv = window.visualViewport;
    if (!vv || !isMobileViewport()) {
      shell.classList.remove("is-kb-open");
      return;
    }
    const kbOpen = vv.height < window.innerHeight * 0.78;
    shell.classList.toggle("is-kb-open", kbOpen);
    if (kbOpen && document.activeElement instanceof HTMLElement && document.activeElement.hasAttribute("data-edit-cell")) {
      document.activeElement.scrollIntoView({ block: "center", inline: "nearest" });
    }
  };
  window.visualViewport.addEventListener("resize", syncMobileKeyboardState);
}

window.addEventListener("keydown", (e) => {
  if (!state.authenticated) return;
  const active = getActiveItem();
  const activeEl = document.activeElement;

  if (e.key === "Escape") {
    if (state.showVersionModal) {
      closeVersionModal();
      return;
    }
    closeTableContextMenu();
    if (isMobileViewport() && (state.layout.leftOpen || state.layout.rightOpen)) {
      setMobileDrawer(null);
      return;
    }
    if (state.showTemplateSaveBox) {
      state.showTemplateSaveBox = false;
      render();
      return;
    }
    if (!active) return;
    if (active.mergePickMode || active.selectedRange) {
      active.mergePickMode = false;
      active.selectedRange = null;
      mergeHoverRect = null;
      updateRangeSelectionVisual();
      updateFocusStrip();
    }
    return;
  }

  if (state.showVersionModal || !active?.result || isNonTableFormControl(activeEl)) return;

  const mod = e.ctrlKey || e.metaKey;
  const lowerKey = e.key.toLowerCase();

  // Ctrl+Z / Cmd+Z (Undo) & Ctrl+Shift+Z / Ctrl+Y (Redo) — works in both EN & Korean IME via e.code
  if (mod && !e.altKey && (e.code === "KeyZ" || lowerKey === "z")) {
    e.preventDefault();
    if (e.shiftKey) redoTableChange();
    else undoTableChange();
    return;
  }
  if (mod && !e.altKey && !e.shiftKey && (e.code === "KeyY" || lowerKey === "y")) {
    e.preventDefault();
    redoTableChange();
    return;
  }

  // Ctrl+D: Fill Down (Excel style)
  if (mod && !e.altKey && !e.shiftKey && (e.code === "KeyD" || lowerKey === "d")) {
    e.preventDefault();
    fillDownSelection();
    return;
  }

  // Delete / Backspace on a multi-cell range selection clears all cells in range
  if (
    !mod &&
    !e.altKey &&
    (e.key === "Delete" || e.key === "Backspace") &&
    active.selectedRange &&
    isMergeableRect(active, active.selectedRange)
  ) {
    e.preventDefault();
    clearSelectedRange();
  }
});

window.addEventListener("pagehide", beaconFlushUnsynced);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") beaconFlushUnsynced();
});

initAnalytics();
render();
if (state.authenticated) {
  void verifyStoredSession(state.apiBaseUrl).then((ok) => {
    if (!ok) {
      state.authenticated = false;
      state.loginError = null;
      render();
      return;
    }
    void refreshHealth();
    void refreshActiveLearningStats();
  });
}
