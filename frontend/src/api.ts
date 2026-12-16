import type {
  ActiveLearningStats,
  CellResult,
  CloudFeedbackResponse,
  FeedbackBatchResponse,
  HealthResponse,
  RecognitionMode,
  RecognitionResponse,
  RotationOption,
} from "./types";

const DEFAULT_API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "https://lab-digit-ocr-api-5f4ry3kloq-de.a.run.app"
).replace(/\/+$/, "");

const DEFAULT_AL_WORKER_URL = (
  import.meta.env.VITE_AL_WORKER_URL || "https://lab-digit-ocr-al-worker.corg-lab-ocr.workers.dev"
).replace(/\/+$/, "");

const SESSION_TOKEN_KEY = "lab_ocr_session_token_v1";

let authExpiredCallback: (() => void) | null = null;

export function setAuthExpiredHandler(cb: () => void): void {
  authExpiredCallback = cb;
}

export function getStoredSessionToken(): string | null {
  try {
    const t = localStorage.getItem(SESSION_TOKEN_KEY);
    return t && t.startsWith("v1.") ? t : null;
  } catch {
    return null;
  }
}

export function setStoredSessionToken(token: string): void {
  try {
    localStorage.setItem(SESSION_TOKEN_KEY, token);
  } catch {
    // ignore storage quota errors
  }
}

export function clearStoredSessionToken(): void {
  try {
    localStorage.removeItem(SESSION_TOKEN_KEY);
  } catch {
    // ignore
  }
}

function getAuthHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = getStoredSessionToken();
  if (token) {
    return { Authorization: `Bearer ${token}`, ...extra };
  }
  return { ...extra };
}

function handlePossibleAuthExpiry(res: Response): void {
  if (res.status === 401 && authExpiredCallback) {
    clearStoredSessionToken();
    authExpiredCallback();
  }
}

export function getDefaultApiBaseUrl(): string {
  return DEFAULT_API_BASE;
}

export function getActiveLearningWorkerUrl(): string {
  return DEFAULT_AL_WORKER_URL;
}

function normalizeBase(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string; error?: string };
    if (data.detail) return data.detail;
  } catch {
    // ignore non-JSON body
  }
  if (res.status === 401) return "로그인이 만료되었습니다. 비밀번호를 다시 입력해 주세요.";
  if (res.status === 429) return "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.";
  return `요청 실패 (HTTP ${res.status})`;
}

export async function loginWithPasscode(
  passcode: string,
  apiBaseUrl?: string
): Promise<{ token: string; expires_at: string }> {
  const payload = JSON.stringify({ passcode: passcode.trim() });
  const isLocalBackend =
    apiBaseUrl && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(apiBaseUrl.trim());
  const url = isLocalBackend
    ? `${normalizeBase(apiBaseUrl)}/api/v1/auth/login`
    : `${DEFAULT_AL_WORKER_URL}/api/auth/login`;

  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  const data = (await res.json()) as { token: string; expires_at: string };
  if (!data.token) {
    throw new Error("인증 토큰을 발급받지 못했습니다.");
  }
  setStoredSessionToken(data.token);
  return data;
}

export async function verifyStoredSession(apiBaseUrl?: string): Promise<boolean> {
  const token = getStoredSessionToken();
  if (!token) return false;
  const isLocalBackend =
    apiBaseUrl && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(apiBaseUrl.trim());
  const url = isLocalBackend
    ? `${normalizeBase(apiBaseUrl)}/api/v1/auth/verify`
    : `${DEFAULT_AL_WORKER_URL}/api/auth/verify`;

  try {
    const res = await fetch(url, {
      method: "GET",
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.status === 401) {
      clearStoredSessionToken();
      return false;
    }
    return true;
  } catch {
    // Keep offline/transient network failures from falsely kicking out logged-in users
    return true;
  }
}

export async function fetchHealth(apiBaseUrl: string): Promise<HealthResponse> {
  const res = await fetch(`${normalizeBase(apiBaseUrl)}/health`, { method: "GET" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as HealthResponse;
}

const MAX_UPLOAD_LONG_SIDE = 2200;

async function prepareImageForUpload(file: File): Promise<File> {
  if (!file.type.startsWith("image/") || file.size < 350 * 1024) {
    return file;
  }
  try {
    const bmp = await createImageBitmap(file);
    const maxDim = Math.max(bmp.width, bmp.height);
    if (maxDim <= MAX_UPLOAD_LONG_SIDE) {
      bmp.close();
      return file;
    }
    const scale = MAX_UPLOAD_LONG_SIDE / maxDim;
    const w = Math.max(1, Math.round(bmp.width * scale));
    const h = Math.max(1, Math.round(bmp.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      bmp.close();
      return file;
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, w, h);
    bmp.close();

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.92)
    );
    if (!blob || blob.size >= file.size) return file;
    const stem = file.name.replace(/\.[^.]+$/, "") || "sheet";
    return new File([blob], `${stem}.jpg`, { type: "image/jpeg" });
  } catch {
    return file;
  }
}

export async function recognizeImage(
  apiBaseUrl: string,
  file: File,
  mode: RecognitionMode,
  confidenceThreshold: number,
  rotation: RotationOption = "auto"
): Promise<RecognitionResponse> {
  const uploadFile = await prepareImageForUpload(file);
  const form = new FormData();
  form.append("file", uploadFile);
  form.append("mode", mode);
  form.append("rotation", rotation);
  form.append("confidence_threshold", confidenceThreshold.toFixed(2));

  const res = await fetch(`${normalizeBase(apiBaseUrl)}/api/v1/recognize`, {
    method: "POST",
    headers: getAuthHeaders(),
    body: form,
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as RecognitionResponse;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename.endsWith(".xlsx") ? filename : `${filename}.xlsx`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function serializeCells(cells: CellResult[]) {
  return cells.map((c) => ({
    row: c.row,
    col: c.col,
    row_span: c.row_span ?? 1,
    col_span: c.col_span ?? 1,
    cell_type: c.cell_type ?? "text",
    text: c.text,
    confidence: c.confidence,
    needs_review: Boolean(c.needs_review && !c.edited && !c.confirmed),
    edited: c.edited,
    original_text: c.original_text,
  }));
}

export async function downloadExcel(
  apiBaseUrl: string,
  params: {
    filename: string;
    sheetTitle?: string;
    rows: number;
    cols: number;
    confidenceThreshold: number;
    metadataLines?: string[];
    detectedDate?: string | null;
    includeAxisHeaders?: boolean;
    includeSummaryRows?: boolean;
    cells: CellResult[];
  }
): Promise<void> {
  const res = await fetch(`${normalizeBase(apiBaseUrl)}/api/v1/export-xlsx`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename: params.filename,
      sheet_title: params.sheetTitle || "인식결과",
      rows: params.rows,
      cols: params.cols,
      confidence_threshold: params.confidenceThreshold,
      metadata_lines: params.metadataLines ?? [],
      detected_date: params.detectedDate ?? null,
      include_axis_headers: params.includeAxisHeaders ?? null,
      include_summary_rows: Boolean(params.includeSummaryRows),
      cells: serializeCells(params.cells),
    }),
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  triggerBlobDownload(await res.blob(), params.filename);
}

export async function downloadBatchExcel(
  apiBaseUrl: string,
  params: {
    filename: string;
    sheets: Array<{
      sheetTitle: string;
      sourceFilename: string;
      rows: number;
      cols: number;
      confidenceThreshold: number;
      metadataLines?: string[];
      detectedDate?: string | null;
      includeAxisHeaders?: boolean;
      includeSummaryRows?: boolean;
      cells: CellResult[];
    }>;
  }
): Promise<void> {
  const res = await fetch(`${normalizeBase(apiBaseUrl)}/api/v1/export-xlsx-batch`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      filename: params.filename,
      sheets: params.sheets.map((s) => ({
        sheet_title: s.sheetTitle,
        source_filename: s.sourceFilename,
        rows: s.rows,
        cols: s.cols,
        confidence_threshold: s.confidenceThreshold,
        metadata_lines: s.metadataLines ?? [],
        detected_date: s.detectedDate ?? null,
        include_axis_headers: s.includeAxisHeaders ?? null,
        include_summary_rows: Boolean(s.includeSummaryRows),
        cells: serializeCells(s.cells),
      })),
    }),
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  triggerBlobDownload(await res.blob(), params.filename);
}

export async function submitActiveLearningFeedback(
  apiBaseUrl: string,
  sourceFilename: string,
  cells: CellResult[]
): Promise<FeedbackBatchResponse> {
  const samples = cells
    .filter(
      (c) =>
        c.crop_base64 &&
        c.text.trim().length > 0 &&
        c.trainable !== false &&
        !c.is_ditto &&
        !c.is_manual &&
        !c.exclude_from_training
    )
    .map((c) => ({
      cell_id: c.cell_id,
      original_text: c.original_text ?? c.text,
      corrected_text: c.text.trim(),
      confidence: c.confidence,
      crop_base64: c.crop_base64 as string,
      exclude_from_training: Boolean(c.exclude_from_training || c.is_ditto || c.is_manual || c.trainable === false),
    }));

  const res = await fetch(`${normalizeBase(apiBaseUrl)}/api/v1/feedback`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      source_filename: sourceFilename,
      samples,
    }),
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as FeedbackBatchResponse;
}

export async function fetchActiveLearningStats(): Promise<ActiveLearningStats> {
  const res = await fetch(`${DEFAULT_AL_WORKER_URL}/api/stats`, {
    method: "GET",
    headers: getAuthHeaders(),
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as ActiveLearningStats;
}

export async function syncFeedbackToCloud(
  sourceFilename: string,
  cells: CellResult[]
): Promise<CloudFeedbackResponse> {
  const samples = cells
    .filter(
      (c) =>
        c.crop_base64 &&
        c.text.trim().length > 0 &&
        c.trainable !== false &&
        !c.is_ditto &&
        !c.is_manual &&
        !c.exclude_from_training
    )
    .map((c) => ({
      cell_id: c.cell_id,
      original_text: c.original_text ?? c.text,
      corrected_text: c.text.trim(),
      confidence: c.confidence,
      action_type: c.edited ? "edited" : "confirmed",
      crop_base64: c.crop_base64 as string,
    }));

  const res = await fetch(`${DEFAULT_AL_WORKER_URL}/api/feedback`, {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      source_filename: sourceFilename,
      samples,
    }),
  });
  handlePossibleAuthExpiry(res);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as CloudFeedbackResponse;
}

export function flushKeepaliveFeedback(sourceFilename: string, cells: CellResult[]): void {
  const token = getStoredSessionToken();
  if (!token) return;
  const samples = cells
    .filter(
      (c) =>
        c.crop_base64 &&
        c.text.trim().length > 0 &&
        c.trainable !== false &&
        !c.is_ditto &&
        !c.is_manual &&
        !c.exclude_from_training
    )
    .map((c) => ({
      cell_id: c.cell_id,
      original_text: c.original_text ?? c.text,
      corrected_text: c.text.trim(),
      confidence: c.confidence,
      action_type: c.edited ? "edited" : "confirmed",
      crop_base64: c.crop_base64 as string,
    }));
  if (!samples.length) return;
  try {
    void fetch(`${DEFAULT_AL_WORKER_URL}/api/feedback`, {
      method: "POST",
      keepalive: true,
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ source_filename: sourceFilename, samples }),
    });
  } catch {
    // best-effort tab-close flush
  }
}
