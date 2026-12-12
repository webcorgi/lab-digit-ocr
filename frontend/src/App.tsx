import React, { useCallback, useEffect, useState } from "react";
import {
  downloadExcel,
  fetchHealth,
  getDefaultApiBaseUrl,
  recognizeImage,
  submitActiveLearningFeedback,
} from "./api";
import { ActiveLearningPanel } from "./components/ActiveLearningPanel";
import { ImageOverlayPreview } from "./components/ImageOverlayPreview";
import { ResultTableEditor } from "./components/ResultTableEditor";
import { UploadDropzone } from "./components/UploadDropzone";
import type {
  CellResult,
  FeedbackBatchResponse,
  HealthResponse,
  RecognitionMode,
  RecognitionResponse,
} from "./types";

export const App: React.FC = () => {
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(() => {
    return localStorage.getItem("lab_ocr_api_url") || getDefaultApiBaseUrl();
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [mode, setMode] = useState<RecognitionMode>("table");
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.95);

  const [loading, setLoading] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [submittingAl, setSubmittingAl] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [result, setResult] = useState<RecognitionResponse | null>(null);
  const [cells, setCells] = useState<CellResult[]>([]);
  const [selectedCellId, setSelectedCellId] = useState<string | null>(null);
  const [lastFeedback, setLastFeedback] = useState<FeedbackBatchResponse | null>(null);

  const refreshHealth = useCallback(async (url: string) => {
    try {
      setHealthError(null);
      const data = await fetchHealth(url);
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "백엔드 연결 실패");
    }
  }, []);

  useEffect(() => {
    refreshHealth(apiBaseUrl);
  }, [apiBaseUrl, refreshHealth]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleApiUrlChange = (nextUrl: string) => {
    setApiBaseUrl(nextUrl);
    localStorage.setItem("lab_ocr_api_url", nextUrl);
  };

  const handleFileSelect = (file: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setCells([]);
    setSelectedCellId(null);
    setError(null);
    setLastFeedback(null);
  };

  const handleRunRecognition = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    setLastFeedback(null);
    try {
      const res = await recognizeImage(apiBaseUrl, selectedFile, mode, confidenceThreshold);
      setResult(res);
      setCells(res.cells);
      const firstWarn = res.cells.find((c) => c.needs_review);
      setSelectedCellId(firstWarn?.cell_id ?? res.cells[0]?.cell_id ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "숫자 인식 요청에 실패했습니다.");
    } finally {
      setLoading(false);
    }
  };

  const handleCellTextChange = (cellId: string, nextText: string) => {
    setCells((prev) =>
      prev.map((c) => {
        if (c.cell_id !== cellId) return c;
        const orig = c.original_text ?? c.text;
        return {
          ...c,
          text: nextText,
          edited: nextText !== orig,
        };
      })
    );
  };

  const handleDownloadExcel = async () => {
    if (!result) return;
    setExporting(true);
    setError(null);
    try {
      const stem = (selectedFile?.name || "lab_handwriting").replace(/\.[^.]+$/, "");
      await downloadExcel(apiBaseUrl, {
        filename: `${stem}_result.xlsx`,
        rows: result.rows,
        cols: result.cols,
        confidenceThreshold: result.confidence_threshold,
        cells,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "엑셀 생성에 실패했습니다.");
    } finally {
      setExporting(false);
    }
  };

  const handleSubmitFeedback = async (targets: CellResult[]) => {
    if (targets.length === 0) return;
    setSubmittingAl(true);
    setError(null);
    try {
      const res = await submitActiveLearningFeedback(
        apiBaseUrl,
        selectedFile?.name || "unknown.png",
        targets
      );
      setLastFeedback(res);
      await refreshHealth(apiBaseUrl);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Active Learning 피드백 저장 실패");
    } finally {
      setSubmittingAl(false);
    }
  };

  return (
    <div className="page">
      <header className="topbar">
        <div className="topbar-inner">
          <div>
            <h1>연구실 필기체 숫자 인식 &amp; 엑셀 변환기</h1>
            <p className="subtitle">
              초경량 CPU 전용 ONNX 추론 (YOLO11 + PARSeq/DigitCRNN) · 월 유지비 0원 서버리스 아키텍처
            </p>
          </div>
          <div className="status-cluster">
            <div className="api-input-group">
              <label htmlFor="api-url">Cloud Run API</label>
              <input
                id="api-url"
                type="url"
                value={apiBaseUrl}
                onChange={(e) => handleApiUrlChange(e.target.value)}
                placeholder="https://lab-digit-ocr-api-xxx.a.run.app"
              />
              <button type="button" className="btn btn-sm" onClick={() => refreshHealth(apiBaseUrl)}>
                확인
              </button>
            </div>
            <div className="status-pills">
              {health ? (
                <>
                  <span className={`pill ${health.status === "ok" ? "pill-ok" : "pill-warn"}`}>
                    {health.status === "ok" ? "ONNX 준비완료" : "ONNX 모델 미배치"}
                  </span>
                  <span className="pill pill-neutral">
                    탐지: {health.detector_loaded ? "YOLO11 ONNX" : "격자 폴백"}
                  </span>
                  <span className="pill pill-neutral">
                    문자집합: <code>{health.allowed_chars}</code>
                  </span>
                </>
              ) : (
                <span className="pill pill-err">{healthError || "API 미연결"}</span>
              )}
            </div>
          </div>
        </div>
      </header>

      <main className="container">
        {health && health.status === "models_missing" && (
          <div className="notice notice-warn">
            <strong>모델 파일 안내:</strong> 백엔드 <code>backend/models/recognizer.onnx</code>가 아직 배치되지 않았습니다.
            1단계(<code>training/train_recognizer.py</code> 또는 <code>export_parseq_onnx.py</code>)에서 ONNX 모델을 생성해 복사한 뒤
            재실행하세요.
          </div>
        )}

        {error && <div className="notice notice-err">{error}</div>}

        <UploadDropzone
          selectedFile={selectedFile}
          mode={mode}
          confidenceThreshold={confidenceThreshold}
          loading={loading}
          onFileSelect={handleFileSelect}
          onModeChange={setMode}
          onThresholdChange={setConfidenceThreshold}
          onRunRecognition={handleRunRecognition}
        />

        {result && (
          <>
            <div className="meta-banner">
              <span>
                탐지 엔진: <strong>{result.detector_used}</strong>
              </span>
              <span>
                인식 모델: <strong>{result.recognizer_architecture}</strong>
              </span>
              <span>
                표 크기: <strong className="mono">{result.rows} × {result.cols}</strong>
              </span>
              <span>
                평균 신뢰도: <strong className="mono">{(result.average_confidence * 100).toFixed(1)}%</strong>
              </span>
              <span>
                CPU 추론 시간: <strong className="mono">{result.inference_ms.toFixed(0)} ms</strong>
              </span>
            </div>

            <div className="workspace-split">
              <ImageOverlayPreview
                imageUrl={previewUrl}
                imageWidth={result.image_width}
                imageHeight={result.image_height}
                cells={cells}
                selectedCellId={selectedCellId}
                onSelectCell={setSelectedCellId}
              />

              <ResultTableEditor
                rows={result.rows}
                cols={result.cols}
                cells={cells}
                confidenceThreshold={result.confidence_threshold}
                selectedCellId={selectedCellId}
                exporting={exporting}
                onSelectCell={setSelectedCellId}
                onCellTextChange={handleCellTextChange}
                onDownloadExcel={handleDownloadExcel}
              />
            </div>

            <ActiveLearningPanel
              sourceFilename={selectedFile?.name || "lab_sheet.png"}
              cells={cells}
              serverAccumulated={lastFeedback?.total_accumulated ?? health?.active_learning_samples ?? 0}
              submitting={submittingAl}
              lastFeedback={lastFeedback}
              onSubmitToBackend={handleSubmitFeedback}
            />
          </>
        )}
      </main>
    </div>
  );
};
