import React, { useRef, useState } from "react";
import type { RecognitionMode } from "../types";

interface UploadDropzoneProps {
  selectedFile: File | null;
  mode: RecognitionMode;
  confidenceThreshold: number;
  loading: boolean;
  onFileSelect: (file: File) => void;
  onModeChange: (mode: RecognitionMode) => void;
  onThresholdChange: (value: number) => void;
  onRunRecognition: () => void;
}

const SAMPLE_MATRIX = [
  ["12.45", "-0.38", "1,024.5", "0.0042"],
  ["15.80", "-1.12", "980.0", "0.0051"],
  ["18.22", "-2.05", "1,150.25", "0.0039"],
  ["21.90", "0.00", "1,290.8", "0.0047"],
];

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
        const x = mx + c * cw + 24;
        const y = my + r * ch + ch / 2;
        ctx.fillText(val, x, y);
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

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({
  selectedFile,
  mode,
  confidenceThreshold,
  loading,
  onFileSelect,
  onModeChange,
  onThresholdChange,
  onRunRecognition,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    const first = files?.[0];
    if (!first) return;
    if (!first.type.startsWith("image/")) {
      alert("PNG, JPG, WebP 형식의 이미지 파일만 업로드할 수 있습니다.");
      return;
    }
    if (first.size > 10 * 1024 * 1024) {
      alert("이미지 크기는 최대 10MB 이하만 지원합니다.");
      return;
    }
    onFileSelect(first);
  };

  const handleGenerateSample = async () => {
    const file = await buildSampleLabSheetFile();
    onFileSelect(file);
  };

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>1. 손글씨 숫자 이미지 업로드</h2>
          <p className="muted">연구실 측정표·실험노트 사진 또는 스캔 이미지 (최대 10MB, 출력 문자집합: <code>0123456789.,-</code>)</p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={handleGenerateSample} disabled={loading}>
          샘플 측정표 생성
        </button>
      </div>

      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          hidden
          onChange={(e) => handleFiles(e.target.files)}
        />
        <div className="dropzone-content">
          <div className="dropzone-title">
            {selectedFile ? selectedFile.name : "여기로 이미지를 드래그하거나 클릭하여 선택"}
          </div>
          <div className="dropzone-sub">
            {selectedFile
              ? `${(selectedFile.size / 1024).toFixed(1)} KB · 다른 이미지를 선택하려면 클릭하세요`
              : "PNG / JPG / WebP 지원 · CPU 전용 ONNX 추론 (Cloud Run 서버리스)"}
          </div>
        </div>
      </div>

      <div className="controls-grid">
        <label className="field">
          <span>양식 탐지 모드</span>
          <select value={mode} onChange={(e) => onModeChange(e.target.value as RecognitionMode)} disabled={loading}>
            <option value="table">표/서식 자동 탐지 (YOLO11 ONNX 우선 + 격자 폴백)</option>
            <option value="grid">규칙 격자표 분할 (선 기반 셀 자동 분리)</option>
            <option value="single_sequence">단일 숫자열 (한 줄 전체 인식)</option>
          </select>
        </label>

        <label className="field">
          <span>저신뢰도 검수 기준 ({Math.round(confidenceThreshold * 100)}%)</span>
          <div className="range-row">
            <input
              type="range"
              min={0.8}
              max={0.99}
              step={0.01}
              value={confidenceThreshold}
              onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
              disabled={loading}
            />
            <span className="mono">{Math.round(confidenceThreshold * 100)}%</span>
          </div>
        </label>

        <div className="field action-field">
          <button
            type="button"
            className="btn btn-primary btn-lg"
            disabled={!selectedFile || loading}
            onClick={onRunRecognition}
          >
            {loading ? "ONNX 숫자 인식 중..." : "숫자 인식 실행"}
          </button>
        </div>
      </div>
    </section>
  );
};
