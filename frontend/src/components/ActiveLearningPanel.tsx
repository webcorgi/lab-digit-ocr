import React from "react";
import type { CellResult, FeedbackBatchResponse } from "../types";

interface ActiveLearningPanelProps {
  sourceFilename: string;
  cells: CellResult[];
  serverAccumulated: number;
  submitting: boolean;
  lastFeedback: FeedbackBatchResponse | null;
  onSubmitToBackend: (targets: CellResult[]) => void;
}

export const ActiveLearningPanel: React.FC<ActiveLearningPanelProps> = ({
  sourceFilename,
  cells,
  serverAccumulated,
  submitting,
  lastFeedback,
  onSubmitToBackend,
}) => {
  const candidates = cells.filter((c) => (c.edited || c.needs_review) && Boolean(c.crop_base64));
  const editedOnly = cells.filter((c) => c.edited && Boolean(c.crop_base64));
  const progressPct = Math.min(100, Math.round((serverAccumulated / 100) * 100));

  const handleDownloadLocalJson = () => {
    const targets = editedOnly.length > 0 ? editedOnly : candidates;
    if (targets.length === 0) return;

    const bundle = {
      exported_at: new Date().toISOString(),
      source_filename: sourceFilename,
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
  };

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>4. 정확도 지속 개선 (Active Learning 오답 수집)</h2>
          <p className="muted">
            신뢰도 95% 미만 또는 수정한 셀의 크롭 이미지를 수집해 <strong>100~200장</strong>이 모이면 로컬/Colab에서 재학습 후{" "}
            <code>recognizer.onnx</code>만 교체해 재배포합니다.
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={candidates.length === 0}
            onClick={handleDownloadLocalJson}
          >
            {editedOnly.length > 0
              ? `수정 오답(.json) 로컬 저장 (${editedOnly.length}건)`
              : `저신뢰도 후보(.json) 로컬 저장 (${candidates.length}건)`}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={candidates.length === 0 || submitting}
            onClick={() => onSubmitToBackend(editedOnly.length > 0 ? editedOnly : candidates)}
          >
            {submitting ? "전송 중..." : "서버 원장에 저장"}
          </button>
        </div>
      </div>

      <div className="al-progress">
        <div className="al-progress-meta">
          <span>
            누적 오답 데이터: <strong className="mono">{serverAccumulated}</strong> / 100~200장 (재학습 권장 구간)
          </span>
          <span className="mono">{progressPct}%</span>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${progressPct}%` }} />
        </div>
      </div>

      {lastFeedback && (
        <div className="notice notice-ok">
          저장 완료: {lastFeedback.saved_count}건 반영 (거부 {lastFeedback.rejected_count}건) · 총 누적{" "}
          <strong>{lastFeedback.total_accumulated}건</strong>
          {lastFeedback.retrain_recommended
            ? " — 100건 이상 누적되었습니다! 로컬/Colab 재학습을 진행하세요."
            : ""}
        </div>
      )}

      {candidates.length > 0 ? (
        <div className="al-grid">
          {candidates.slice(0, 12).map((c) => (
            <div key={c.cell_id} className="al-item">
              {c.crop_base64 && <img src={c.crop_base64} alt={c.cell_id} className="al-thumb" />}
              <div className="al-item-info">
                <div className="al-loc">
                  R{c.row + 1}C{c.col + 1} · {(c.confidence * 100).toFixed(1)}%
                </div>
                <div className="mono al-diff">
                  {c.edited ? (
                    <>
                      <span className="strike">{c.original_text || "(공백)"}</span> → <strong>{c.text}</strong>
                    </>
                  ) : (
                    <span>예측: {c.text || "(공백)"}</span>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <p className="muted">현재 이미지에서 수집할 저신뢰도·수정 셀이 없습니다.</p>
      )}
    </section>
  );
};
