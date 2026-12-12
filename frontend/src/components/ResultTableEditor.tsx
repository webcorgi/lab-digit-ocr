import React, { useMemo, useState } from "react";
import type { CellResult } from "../types";

const ALLOWED_REGEX = /^[0-9.,-]*$/;

interface ResultTableEditorProps {
  rows: number;
  cols: number;
  cells: CellResult[];
  confidenceThreshold: number;
  selectedCellId: string | null;
  exporting: boolean;
  onSelectCell: (cellId: string) => void;
  onCellTextChange: (cellId: string, nextText: string) => void;
  onDownloadExcel: () => void;
}

export const ResultTableEditor: React.FC<ResultTableEditorProps> = ({
  rows,
  cols,
  cells,
  confidenceThreshold,
  selectedCellId,
  exporting,
  onSelectCell,
  onCellTextChange,
  onDownloadExcel,
}) => {
  const [onlyReviewFocus, setOnlyReviewFocus] = useState(false);

  const cellMap = useMemo(() => {
    const map = new Map<string, CellResult>();
    for (const c of cells) {
      map.set(`${c.row}:${c.col}`, c);
    }
    return map;
  }, [cells]);

  const selectedCell = useMemo(
    () => cells.find((c) => c.cell_id === selectedCellId) ?? null,
    [cells, selectedCellId]
  );

  const lowConfCount = cells.filter((c) => c.needs_review && !c.edited).length;
  const editedCount = cells.filter((c) => c.edited).length;

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>3. 인식 결과 미리보기 &amp; 엑셀(.xlsx) 내보내기</h2>
          <p className="muted">
            신뢰도 {Math.round(confidenceThreshold * 100)}% 미만 셀은 노란색으로 강조됩니다. 셀을 직접 클릭해 수정 후 엑셀로 내려받을 수 있습니다.
          </p>
        </div>
        <div className="header-actions">
          <label className="checkbox-toggle">
            <input
              type="checkbox"
              checked={onlyReviewFocus}
              onChange={(e) => setOnlyReviewFocus(e.target.checked)}
            />
            <span>검수 필요 셀만 집중 강조</span>
          </label>
          <button
            type="button"
            className="btn btn-success"
            disabled={cells.length === 0 || exporting}
            onClick={onDownloadExcel}
          >
            {exporting ? "엑셀 생성 중..." : "엑셀 (.xlsx) 다운로드"}
          </button>
        </div>
      </div>

      <div className="summary-strip">
        <div className="kpi">
          <span className="kpi-label">전체 셀</span>
          <strong className="mono">{cells.length}</strong>
        </div>
        <div className="kpi kpi-warn">
          <span className="kpi-label">미검수 저신뢰도</span>
          <strong className="mono">{lowConfCount}</strong>
        </div>
        <div className="kpi kpi-edit">
          <span className="kpi-label">사용자 수정 완료</span>
          <strong className="mono">{editedCount}</strong>
        </div>
      </div>

      {selectedCell && (
        <div className="inspector-bar">
          <div className="inspector-meta">
            <strong>
              선택 셀: Row {selectedCell.row + 1}, Col {selectedCell.col + 1}
            </strong>
            <span className="mono">
              신뢰도: {(selectedCell.confidence * 100).toFixed(1)}%
              {selectedCell.review_reason ? ` · 사유: ${selectedCell.review_reason}` : " · 정상"}
            </span>
          </div>
          {selectedCell.crop_base64 && (
            <img
              src={selectedCell.crop_base64}
              alt={`R${selectedCell.row + 1}C${selectedCell.col + 1} 원본 크롭`}
              className="crop-thumb"
            />
          )}
        </div>
      )}

      <div className="table-scroll">
        <table className="result-table">
          <thead>
            <tr>
              <th className="row-hdr">행 \ 열</th>
              {Array.from({ length: cols }, (_, c) => (
                <th key={c}>Col {c + 1}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: rows }, (_, r) => (
              <tr key={r}>
                <th className="row-hdr">Row {r + 1}</th>
                {Array.from({ length: cols }, (_, c) => {
                  const cell = cellMap.get(`${r}:${c}`);
                  if (!cell) {
                    return (
                      <td key={c} className="cell-empty">
                        —
                      </td>
                    );
                  }
                  const isInvalid = !ALLOWED_REGEX.test(cell.text);
                  const isWarn = cell.needs_review && !cell.edited;
                  const dimmed = onlyReviewFocus && !isWarn && !cell.edited;
                  const cls = [
                    "cell-box",
                    isWarn ? "cell-warn" : "",
                    cell.edited ? "cell-edited" : "",
                    isInvalid ? "cell-invalid" : "",
                    selectedCellId === cell.cell_id ? "cell-selected" : "",
                    dimmed ? "cell-dimmed" : "",
                  ]
                    .filter(Boolean)
                    .join(" ");

                  return (
                    <td key={c} className={cls} onClick={() => onSelectCell(cell.cell_id)}>
                      <input
                        type="text"
                        className="cell-input mono"
                        value={cell.text}
                        aria-label={`Row ${r + 1} Col ${c + 1}`}
                        onFocus={() => onSelectCell(cell.cell_id)}
                        onChange={(e) => onCellTextChange(cell.cell_id, e.target.value)}
                      />
                      <div className="cell-footer">
                        <span className={`conf-pill ${isWarn ? "pill-warn" : cell.edited ? "pill-edit" : "pill-ok"}`}>
                          {cell.edited ? "수정됨" : `${(cell.confidence * 100).toFixed(1)}%`}
                        </span>
                        {isInvalid && <span className="invalid-hint">숫자·기호만 허용</span>}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
