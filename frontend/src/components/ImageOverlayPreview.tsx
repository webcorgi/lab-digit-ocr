import React from "react";
import type { CellResult } from "../types";

interface ImageOverlayPreviewProps {
  imageUrl: string | null;
  imageWidth: number;
  imageHeight: number;
  cells: CellResult[];
  selectedCellId: string | null;
  onSelectCell: (cellId: string) => void;
}

export const ImageOverlayPreview: React.FC<ImageOverlayPreviewProps> = ({
  imageUrl,
  imageWidth,
  imageHeight,
  cells,
  selectedCellId,
  onSelectCell,
}) => {
  if (!imageUrl) return null;

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2>2. 영역 탐지 및 신뢰도 오버레이</h2>
          <p className="muted">박스를 클릭하면 우측 엑셀 셀과 연동됩니다. 주황색 테두리는 신뢰도 기준 미만 검수 대상입니다.</p>
        </div>
        <div className="legend">
          <span className="badge badge-ok">≥ 95% 정상</span>
          <span className="badge badge-warn">&lt; 95% 검수필요</span>
          <span className="badge badge-edit">사용자 수정</span>
        </div>
      </div>

      <div className="overlay-stage">
        <img src={imageUrl} alt="업로드된 연구실 필기체 이미지" className="overlay-img" />
        {imageWidth > 0 && imageHeight > 0 && (
          <div className="overlay-boxes">
            {cells.map((cell) => {
              const [x1, y1, x2, y2] = cell.bbox;
              const leftPct = (x1 / imageWidth) * 100;
              const topPct = (y1 / imageHeight) * 100;
              const widthPct = ((x2 - x1) / imageWidth) * 100;
              const heightPct = ((y2 - y1) / imageHeight) * 100;

              const statusClass = cell.edited
                ? "box-edited"
                : cell.needs_review
                  ? "box-warn"
                  : "box-ok";

              return (
                <button
                  key={cell.cell_id}
                  type="button"
                  className={`bbox ${statusClass} ${selectedCellId === cell.cell_id ? "box-selected" : ""}`}
                  style={{
                    left: `${leftPct}%`,
                    top: `${topPct}%`,
                    width: `${widthPct}%`,
                    height: `${heightPct}%`,
                  }}
                  title={`R${cell.row + 1}C${cell.col + 1}: ${cell.text} (${(cell.confidence * 100).toFixed(1)}%)`}
                  onClick={() => onSelectCell(cell.cell_id)}
                >
                  <span className="bbox-tag">
                    {cell.text || "?"} ({Math.round(cell.confidence * 100)}%)
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};
