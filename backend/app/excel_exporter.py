"""Excel (.xlsx) Exporter using openpyxl with single & multi-sheet batch export."""

from __future__ import annotations

import io
import re

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from app.charset import parse_numeric_value
from app.schemas import ExcelBatchExportRequest, ExcelCellInput, ExcelExportRequest

# Styles
_HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_WARN_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_WARN_FONT = Font(name="Calibri", size=11, bold=True, color="92400E")
_EDITED_FILL = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")
_EDITED_FONT = Font(name="Calibri", size=11, bold=False, color="1E40AF")
_DEFAULT_FONT = Font(name="Calibri", size=11, color="0F172A")

_THIN_SIDE = Side(style="thin", color="CBD5E1")
_WARN_SIDE = Side(style="medium", color="D97706")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
_WARN_BORDER = Border(left=_WARN_SIDE, right=_WARN_SIDE, top=_WARN_SIDE, bottom=_WARN_SIDE)

_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")


def _safe_excel_text(value: str) -> str:
    """Prevent spreadsheet formula injection for non-numeric fallback text."""
    stripped = value.strip()
    if stripped.startswith(_FORMULA_PREFIXES):
        return f"'{stripped}"
    return stripped


def _sanitize_sheet_title(title: str, used_titles: set[str] | None = None) -> str:
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", title).strip().strip("'")
    base = (cleaned or "인식결과")[:31]
    if used_titles is None:
        return base

    candidate = base
    suffix = 2
    while candidate.lower() in used_titles or candidate == "검수필요목록":
        tag = f"_{suffix}"
        candidate = f"{base[: 31 - len(tag)]}{tag}"
        suffix += 1
    used_titles.add(candidate.lower())
    return candidate


def _populate_data_sheet(
    ws,
    rows: int,
    cols: int,
    cells: list[ExcelCellInput],
    confidence_threshold: float,
    sheet_label: str,
) -> list[tuple[str, int, int, str, str, float, str, str]]:
    """Fill a worksheet with numeric values, warning highlights, and return review rows."""
    ws.freeze_panes = "B2"

    max_row = max(rows, max((c.row + 1 for c in cells), default=0))
    max_col = max(cols, max((c.col + 1 for c in cells), default=0))

    corner = ws.cell(row=1, column=1, value="행 \\ 열")
    corner.fill = _HEADER_FILL
    corner.font = _HEADER_FONT
    corner.alignment = Alignment(horizontal="center", vertical="center")
    corner.border = _CELL_BORDER

    for c in range(max_col):
        hdr = ws.cell(row=1, column=c + 2, value=f"Col {c + 1}")
        hdr.fill = _HEADER_FILL
        hdr.font = _HEADER_FONT
        hdr.alignment = Alignment(horizontal="center", vertical="center")
        hdr.border = _CELL_BORDER

    for r in range(max_row):
        rh = ws.cell(row=r + 2, column=1, value=f"Row {r + 1}")
        rh.fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
        rh.font = Font(name="Calibri", size=10, bold=True, color="334155")
        rh.alignment = Alignment(horizontal="center", vertical="center")
        rh.border = _CELL_BORDER

    review_rows: list[tuple[str, int, int, str, str, float, str, str]] = []
    col_widths: dict[int, int] = {1: 10}

    for cell_data in cells:
        excel_r = cell_data.row + 2
        excel_c = cell_data.col + 2
        xl_cell = ws.cell(row=excel_r, column=excel_c)

        numeric_val = parse_numeric_value(cell_data.text)
        if numeric_val is not None:
            xl_cell.value = numeric_val
            xl_cell.number_format = "#,##0.####" if isinstance(numeric_val, float) else "#,##0"
            xl_cell.alignment = Alignment(horizontal="right", vertical="center")
        else:
            xl_cell.value = _safe_excel_text(cell_data.text)
            xl_cell.alignment = Alignment(horizontal="center", vertical="center")

        is_low_conf = cell_data.needs_review or (cell_data.confidence < confidence_threshold)

        if cell_data.edited:
            xl_cell.fill = _EDITED_FILL
            xl_cell.font = _EDITED_FONT
            xl_cell.border = _CELL_BORDER
            xl_cell.comment = Comment(
                f"사용자 수정됨\n원본 인식값: {cell_data.original_text or '-'}\n원본 신뢰도: {cell_data.confidence * 100:.1f}%",
                "LabDigitOCR",
            )
            review_rows.append(
                (
                    sheet_label,
                    cell_data.row + 1,
                    cell_data.col + 1,
                    cell_data.original_text or "",
                    cell_data.text,
                    round(cell_data.confidence * 100, 2),
                    "수정 완료",
                    "Y",
                )
            )
        elif is_low_conf:
            xl_cell.fill = _WARN_FILL
            xl_cell.font = _WARN_FONT
            xl_cell.border = _WARN_BORDER
            xl_cell.comment = Comment(
                f"신뢰도 낮음 ({cell_data.confidence * 100:.1f}% < {confidence_threshold * 100:.0f}%)\n육안 검수가 필요합니다.",
                "LabDigitOCR",
            )
            review_rows.append(
                (
                    sheet_label,
                    cell_data.row + 1,
                    cell_data.col + 1,
                    cell_data.original_text or cell_data.text,
                    cell_data.text,
                    round(cell_data.confidence * 100, 2),
                    "검수 필요",
                    "N",
                )
            )
        else:
            xl_cell.font = _DEFAULT_FONT
            xl_cell.border = _CELL_BORDER

        col_widths[excel_c] = max(col_widths.get(excel_c, 12), len(cell_data.text) + 4)

    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = min(28, max(12, width))

    return review_rows


def _append_review_sheet(
    wb: Workbook,
    review_rows: list[tuple[str, int, int, str, str, float, str, str]],
    include_sheet_col: bool,
    threshold_pct: int,
) -> None:
    ws_rev = wb.create_sheet(title="검수필요목록")
    if include_sheet_col:
        headers = ["시트/파일", "행(Row)", "열(Col)", "원본 인식값", "최종 출력값", "신뢰도(%)", "상태", "사용자 수정"]
        widths = [20, 10, 10, 16, 16, 13, 14, 13]
    else:
        headers = ["행(Row)", "열(Col)", "원본 인식값", "최종 출력값", "신뢰도(%)", "상태", "사용자 수정"]
        widths = [10, 10, 16, 16, 13, 14, 13]

    for idx, text in enumerate(headers, start=1):
        c = ws_rev.cell(row=1, column=idx, value=text)
        c.fill = _HEADER_FILL
        c.font = _HEADER_FONT
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = _CELL_BORDER

    if review_rows:
        for r_idx, row_tuple in enumerate(review_rows, start=2):
            vals = row_tuple if include_sheet_col else row_tuple[1:]
            status_val = row_tuple[6]
            for c_idx, val in enumerate(vals, start=1):
                c = ws_rev.cell(
                    row=r_idx,
                    column=c_idx,
                    value=_safe_excel_text(val) if isinstance(val, str) else val,
                )
                c.border = _CELL_BORDER
                c.alignment = Alignment(horizontal="center", vertical="center")
                if status_val == "검수 필요":
                    c.fill = _WARN_FILL
                    c.font = _WARN_FONT
                else:
                    c.fill = _EDITED_FILL
                    c.font = _EDITED_FONT
    else:
        ok_cell = ws_rev.cell(
            row=2,
            column=1,
            value=f"모든 셀이 신뢰도 기준({threshold_pct}%) 이상입니다.",
        )
        ok_cell.font = Font(name="Calibri", size=11, italic=True, color="15803D")

    for col_idx, width in enumerate(widths, start=1):
        ws_rev.column_dimensions[get_column_letter(col_idx)].width = width


def build_excel_bytes(payload: ExcelExportRequest) -> bytes:
    """Build a two-sheet `.xlsx` workbook: `인식결과` (numeric grid) + `검수필요목록`."""
    wb = Workbook()
    ws = wb.active
    title = _sanitize_sheet_title(payload.sheet_title)
    ws.title = title

    review_rows = _populate_data_sheet(
        ws=ws,
        rows=payload.rows,
        cols=payload.cols,
        cells=payload.cells,
        confidence_threshold=payload.confidence_threshold,
        sheet_label=title,
    )
    _append_review_sheet(
        wb=wb,
        review_rows=review_rows,
        include_sheet_col=False,
        threshold_pct=int(round(payload.confidence_threshold * 100)),
    )

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_batch_excel_bytes(payload: ExcelBatchExportRequest) -> bytes:
    """Build a multi-sheet `.xlsx` workbook (one sheet per uploaded image + consolidated `검수필요목록`)."""
    wb = Workbook()
    used_titles: set[str] = set()
    all_review_rows: list[tuple[str, int, int, str, str, float, str, str]] = []

    for idx, sheet in enumerate(payload.sheets):
        ws = wb.active if idx == 0 else wb.create_sheet()
        raw_title = sheet.sheet_title or sheet.source_filename or f"Sheet_{idx + 1}"
        # Strip file extension for cleaner tab names
        raw_title = re.sub(r"\.[^.]+$", "", raw_title)
        safe_title = _sanitize_sheet_title(raw_title, used_titles=used_titles)
        ws.title = safe_title

        review_rows = _populate_data_sheet(
            ws=ws,
            rows=sheet.rows,
            cols=sheet.cols,
            cells=sheet.cells,
            confidence_threshold=sheet.confidence_threshold,
            sheet_label=safe_title,
        )
        all_review_rows.extend(review_rows)

    avg_thresh = int(round(payload.sheets[0].confidence_threshold * 100))
    _append_review_sheet(
        wb=wb,
        review_rows=all_review_rows,
        include_sheet_col=True,
        threshold_pct=avg_thresh,
    )

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
