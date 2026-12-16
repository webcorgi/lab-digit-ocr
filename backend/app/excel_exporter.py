"""Excel (.xlsx) Exporter using openpyxl with merged cells, metadata, and multi-sheet batch export."""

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
_HEADER_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="FFFFFF")
_TABLE_HEADER_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_TABLE_HEADER_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="0F172A")
_META_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
_META_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="334155")
_WARN_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_WARN_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="92400E")
_EDITED_FILL = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")
_EDITED_FONT = Font(name="Malgun Gothic", size=10, bold=False, color="1E40AF")
_SUMMARY_AVG_FILL = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid")
_SUMMARY_STD_FILL = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
_SUMMARY_LABEL_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="0F172A")
_SUMMARY_AVG_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="065F46")
_SUMMARY_STD_FONT = Font(name="Malgun Gothic", size=10, bold=True, color="1E40AF")
_DEFAULT_FONT = Font(name="Malgun Gothic", size=10, color="0F172A")

_THIN_SIDE = Side(style="thin", color="CBD5E1")
_DARK_SIDE = Side(style="thin", color="94A3B8")
_SUMMARY_TOP_SIDE = Side(style="medium", color="475569")
_WARN_SIDE = Side(style="medium", color="D97706")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
_HEADER_BORDER = Border(left=_DARK_SIDE, right=_DARK_SIDE, top=_DARK_SIDE, bottom=_DARK_SIDE)
_SUMMARY_TOP_BORDER = Border(left=_DARK_SIDE, right=_DARK_SIDE, top=_SUMMARY_TOP_SIDE, bottom=_DARK_SIDE)
_WARN_BORDER = Border(left=_WARN_SIDE, right=_WARN_SIDE, top=_WARN_SIDE, bottom=_WARN_SIDE)

_INDEX_HEADER_RE = re.compile(
    r"^(sr\.?|no\.?|#|id|번호|순번|시료(\s*번호)?|구분|항목|샘플)$",
    re.IGNORECASE,
)

_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")


def _safe_excel_text(value: str) -> str:
    """Prevent spreadsheet formula injection for non-numeric fallback text."""
    stripped = value.strip()
    if stripped.startswith(_FORMULA_PREFIXES):
        return f"'{stripped}"
    return stripped


def _display_width(text: str) -> int:
    """Approximate visual column width accounting for full-width Korean CJK characters."""
    if not text:
        return 0
    longest = 0
    for line in text.splitlines():
        w = 0
        for ch in line:
            w += 2 if ord(ch) > 127 else 1
        if w > longest:
            longest = w
    return longest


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


def _should_use_axis_headers(
    cells: list[ExcelCellInput],
    metadata_lines: list[str],
    include_axis_headers: bool | None,
) -> bool:
    if include_axis_headers is not None:
        return include_axis_headers
    if metadata_lines:
        return False
    for c in cells:
        if c.row_span > 1 or c.col_span > 1 or c.cell_type in ("header", "metadata", "date", "empty"):
            return False
    return True


def _populate_data_sheet(
    ws,
    rows: int,
    cols: int,
    cells: list[ExcelCellInput],
    confidence_threshold: float,
    sheet_label: str,
    metadata_lines: list[str] | None = None,
    detected_date: str | None = None,
    include_axis_headers: bool | None = None,
    include_summary_rows: bool = False,
) -> list[tuple[str, int, int, str, str, float, str, str]]:
    """Fill a worksheet preserving merged cells, Korean headers, dates, numbers, and review highlights."""
    meta = [m.strip() for m in (metadata_lines or []) if m and m.strip()]
    use_axis = _should_use_axis_headers(cells, meta, include_axis_headers)

    max_row = max(rows, max((c.row + max(1, c.row_span) for c in cells), default=0))
    max_col = max(cols, max((c.col + max(1, c.col_span) for c in cells), default=0))

    review_rows: list[tuple[str, int, int, str, str, float, str, str]] = []
    col_widths: dict[int, int] = {}

    if use_axis:
        ws.freeze_panes = "B2"
        row_offset = 2
        col_offset = 2
        col_widths[1] = 10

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
            rh.font = Font(name="Malgun Gothic", size=10, bold=True, color="334155")
            rh.alignment = Alignment(horizontal="center", vertical="center")
            rh.border = _CELL_BORDER
    else:
        # Exact table mirror mode: metadata banner on top, real table starting at column A
        current_row = 1
        span_cols = max(1, max_col)
        for line in meta:
            cell = ws.cell(row=current_row, column=1, value=_safe_excel_text(line))
            cell.fill = _META_FILL
            cell.font = _META_FONT
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            for cc in range(1, span_cols + 1):
                mc = ws.cell(row=current_row, column=cc)
                mc.fill = _META_FILL
                mc.border = _CELL_BORDER
            if span_cols > 1:
                ws.merge_cells(start_row=current_row, start_column=1, end_row=current_row, end_column=span_cols)
            ws.row_dimensions[current_row].height = 20
            current_row += 1

        if detected_date and not any(detected_date in line for line in meta):
            # Only append detected date banner if not already present inside table cells or metadata
            has_date_in_cells = any(
                detected_date in c.text or c.cell_type == "date" for c in cells
            )
            if not has_date_in_cells:
                dcell = ws.cell(row=current_row, column=1, value=f"인식된 날짜: {detected_date}")
                dcell.fill = _META_FILL
                dcell.font = _META_FONT
                dcell.alignment = Alignment(horizontal="left", vertical="center")
                if span_cols > 1:
                    ws.merge_cells(start_row=current_row, start_column=1, end_row=current_row, end_column=span_cols)
                current_row += 1

        row_offset = current_row
        col_offset = 1

    occupied: set[tuple[int, int]] = set()
    sorted_cells = sorted(cells, key=lambda c: (c.row, c.col))
    numeric_rows_by_col: dict[int, list[int]] = {}
    header_texts_by_col: dict[int, list[str]] = {}
    non_numeric_data_cols: set[int] = set()

    for cell_data in sorted_cells:
        r1 = cell_data.row + row_offset
        c1 = cell_data.col + col_offset
        r_span = max(1, cell_data.row_span)
        c_span = max(1, cell_data.col_span)
        r2 = r1 + r_span - 1
        c2 = c1 + c_span - 1

        if (r1, c1) in occupied:
            continue

        # Clamp spans if any covered cell already belongs to an earlier merge
        can_merge = True
        for rr in range(r1, r2 + 1):
            for cc in range(c1, c2 + 1):
                if (rr, cc) in occupied:
                    can_merge = False
                    break
            if not can_merge:
                break
        if not can_merge:
            r2, c2 = r1, c1

        for rr in range(r1, r2 + 1):
            for cc in range(c1, c2 + 1):
                occupied.add((rr, cc))

        xl_cell = ws.cell(row=r1, column=c1)
        clean_text = cell_data.text.strip()
        is_header_like = cell_data.cell_type in ("header", "metadata")

        if (is_header_like or cell_data.row == 0) and clean_text and c1 == c2:
            header_texts_by_col.setdefault(c1, []).append(clean_text)

        numeric_val = (
            parse_numeric_value(clean_text)
            if (clean_text and cell_data.cell_type not in ("date", "metadata"))
            else None
        )

        if numeric_val is not None and not (is_header_like and ("\n" in clean_text or " " in clean_text)):
            xl_cell.value = numeric_val
            xl_cell.number_format = "#,##0.####" if isinstance(numeric_val, float) else "#,##0"
            horiz = "center" if is_header_like else "right"
            xl_cell.alignment = Alignment(horizontal=horiz, vertical="center")
            if not is_header_like and r1 == r2 and c1 == c2:
                numeric_rows_by_col.setdefault(c1, []).append(r1)
        else:
            xl_cell.value = _safe_excel_text(cell_data.text) if clean_text else None
            horiz = "left" if (cell_data.cell_type == "metadata" or c_span >= 4) else "center"
            xl_cell.alignment = Alignment(horizontal=horiz, vertical="center", wrap_text=True)
            if not is_header_like and clean_text and c1 == c2:
                non_numeric_data_cols.add(c1)

        is_blank = clean_text == "" or cell_data.cell_type == "empty"
        is_low_conf = (not is_blank) and (
            cell_data.needs_review
            or (not is_header_like and cell_data.confidence < confidence_threshold)
        )

        cell_fill = None
        cell_border = _CELL_BORDER

        if cell_data.edited:
            cell_fill = _EDITED_FILL
            xl_cell.font = _EDITED_FONT
            cell_border = _CELL_BORDER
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
        elif is_header_like:
            cell_fill = _META_FILL if cell_data.cell_type == "metadata" else _TABLE_HEADER_FILL
            xl_cell.font = _META_FONT if cell_data.cell_type == "metadata" else _TABLE_HEADER_FONT
            cell_border = _HEADER_BORDER
        elif is_low_conf:
            cell_fill = _WARN_FILL
            xl_cell.font = _WARN_FONT
            cell_border = _WARN_BORDER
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
            cell_border = _CELL_BORDER

        # Apply borders & fills to every cell in merged rectangle before merging
        for rr in range(r1, r2 + 1):
            for cc in range(c1, c2 + 1):
                mc = ws.cell(row=rr, column=cc)
                mc.border = cell_border
                if cell_fill is not None:
                    mc.fill = cell_fill

        if r2 > r1 or c2 > c1:
            ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)

        # Row height for multi-line wrapped cells
        line_count = max(1, len(clean_text.splitlines()))
        if line_count > 1 and r1 == r2:
            cur_h = ws.row_dimensions[r1].height or 18
            ws.row_dimensions[r1].height = max(cur_h, min(90, line_count * 16 + 6))

        # Track column width (only for single-column or narrow 2-column cells so wide banners don't distort col A)
        if c_span <= 2:
            per_col_w = int((_display_width(clean_text) + 3) / c_span)
            for cc in range(c1, c2 + 1):
                col_widths[cc] = max(col_widths.get(cc, 8), per_col_w)

    # Ensure every cell in grid range gets thin borders (including empty unemitted grid slots)
    for r in range(row_offset, row_offset + max_row):
        for c in range(col_offset, col_offset + max_col):
            if (r, c) not in occupied:
                ws.cell(row=r, column=c).border = _CELL_BORDER

    # Optional Excel formula summary rows: AVERAGE & STDEV per numeric column
    extra_label_col: int | None = None
    if include_summary_rows and max_row > 0 and max_col > 0 and numeric_rows_by_col:
        first_col_xl = col_offset
        first_col_headers = [h.strip() for h in header_texts_by_col.get(first_col_xl, [])]
        first_col_is_index = (not use_axis) and (
            any(_INDEX_HEADER_RE.match(h) for h in first_col_headers)
            or (first_col_xl in non_numeric_data_cols and first_col_xl not in numeric_rows_by_col)
            or (first_col_xl not in numeric_rows_by_col)
        )

        # Exclude index column (e.g., Sr. / 번호) from summary formulas when it hosts the row labels
        stat_cols = {
            col_xl: r_list
            for col_xl, r_list in numeric_rows_by_col.items()
            if not (first_col_is_index and col_xl == first_col_xl)
        }
        if not stat_cols:
            # Fallback: if only col 0 had numbers, treat it as a real measurement column
            first_col_is_index = False
            stat_cols = dict(numeric_rows_by_col)

        all_data_rows = [r for r_list in stat_cols.values() for r in r_list]
        if all_data_rows:
            data_start_xl = min(all_data_rows)
            data_end_xl = max(all_data_rows)
            avg_row = row_offset + max_row
            std_row = avg_row + 1

            if use_axis:
                label_col = 1
            elif first_col_is_index:
                label_col = first_col_xl
            else:
                label_col = col_offset + max_col
                extra_label_col = label_col

            summary_specs = [
                (avg_row, "평균 (AVG)", "AVERAGE", _SUMMARY_AVG_FILL, _SUMMARY_AVG_FONT, _SUMMARY_TOP_BORDER, 1),
                (std_row, "표준편차 (STDEV)", "STDEV", _SUMMARY_STD_FILL, _SUMMARY_STD_FONT, _HEADER_BORDER, 2),
            ]
            span_end_col = max(col_offset + max_col - 1, label_col)
            for s_row, label_text, fn_name, s_fill, s_font, s_border, min_count in summary_specs:
                for cc in range(1 if use_axis else col_offset, span_end_col + 1):
                    sc = ws.cell(row=s_row, column=cc)
                    sc.fill = s_fill
                    sc.border = s_border
                    if cc == label_col:
                        sc.value = label_text
                        sc.font = _SUMMARY_LABEL_FONT
                        sc.alignment = Alignment(horizontal="center", vertical="center")
                        col_widths[cc] = max(col_widths.get(cc, 10), _display_width(label_text) + 3)
                    elif cc in stat_cols and len(stat_cols[cc]) >= min_count:
                        col_ltr = get_column_letter(cc)
                        sc.value = f"={fn_name}({col_ltr}{data_start_xl}:{col_ltr}{data_end_xl})"
                        sc.font = s_font
                        sc.number_format = "#,##0.00"
                        sc.alignment = Alignment(horizontal="right", vertical="center")
                ws.row_dimensions[s_row].height = 20

    total_cols_to_size = max(col_offset + max_col, (extra_label_col + 1) if extra_label_col else 0)
    for col_idx in range(1, total_cols_to_size):
        width = col_widths.get(col_idx, 10)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(28, max(8, width))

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
        ok_cell.font = Font(name="Malgun Gothic", size=10, italic=True, color="15803D")

    for col_idx, width in enumerate(widths, start=1):
        ws_rev.column_dimensions[get_column_letter(col_idx)].width = width


def build_excel_bytes(payload: ExcelExportRequest) -> bytes:
    """Build a two-sheet `.xlsx` workbook: `인식결과` (faithful table) + `검수필요목록`."""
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
        metadata_lines=payload.metadata_lines,
        detected_date=payload.detected_date,
        include_axis_headers=payload.include_axis_headers,
        include_summary_rows=payload.include_summary_rows,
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
        # Strip image file extension for cleaner tab names
        raw_title = re.sub(r"\.(png|jpe?g|webp|bmp|tiff?)$", "", raw_title, flags=re.IGNORECASE)
        safe_title = _sanitize_sheet_title(raw_title, used_titles=used_titles)
        ws.title = safe_title

        review_rows = _populate_data_sheet(
            ws=ws,
            rows=sheet.rows,
            cols=sheet.cols,
            cells=sheet.cells,
            confidence_threshold=sheet.confidence_threshold,
            sheet_label=safe_title,
            metadata_lines=sheet.metadata_lines,
            detected_date=sheet.detected_date,
            include_axis_headers=sheet.include_axis_headers,
            include_summary_rows=sheet.include_summary_rows,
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
