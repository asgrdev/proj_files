from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Iterable, Mapping
from rag_common.finance_rules import parse_financial_number, parse_regulatory_date
from typing import Any

SCHEMA_VERSION = 1
MAX_EXTRACTED_TEXT_CHARS = 2_000_000
MAX_TABLES = 100
MAX_TABLE_ROWS = 2_500
MAX_TABLE_COLUMNS = 64
MAX_CELL_CHARS = 4_000

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_SPACE_RE = re.compile(r"\s+")
_DATE_VALUE_PATTERN = r"(?:1[34]\d{2}|19\d{2}|20\d{2})[/-](?:\d{1,2})[/-](?:\d{1,2})"
_DATE_RE = re.compile(rf"(?<!\d)({_DATE_VALUE_PATTERN})(?!\d)")

COLUMN_FIELDS: dict[str, tuple[str, ...]] = {
    "account_code": ("کد حساب", "شماره حساب", "کد کل", "کد معین", "کد تفصیلی"),
    "account_name": ("نام حساب", "عنوان حساب", "سرفصل حساب", "شرح حساب"),
    "opening_debit": ("مانده اول دوره بدهکار", "مانده افتتاحیه بدهکار", "اول دوره بدهکار"),
    "opening_credit": ("مانده اول دوره بستانکار", "مانده افتتاحیه بستانکار", "اول دوره بستانکار"),
    "debit_amount": ("جمع بدهکار", "گردش بدهکار", "مبلغ گردش بدهکار"),
    "credit_amount": ("جمع بستانکار", "گردش بستانکار", "مبلغ گردش بستانکار"),
    "debit_balance": ("مانده بدهکار", "مانده نهایی بدهکار", "بدهکار"),
    "credit_balance": ("مانده بستانکار", "مانده نهایی بستانکار", "بستانکار"),
    "balance": ("مانده حساب", "مانده خالص", "مانده"),
    "transaction_date": ("تاریخ تراکنش", "تاریخ عملیات", "تاریخ سند", "تاریخ"),
    "service_name": ("شرح خدمت", "عنوان خدمت", "نوع خدمت", "خدمت", "شرح عملیات", "سرفصل"),
    "fee_rate": ("نرخ کارمزد", "درصد کارمزد", "کارمزد درصدی", "درصد"),
    "fixed_fee": ("کارمزد ثابت", "مبلغ ثابت", "وجه ثابت", "مبلغ کارمزد"),
    "minimum_fee": ("حداقل کارمزد", "کف کارمزد", "حداقل مبلغ", "حداقل"),
    "maximum_fee": ("حداکثر کارمزد", "سقف کارمزد", "حداکثر مبلغ", "سقف"),
    "discount_rate": ("درصد تخفیف", "نرخ تخفیف", "تخفیف درصدی"),
    "transaction_amount": ("مبلغ تراکنش", "اصل مبلغ", "مبلغ عملیات", "مبلغ"),
    "quantity": ("تعداد", "مقدار", "تعداد واحد"),
    "unit_price": ("قیمت واحد", "بهای واحد"),
    "total_amount": ("مبلغ کل", "جمع کل", "مبلغ نهایی"),
    "tax_rate": ("نرخ مالیات", "درصد مالیات", "نرخ ارزش افزوده"),
    "tax_amount": ("مبلغ مالیات", "مالیات و عوارض"),
    "currency": ("واحد پول", "نوع ارز", "ارز", "واحد پولی"),
    "days": ("تعداد روز", "مدت", "روز", "مدت زمان"),
    "day_basis": ("مبنای سال", "مبنای روز", "تعداد روز سال"),
    "effective_from": ("تاریخ اجرا", "از تاریخ", "تاریخ شروع اعتبار"),
    "effective_to": ("تاریخ پایان", "تا تاریخ", "تاریخ انقضا"),
    "description": ("توضیحات", "ملاحظات", "شرایط", "شرح"),
}


def normalize_digits(value: str) -> str:
    return value.translate(_DIGITS).replace("٫", ".").replace("٬", ",")


def _text_from_source(source: Any) -> tuple[str, bool]:
    if isinstance(source, str):
        text = source
    else:
        exporter = getattr(source, "export_to_markdown", None)
        if callable(exporter):
            try:
                parameters = inspect.signature(exporter).parameters
            except (TypeError, ValueError):
                parameters = {}
            if "traverse_pictures" in parameters:
                text = exporter(traverse_pictures=True)
            else:
                text = exporter()
        else:
            text = str(getattr(source, "text", "") or "")
    if not isinstance(text, str):
        raise TypeError("Document extraction must produce text")
    return text[:MAX_EXTRACTED_TEXT_CHARS], len(text) > MAX_EXTRACTED_TEXT_CHARS


def _plain(value: Any) -> str:
    if value is None:
        return ""
    text = getattr(value, "value", value)
    return str(text).strip()


def _page_numbers(item: Any) -> list[int]:
    pages: list[int] = []
    for provenance in getattr(item, "prov", None) or []:
        page = getattr(provenance, "page_no", None)
        if isinstance(page, int) and page > 0 and page not in pages:
            pages.append(page)
    return pages


def _cell_provenance(cell: Any) -> dict[str, Any]:
    pages = _page_numbers(cell)
    bbox = getattr(cell, "bbox", None)
    coordinates = None
    if bbox is not None:
        if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
            coordinates = [float(value) for value in bbox]
        else:
            values = [getattr(bbox, name, None) for name in ("l", "t", "r", "b")]
            if all(isinstance(value, (int, float)) for value in values):
                coordinates = [float(value) for value in values]
    result: dict[str, Any] = {}
    if pages:
        result["page_numbers"] = pages
    if coordinates is not None:
        result["bbox"] = coordinates
    for name in ("row_span", "col_span"):
        value = getattr(cell, name, None)
        if isinstance(value, int) and value > 1:
            result[name] = value
    return result


def _table_matrix(table: Any) -> tuple[list[list[str]], dict[tuple[int, int], dict[str, Any]]]:
    data = getattr(table, "data", None)
    cells = getattr(data, "table_cells", None) or getattr(table, "table_cells", None)
    if cells:
        positioned: list[tuple[int, int, str, dict[str, Any]]] = []
        max_row = -1
        max_col = -1
        for cell in cells:
            row = getattr(cell, "start_row_offset_idx", getattr(cell, "row_index", None))
            col = getattr(cell, "start_col_offset_idx", getattr(cell, "column_index", None))
            if not isinstance(row, int) or not isinstance(col, int) or row < 0 or col < 0:
                continue
            value = _plain(getattr(cell, "text", ""))[:MAX_CELL_CHARS]
            positioned.append((row, col, value, _cell_provenance(cell)))
            max_row = max(max_row, row)
            max_col = max(max_col, col)
        if not positioned or max_row >= MAX_TABLE_ROWS or max_col >= MAX_TABLE_COLUMNS:
            return [], {}
        matrix = [["" for _ in range(max_col + 1)] for _ in range(max_row + 1)]
        provenance: dict[tuple[int, int], dict[str, Any]] = {}
        for row, col, value, source in positioned:
            matrix[row][col] = value
            if source:
                provenance[(row, col)] = source
        return matrix, provenance

    # Some Docling versions/adapters expose the grid directly.
    grid = getattr(data, "grid", None)
    if grid:
        matrix = []
        for row in grid[:MAX_TABLE_ROWS]:
            matrix.append([_plain(getattr(cell, "text", cell))[:MAX_CELL_CHARS] for cell in row[:MAX_TABLE_COLUMNS]])
        return matrix, {}
    return [], {}


def _markdown_tables(text: str) -> list[list[list[str]]]:
    found: list[list[list[str]]] = []
    current: list[list[str]] = []
    has_separator = False

    def flush() -> None:
        nonlocal current, has_separator
        if has_separator and len(current) >= 2:
            width = max((len(row) for row in current), default=0)
            if width >= 2 and sum(bool(any(cell.strip() for cell in row)) for row in current) >= 2:
                found.append(current)
        current = []
        has_separator = False

    for line in text.splitlines():
        stripped = line.strip()
        if "|" not in stripped:
            flush()
            continue
        cells = [part.strip() for part in stripped.strip("|").split("|")]
        if len(cells) < 2:
            flush()
            continue
        if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
            has_separator = True
            continue
        current.append(cells[:MAX_TABLE_COLUMNS])
        if len(current) >= MAX_TABLE_ROWS + 1:
            flush()
    flush()
    return found[:MAX_TABLES]


def _iter_docling_tables(source: Any) -> list[tuple[Any, list[list[str]], dict[tuple[int, int], dict[str, Any]]]]:
    iterator = getattr(source, "iterate_items", None)
    if not callable(iterator):
        return []
    result: list[tuple[Any, list[list[str]], dict[tuple[int, int], dict[str, Any]]]] = []
    try:
        for entry in iterator():
            item = entry[0] if isinstance(entry, tuple) else entry
            label = _plain(getattr(item, "label", "")).lower()
            class_name = type(item).__name__.lower()
            if "table" not in label and "table" not in class_name:
                continue
            matrix, cell_sources = _table_matrix(item)
            if matrix:
                result.append((item, matrix, cell_sources))
            if len(result) >= MAX_TABLES:
                break
    except (TypeError, AttributeError, RuntimeError):
        # Markdown export remains a safe fallback for custom Docling adapters.
        return []
    return result


def _clause_kind(text: str) -> str | None:
    normalized = text.replace("ي", "ی").replace("ك", "ک")
    if any(term in normalized for term in ("ممنوع است", "مجاز نیست", "نباید", "عدم جواز", "ممنوع می باشد")):
        return "prohibition"
    if any(term in normalized for term in ("به استثنای", "مستثنی", "مگر آنکه", "مگر اینکه")):
        return "exception"
    if any(term in normalized for term in ("در صورتی که", "مشروط به", "به شرط آنکه", "منوط به")):
        return "condition"
    if any(term in normalized for term in ("حداکثر", "حداقل", "سقف", "کف", "بیش از", "کمتر از")):
        return "limit"
    if any(term in normalized for term in ("مکلف است", "موظف است", "باید", "الزامی است", "ضروری است")):
        return "obligation"
    return None


def _clause_segments(source: Any, text: str) -> list[tuple[str, list[int]]]:
    iterator = getattr(source, "iterate_items", None)
    if callable(iterator):
        segments: list[tuple[str, list[int]]] = []
        try:
            for entry in iterator():
                item = entry[0] if isinstance(entry, tuple) else entry
                class_name = type(item).__name__.lower()
                label = _plain(getattr(item, "label", "")).lower()
                if "table" in class_name or "table" in label:
                    continue
                raw = _plain(getattr(item, "text", ""))
                if raw.strip():
                    segments.append((raw, _page_numbers(item)))
                if len(segments) >= 5000:
                    break
        except (TypeError, AttributeError, RuntimeError):
            segments = []
        if segments:
            return segments

    # Text-only adapters do not expose reliable page provenance.
    return [(part.strip(), []) for part in re.split(r"\n\s*\n|\n", text) if part.strip()]


def _extract_clauses(source: Any, text: str, classification: Mapping[str, Any]) -> list[dict[str, Any]]:
    doc_type = str(classification.get("document_type") or "")
    legal_context = doc_type in {"regulatory_document", "financial_regulation"} or any(
        term in text for term in ("قانون", "بخشنامه", "دستورالعمل", "آیین نامه", "آیین‌نامه", "مصوبه", "مقررات")
    )
    if not legal_context:
        return []

    clauses: list[dict[str, Any]] = []
    seen: set[str] = set()
    article_pattern = re.compile(r"(?:ماده|تبصره|بند|جزء)\s*([0-9۰-۹٠-٩]+(?:[-./][0-9۰-۹٠-٩]+)?)")
    for raw, pages in _clause_segments(source, text):
        candidate = _SPACE_RE.sub(" ", raw).strip()
        if len(candidate) < 12:
            continue
        kind = _clause_kind(candidate)
        if kind is None:
            continue
        key = candidate.casefold()
        if key in seen:
            continue
        seen.add(key)
        reference = article_pattern.search(candidate)
        clauses.append({
            "clause_id": f"clause_{len(clauses) + 1:04d}",
            "clause_type": kind,
            "reference": reference.group(0) if reference else None,
            "text": candidate[:MAX_CELL_CHARS],
            "truncated": len(candidate) > MAX_CELL_CHARS,
            "source": {"page_numbers": pages},
            "review_status": "pending",
        })
        if len(clauses) >= 5000:
            break
    return clauses


def _normal_header(value: str) -> str:
    value = normalize_digits(value).replace("ي", "ی").replace("ك", "ک")
    return _SPACE_RE.sub(" ", value).strip().lower()


def _suggest_column_field(header: str) -> tuple[str | None, float]:
    normalized = _normal_header(header)
    if not normalized:
        return None, 0.0
    # Prefer exact/longest semantic aliases before broad partial matches such
    # as "بدهکار", which also appears inside "مانده بدهکار".
    candidates = [
        (field, _normal_header(alias))
        for field, aliases in COLUMN_FIELDS.items()
        for alias in aliases
        if _normal_header(alias)
    ]
    for field, candidate in sorted(candidates, key=lambda item: len(item[1]), reverse=True):
        if normalized == candidate:
            return field, 0.98
    for field, candidate in sorted(candidates, key=lambda item: len(item[1]), reverse=True):
        if candidate in normalized:
            return field, 0.82
    return None, 0.0


def _decimal_candidate(raw: str) -> tuple[str | None, str, str | None]:
    """Parse a candidate without approving it; preserve any explicit unit."""
    if not raw or not raw.strip():
        return None, "not_numeric", None
    if not re.search(r"[0-9۰-۹٠-٩]", raw):
        return None, "not_numeric", None
    try:
        amount, unit = parse_financial_number(raw)
    except (TypeError, ValueError):
        return None, "ambiguous", None
    return format(amount, "f"), "pending_review", unit


def _table_record(
    table_id: str,
    matrix: list[list[str]],
    *,
    page_numbers: list[int] | None = None,
    caption: str | None = None,
    cell_sources: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    indexed_rows = [(index, row) for index, row in enumerate(matrix) if any(cell.strip() for cell in row)]
    if len(indexed_rows) < 2:
        return None
    header_row_index, header_values = indexed_rows[0]
    headers = [str(value)[:MAX_CELL_CHARS] for value in header_values[:MAX_TABLE_COLUMNS]]
    if not any(headers):
        return None
    columns = []
    for index, header in enumerate(headers):
        suggested, confidence = _suggest_column_field(header)
        columns.append({
            "index": index,
            "source_header": header,
            "suggested_field": suggested,
            "mapping": suggested,
            "mapping_confidence": confidence,
            "mapping_status": "suggested" if suggested else "unmapped",
        })

    data_rows = []
    for row_index, (source_row_index, values) in enumerate(indexed_rows[1:MAX_TABLE_ROWS + 1], start=1):
        cells = []
        for column_index in range(len(headers)):
            raw = str(values[column_index] if column_index < len(values) else "")[:MAX_CELL_CHARS]
            number, number_status, number_unit = _decimal_candidate(raw)
            cell_source = dict((cell_sources or {}).get((source_row_index, column_index)) or {})
            cell_pages = cell_source.get("page_numbers") or list(page_numbers or [])
            cells.append({
                "cell_id": f"r{row_index}c{column_index}",
                "raw": raw,
                "numeric_candidate": number,
                "approved_numeric_value": None,
                "numeric_unit": number_unit,
                "approved_numeric_unit": None,
                "numeric_review_status": number_status,
                "source": {
                    "page_numbers": list(cell_pages),
                    "column_header": headers[column_index],
                    **({"bbox": cell_source["bbox"]} if cell_source.get("bbox") is not None else {}),
                    "row_index": row_index,
                    "row_number": row_index + 1,
                    "column_index": column_index,
                    "column_number": column_index + 1,
                    **({"row_span": cell_source["row_span"]} if cell_source.get("row_span") else {}),
                    **({"col_span": cell_source["col_span"]} if cell_source.get("col_span") else {}),
                },
            })
        data_rows.append({"row_index": row_index, "cells": cells})

    return {
        "table_id": table_id,
        "caption": caption,
        "page_numbers": list(page_numbers or []),
        "headers": headers,
        "columns": columns,
        "rows": data_rows,
        "mapping_status": "needs_review",
    }


def _header_text(text: str, *, max_lines: int = 15, max_chars: int = 3_000) -> str:
    return "\n".join(text.splitlines()[:max_lines])[:max_chars]


def _issuer_from_header(header: str) -> tuple[str | None, str | None]:
    """Resolve only explicit, known issuers in the document header.

    Generic words such as "وزارت" or words in the document body are not
    sufficient evidence for an issuing authority.
    """
    normalized = _normal_header(header)
    candidates = (
        ("مجلس شورای اسلامی", "governmental"),
        ("هیئت وزیران", "governmental"),
        ("هیات وزیران", "governmental"),
        ("قوه قضائیه", "governmental"),
        ("ریاست جمهوری", "governmental"),
        ("دیوان عدالت اداری", "governmental"),
        ("گمرک جمهوری اسلامی ایران", "national"),
        ("سازمان امور مالیاتی کشور", "national"),
        ("سازمان امور مالیاتی", "national"),
        ("سازمان بورس و اوراق بهادار", "national"),
        ("سازمان بورس", "national"),
        ("سازمان ملی استاندارد ایران", "national"),
        ("شورای پول و اعتبار", "national"),
        ("بانک مرکزی جمهوری اسلامی ایران", "national"),
        ("بانک مرکزی", "national"),
        ("وزارت امور اقتصادی و دارایی", "national"),
        ("وزارت تعاون، کار و رفاه اجتماعی", "national"),
        ("وزارت راه و شهرسازی", "national"),
        ("وزارت بهداشت", "national"),
        ("وزارت کشور", "national"),
        ("وزارت اقتصاد", "national"),
    )
    for issuer, scope in candidates:
        if _normal_header(issuer) in normalized:
            return issuer, scope
    return None, None


def _classify(text: str, hint: str | None, *, header: str | None = None) -> dict[str, Any]:
    header_text = header if header is not None else _header_text(text)
    normalized_header = header_text.replace("ي", "ی").replace("ك", "ک")
    normalized_body = text.replace("ي", "ی").replace("ك", "ک")

    valid_hints = {
        "law", "circular", "directive", "policy", "regulatory_document",
        "financial_regulation", "financial_document", "invoice", "bank_statement",
        "trial_balance", "contract", "report", "general_document",
    }
    hint_value = (hint or "").strip().lower().replace("-", "_").replace(" ", "_")
    if hint_value not in valid_hints:
        hint_value = ""

    header_type = None
    if "قانون" in normalized_header:
        header_type = "law"
    elif "بخشنامه" in normalized_header:
        header_type = "circular"
    elif "دستورالعمل" in normalized_header or "آیین نامه" in normalized_header or "آیین‌نامه" in normalized_header:
        header_type = "directive"
    elif "مصوبه" in normalized_header:
        header_type = "regulatory_document"

    financial_terms = ("کارمزد", "نرخ", "تسهیلات", "حسابداری", "تراز آزمایشی", "ریال", "تومان", "صورت مالی")
    financial_hits = sum(term in normalized_body for term in financial_terms)
    if header_type:
        if financial_hits:
            detected_type, confidence, source = "financial_regulation", 0.82, "header_and_body"
        else:
            detected_type, confidence, source = header_type, 0.82, "document_header"
    elif hint_value:
        # Upload metadata is user-provided input, not proof of document type.
        detected_type, confidence, source = hint_value, 0.55, "upload_hint_requires_review"
    elif financial_hits >= 2:
        detected_type, confidence, source = "financial_document", 0.62, "body_heuristic"
    else:
        detected_type, confidence, source = "general_document", 0.35, "fallback"

    regulatory_types = {
        "law", "circular", "directive", "policy", "regulatory_document", "financial_regulation",
    }
    hint_conflict = bool(
        hint_value and header_type and hint_value != detected_type
        and not (hint_value in regulatory_types and detected_type in regulatory_types)
    )

    issuer, issuer_scope = _issuer_from_header(header_text)
    internal_markers = (
        "بخشنامه داخلی", "دستورالعمل داخلی", "رویه داخلی", "سیاست داخلی",
        "مصوبه داخلی", "ابلاغ داخلی", "آیین نامه داخلی", "آیین‌نامه داخلی",
    )
    if any(term in normalized_header for term in internal_markers):
        regulatory_scope, scope_source, scope_confidence = "internal", "explicit_header_marker", 0.90
    elif issuer_scope:
        regulatory_scope, scope_source, scope_confidence = issuer_scope, "issuing_authority_in_header", 0.90
    else:
        # Body terms such as «حاکمیتی» never prove the legal level or issuer.
        regulatory_scope, scope_source, scope_confidence = "unknown", "insufficient_header_evidence", 0.0

    is_regulatory = detected_type in regulatory_types
    review_required = is_regulatory or hint_conflict or confidence < 0.80 or regulatory_scope == "unknown"
    return {
        "document_type": detected_type,
        "confidence": confidence,
        "source": source,
        "upload_hint": hint_value or None,
        "hint_conflict": hint_conflict,
        "regulatory_scope": regulatory_scope,
        "authority_level": regulatory_scope,
        "scope_source": scope_source,
        "scope_confidence": scope_confidence,
        "review_required": review_required,
        "review_status": "pending" if review_required else "not_required",
        "issuer": issuer,
    }


def _first_labeled_date(text: str, labels: Iterable[str]) -> str | None:
    for label in labels:
        pattern = re.compile(
            rf"{re.escape(label)}\s*[:：]?\s*({_DATE_VALUE_PATTERN})",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            value = normalize_digits(match.group(1)).replace("٫", "/").replace("-", "/")
            # Invalid OCR dates (including invalid Jalali leap days) are never
            # promoted to an effective/issue/expiry date.
            if parse_regulatory_date(value) is not None:
                return value
    return None


def _invalid_labeled_date(text: str, labels: Iterable[str]) -> str | None:
    """Return the first invalid labeled date only when no valid date was found."""
    if _first_labeled_date(text, labels) is not None:
        return None
    for label in labels:
        pattern = re.compile(
            rf"{re.escape(label)}\s*[:：]?\s*({_DATE_VALUE_PATTERN})",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            value = normalize_digits(match.group(1)).replace("٫", "/").replace("-", "/")
            if parse_regulatory_date(value) is None:
                return value
    return None


def _header_document_number(text: str) -> str | None:
    """Read a number printed in the first few header lines, not a quoted reference."""
    for line in normalize_digits(text).splitlines()[:8]:
        candidate = line.strip().strip("()[]{}:؛،. ")
        candidate = re.sub(r"\s+", "", candidate)
        # A date printed at the top of a scan is not the document number.
        if re.fullmatch(_DATE_VALUE_PATTERN, candidate):
            continue
        if re.fullmatch(r"[0-9]{4,}(?:[/._-][0-9A-Za-z]{1,}){0,3}", candidate):
            return candidate
    return None


def _extract_metadata(text: str) -> dict[str, Any]:
    normalized = normalize_digits(text)
    header = _header_text(text)
    header_number = _header_document_number(text)
    issuer, _issuer_scope = _issuer_from_header(header)
    number_header = normalize_digits("\n".join(text.splitlines()[:12]))
    explicit_number = None
    number_pattern = re.compile(
        r"(?:شماره\s*(?:بخشنامه|دستورالعمل|نامه)|بخشنامه\s*شماره)\s*[:：]?\s*"
        r"([0-9][0-9A-Za-z]*(?:\s*[/._-]\s*[0-9A-Za-z]+){0,3})"
    )
    for match in number_pattern.finditer(number_header):
        prefix = number_header[max(0, match.start() - 100):match.start()]
        if re.search(r"(?:پیرو|عطف\s+به|با\s+استناد\s+به)", prefix[-100:]):
            continue
        explicit_number = match
        break
    issue_date = _first_labeled_date(normalized, ("تاریخ صدور", "تاریخ ابلاغ", "تاریخ نامه"))
    effective_date = _first_labeled_date(normalized, ("تاریخ اجرا", "تاریخ لازم الاجرا", "لازم الاجرا از", "از تاریخ"))
    expiry_date = _first_labeled_date(normalized, ("تاریخ انقضا", "تاریخ پایان اعتبار", "تا تاریخ"))
    date_review_candidates = []
    for field, labels in (
        ("issue_date", ("تاریخ صدور", "تاریخ ابلاغ", "تاریخ نامه")),
        ("effective_date", ("تاریخ اجرا", "تاریخ لازم الاجرا", "لازم الاجرا از", "از تاریخ")),
        ("expiry_date", ("تاریخ انقضا", "تاریخ پایان اعتبار", "تا تاریخ")),
    ):
        invalid_value = _invalid_labeled_date(normalized, labels)
        if invalid_value:
            date_review_candidates.append({
                "field": field,
                "raw_value": invalid_value,
                "status": "invalid_date",
                "review_status": "pending",
            })
    # A header number identifies this document. Numbers introduced by "پیرو"
    # or "عطف به" are references to other documents and must not replace it.
    explicit_number_value = (
        re.sub(r"\s+", "", explicit_number.group(1)).strip(" ./-")
        if explicit_number else None
    )
    number = header_number or explicit_number_value
    relation_patterns = (
        ("replaces", r"(?:جایگزین(?:\s+می\s+شود|\s+گردد)?|جایگزینِ)\s+(?:(?:بخشنامه|دستورالعمل)\s+)?(?:شماره\s*)?([0-9][0-9A-Za-z._/\-]{2,60})"),
        ("repeals", r"(?:لغو|ابطال|نسخ)\s+(?:(?:بخشنامه|دستورالعمل)\s+)?(?:شماره\s*)?([0-9][0-9A-Za-z._/\-]{2,60})"),
        ("repeals", r"(?:بخشنامه|دستورالعمل)\s+شماره\s*([0-9][0-9A-Za-z._/\-]{2,60}).{0,50}?(?:لغو|ابطال|نسخ)"),
        ("amends", r"(?:اصلاحیه|اصلاح)\s+(?:(?:بخشنامه|دستورالعمل)\s+)?(?:شماره\s*)?([0-9][0-9A-Za-z._/\-]{2,60})"),
        ("amends", r"(?:بخشنامه|دستورالعمل)\s+شماره\s*([0-9][0-9A-Za-z._/\-]{2,60}).{0,50}?(?:اصلاح|اصلاحیه)"),
        ("references", r"(?:پیرو|عطف\s+به|با\s+استناد\s+به)\s+(?:(?:بخشنامه|بخشنانه|بخشنامۀ|دستورالعمل|نامه)\s+)?(?:شماره\s*)?([0-9][0-9A-Za-z._/\-]{2,60})"),
    )
    relations: list[dict[str, str]] = []
    for relation_type, pattern in relation_patterns:
        for match in re.finditer(pattern, normalized):
            prefix = normalized[max(0, match.start() - 100):match.start()]
            # A reference introduced by "پیرو/عطف به" is not proof that the
            # cited instrument itself is being amended or repealed.
            if relation_type != "references" and re.search(r"(?:پیرو|عطف\s+به|با\s+استناد\s+به)", prefix):
                continue
            target = match.group(1).strip(" ./-")
            evidence = normalized[max(0, match.start() - 24):min(len(normalized), match.end() + 16)]
            relation_id = "relation_" + hashlib.sha256(
                f"{relation_type}:{target}:{evidence}".encode("utf-8")
            ).hexdigest()[:16]
            relation = {
                "relation_id": relation_id,
                "relation_type": relation_type,
                "target_reference_number": target,
                "evidence_text": evidence[:240],
                "review_status": "pending",
            }
            if relation not in relations:
                relations.append(relation)
            if len(relations) >= 50:
                break
    return {
        "issuer": issuer,
        "authority": issuer,
        "regulation_number": number,
        "reference_number": number,
        "circular_number": number if "بخشنامه" in header else None,
        "regulatory_scope": "unknown",
        "authority_level": "unknown",
        "scope_source": "pending_classification",
        "scope_confidence": 0.0,
        "amends_reference_number": next((
            relation["target_reference_number"] for relation in relations
            if relation["relation_type"] == "amends"
        ), None),
        "supersedes_reference_numbers": list(dict.fromkeys(
            relation["target_reference_number"] for relation in relations
            if relation["relation_type"] in {"replaces", "repeals"}
        ))[:20],
        "related_reference_numbers": list(dict.fromkeys(
            relation["target_reference_number"] for relation in relations
            if relation["relation_type"] == "references"
        ))[:20],
        "regulatory_relations": relations,
        "regulatory_relation_review_status": "pending" if relations else "none",
        "issue_date": issue_date,
        "effective_date": effective_date,
        "expiry_date": expiry_date,
        "date_calendar": (
            next(iter({"jalali" if value[:2] in {"13", "14"} else "gregorian"
                       for value in (issue_date, effective_date, expiry_date) if value}))
            if len({"jalali" if value[:2] in {"13", "14"} else "gregorian"
                    for value in (issue_date, effective_date, expiry_date) if value}) == 1
            else "mixed" if any((issue_date, effective_date, expiry_date)) else None
        ),
        "date_review_candidates": date_review_candidates,
    }


def extract_structured_document(
    source: Any,
    *,
    filename: str,
    document_type_hint: str | None = None,
    category_hint: str | None = None,
) -> dict[str, Any]:
    """Extract auditable metadata/tables without treating OCR numbers as approved facts."""
    text, text_truncated = _text_from_source(source)
    docling_tables = _iter_docling_tables(source)
    records: list[dict[str, Any]] = []
    for index, (item, matrix, cell_sources) in enumerate(docling_tables, start=1):
        caption = _plain(getattr(item, "caption", None)) or None
        record = _table_record(
            f"table_{index:04d}", matrix, page_numbers=_page_numbers(item),
            caption=caption, cell_sources=cell_sources,
        )
        if record:
            records.append(record)

    if not records:
        for index, matrix in enumerate(_markdown_tables(text), start=1):
            record = _table_record(f"table_{index:04d}", matrix)
            if record:
                records.append(record)

    metadata = _extract_metadata(text)
    classification = _classify(text, document_type_hint, header=_header_text(text))
    clauses = _extract_clauses(source, text, classification)
    metadata["regulatory_scope"] = classification.get("regulatory_scope", "unknown")
    metadata["authority_level"] = classification.get("authority_level", "unknown")
    metadata["scope_source"] = classification.get("scope_source")
    metadata["scope_confidence"] = classification.get("scope_confidence", 0.0)
    if category_hint:
        metadata["category_hint"] = str(category_hint)[:120]
    metadata["filename"] = filename[:255]
    return {
        "schema_version": SCHEMA_VERSION,
        "classification": classification,
        "metadata": metadata,
        "extracted_text": text,
        "extracted_text_truncated": text_truncated,
        "extracted_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tables": records[:MAX_TABLES],
        "clauses": clauses,
        "review": {
            "status": "pending" if records else "text_only",
            "revision": 0,
            "reviewed_by": None,
            "reviewed_at": None,
        },
    }
