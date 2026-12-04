from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    OcrMode,
    PdfPipelineOptions,
    RapidOcrOptions,
    TableStructureOptions,
)
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)

logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

OCR_LANGUAGE_BY_DIRECTION = {
    "rtl": "iso:fa",
    "ltr": "iso:en",
}

DEFAULT_OCR_DIRECTION = os.getenv(
    "OCR_DEFAULT_DIRECTION",
    "rtl",
).strip().lower()

# Persian/Arabic-script pages are OCRed in full by default. This is deliberate:
# a PDF text layer can contain valid Persian Unicode characters in the wrong
# order or with incorrect glyph mappings, which Docling cannot always detect.
# Set this to false only for a measured performance/quality trade-off.
OCR_PERSIAN_FULL_PAGE_OCR = os.getenv(
    "OCR_PERSIAN_FULL_PAGE_OCR",
    "true",
).strip().lower() in {"1", "true", "yes", "on"}

TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD",
    "tesseract",
)

TESSDATA_DIR = (
    os.getenv("OCR_TESSDATA_DIR")
    or os.getenv("TESSDATA_PREFIX")
    or "/opt/tessdata-best"
)

OSD_MIN_CONFIDENCE = float(
    os.getenv("OCR_OSD_MIN_CONFIDENCE", "1.0")
)

IMAGE_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".bmp": "BMP",
    ".webp": "WEBP",
    ".gif": "GIF",
}

# The page map is consumed by Docling's reading-order predictor while one
# document range is being converted. ContextVar avoids cross-task leakage.
_PAGE_DIRECTION_CONTEXT: ContextVar[dict[int, str] | None] = ContextVar(
    "docling_page_directions",
    default=None,
)

_RTL_PATCH_LOCK = threading.Lock()


# ============================================================
# Script Detection
# ============================================================


def _detect_direction_from_text(text: str) -> str | None:
    """Detect the dominant writing direction using Unicode bidi properties.

    RTL remains the selected route for Persian/English mixed pages when there
    is a meaningful amount of Arabic-script text. A short page can still be
    classified when it contains enough letters in one direction.
    """
    rtl_count = 0
    ltr_count = 0

    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        direction = unicodedata.bidirectional(char)
        if direction in ("R", "AL"):
            rtl_count += 1
        elif direction == "L":
            ltr_count += 1

    total = rtl_count + ltr_count
    if total == 0:
        return None

    # Avoid sending a mostly numeric or nearly empty page to the wrong OCR
    # language based on one or two characters.
    if total < 12:
        if rtl_count >= 4 and rtl_count > ltr_count:
            return "rtl"
        if ltr_count >= 4 and ltr_count > rtl_count:
            return "ltr"
        return None

    rtl_ratio = rtl_count / total

    # Persian/Arabic-dominant and meaningfully mixed pages use Persian OCR.
    if rtl_count >= 8 and rtl_ratio >= 0.08:
        return "rtl"

    if ltr_count >= 12 and rtl_ratio < 0.08:
        return "ltr"

    if rtl_count > ltr_count and rtl_count >= 8:
        return "rtl"

    if ltr_count > rtl_count and ltr_count >= 12:
        return "ltr"

    return None


def _default_direction() -> str:
    """Return the configured fallback direction."""
    if DEFAULT_OCR_DIRECTION in OCR_LANGUAGE_BY_DIRECTION:
        return DEFAULT_OCR_DIRECTION

    logger.warning(
        "Invalid OCR_DEFAULT_DIRECTION=%s; using rtl.",
        DEFAULT_OCR_DIRECTION,
    )
    return "rtl"


def _detect_direction_with_osd(image_path: str | Path) -> str | None:
    """Use Tesseract OSD for script detection; RapidOCR performs recognition."""
    executable = shutil.which(TESSERACT_CMD)
    if executable is None and Path(TESSERACT_CMD).is_file():
        executable = TESSERACT_CMD

    if executable is None:
        logger.warning("Tesseract executable not found: %s", TESSERACT_CMD)
        return None

    command = [executable, str(image_path), "stdout"]
    if TESSDATA_DIR and Path(TESSDATA_DIR).is_dir():
        command.extend(["--tessdata-dir", TESSDATA_DIR])
    command.extend(["-l", "osd", "--psm", "0"])

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Tesseract OSD failed: %s", exc)
        return None

    output = f"{result.stdout}\n{result.stderr}"
    script_match = re.search(r"(?im)^\s*Script:\s*([A-Za-z]+)", output)
    confidence_match = re.search(
        r"(?im)^\s*Script confidence:\s*([\d.]+)",
        output,
    )
    if not script_match or not confidence_match:
        return None

    try:
        confidence = float(confidence_match.group(1))
    except ValueError:
        return None

    if confidence < OSD_MIN_CONFIDENCE:
        return None

    script = script_match.group(1).lower()
    if script == "arabic":
        return "rtl"
    if script in ("latin", "fraktur"):
        return "ltr"
    return None


def _resolve_unknown_directions(
    detected: list[tuple[str | None, str]],
) -> list[tuple[str, str]]:
    """Resolve ambiguous pages from the nearest known page or configured default."""
    known_pages = [
        (index, direction)
        for index, (direction, _) in enumerate(detected)
        if direction is not None
    ]

    resolved: list[tuple[str, str]] = []
    for index, (direction, source) in enumerate(detected):
        if direction is not None:
            resolved.append((direction, source))
            continue

        if known_pages:
            nearest_index, direction = min(
                known_pages,
                key=lambda item: abs(item[0] - index),
            )
            source = f"nearest_page_{nearest_index + 1}"
        else:
            direction = _default_direction()
            source = "configured_default"
            logger.warning(
                "Page direction is unknown; using configured default: %s",
                direction,
            )

        resolved.append((direction, source))

    return resolved


# ============================================================
# Tesseract OSD Helpers
# ============================================================


def _run_osd_on_pil_image(image: Any) -> str | None:
    """Run OSD on a PIL image without retaining temporary files."""
    image_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temporary:
            image_path = temporary.name
        image.save(image_path, format="PNG")
        return _detect_direction_with_osd(image_path)
    finally:
        if image_path:
            try:
                os.unlink(image_path)
            except FileNotFoundError:
                pass


def _render_pdf_page_for_osd(page: Any) -> str:
    """Render a PDF page temporarily for script detection."""
    bitmap = None
    image = None
    image_path: str | None = None
    try:
        bitmap = page.render(scale=1.0)
        image = bitmap.to_pil()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temporary:
            image_path = temporary.name
        image.save(image_path, format="PNG")
        return image_path
    except Exception:
        if image_path:
            try:
                os.unlink(image_path)
            except FileNotFoundError:
                pass
        raise
    finally:
        if image is not None:
            image.close()
        if bitmap is not None:
            close_bitmap = getattr(bitmap, "close", None)
            if callable(close_bitmap):
                close_bitmap()


def _get_pdf_page_text(page: Any) -> str:
    """Extract native PDF text for lightweight direction detection only."""
    text_page = page.get_textpage()
    try:
        return text_page.get_text_bounded()
    finally:
        text_page.close()


# ============================================================
# PDF Page Analysis
# ============================================================


def _detect_pdf_page_directions(
    pdf_path: str | Path,
) -> list[tuple[str, str]]:
    """Detect direction per page; do not treat native text as final extraction.

    Every resolved RTL page is sent to Docling in FULL_PAGE OCR mode by default.
    The native PDF text is used here only for direction classification.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "pypdfium2 is required for PDF page analysis. "
            "Install it using: uv add pypdfium2"
        ) from exc

    pdf = pdfium.PdfDocument(str(pdf_path))
    detected: list[tuple[str | None, str]] = []

    try:
        page_count = len(pdf)
        if page_count == 0:
            raise ValueError("PDF contains no pages.")

        for page_index in range(page_count):
            page_no = page_index + 1
            page = pdf[page_index]
            direction = None
            source = "unknown"

            try:
                try:
                    page_text = _get_pdf_page_text(page)
                    direction = _detect_direction_from_text(page_text)
                    if direction:
                        source = "pdf_text_direction_only"
                except Exception:
                    logger.debug(
                        "Native text direction detection failed for page %d.",
                        page_no,
                        exc_info=True,
                    )

                # OSD is only a fallback for direction. It does not decide
                # whether native PDF text is trustworthy for extraction.
                if direction is None:
                    image_path = None
                    try:
                        image_path = _render_pdf_page_for_osd(page)
                        direction = _detect_direction_with_osd(image_path)
                        if direction:
                            source = "tesseract_osd"
                    except Exception:
                        logger.debug(
                            "OSD direction detection failed for page %d.",
                            page_no,
                            exc_info=True,
                        )
                    finally:
                        if image_path:
                            try:
                                os.unlink(image_path)
                            except FileNotFoundError:
                                pass
            finally:
                close_page = getattr(page, "close", None)
                if callable(close_page):
                    close_page()

            detected.append((direction, source))

    finally:
        pdf.close()

    resolved = _resolve_unknown_directions(detected)
    for page_no, (direction, source) in enumerate(resolved, start=1):
        full_page_ocr = (
            direction == "rtl" and OCR_PERSIAN_FULL_PAGE_OCR
        )
        logger.info(
            "PDF page direction: page=%d direction=%s language=%s "
            "direction_source=%s extraction_ocr_mode=%s",
            page_no,
            direction,
            OCR_LANGUAGE_BY_DIRECTION[direction],
            source,
            "full_page" if full_page_ocr else "default",
        )

    return resolved


# ============================================================
# Image Validation and Multi-frame Analysis
# ============================================================


def _validate_image_file(image_path: str | Path, filename: str) -> int:
    """Validate actual image format and return frame/page count."""
    from PIL import Image

    suffix = Path(filename).suffix.lower()
    expected_format = IMAGE_FORMATS.get(suffix)
    if expected_format is None:
        raise ValueError(f"Unsupported image extension: {suffix}")

    with Image.open(image_path) as image:
        actual_format = image.format
        frame_count = getattr(image, "n_frames", 1)
        if actual_format != expected_format:
            raise ValueError(
                "Image extension/content mismatch: "
                f"extension={suffix}, actual={actual_format}"
            )
        image.verify()

    if frame_count < 1:
        raise ValueError("Image contains no frames.")
    return frame_count


def _detect_image_page_directions(
    image_path: str | Path,
    frame_count: int,
) -> list[tuple[str, str]]:
    """Detect RTL/LTR separately for each image frame."""
    from PIL import Image, ImageOps

    detected: list[tuple[str | None, str]] = []
    with Image.open(image_path) as source:
        for frame_index in range(frame_count):
            frame = None
            oriented = None
            try:
                source.seek(frame_index)
                frame = source.copy()
                oriented = ImageOps.exif_transpose(frame)
                direction = _run_osd_on_pil_image(oriented)
                detected.append(
                    (direction, "tesseract_osd" if direction else "unknown")
                )
            except Exception:
                logger.debug(
                    "Image frame direction detection failed: frame=%d",
                    frame_index + 1,
                    exc_info=True,
                )
                detected.append((None, "unknown"))
            finally:
                if oriented is not None and oriented is not frame:
                    oriented.close()
                if frame is not None:
                    frame.close()

    resolved = _resolve_unknown_directions(detected)
    for frame_no, (direction, source_name) in enumerate(resolved, start=1):
        full_page_ocr = (
            direction == "rtl" and OCR_PERSIAN_FULL_PAGE_OCR
        )
        logger.info(
            "Image OCR route: frame=%d direction=%s language=%s "
            "source=%s mode=%s",
            frame_no,
            direction,
            OCR_LANGUAGE_BY_DIRECTION[direction],
            source_name,
            "full_page" if full_page_ocr else "default",
        )
    return resolved


# ============================================================
# Page Range Grouping
# ============================================================


def _group_page_ranges(
    page_directions: list[tuple[str, str]],
) -> list[tuple[int, int, str]]:
    """Group consecutive pages using the same OCR recognizer/language."""
    if not page_directions:
        return []

    groups: list[tuple[int, int, str]] = []
    start_page = 1
    current_direction = page_directions[0][0]

    for page_no, (direction, _) in enumerate(page_directions[1:], start=2):
        if direction != current_direction:
            groups.append((start_page, page_no - 1, current_direction))
            start_page = page_no
            current_direction = direction

    groups.append((start_page, len(page_directions), current_direction))
    return groups


# ============================================================
# RTL Reading Order
# ============================================================


def _mirror_element_x(element: Any, page_directions: dict[int, str]) -> Any:
    """Mirror X coordinates temporarily for RTL reading-order logic."""
    page_no = getattr(element, "page_no", None)
    if page_directions.get(page_no) != "rtl":
        return element

    page_size = getattr(element, "page_size", None)
    if page_size is None:
        return element

    left = getattr(element, "l", None)
    right = getattr(element, "r", None)
    if left is None or right is None:
        return element

    width = page_size.width
    return element.model_copy(
        update={
            "l": width - right,
            "r": width - left,
        }
    )


def _mirror_elements(elements: Any, page_directions: dict[int, str]) -> list[Any]:
    return [
        _mirror_element_x(element, page_directions)
        for element in elements
    ]


def _install_rtl_reading_order_patch() -> None:
    """Install an RTL-aware wrapper around Docling's internal predictor.

    This integration uses an internal Docling API. Keep Docling pinned and run
    regression tests before upgrading it.
    """
    with _RTL_PATCH_LOCK:
        try:
            module = importlib.import_module(
                "docling.models.postprocessing.reading_order_rb"
            )
            predictor_class = module.ReadingOrderPredictor
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "RTL reading-order support requires "
                "docling.models.postprocessing.reading_order_rb "
                "with ReadingOrderPredictor."
            ) from exc

        original_predict = predictor_class.predict_reading_order
        if getattr(original_predict, "_rag_rtl_aware", False):
            return

        original_captions = getattr(predictor_class, "predict_to_captions", None)
        original_merges = getattr(predictor_class, "predict_merges", None)
        if not callable(original_captions) or not callable(original_merges):
            raise RuntimeError(
                "Unsupported Docling ReadingOrderPredictor API. "
                "Required methods: predict_to_captions, predict_merges."
            )

        @wraps(original_predict)
        def predict_reading_order_rtl(
            self: Any,
            page_elements: Any,
            page_separators: Any = None,
        ) -> Any:
            page_directions = _PAGE_DIRECTION_CONTEXT.get() or {}
            rtl_pages = {
                page_no
                for page_no, direction in page_directions.items()
                if direction == "rtl"
            }
            if not rtl_pages:
                return original_predict(self, page_elements, page_separators)

            transformed_elements = _mirror_elements(
                page_elements,
                page_directions,
            )
            transformed_separators = None
            if page_separators is not None:
                transformed_separators = _mirror_elements(
                    page_separators,
                    page_directions,
                )

            original_by_key = {
                (element.page_no, element.cid): element
                for element in page_elements
            }
            transformed_order = original_predict(
                self,
                transformed_elements,
                transformed_separators,
            )

            ordered_original = []
            for element in transformed_order:
                key = (element.page_no, element.cid)
                original = original_by_key.get(key)
                if original is None:
                    raise RuntimeError(
                        "Could not restore original Docling element "
                        "after RTL reading-order calculation."
                    )
                ordered_original.append(original)
            return ordered_original

        predict_reading_order_rtl._rag_rtl_aware = True
        predictor_class.predict_reading_order = predict_reading_order_rtl

        def wrap_geometry_method(original_method: Any) -> Any:
            if getattr(original_method, "_rag_rtl_aware", False):
                return original_method

            @wraps(original_method)
            def wrapped(
                self: Any,
                sorted_elements: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                page_directions = _PAGE_DIRECTION_CONTEXT.get() or {}
                if not page_directions:
                    return original_method(
                        self,
                        sorted_elements,
                        *args,
                        **kwargs,
                    )
                transformed_elements = _mirror_elements(
                    sorted_elements,
                    page_directions,
                )
                return original_method(
                    self,
                    transformed_elements,
                    *args,
                    **kwargs,
                )

            wrapped._rag_rtl_aware = True
            return wrapped

        predictor_class.predict_to_captions = wrap_geometry_method(
            original_captions
        )
        predictor_class.predict_merges = wrap_geometry_method(original_merges)

        logger.info("RTL-aware Docling reading-order patch installed.")


# ============================================================
# RTL Table Column Order
# ============================================================


def _apply_rtl_table_column_order(
    document: Any,
    page_directions: dict[int, str],
) -> int:
    """Reverse logical column indexes only for clearly RTL horizontal tables.

    Cell text, bbox, row positions, row/column spans and references are kept.
    """
    corrected_tables = 0

    for table in document.tables:
        provenance = getattr(table, "prov", None) or []
        table_pages = {
            item.page_no
            for item in provenance
            if getattr(item, "page_no", None) is not None
        }
        if not table_pages:
            continue

        directions = {
            page_directions.get(page_no)
            for page_no in table_pages
        }
        if directions != {"rtl"}:
            continue

        data = table.data
        orientation = getattr(
            getattr(data, "orientation", None),
            "value",
            getattr(data, "orientation", None),
        )
        if orientation != "rot_0":
            logger.debug(
                "Skipping rotated RTL table: table=%s orientation=%s",
                getattr(table, "self_ref", "-"),
                orientation,
            )
            continue

        num_cols = data.num_cols
        cells = list(data.table_cells)
        if num_cols <= 1 or not cells:
            continue

        header_text = "\n".join(
            str(cell.text)
            for cell in cells
            if (
                getattr(cell, "column_header", False)
                or getattr(cell, "row_header", False)
            )
        )
        table_text = "\n".join(
            str(cell.text)
            for cell in cells
            if getattr(cell, "text", None)
        )
        table_direction = (
            _detect_direction_from_text(header_text)
            if header_text
            else None
        )
        if table_direction is None:
            table_direction = _detect_direction_from_text(table_text)
        if table_direction != "rtl":
            logger.debug(
                "Skipping table with unknown/non-RTL direction: %s",
                getattr(table, "self_ref", "-"),
            )
            continue

        updated_cells = []
        valid_table = True
        for cell in cells:
            old_start = cell.start_col_offset_idx
            old_end = cell.end_col_offset_idx
            # end_col_offset_idx is an exclusive boundary.
            if not (
                isinstance(old_start, int)
                and isinstance(old_end, int)
                and 0 <= old_start < old_end <= num_cols
            ):
                valid_table = False
                break

            updated_cells.append(
                cell.model_copy(
                    update={
                        "start_col_offset_idx": num_cols - old_end,
                        "end_col_offset_idx": num_cols - old_start,
                    }
                )
            )

        if not valid_table:
            logger.warning(
                "Skipping RTL table with invalid cell offsets: %s",
                getattr(table, "self_ref", "-"),
            )
            continue

        updated_cells.sort(
            key=lambda cell: (
                cell.start_row_offset_idx,
                cell.start_col_offset_idx,
            )
        )
        table.data.table_cells = updated_cells
        corrected_tables += 1

        logger.info(
            "RTL table columns corrected: table=%s pages=%s columns=%d",
            getattr(table, "self_ref", "-"),
            sorted(table_pages),
            num_cols,
        )

    return corrected_tables


# ============================================================
# Converter Factory
# ============================================================


@lru_cache(maxsize=2)
def build_converter(direction: str) -> DocumentConverter:
    """Build one shared converter per OCR language/direction.

    Persian/Arabic-script pages use FULL_PAGE OCR by default so Docling does
    not trust a semantically corrupted but Unicode-valid PDF text layer.
    LTR pages retain the normal PDF-aware OCR behavior.
    """
    if direction not in OCR_LANGUAGE_BY_DIRECTION:
        raise ValueError(f"Unsupported OCR direction: {direction}")

    full_page_ocr = (
        direction == "rtl" and OCR_PERSIAN_FULL_PAGE_OCR
    )
    ocr_mode = OcrMode.FULL_PAGE if full_page_ocr else OcrMode.DEFAULT

    logger.info(
        "Building Docling converter: direction=%s language=%s "
        "ocr_mode=%s replace_broken_text_layer=true",
        direction,
        OCR_LANGUAGE_BY_DIRECTION[direction],
        getattr(ocr_mode, "value", str(ocr_mode)),
    )

    ocr_options = RapidOcrOptions(
        mode=ocr_mode,
        lang=[OCR_LANGUAGE_BY_DIRECTION[direction]],
        backend="onnxruntime",
        replace_broken_text_layer=True,
        scale=3.0,
        detect_orientation=True,
    )

    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=ocr_options,
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            do_cell_matching=True,
            mode="accurate",
        ),
        generate_picture_images=True,
        use_embedded_picture_images=True,
        images_scale=1.0,
        generate_page_images=False,
    )

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
            ),
            InputFormat.IMAGE: ImageFormatOption(
                pipeline_options=pipeline_options,
            ),
        },
    )


# ============================================================
# Conversion and Validation
# ============================================================


def _get_successful_document(result: Any, context: str) -> Any:
    """Accept only fully successful conversions; reject partial conversions."""
    status = getattr(result, "status", None)
    status_name = getattr(
        status,
        "name",
        str(status).rsplit(".", 1)[-1],
    ).upper()

    if status_name != "SUCCESS":
        errors = getattr(result, "errors", None)
        raise RuntimeError(
            "Docling conversion was not fully successful: "
            f"context={context}, status={status_name}, errors={errors}"
        )

    document = getattr(result, "document", None)
    if document is None:
        raise RuntimeError(f"Docling returned no document: {context}")
    return document


def _assert_document_pages(
    document: Any,
    expected_pages: set[int],
    context: str,
) -> None:
    """Ensure all requested pages exist in the converted document."""
    actual_pages = {int(page_no) for page_no in document.pages.keys()}
    if actual_pages != expected_pages:
        raise RuntimeError(
            f"Incomplete document pages ({context}): "
            f"expected={sorted(expected_pages)}, actual={sorted(actual_pages)}"
        )


def _merge_documents(documents: list[Any]) -> Any:
    """Merge consecutive page-range documents into one document."""
    if not documents:
        raise RuntimeError("No Docling documents were produced.")
    if len(documents) == 1:
        return documents[0]

    document_class = type(documents[0])
    concatenate = getattr(document_class, "concatenate", None)
    if not callable(concatenate):
        raise RuntimeError(
            "Installed docling-core does not provide DoclingDocument.concatenate."
        )

    original_origin = getattr(documents[0], "origin", None)
    document = concatenate(documents)
    if original_origin is not None:
        document.origin = original_origin
    return document


# ============================================================
# Processor
# ============================================================


class DoclingDocumentProcessor:
    """Process PDF documents and standalone/multi-frame images.

    Public API remains backward-compatible:
        extract_document(content, filename) -> DoclingDocument
        extract_text(content, filename) -> Markdown string
    """

    def __init__(self) -> None:
        _install_rtl_reading_order_patch()

    def _convert_page_ranges(
        self,
        input_path: str,
        page_directions: list[tuple[str, str]],
        context_name: str,
    ) -> Any:
        """Convert consecutive page ranges with their selected OCR language."""
        page_direction_map = {
            page_no: direction
            for page_no, (direction, _) in enumerate(
                page_directions,
                start=1,
            )
        }
        page_ranges = _group_page_ranges(page_directions)
        converted_documents = []

        for first_page, last_page, direction in page_ranges:
            converter = build_converter(direction)
            range_directions = {
                page_no: page_direction_map[page_no]
                for page_no in range(first_page, last_page + 1)
            }
            context_token = _PAGE_DIRECTION_CONTEXT.set(range_directions)

            full_page_ocr = (
                direction == "rtl" and OCR_PERSIAN_FULL_PAGE_OCR
            )
            logger.info(
                "%s OCR execution: pages=%d-%d direction=%s language=%s mode=%s",
                context_name,
                first_page,
                last_page,
                direction,
                OCR_LANGUAGE_BY_DIRECTION[direction],
                "full_page" if full_page_ocr else "default",
            )

            try:
                result = converter.convert(
                    input_path,
                    page_range=(first_page, last_page),
                )
            finally:
                _PAGE_DIRECTION_CONTEXT.reset(context_token)

            document = _get_successful_document(
                result,
                f"{context_name}: pages {first_page}-{last_page}",
            )
            _assert_document_pages(
                document,
                set(range(first_page, last_page + 1)),
                f"{context_name}: pages {first_page}-{last_page}",
            )
            converted_documents.append(document)

        document = _merge_documents(converted_documents)
        expected_pages = set(range(1, len(page_directions) + 1))
        _assert_document_pages(document, expected_pages, context_name)

        corrected_tables = _apply_rtl_table_column_order(
            document,
            page_direction_map,
        )

        logger.info(
            "%s processing completed: pages=%d rtl=%d ltr=%d ranges=%d "
            "corrected_tables=%d full_page_ocr_pages=%d",
            context_name,
            len(page_directions),
            sum(direction == "rtl" for direction in page_direction_map.values()),
            sum(direction == "ltr" for direction in page_direction_map.values()),
            len(page_ranges),
            corrected_tables,
            (
                sum(direction == "rtl" for direction in page_direction_map.values())
                if OCR_PERSIAN_FULL_PAGE_OCR
                else 0
            ),
        )
        return document

    def _extract_pdf_document(self, pdf_path: str) -> Any:
        page_directions = _detect_pdf_page_directions(pdf_path)
        return self._convert_page_ranges(
            input_path=pdf_path,
            page_directions=page_directions,
            context_name="PDF",
        )

    def _extract_image_document(
        self,
        image_path: str,
        filename: str,
    ) -> Any:
        frame_count = _validate_image_file(image_path, filename)
        page_directions = _detect_image_page_directions(
            image_path,
            frame_count,
        )
        return self._convert_page_ranges(
            input_path=image_path,
            page_directions=page_directions,
            context_name="IMAGE",
        )

    def extract_document(self, content: bytes, filename: str) -> Any:
        """Detect input format and return a DoclingDocument."""
        if not content:
            raise ValueError("Uploaded document is empty.")

        suffix = Path(filename).suffix.lower()
        is_pdf = suffix == ".pdf"
        is_image = suffix in IMAGE_FORMATS
        if not is_pdf and not is_image:
            raise ValueError(f"Unsupported document format: {suffix}")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(content)
            temporary_path = temporary.name

        try:
            if is_pdf:
                return self._extract_pdf_document(temporary_path)
            return self._extract_image_document(temporary_path, filename)
        finally:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass

    def extract_text(self, content: bytes, filename: str) -> str:
        """Backward-compatible Markdown export including picture OCR text."""
        document = self.extract_document(content, filename)
        export_method = document.export_to_markdown

        try:
            parameters = inspect.signature(export_method).parameters
        except (TypeError, ValueError):
            parameters = {}

        if "traverse_pictures" not in parameters:
            raise RuntimeError(
                "Installed docling-core does not support "
                "export_to_markdown(traverse_pictures=True). "
                "Check the pinned docling-core version."
            )

        return export_method(traverse_pictures=True)
