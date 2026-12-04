from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
   # RapidOcrOptions,
   TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import PdfFormatOption


class DoclingDocumentProcessor:
    """Convert uploaded bytes with Docling and retain its structured document."""

    def __init__(self) -> None:
        from docling.document_converter import DocumentConverter
        #  ocr_options=RapidOcrOptions(
        #          mode="full_page",
        #          lang=["iso:fa"],
        #          backend="onnxruntime",
        #          replace_broken_text_layer=True,
        #          scale=2.0,
        #           ),
        ocr_options=TesseractCliOcrOptions(
                   lang=["fas", "eng"],
                   force_full_page_ocr=True,
                   replace_broken_text_layer=True,
                   path="/opt/tessdata-best", 
   scale=4,
    psm=3,
    )
        pipeline_options = PdfPipelineOptions(
           do_ocr=True, ocr_options=ocr_options ,  # scale up for better OCR accuracy
               do_table_structure=True,
    table_structure_options=TableStructureOptions(
        do_cell_matching=True,
        mode="accurate",
    ),

        )
        
        
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                )
            }
        )

    def extract_document(self, content: bytes, filename: str) -> Any:
        """Return DoclingDocument so chunking can preserve section and page data."""
        suffix = Path(filename).suffix or ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(content)
            temporary_path = temporary.name
        try:
            result = self._converter.convert(temporary_path)
            return result.document
        finally:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass

    def extract_text(self, content: bytes, filename: str) -> str:
        """Backward-compatible Markdown export for existing callers."""
        document = self.extract_document(content, filename)
        return document.export_to_markdown()
