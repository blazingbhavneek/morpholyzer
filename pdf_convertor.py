#!/usr/bin/env python3

import json
import sys
from pathlib import Path
from typing import Union

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def convert_pdf_to_markdown(
    pdf_path: Union[str, Path],
    output_path: Union[str, Path] = None,
    force_ocr: bool = False,
    dpi: int = 144,
) -> str:
    """
    Convert PDF to Markdown using docling.

    Args:
        pdf_path: Path to the PDF file
        output_path: Path to save the Markdown output (optional)
        force_ocr: Whether to force OCR processing
        dpi: DPI for OCR processing

    Returns:
        Markdown content as string
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = force_ocr
    pipeline_options.images_scale = 1.0

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    print(f"Converting PDF: {pdf_path}")
    result = converter.convert(pdf_path)

    markdown_content = result.document.export_to_markdown()

    if output_path:
        output_path = Path(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        print(f"Markdown saved to: {output_path}")

    return markdown_content


def convert_pdf_to_json(
    pdf_path: Union[str, Path], output_path: Union[str, Path] = None
) -> dict:
    """
    Convert PDF to JSON structure using docling.

    Args:
        pdf_path: Path to the PDF file
        output_path: Path to save the JSON output (optional)

    Returns:
        JSON document structure as dictionary
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pipeline_options = PdfPipelineOptions()

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    print(f"Converting PDF to JSON: {pdf_path}")
    result = converter.convert(pdf_path)

    json_content = result.document.export_to_dict()

    if output_path:
        output_path = Path(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(json_content, f, ensure_ascii=False, indent=2)
        print(f"JSON saved to: {output_path}")

    return json_content


def main():
    """Main function to demonstrate PDF conversion."""

    pdf_path = "ryuutu-j20240401.pdf"
    output_path = "output.md"

    try:
        markdown_content = convert_pdf_to_markdown(
            pdf_path=pdf_path, output_path=output_path
        )

        json_output = (
            Path(pdf_path).stem + ".json"
            if not output_path
            else str(Path(output_path).with_suffix(".json"))
        )
        convert_pdf_to_json(pdf_path, json_output)

        print("\nConversion completed successfully!")
        print(f"PDF: {pdf_path}")
        if output_path:
            print(f"Markdown: {output_path}")
        print(f"JSON: {json_output}")

        print("\nPreview of converted content (first 500 characters):")
        print("-" * 50)
        print(
            markdown_content[:500] + "..."
            if len(markdown_content) > 500
            else markdown_content
        )
        print("-" * 50)

    except Exception as e:
        print(f"Error converting PDF: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
