"""Convert a book (directory of PDFs) into DoclingDocuments.

Usage:
    python pdf_to_doc.py books/<book_dir> [out_root] [flags]

Flags:
    --no-formulas              Skip formula enrichment (CodeFormulaV2).
    --no-picture-description   Skip OpenAI captioning of pictures.
    --force                    Re-convert chapters that already have doc.json.

Runs by default:
    - Formula enrichment (CodeFormulaV2, local)
    - Picture image extraction + classification (DocumentFigureClassifier-v2.5)
    - Picture description via OpenAI gpt-5.4 (requires OPENAI_API_KEY)

Output layout (under `out_root`, default `out/`):
    <book_name>/
        book.json                    book-level manifest
        <chapter_stem>/
            doc.json                 full DoclingDocument (reloadable)
            doc.md                   markdown rendering with linked figures
            doc_artifacts/*.png      extracted figure crops
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PictureDescriptionVlmEngineOptions,
)
from docling.datamodel.vlm_engine_options import (
    ApiVlmEngineOptions,
    VlmEngineType,
)
from docling_core.types.doc import ImageRefMode


OPENAI_MODEL = "gpt-5.4"
MAX_COMPLETION_TOKENS = 500


def build_converter(
    enrich_formulas: bool,
    describe_pictures: bool,
) -> DocumentConverter:
    opts = PdfPipelineOptions()

    opts.do_formula_enrichment = enrich_formulas

    opts.generate_picture_images = True
    opts.images_scale = 2.0
    opts.do_picture_classification = True

    if describe_pictures:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY is required for picture description "
                "(set it in the environment or a .env file, or pass --no-picture-description)."
            )

        opts.enable_remote_services = True
        opts.do_picture_description = True
        opts.picture_description_options = (
            PictureDescriptionVlmEngineOptions.from_preset(
                "granite_vision",
                engine_options=ApiVlmEngineOptions(
                    runtime_type=VlmEngineType.API_OPENAI,
                    headers={"Authorization": f"Bearer {api_key}"},
                    params={
                        "model": OPENAI_MODEL,
                        "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    },
                    timeout=120,
                ),
            )
        )
        opts.picture_description_options.prompt = (
            "Describe this figure from a textbook in one concise sentence."
        )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
        }
    )


def convert_pdf(
    converter: DocumentConverter,
    pdf_path: Path,
    chapter_dir: Path,
) -> dict:
    chapter_dir.mkdir(parents=True, exist_ok=True)
    json_path = chapter_dir / "doc.json"
    md_path = chapter_dir / "doc.md"

    result = converter.convert(str(pdf_path))
    doc = result.document

    json_path.write_text(
        json.dumps(doc.export_to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    doc.save_as_markdown(md_path, image_mode=ImageRefMode.REFERENCED)

    return {
        "id": pdf_path.stem,
        "source_pdf": str(pdf_path),
        "pages": len(doc.pages),
        "texts": len(doc.texts),
        "tables": len(doc.tables),
        "pictures": len(doc.pictures),
    }


def process_book(
    book_dir: Path,
    out_root: Path,
    enrich_formulas: bool,
    describe_pictures: bool,
    force: bool,
) -> Path:
    pdfs = sorted(book_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {book_dir}")

    book_out = (out_root / book_dir.name).resolve()
    book_out.mkdir(parents=True, exist_ok=True)

    print(f"book:            {book_dir.name}")
    print(f"chapters found:  {len(pdfs)}")
    print(f"output root:     {book_out}")
    print(f"formula enrich:  {enrich_formulas}")
    print(f"describe pics:   {describe_pictures} "
          f"({OPENAI_MODEL if describe_pictures else '-'})")
    print()

    converter = build_converter(enrich_formulas, describe_pictures)

    chapters: list[dict] = []
    for i, pdf in enumerate(pdfs, start=1):
        chapter_dir = book_out / pdf.stem
        doc_json = chapter_dir / "doc.json"

        prefix = f"[{i}/{len(pdfs)}] {pdf.stem}"
        if doc_json.exists() and not force:
            print(f"{prefix}  SKIP (cached: {doc_json.relative_to(book_out)})")
            chapters.append({
                "id": pdf.stem,
                "source_pdf": str(pdf),
                "status": "cached",
            })
            continue

        print(f"{prefix}  converting...", flush=True)
        t0 = time.time()
        info = convert_pdf(converter, pdf, chapter_dir)
        elapsed = time.time() - t0
        info["status"] = "converted"
        info["elapsed_s"] = round(elapsed, 2)
        chapters.append(info)
        print(
            f"{prefix}  done in {elapsed:.1f}s  "
            f"(pages={info['pages']}, pictures={info['pictures']})"
        )

    manifest = {
        "book_id": book_dir.name,
        "book_dir": str(book_dir.resolve()),
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "settings": {
            "formula_enrichment": enrich_formulas,
            "picture_description": describe_pictures,
            "picture_description_model": OPENAI_MODEL if describe_pictures else None,
        },
        "chapters": chapters,
    }

    manifest_path = book_out / "book.json"
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)

    print()
    print(f"wrote manifest:  {manifest_path}")
    return book_out


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Book directory -> DoclingDocuments")
    parser.add_argument(
        "book_dir",
        type=Path,
        help="Path to a book directory containing one or more PDFs",
    )
    parser.add_argument(
        "out_root",
        type=Path,
        nargs="?",
        default=Path("out"),
        help="Root output directory (default: ./out). Book outputs go under <out_root>/<book_dir_name>/.",
    )
    parser.add_argument(
        "--no-formulas",
        action="store_true",
        help="Disable formula enrichment (leaves 'formula-not-decoded' placeholders)",
    )
    parser.add_argument(
        "--no-picture-description",
        action="store_true",
        help=f"Disable picture captioning via OpenAI {OPENAI_MODEL}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-convert chapters even if doc.json already exists",
    )
    args = parser.parse_args()

    book_dir = args.book_dir.resolve()
    if not book_dir.is_dir():
        raise SystemExit(f"Book directory not found: {book_dir}")

    process_book(
        book_dir=book_dir,
        out_root=args.out_root.resolve(),
        enrich_formulas=not args.no_formulas,
        describe_pictures=not args.no_picture_description,
        force=args.force,
    )


if __name__ == "__main__":
    main()
