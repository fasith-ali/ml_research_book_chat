# ml_research_book_chat

Tiny pipeline that will eventually turn an ML/research PDF book into a graph of
its contents. Step 1: per-book PDF -> `DoclingDocument` with formula + picture
enrichment.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put your OpenAI key in a `.env` file at the repo root:

```text
OPENAI_API_KEY=sk-...
```

First run downloads docling layout/OCR models plus `CodeFormulaV2` and
`DocumentFigureClassifier-v2.5` into `~/.cache/huggingface/` (a few hundred MB
total).

## Input layout

A **book** is a directory of one or more PDFs (typically one per chapter):

```text
books/
├── keph1dd/
│   ├── keph101.pdf
│   ├── keph102.pdf
│   └── ...
└── another_book/
    └── book.pdf
```

## Run

```bash
python pdf_to_doc.py books/keph1dd
```

Produces:

```text
out/
└── keph1dd/
    ├── book.json              manifest (chapters + settings + timestamps)
    └── keph101/
        ├── doc.json           full DoclingDocument (reloadable)
        ├── doc.md             markdown with linked figures
        └── doc_artifacts/*.png
```

Each chapter is cached by the presence of `doc.json`. Re-running the command
skips already-converted chapters unless you pass `--force`.

## What runs

- **Formula enrichment** (`CodeFormulaV2`, local) - fills each formula item's
  `text` with LaTeX.
- **Picture image extraction** - crops each figure at 2x resolution.
- **Picture classification** (`DocumentFigureClassifier-v2.5`, local) - tags
  each picture (bar chart, flow diagram, logo, etc.) into its `annotations`.
- **Picture description** - captions each picture via OpenAI `gpt-5.4` and
  stores the caption in the picture's `annotations`.

## Flags

- `--no-formulas` - skip formula enrichment.
- `--no-picture-description` - skip OpenAI captioning (runs fully offline;
  classification still happens locally).
- `--force` - re-convert chapters that already have `doc.json`.

## Next step

Walk `doc.json` files under `out/<book>/*/doc.json` to build a structural
graph (book -> chapter -> section -> figure/table/text) with `networkx`, then
layer concept/knowledge-graph edges on top.
