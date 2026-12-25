"""Read one PDF file, or a picture of a page, with Docling: turn it into the folder of a source.

    <python of Docling> -I with_docling.py FILE FOLDER --id N
        [--pages A-B] [--chunk 50] [--models DIR] [--formulas]

FOLDER gets two files. `blocks.jsonl` holds the text as blocks in reading order, one JSON object a
line. `card.json` says what the source is. It is written last, so a folder with a card is a complete
source.

While the reading goes on, `progress.json` says how far it is. After a stop, the same command goes
on from there.

A picture becomes a PDF file with one page first, or with one for each picture that it holds. This
file, `pages.pdf`, stays in FOLDER, so that passages can be shown as they are printed.

The pages go to Docling in chunks. A paragraph that runs over the end of a page stays whole only
when both pages are in the same chunk, so a large chunk keeps more paragraphs whole.

Everything runs on this computer. Nothing is downloaded, so Docling's model files must be in the
folder of `--models`.

A file with no text on most of its pages is a scan. On a Mac its text is recognised by macOS, with
`scan.js`, elsewhere by RapidOCR. Formulas come out wrong there, so those that stand alone get no
text, unless `--formulas` reads them.

Docling lives in an environment of its own. So this file imports only the standard library at the
top, and Docling inside the functions that need it.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODELS = "~/.local/share/epistegraph/docling/models"

_KINDS = {
    "title": "heading",
    "section_header": "heading",
    "text": "text",
    "paragraph": "text",
    "list_item": "list",
    "formula": "formula",
    "code": "code",
    "table": "table",
    "document_index": "index",
    "caption": "caption",
    "footnote": "footnote",
    "picture": "picture",
    "chart": "picture",
    "page_header": "header",
    "page_footer": "footer",
}


_LANGUAGES = ["de-DE", "en-US"]  # of the text in scans, as in `scan.js`


def kind_of(label: str) -> str:
    """Return the kind of a block for a label of Docling. An unknown label gives "text"."""
    return _KINDS.get(label, "text")


def read(
    file: Path,
    folder: Path,
    source: int,
    pages: tuple[int, int] | None,
    chunk: int,
    models: Path,
    formulas: bool,
) -> None:
    """Read the PDF file into the folder. `source` is the id of the source.

    `pages` are the first and the last page to read, None for all. `chunk` is how many pages go to
    Docling in one call, `models` the folder with its model files. With `formulas`, formulas are
    also read as LaTeX.

    A folder with a card is complete, and nothing is done. A reading that was stopped goes on after
    its last finished chunk. Pages that Docling cannot read are listed in the card as
    `failed_pages`.

    Ends the program with a message when the file or the models are missing, when the file has no
    such pages, and when the folder holds a started reading of another file, or with other
    options or pages.
    """
    start = time.monotonic()
    card_file = folder / "card.json"
    blocks_file = folder / "blocks.jsonl"
    progress_file = folder / "progress.json"
    if card_file.exists():
        print(f"read already: {folder}", flush=True)
        return
    if not file.is_file():
        sys.exit(f"There is no file {file}.")
    if not models.is_dir():
        sys.exit(f"The folder with Docling's models is missing: {models}.")

    folder.mkdir(parents=True, exist_ok=True)
    original = file
    if file.suffix.lower() != ".pdf":
        file = folder / "pages.pdf"
        _as_pages(original, file)
    count, title, author, scan = _about(file)
    first, last = pages or (1, count)
    if last > count:
        sys.exit(f"The file has {count} pages, so it has no pages {first}-{last}.")
    same = {
        "sha256": _sha256(original),
        "options": {"ocr": scan, "tables": True, "formulas": formulas, "chunk": chunk},
        "page_range": list(pages) if pages else None,
    }

    page, size, before, failed = first, 0, 0.0, []
    if progress_file.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if any(progress[key] != value for key, value in same.items()):
            sys.exit(
                "The folder holds a started reading of another file, or with other options or "
                f"pages. Remove the folder to start again: {folder}."
            )
        page, size = progress["next"], progress["bytes"]
        before, failed = progress["seconds"], progress["failed_pages"]
        if size and (not blocks_file.exists() or blocks_file.stat().st_size < size):
            sys.exit(
                "blocks.jsonl is shorter than progress.json says. "
                f"Remove the folder to start again: {folder}."
            )

    with open(blocks_file, "ab") as out:
        out.truncate(size)
        converter = _converter(models, formulas, scan) if page <= last else None
        while page <= last:
            began = time.monotonic()
            end = min(page + chunk - 1, last)
            blocks, lost = _read_chunk(converter, file, page, end, formulas)
            for block in blocks:
                if scan and block["kind"] == "formula" and "latex" not in block:
                    block["text"] = ""  # what is recognised of a formula is mostly wrong
                out.write(_bytes(json.dumps(block, ensure_ascii=False) + "\n"))
            _sync(out)
            failed = failed + lost
            _write_json(
                progress_file,
                {
                    "file": str(original),
                    "sha256": same["sha256"],
                    "next": end + 1,
                    "bytes": blocks_file.stat().st_size,
                    "seconds": round(before + time.monotonic() - start, 1),
                    "failed_pages": failed,
                    "options": same["options"],
                    "page_range": same["page_range"],
                },
            )
            seconds = time.monotonic() - began
            print(
                f"pages {page}-{end} of {count} | {len(blocks)} blocks | {seconds:.1f} s",
                flush=True,
            )
            page = end + 1

    with open(blocks_file, "rb") as lines:
        total = sum(1 for _ in lines)
    seconds = round(before + time.monotonic() - start, 1)
    card = {
        "id": source,
        "name": original.stem,
        "title": title,
        "author": author,
        "year": None,
        "language": "",
        "file": str(original),
        "kind": "pdf" if file is original else "image",
        "pages": count,
        "sha256": same["sha256"],
        "reader": "docling " + importlib.metadata.version("docling"),
        "read": datetime.now(UTC).isoformat(timespec="seconds"),
        "options": same["options"],
    }
    if pages:
        card["page_range"] = list(pages)
    card |= {"seconds": seconds, "blocks": total, "failed_pages": failed}
    _write_json(card_file, card)
    progress_file.unlink(missing_ok=True)
    print(
        f"done: {last - first + 1} pages, {total} blocks, {seconds:.1f} s, "
        f"{len(failed)} failed pages -> {folder}",
        flush=True,
    )


def _as_pages(picture: Path, file: Path) -> None:
    """Write a picture as a PDF file whose pages are as wide as paper."""
    from PIL import Image, ImageOps, ImageSequence

    pages = []
    with Image.open(picture) as opened:
        moves = opened.format in ("GIF", "WEBP")  # only the first picture of a film
        for some in [opened] if moves else ImageSequence.Iterator(opened):
            upright = ImageOps.exif_transpose(some).convert("RGBA")
            page = Image.new("RGB", upright.size, "white")
            page.paste(upright, mask=upright)
            pages.append(page)
    first, *others = pages
    dots = max(min(first.size) / 8.27, 1)  # for an inch: a page is 8.27 inches wide
    first.save(file, "PDF", save_all=True, append_images=others, resolution=dots, quality=92)


def _about(file: Path) -> tuple[int, str, str, bool]:
    """The number of pages of the file, the title and the author that it names, and whether it is a
    scan: whether most of 40 pages from all over it have next to no text.
    """
    import pypdfium2

    try:
        pdf = pypdfium2.PdfDocument(file)
    except pypdfium2.PdfiumError as error:
        sys.exit(f"The file cannot be opened as a PDF file: {file} ({error}).")
    try:
        about = pdf.get_metadata_dict()
        title, author = ((about.get(key) or "").strip() for key in ("Title", "Author"))
        some = range(0, len(pdf), max(1, len(pdf) // 40))
        empty = sum(len(pdf[n].get_textpage().get_text_bounded().strip()) < 20 for n in some)
        return len(pdf), title, author, empty > len(some) / 2
    finally:
        pdf.close()


def _converter(models: Path, formulas: bool, scan: bool) -> Any:
    """Load Docling with its models from the folder, without the network."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # On a graphics card the formula model would ask the Hugging Face Hub for faster code and stop.
    os.environ["USE_HUB_KERNELS"] = "NO"
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrMacOptions,
        OcrMode,
        PdfPipelineOptions,
        RapidOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(artifacts_path=str(models))
    options.do_ocr = scan
    if scan and sys.platform == "darwin":
        _use_macos()
        options.ocr_options = OcrMacOptions(lang=_LANGUAGES, mode=OcrMode.FULL_PAGE)
    elif scan:  # its model for German reads English too
        options.ocr_options = RapidOcrOptions(
            lang=["iso:de"], backend="onnxruntime", mode=OcrMode.FULL_PAGE
        )
    options.do_table_structure = True
    options.do_formula_enrichment = formulas
    options.enable_remote_services = False
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    converter.initialize_pipeline(InputFormat.PDF)
    return converter


def _use_macos() -> None:
    """Let Docling's part for macOS use `scan.js` in place of the package ocrmac."""
    from docling.models.stages.ocr import ocr_mac_model

    program = Path(__file__).resolve().parent / "scan.js"
    scanner = subprocess.Popen(
        ["osascript", "-l", "JavaScript", str(program)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    folder = tempfile.TemporaryDirectory()
    picture = Path(folder.name) / "page.png"
    one_at_a_time = threading.Lock()

    class OCR:
        def __init__(self, image: Any, **_: Any) -> None:
            self.image = image

        def recognize(self) -> list:
            with one_at_a_time:
                self.image.save(picture, compress_level=1)
                print(picture, file=scanner.stdin, flush=True)
                found = json.loads(scanner.stdout.readline())
            if found is None:
                raise RuntimeError("macOS could not read the page")
            return found

    module = types.ModuleType("ocrmac")
    module.ocrmac = types.SimpleNamespace(OCR=OCR, folder=folder)  # the folder lives as long
    sys.modules["ocrmac"] = module
    ocr_mac_model._get_vision_languages = lambda recognition: _LANGUAGES


def _read_chunk(
    converter: Any, file: Path, first: int, last: int, formulas: bool
) -> tuple[list[dict], list[int]]:
    """The blocks of the pages first to last, and the pages that could not be read."""
    blocks = _convert(converter, file, first, last, formulas)
    if blocks is not None:
        return blocks, []
    # One bad page fails the whole chunk, so each page is tried once more alone.
    blocks, failed = [], []
    for page in range(first, last + 1):
        found = _convert(converter, file, page, page, formulas)
        if found is None:
            failed.append(page)
        else:
            blocks += found
    return blocks, failed


def _convert(
    converter: Any, file: Path, first: int, last: int, formulas: bool
) -> list[dict] | None:
    """The blocks of these pages from one call of Docling, or None when it did not succeed."""
    from docling.datamodel.base_models import ConversionStatus

    try:
        result = converter.convert(file, page_range=(first, last), raises_on_error=False)
        # Partial success can mean a missing page, or an error in a step after the pages. For one
        # page it counts as read when the page is there.
        partial = result.status == ConversionStatus.PARTIAL_SUCCESS
        alone = first == last and [page.page_no for page in result.pages] == [first]
        if result.status == ConversionStatus.SUCCESS or (partial and alone):
            return _blocks(result.document, formulas)
        reason = f"status {result.status.value}"
    except Exception as error:
        # Only the name: the message of an error could hold text of the document.
        reason = type(error).__name__
    print(f"pages {first}-{last} were not converted: {reason}", file=sys.stderr, flush=True)
    return None


def _blocks(doc: Any, formulas: bool) -> list[dict]:
    """The blocks of a document of Docling, in Docling's order, sorted by page."""
    from docling_core.types.doc.common.content_layer import ContentLayer

    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    # An item without a place in the file has no page and is left out.
    blocks = [
        _block(item, doc, formulas)
        for item, _ in doc.iterate_items(included_content_layers=layers)
        if getattr(item, "prov", None)
    ]
    return sorted(blocks, key=lambda block: block["page"])


def _block(item: Any, doc: Any, formulas: bool) -> dict:
    label = item.label.value
    kind = kind_of(label)
    text = getattr(item, "text", "") or ""
    orig = getattr(item, "orig", "") or ""
    block = {"page": item.prov[0].page_no, "kind": kind, "text": text or orig}
    if kind == "heading":
        block["level"] = 0 if label == "title" else getattr(item, "level", 1)
    elif kind == "list":
        # Docling takes the number or the bullet out of the text.
        marker = (getattr(item, "marker", "") or "").strip()
        if marker and not block["text"].startswith(marker):
            block["text"] = f"{marker} {block['text']}"
    elif kind in ("table", "index"):
        block["text"] = _table(item, doc)
    elif kind == "picture":
        block["text"] = ""
    elif kind == "formula":
        block["text"] = orig or text
        if formulas and text and text != orig:
            block["latex"] = text
    box = _box(item.prov[0], doc)
    if box:
        block["box"] = box
    block["label"] = label
    return block


def _table(item: Any, doc: Any) -> str:
    """The table or index as Markdown. Its caption and footnotes are blocks of their own."""
    from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams
    from docling_core.types.doc import DocItemLabel

    labels = MarkdownParams().labels - {DocItemLabel.CAPTION, DocItemLabel.FOOTNOTE}
    serializer = MarkdownDocSerializer(doc=doc, params=MarkdownParams(labels=labels))
    return serializer.serialize(item=item).text


def _box(place: Any, doc: Any) -> list[float] | None:
    """Left, top, right, bottom in fractions of the page from its top-left corner, within 0 to 1."""
    page = doc.pages.get(place.page_no)
    size = page.size if page else None
    if not place.bbox or not size or not size.width or not size.height:
        return None
    box = place.bbox.to_top_left_origin(size.height)
    parts = (box.l / size.width, box.t / size.height, box.r / size.width, box.b / size.height)
    return [round(min(max(part, 0.0), 1.0), 4) for part in parts]


def _sha256(file: Path) -> str:
    with open(file, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def _bytes(text: str) -> bytes:
    # A PDF file can give half of a character pair, which UTF-8 cannot hold. It becomes "?".
    return text.encode("utf-8", errors="replace")


def _sync(file: Any) -> None:
    file.flush()
    os.fsync(file.fileno())


def _write_json(file: Path, value: dict) -> None:
    """Write the file whole or not at all."""
    other = file.with_name(file.name + ".tmp")
    with open(other, "wb") as out:
        out.write(_bytes(json.dumps(value, ensure_ascii=False, indent=1) + "\n"))
        _sync(out)
    other.replace(file)


def _from_one(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return int(text)


def _range(text: str) -> tuple[int, int]:
    first, _, last = text.partition("-")
    if not (first.isdecimal() and last.isdecimal() and 1 <= int(first) <= int(last)):
        raise argparse.ArgumentTypeError("must be A-B, with A from 1 and B not below A")
    return int(first), int(last)


def _path(text: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(text)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one PDF file or picture with Docling.")
    parser.add_argument("file", type=_path, metavar="FILE", help="a PDF file or a picture")
    parser.add_argument("folder", type=_path, metavar="FOLDER", help="the folder of the source")
    parser.add_argument("--id", type=_from_one, required=True, help="the id of the source")
    parser.add_argument("--pages", type=_range, metavar="A-B", help="read only these pages")
    parser.add_argument("--chunk", type=_from_one, default=50, help="pages in one call of Docling")
    parser.add_argument(
        "--models",
        type=_path,
        default=MODELS,
        help="the folder with Docling's models",
    )
    parser.add_argument("--formulas", action="store_true", help="read formulas as LaTeX (slow)")
    args = parser.parse_args()
    try:
        read(args.file, args.folder, args.id, args.pages, args.chunk, args.models, args.formulas)
    except Exception as error:
        sys.exit(f"The file could not be read: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
