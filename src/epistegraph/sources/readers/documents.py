"""Read files that are not printed pages with Docling: Office files, web pages, books, mail, wikis.

    <python of Docling> -I documents.py
    <python of Docling> -I documents.py --wiki EXPORT FOLDER --skip N

In the first form each line on stdin is a JSON object with the `file` and its `kind`, one of those
of `files.DOCUMENTS`. Each line on stdout is a JSON object with the `blocks` as `source.write` has
them and the number of `pages`, or with the reason as `error`. One program reads many files, because
Docling takes long to start.

Slides and sheets keep their numbers as pages. Other files have none, so they are cut into parts of
a few paragraphs that are read together, as in `plain.py`.

The second form reads the export of a wiki, such as those of Wikipedia, article by article, so it
can have any size. It is cut into sources: for each, `blocks.jsonl` is written into FOLDER, and a
line on stdout says what is in it. The caller takes the file away and answers with a line. `--skip`
is how many articles were read before. Other lines on stdout have only `articles`, how many there
are so far.

Nothing is fetched from the network, also not the pictures of a web page.

Like `with_docling.py` it imports only the standard library at the top.
"""

import argparse
import bz2
import csv
import email
import email.policy
import gzip
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import deque
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent))  # `-I` leaves it out
import mathml
import wikitext

LONG = 3000  # characters of a block, so that all of it goes into its vector
PAGE = 4000  # characters that are read together
SHORT = 1500  # characters: a part that has as many ends at the next heading
BLOCKS = 200  # blocks on a page at most
ROWS = 5000  # of a table; a larger one is data to compute with, and no text to read

ARTICLES = 20_000  # of a wiki in one source
PAGES = 85_000  # in one source, with room for a last long article below the most it can have
AT_ONCE = 25  # articles for one process
WORKERS = 6

# What stands under these headings only points to other places.
_POINTERS = frozenset(
    """
    references|notes|citations|sources|bibliography|further reading|external links|see also
    |footnotes|notes and references|other websites|related pages
    |einzelnachweise|weblinks|literatur|siehe auch|quellen|anmerkungen|fußnoten|belege
    """.replace("\n", "")
    .replace("    ", "")
    .split("|")
)
_REDIRECT = re.compile(r"\s*#\s*(redirect|weiterleitung)\b", re.IGNORECASE)
_FORMULA = re.compile(rb"<(?:\w+:)?math[\s>]|katex")
_SCRIPT = re.compile(rb"<su([bp])>([0-9+-]{1,6})</su\1>", re.IGNORECASE)
_OPEN_DOCUMENT = frozenset("odt ott odp otp ods ots".split())
_MODERN = {"doc": "docx", "dot": "docx", "rtf": "docx"}


def main() -> None:
    logging.disable(logging.CRITICAL)
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description="Read files with Docling.")
    parser.add_argument("--wiki", nargs=2, type=Path, metavar=("EXPORT", "FOLDER"))
    parser.add_argument("--skip", type=int, default=0)
    args = parser.parse_args()
    if args.wiki:
        try:
            wiki(*args.wiki, args.skip)
        except (EOFError, SyntaxError):  # an error of XML is a SyntaxError
            say(error="the file is damaged, or not all of it is there")
        except Exception as error:
            say(error=f"{type(error).__name__}: {error}")
        return
    # What a library prints must not come between the answers.
    out, sys.stdout = sys.stdout, sys.stderr
    for line in sys.stdin:
        asked = json.loads(line)
        try:
            answer = read(Path(asked["file"]), asked["kind"])
        except ImportError:
            answer = {
                "error": "Docling lacks a package for this kind of file: "
                "`epistegraph models install pdf` adds it"
            }
        except ValueError as error:
            answer = {"error": str(error)}
        except Exception as error:
            answer = {"error": f"Docling could not read it: {type(error).__name__}"}
        print(json.dumps(answer), file=out, flush=True)


def say(**values: Any) -> None:
    print(json.dumps(values), flush=True)


def read(file: Path, kind: str) -> dict[str, Any]:
    """The blocks and the number of pages of a file. Raises ValueError with a reason."""
    with tempfile.TemporaryDirectory() as folder:
        doc = _document(file, Path(folder))
    blocks = list(_blocks(doc))
    if kind in ("slides", "sheet"):
        pages = max([len(doc.pages), *(block["page"] for block in blocks)])
        # The notes of a slide can come after the next slide.
        blocks.sort(key=lambda block: block["page"])
    else:
        blocks, pages = _in_parts(blocks, 0)
    return {"blocks": blocks, "pages": pages}


def _document(file: Path, folder: Path) -> Any:
    """The file as a document of Docling. `folder` is for files in between."""
    from docling.datamodel.base_models import ConversionStatus, DocumentStream

    ending = file.suffix.lower().removeprefix(".")
    asked: Any = file
    if ending in ("html", "htm", "xhtml"):
        asked = DocumentStream(name="page.html", stream=io.BytesIO(_with_tex(file.read_bytes())))
    elif ending in ("mhtml", "mht"):
        asked = DocumentStream(name="page.html", stream=io.BytesIO(_with_tex(_saved_page(file))))
    elif ending == "epub":
        asked = DocumentStream(name="book.epub", stream=_book_with_tex(file))
    elif ending in ("nxml", "xml"):
        asked = DocumentStream(name="paper.nxml", stream=io.BytesIO(_paper(file.read_bytes())))
    elif ending in _OPEN_DOCUMENT:
        asked = DocumentStream(name=f"file.{ending}", stream=_open_document(file))
    elif ending in ("csv", "tsv"):
        asked = DocumentStream(name="table.csv", stream=io.BytesIO(_table_file(file)))
    elif ending in _MODERN and not _office() and (tool := shutil.which("textutil")):
        asked = folder / "file.docx"  # macOS knows these files itself
        done = subprocess.run(
            [tool, "-convert", "docx", str(file), "-output", str(asked)], capture_output=True
        )
        if done.returncode or not asked.is_file():
            raise ValueError("macOS could not open it")
    elif ending in ("doc", "dot", "rtf", "ppt", "pot", "pps", "xls", "xlt") and not _office():
        raise ValueError("this older kind of Office file needs LibreOffice, which is not installed")
    result = _converter().convert(asked, raises_on_error=False)
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ValueError("Docling could not read it")
    return result.document


_made: list[Any] = []


def _converter() -> Any:
    if not _made:
        from docling.document_converter import DocumentConverter

        _made.append(DocumentConverter())
    return _made[0]


def _office() -> bool:
    """Whether LibreOffice is there, which Docling asks for older files."""
    names = ("soffice", "libreoffice")
    places = ("/Applications/LibreOffice.app/Contents/MacOS/soffice",)
    return any(map(shutil.which, names)) or any(map(os.path.exists, places))


def _with_tex(page: bytes, xml: bool = False) -> bytes:
    """A web page, with its formulas in the form in which Docling keeps their LaTeX.

    Web pages mostly give a formula twice, for the eye and as LaTeX. Without this the text would
    have both, one after the other and without fractions and powers. Where there is no LaTeX, it is
    made from the MathML.
    """
    page = _SCRIPT.sub(_raised, page)
    if not _FORMULA.search(page):
        return page
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(page, "xml" if xml else "lxml")
    for drawn in soup.select(".katex-html, .mwe-math-fallback-image-inline, .MathJax_Preview"):
        drawn.decompose()
    for formula in soup.find_all(re.compile(r"^(\w+:)?math$")):
        noted = formula.find(
            re.compile(r"^(\w+:)?annotation$"), encoding=re.compile("tex", re.IGNORECASE)
        )
        tex = (noted.get_text() if noted else "") or formula.get("alttext") or ""
        if tex := _plain_tex(tex) or mathml.tex(_parsed(str(formula).encode())):
            kept = soup.new_tag("span")
            kept["data-math-tex"] = tex
            formula.replace_with(kept)
    return str(soup).encode()


def _raised(found: re.Match[bytes]) -> bytes:
    """A number that is a power or an index, with the signs for it, whatever the page's encoding."""
    made = wikitext.raised(found[2].decode("ascii"), low=found[1].lower() == b"b")
    return made.encode("ascii", "xmlcharrefreplace")


def _plain_tex(tex: str) -> str:
    """LaTeX without the frame that Wikipedia puts around it."""
    tex = tex.strip()
    if framed := re.fullmatch(r"\{\\(?:displaystyle|textstyle)\s*(.*)\}", tex, re.DOTALL):
        tex = framed[1].strip()
    return tex


def _parsed(data: bytes) -> Any:
    """The first element of XML, without what it names elsewhere."""
    from lxml import etree

    parser = etree.XMLParser(
        recover=True, resolve_entities=False, load_dtd=False, no_network=True, huge_tree=True
    )
    if (root := etree.fromstring(data, parser)) is None:
        raise ValueError("the file is damaged")
    return root


def _paper(data: bytes) -> bytes:
    """A paper in JATS, whose formulas in MathML are also there as LaTeX, which Docling keeps."""
    if not _FORMULA.search(data):
        return data
    from lxml import etree

    root = _parsed(data)
    for formula in list(root.iter("{*}math")):
        around = formula.getparent()
        if around is None or around.find("tex-math") is not None:
            continue
        kept = etree.Element("tex-math")
        kept.text, kept.tail = mathml.tex(formula), formula.tail
        around.replace(formula, kept)
    return etree.tostring(root.getroottree(), encoding="utf-8", xml_declaration=True)


def _open_document(file: Path) -> io.BytesIO:
    """An OpenDocument file with the formulas as text. They are files of their own in it."""
    from lxml import etree

    made = io.BytesIO()
    with zipfile.ZipFile(file) as old, zipfile.ZipFile(made, "w", zipfile.ZIP_DEFLATED) as new:
        names = set(old.namelist())
        for entry in old.infolist():
            data = old.read(entry)
            if entry.filename == "content.xml":
                root = _parsed(data)
                for part in list(root.iter("{*}object")):
                    _put_formula(part, old, names)
                data = etree.tostring(root, encoding="utf-8", xml_declaration=True)
            new.writestr(entry, data)
    made.seek(0)
    return made


def _put_formula(part: Any, file: zipfile.ZipFile, names: set[str]) -> None:
    """Put the LaTeX of an object that is a formula in the place of its frame."""
    from lxml import etree

    frame = part.getparent()
    if frame is None or not str(frame.tag).endswith("}frame"):
        return
    place = part.get("{http://www.w3.org/1999/xlink}href") or ""
    name = place.removeprefix("./").rstrip("/") + "/content.xml"
    formula = _parsed(file.read(name)) if name in names else next(iter(part), None)
    if formula is None or not str(formula.tag).endswith("math"):
        return
    if not (tex := mathml.tex(formula)):
        return
    text = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    around = frame.getparent()
    if around.tag not in (f"{text}p", f"{text}h", f"{text}span", f"{text}a"):
        # On a slide or a sheet the frame stands for itself, so the formula becomes its text.
        for child in list(frame):
            frame.remove(child)
        box = etree.SubElement(frame, frame.tag.replace("}frame", "}text-box"))
        etree.SubElement(box, f"{text}p").text = f"$${tex}$$"
        return
    alone = len(around) == 1 and not "".join(around.itertext()).strip()
    words = (f"$${tex}$$" if alone else f"${tex}$") + (frame.tail or "")
    before = frame.getprevious()
    if before is None:
        around.text = (around.text or "") + words
    else:
        before.tail = (before.tail or "") + words
    around.remove(frame)


def _saved_page(file: Path) -> bytes:
    """The page in a web page that a browser saved as one file."""
    message = email.message_from_bytes(file.read_bytes(), policy=email.policy.default)
    for part in message.walk():
        if part.get_content_type() in ("text/html", "application/xhtml+xml"):
            return (
                part.get_content().encode()
                if part.get_content_maintype() == "text"
                else (part.get_payload(decode=True))
            )
    raise ValueError("there is no web page in it")


def _book_with_tex(file: Path) -> io.BytesIO:
    made = io.BytesIO()
    with zipfile.ZipFile(file) as book, zipfile.ZipFile(made, "w") as new:
        for entry in book.infolist():
            data = book.read(entry)
            if entry.filename.lower().endswith((".xhtml", ".html", ".htm")):
                data = _with_tex(data, xml=True)
            new.writestr(entry, data)
    made.seek(0)
    return made


def _table_file(file: Path) -> bytes:
    """A table of text in UTF-8 with commas. Raises ValueError when it is too long."""
    data = file.read_bytes()
    for name in ("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "cp1252"):
        try:
            text = data.decode(name)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("latin-1")
    if text.count("\n") > ROWS:
        raise ValueError(f"a table of more than {ROWS:,} rows")
    head = "\n".join(text.splitlines()[:20])
    mark = max("\t;,|", key=head.count)
    made = io.StringIO()
    csv.writer(made).writerows(csv.reader(io.StringIO(text), delimiter=mark))
    return made.getvalue().encode()


def _blocks(doc: Any) -> Iterator[dict]:
    """The blocks of a document of Docling, with the headings above as the text of a heading."""
    path: list[tuple[int, str]] = []
    for page, kind, text, level in _items(doc.body, doc, 1):
        if kind == "heading":
            text = " ".join(text.split())
            if not text:
                continue
            path = [some for some in path if some[0] < level] + [(level, text)]
            text = " / ".join(title for _, title in path)
        elif not text.strip():
            continue
        for piece in _short(text, kind):
            yield {"page": page, "kind": kind, "text": piece} | (
                {"level": level} if kind == "heading" else {}
            )


def _items(node: Any, doc: Any, page: int) -> Iterator[tuple[int, str, str, int]]:
    """The page, the kind, the text and the level of everything in `node`, in reading order."""
    for reference in node.children:
        item = reference.resolve(doc)
        if getattr(getattr(item, "content_layer", None), "value", "body") not in ("body", "notes"):
            continue
        label = getattr(item.label, "value", str(item.label))
        page = _page(item, doc) or page
        if label == "inline":
            yield page, "text", _joined(item, doc), 0
        elif label in ("title", "section_header"):
            level = 0 if label == "title" else getattr(item, "level", 1)
            yield page, "heading", _own(item, doc), level
            yield from _items(_Rest(item, doc), doc, page)
        elif label == "list_item":
            marker = (getattr(item, "marker", "") or "").strip()
            text = _own(item, doc)
            if marker and marker not in ("-", "*", "•", "·") and not text.startswith(marker):
                text = f"{marker} {text}"
            yield page, "list", text, 0
            yield from _items(_Rest(item, doc), doc, page)
        elif label in ("table", "document_index"):
            for piece in _table(item, doc):
                yield page, "table", piece, 0
            for caption in item.captions:  # its other children are the insides of cells
                yield page, "caption", caption.resolve(doc).text, 0
        elif label == "formula":
            yield page, "formula", f"$${_tex(item)}$$", 0
        elif hasattr(item, "text"):
            kind = label if label in ("code", "caption", "footnote") else "text"
            text = _own(item, doc)
            if re.fullmatch(r"\$\$[^$]+\$\$", text):
                kind = "formula"
            yield page, kind, text, 0
            yield from _items(_Rest(item, doc), doc, page)
        else:
            name = getattr(item, "name", None) or ""
            if item.children and (label == "sheet" or name.startswith("sheet: ")):
                yield page, "heading", name.removeprefix("sheet: "), 0
            # A list, a picture with its caption, a slide, a chapter.
            yield from _items(item, doc, page)


def _page(item: Any, doc: Any) -> int | None:
    """The number of the page, slide or sheet where an item begins, if Docling says it."""
    if places := getattr(item, "prov", None):
        return places[0].page_no
    if getattr(item.label, "value", "") == "chapter":  # a slide; the names begin with slide-0
        if named := re.fullmatch(r"slide-(\d+)", getattr(item, "name", None) or ""):
            return int(named[1]) + 1
    if hasattr(item, "text"):
        return None
    pages = (_page(child.resolve(doc), doc) for child in item.children)
    return next((page for page in pages if page), None)


class _Rest:
    """An item without the text that stands in its first child."""

    def __init__(self, item: Any, doc: Any) -> None:
        self.children = item.children[1:] if _inner(item, doc) else item.children


def _inner(item: Any, doc: Any) -> Any:
    """The pieces of the text of an item, when Docling has put them into a child."""
    if item.text or not item.children:
        return None
    first = item.children[0].resolve(doc)
    return first if getattr(first.label, "value", "") == "inline" else None


def _own(item: Any, doc: Any) -> str:
    inner = _inner(item, doc)
    return _joined(inner, doc) if inner else (item.text or getattr(item, "orig", "") or "")


def _joined(group: Any, doc: Any) -> str:
    """A paragraph that Docling has split where its type changes, as one text."""
    found = []
    for reference in group.children:
        item = reference.resolve(doc)
        label = getattr(item.label, "value", "")
        if label == "formula":
            found.append(f"${_tex(item)}$")
        elif label == "inline":
            found.append(_joined(item, doc))
        else:
            text = getattr(item, "text", "") or ""
            script = getattr(getattr(item, "formatting", None), "script", None)
            if (script := getattr(script, "value", script)) in ("super", "sub"):
                text = wikitext.raised(text, low=script == "sub")
            found.append(text)
    return "".join(found)


def _tex(item: Any) -> str:
    tex = (item.text or getattr(item, "orig", "") or "").strip()
    if tex.startswith("<"):  # MathML in a wiki
        noted = re.search(r"<annotation[^>]*tex[^>]*>(.*?)</annotation>", tex, re.DOTALL)
        tex = noted[1] if noted else re.sub(r"<[^>]+>", " ", tex)
    return " ".join(_plain_tex(tex).split())


def _table(item: Any, doc: Any) -> Iterator[str]:
    """The table as Markdown, in pieces that each begin with its first row."""
    if item.data.num_rows > ROWS:
        raise ValueError(f"a table of more than {ROWS:,} rows")
    rows = []
    for cells in item.data.grid:
        texts = [_cell(cell, doc).replace("|", "\\|") for cell in cells]
        if any(texts):
            rows.append("| " + " | ".join(texts) + " |")
    if not rows:
        return
    head = rows[0] + "\n|" + " --- |" * len(item.data.grid[0])
    held, size = [head], len(head)
    for row in rows[1:]:
        if len(held) > 1 and size + len(row) > LONG:
            yield "\n".join(held)
            held, size = [head], len(head)
        held.append(row)
        size += len(row) + 1
    yield "\n".join(held)


def _cell(cell: Any, doc: Any) -> str:
    """What a cell says. Docling has the parts of one with links or formulas as items of their own.

    Its own way to put them together goes through the whole document for each cell.
    """
    if (reference := getattr(cell, "ref", None)) is None:
        text = cell.text
    else:
        item = reference.resolve(doc)
        if getattr(item.label, "value", "") == "inline":
            text = _joined(item, doc)
        else:
            text = " ".join(some for _, _, some, _ in _items(_Just(reference), doc, 1))
        text = text.replace("$$", "$")
    return " ".join(text.split())


class _Just:
    """A parent of one item."""

    def __init__(self, reference: Any) -> None:
        self.children = [reference]


def _short(text: str, kind: str) -> Iterator[str]:
    """The text, cut at the ends of lines, sentences or words when it is longer than `LONG`."""
    if kind == "table":
        yield text
        return
    while len(text) > LONG:
        for mark in ("\n", ". ", " "):
            if (at := text.rfind(mark, LONG // 2, LONG)) > 0:
                break
        else:
            at = LONG
        yield text[: at + 1].rstrip()
        text = text[at + 1 :]
    yield text


def _in_parts(blocks: list[dict], page: int) -> tuple[list[dict], int]:
    """The blocks with the number of their part as the page, after the page `page`.

    Returns them with the number of the last part.
    """
    page += 1
    size = count = 0
    for block in blocks:
        longer = size + len(block["text"])
        if count and (
            longer > PAGE or count >= BLOCKS or (block["kind"] == "heading" and size >= SHORT)
        ):
            page, size, count = page + 1, 0, 0
        block["page"] = page
        size += len(block["text"])
        count += 1
    return blocks, page


def wiki(export: Path, folder: Path, skip: int) -> None:
    """Read the export of a wiki into sources. See the text at the top."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    about: dict[str, str] = {}
    articles = _articles(export, about)
    for _ in range(skip):
        if next(articles, None) is None:
            break
    done = skip
    count = page = lines = 0
    out = open(folder / "blocks.jsonl", "wb")

    def finish() -> None:
        nonlocal out, count, page, lines
        out.close()
        say(source=count, pages=page, blocks=lines, articles=done, **about)
        if not sys.stdin.readline():
            sys.exit(1)
        count = page = lines = 0
        out = open(folder / "blocks.jsonl", "wb")

    workers = max(1, min(WORKERS, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        waiting: deque[Any] = deque()
        groups = batched(articles, AT_ONCE, strict=False)
        while True:
            while len(waiting) < 4 * workers and (group := next(groups, None)):
                waiting.append(pool.submit(_read_articles, group))
            if not waiting:
                break
            for blocks in waiting.popleft().result():
                done += 1
                count += 1
                if blocks:
                    blocks, page = _in_parts(blocks, page)
                for block in blocks:
                    out.write(
                        (json.dumps(block, ensure_ascii=False) + "\n").encode(errors="replace")
                    )
                lines += len(blocks)
                if done % 5000 == 0:
                    say(articles=done)
                if count >= ARTICLES or page >= PAGES:
                    finish()
    if count:
        finish()
    out.close()


def _articles(export: Path, about: dict[str, str]) -> Iterator[tuple[str, str]]:
    """The title and the text of each article. What is about the wiki goes into `about`."""
    from docling.backend.xml.mediawiki.export import read_wiki_pages

    openers = {".bz2": bz2.open, ".gz": gzip.open}
    opener = openers.get(export.suffix.lower(), open)
    with opener(export, "rb") as stream:
        head = stream.read(100_000).decode("utf-8", errors="replace")
    named = re.search(r"<sitename>([^<]*)</sitename>", head)
    about["wiki"] = named[1] if named else export.name
    others = re.findall(r'<namespace key="-?[1-9]\d*"[^>]*>([^<]+)</namespace>', head)
    about["site"] = ""
    with opener(export, "rb") as stream:
        for page in read_wiki_pages(stream, 1 << 31):
            about["site"] = page.wiki_base or ""
            space, colon, _ = page.title.partition(":")
            if (colon and space in others) or _REDIRECT.match(page.wikitext):
                continue
            yield page.title, page.wikitext


def _read_articles(articles: tuple[tuple[str, str], ...]) -> list[list[dict]]:
    """The blocks of each article. One that Docling cannot read gives none."""
    logging.disable(logging.CRITICAL)
    return [_article(title, text) for title, text in articles]


def _article(title: str, text: str) -> list[dict]:
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.document_converter import DocumentConverter

    if not _made:
        _made.append(DocumentConverter(allowed_formats=[InputFormat.MEDIAWIKI]))
    text = wikitext.prepared(text)
    stream = DocumentStream(name="article.wiki", stream=io.BytesIO(text.encode(errors="replace")))
    try:
        found = list(_blocks(_made[0].convert(stream).document))
    except Exception:
        return []
    blocks: list[dict] = [{"page": 1, "kind": "heading", "text": title, "level": 0}]
    points = False
    for block in found:
        if block["kind"] == "heading":
            parts = block["text"].split(" / ")
            points = any(part.casefold() in _POINTERS for part in parts)
            block["text"] = f"{title} / {block['text']}"
        if block["kind"] in ("text", "list", "caption"):
            block["text"] = wikitext.tidy(block["text"])
        if not points and block["text"].strip(" .,;:"):
            blocks.append(block)
    return blocks if len(blocks) > 1 else []


if __name__ == "__main__":
    main()
