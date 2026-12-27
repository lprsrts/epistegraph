"""Notes in Markdown keep their lines on the way from the file to a passage."""

import json
from dataclasses import asdict

import pytest

from epistegraph.sources import link, source
from epistegraph.sources.passage import Place
from epistegraph.sources.readers import plain

NOTE = """\
# Waves

The wavelength
is short.

1. Take the energy
2. Find the momentum
   - of a photon

- Another list

> Particles show
> wave-like properties.

| a | b |
| --- | --- |
| 1 | x |
"""


def passages(kind, text=NOTE):
    return [some.text for some in source.paragraphs(plain.blocks(kind, text, "note"), kind)]


def test_lists_and_quotes_of_a_note_keep_their_lines():
    first, lists, quoted, table = passages("markdown")
    assert first == "The wavelength\nis short."
    assert lists == ("1. Take the energy\n2. Find the momentum\n   - of a photon\n\n- Another list")
    assert quoted == "> Particles show\n> wave-like properties."
    assert table.splitlines()[2] == "| 1 | x |"


def test_a_section_stays_one_line_and_letters_are_put_together():
    note = "# Fu\u0308r\n\nU\u0308ber die Welle."
    (some,) = source.paragraphs(plain.blocks("markdown", note, "note"), "markdown")
    assert (some.section, some.text) == ("Für", "Über die Welle.")


@pytest.mark.parametrize("kind", ["text"])
def test_the_lines_of_a_plain_text_are_joined(kind):
    assert passages(kind, "The wavelength\nis short.\n") == ["The wavelength is short."]


def test_a_passage_of_a_note_leads_to_its_line(tmp_path):
    file = tmp_path / "note.md"
    file.write_text(NOTE)
    folder = tmp_path / "001 note"
    folder.mkdir()
    card = {"id": 1, "name": "note", "file": str(file), "kind": "markdown", "read": "x"}
    (folder / "card.json").write_text(json.dumps(card))
    blocks = plain.blocks("markdown", NOTE, "note")
    lines = [{key: some for key, some in asdict(one).items() if some} for one in blocks]
    (folder / "blocks.jsonl").write_text("\n".join(map(json.dumps, lines)))
    lines = NOTE.split("\n")
    for some in source.paragraphs(blocks, "markdown"):
        place = Place(source.PAGES + some.page, some.section, some.para)
        at = link.position(place, tmp_path)
        assert lines[at.line - 1] == some.text.split("\n")[0]
