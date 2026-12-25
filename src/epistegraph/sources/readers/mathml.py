"""Write a formula in MathML as LaTeX.

OpenDocument files, many papers and some web pages have their formulas only in MathML, and Docling
passes over it or runs its signs together, so that a fraction a/b would read "ab".

It runs in the Python of Docling, for `documents.py`, and needs only the standard library.
"""

import re
import unicodedata
from typing import Any

# Signs with a name in LaTeX. The others stay as they are.
_NAMES = {
    sign: name
    for signs, names in (
        ("αβγδεζηθικλμ", "alpha beta gamma delta varepsilon zeta eta theta iota kappa lambda mu"),
        ("νξπρςστυφχψω", "nu xi pi rho varsigma sigma tau upsilon varphi chi psi omega"),
        ("ϵϑϕϱϖΓΔΘΛΞΠ", "epsilon vartheta phi varrho varpi Gamma Delta Theta Lambda Xi Pi"),
        ("ΣΥΦΨΩ∂∇∆ℏℓℜℑℵ", "Sigma Upsilon Phi Psi Omega partial nabla Delta hbar ell Re Im aleph"),
        ("×·⋅∗∘÷±∓⊗⊕∧∨", "times cdot cdot ast circ div pm mp otimes oplus wedge vee"),
        ("≤≥≠≈≡∼≃≅∝≪≫≔", "leq geq neq approx equiv sim simeq cong propto ll gg coloneqq"),
        (
            "∈∉∋⊂⊃⊆⊇∪∩∅∖⧵",
            "in notin ni subset supset subseteq supseteq cup cap emptyset setminus setminus",
        ),
        ("∀∃¬⊥∥∣∞∠", "forall exists neg perp parallel mid infty angle"),
        (
            "→←↔↦⇒⇐⇔↑↓⟶",
            "to leftarrow leftrightarrow mapsto Rightarrow Leftarrow Leftrightarrow "
            "uparrow downarrow longrightarrow",
        ),
        ("∑∏∐∫∬∭∮⋃⋂", "sum prod coprod int iint iiint oint bigcup bigcap"),
        ("…⋯⋮⋱⟨⟩⌊⌋⌈⌉‖", "ldots cdots vdots ddots langle rangle lfloor rfloor lceil rceil |"),
    )
    for sign, name in zip(signs, names.split(), strict=True)
}
_ESCAPED = {"{": r"\{", "}": r"\}", "%": r"\%", "#": r"\#", "&": r"\&", "$": r"\$", "_": r"\_"}
_PLAIN = {"−": "-", "′": "'", "″": "''", "‴": "'''", "\\": r"\backslash "}
_UNSEEN = re.compile("[\u200b\u2061-\u2064\ufeff]")  # "apply the function", "times" and the like
_FUNCTIONS = frozenset(
    "sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth exp ln log lg det dim ker "
    "lim sup inf max min gcd arg deg Pr hom limsup liminf".split()
)
_ABOVE = {
    "^": "hat", "ˆ": "hat", "\u0302": "hat", "~": "tilde", "˜": "tilde", "∼": "tilde",
    "\u0303": "tilde", "¯": "bar", "‾": "overline", "―": "overline", "\u0304": "bar",
    "\u0305": "overline", "_": "overline", "→": "vec", "⃗": "vec", "⇀": "vec", "˙": "dot",
    ".": "dot", "\u0307": "dot", "¨": "ddot", "\u0308": "ddot", "ˇ": "check", "˘": "breve",
    "⏞": "overbrace", "︷": "overbrace",
}  # fmt: skip
_BELOW = {"_": "underline", "¯": "underline", "‾": "underline", "\u0332": "underline",
          "―": "underline", "⏟": "underbrace", "︸": "underbrace"}  # fmt: skip
_LIMITS = frozenset("∑∏∐∫∬∭∮⋃⋂") | {"lim", "max", "min", "sup", "inf", "limsup", "liminf"}
_TYPES = {
    "bold": "mathbf", "bold-italic": "boldsymbol", "double-struck": "mathbb", "script": "mathcal",
    "bold-script": "mathcal", "fraktur": "mathfrak", "sans-serif": "mathsf",
    "monospace": "mathtt",
}  # fmt: skip
_OPEN, _CLOSED = "([{⟨⌊⌈|‖∣∥", ")]}⟩⌋⌉|‖∣∥"
_TALL = re.compile(r"\\(?:frac|genfrac|begin|sum|prod|int|sqrt|over|under)")
_LETTERS = frozenset(("mi", "mn", "mtext", "ms"))


def tex(formula: Any) -> str:
    """The LaTeX of an element `math`, of `xml.etree` or lxml. "" for an empty one."""
    return " ".join(_all(formula).split())


def _name(node: Any) -> str:
    return node.tag.rpartition("}")[2].rpartition(":")[2] if isinstance(node.tag, str) else ""


def _parts(node: Any) -> list[Any]:
    return [part for part in node if _name(part) not in ("", "annotation", "annotation-xml")]


def _text(node: Any) -> str:
    return " ".join(_UNSEEN.sub("", "".join(node.itertext())).split())


def _signs(text: str) -> str:
    """Each sign as LaTeX has it, with a space after a name so that no letter joins it."""
    found = []
    for sign in text:
        if sign in _NAMES:
            found.append(f"\\{_NAMES[sign]} ")
        else:
            found.append(_ESCAPED.get(sign) or _PLAIN.get(sign) or _set_letter(sign))
    return "".join(found)


def _set_letter(sign: str) -> str:
    """A letter that has a sign of its own in Unicode for its type, such as ℝ, as a command."""
    if sign.isascii():
        return sign
    name = unicodedata.name(sign, "")
    if not name.startswith(("MATHEMATICAL ", "DOUBLE-STRUCK ", "SCRIPT ", "BLACK-LETTER ")):
        return sign
    plain = unicodedata.normalize("NFKC", sign)
    if len(plain) != 1 or not plain.isalnum():
        return sign
    letter = f"\\{_NAMES[plain]}" if plain in _NAMES else plain
    for word, command in (
        ("DOUBLE-STRUCK", "mathbb"),
        ("SCRIPT", "mathcal"),
        ("FRAKTUR", "mathfrak"),
        ("BLACK-LETTER", "mathfrak"),
        ("BOLD ITALIC", "boldsymbol"),
        ("BOLD", "mathbf" if plain == letter else "boldsymbol"),
        ("SANS-SERIF", "mathsf"),
        ("MONOSPACE", "mathtt"),
    ):
        if word in name:
            return rf"\{command}{{{letter}}}"
    return letter if plain == letter else f"{letter} "


def _all(node: Any) -> str:
    """What stands in `node`, one after the other."""
    parts = _parts(node)
    if len(parts) > 1 and _name(parts[0]) == "mo":
        opened, closed = _text(parts[0]), _text(parts[-1]) if _name(parts[-1]) == "mo" else ""
        if opened and opened in _OPEN and (not closed or closed in _CLOSED):
            inner = "".join(map(_one, parts[1:-1] if closed else parts[1:]))
            # Without its end, a bracket only stands for cases.
            if _TALL.search(inner) and (closed or r"\begin" in inner):
                return _fenced(opened, inner, closed)
    return "".join(map(_one, parts))


def _fenced(opened: str, inner: str, closed: str) -> str:
    left, right = (_signs(sign).strip() if sign else "." for sign in (opened, closed))
    return rf"\left{left} {inner}\right{right} "


def _group(node: Any) -> str:
    """The node in braces, as the argument of a command."""
    return "{" + _one(node).strip() + "}"


def _base(node: Any) -> str:
    """The node as what an index or a power belongs to."""
    text = _one(node).strip()
    whole = len(text) == 1 or re.fullmatch(r"\\[a-zA-Z]+(?:\{[^{}]*\})?", text)
    return text if whole or _name(node) == "mn" else "{" + text + "}"


def _one(node: Any) -> str:
    kind = _name(node)
    parts = _parts(node)
    if kind == "mi":
        return _letter(node)
    if kind == "mn":
        return _signs(_text(node))
    if kind == "mo":
        text = _text(node)
        if text in _FUNCTIONS:
            return f"\\{text} "
        if len(text) > 1 and text.isalpha():
            return rf"\operatorname{{{text}}}"
        return _signs(text)
    if kind in ("mtext", "ms"):
        text = _UNSEEN.sub("", "".join(node.itertext()))
        text = "".join(_ESCAPED.get(sign, sign) for sign in text)
        return rf"\text{{{text}}}" if text.strip() else r"\ "
    if kind == "mspace":
        return _space(node.get("width") or "")
    if kind == "mfrac" and len(parts) == 2:
        thick = (node.get("linethickness") or "").strip()
        if re.match(r"0(?:\D|$)", thick):
            return rf"{{{_one(parts[0]).strip()} \atop {_one(parts[1]).strip()}}}"
        return rf"\frac{_group(parts[0])}{_group(parts[1])}"
    if kind == "msqrt":
        return rf"\sqrt{{{_all(node).strip()}}}"
    if kind == "mroot" and len(parts) == 2:
        return rf"\sqrt[{_one(parts[1]).strip()}]{_group(parts[0])}"
    if kind == "msub" and len(parts) == 2:
        return f"{_base(parts[0])}_{_group(parts[1])}"
    if kind == "msup" and len(parts) == 2:
        return _base(parts[0]) + _power(parts[1])
    if kind == "msubsup" and len(parts) == 3:
        return f"{_base(parts[0])}_{_group(parts[1])}{_power(parts[2])}"
    if kind == "mmultiscripts" and parts:
        return _scripts(parts)
    if kind in ("munder", "mover", "munderover") and len(parts) == (3 if len(kind) > 6 else 2):
        return _stacked(kind, parts)
    if kind == "mtable":
        rows = [_parts(row) for row in parts]
        lines = [" & ".join(_all(cell).strip() for cell in row) for row in rows]
        return r"\begin{matrix}" + r" \\ ".join(lines) + r"\end{matrix}"
    if kind == "mfenced":
        marks = "".join((node.get("separators", ",")).split()) or " "
        inner = ""
        for at, part in enumerate(parts):
            inner += (_signs(marks[min(at, len(marks)) - 1]) if at else "") + _one(part)
        opened, closed = node.get("open", "("), node.get("close", ")")
        if _TALL.search(inner):
            return _fenced(opened, inner, closed)
        return _signs(opened) + inner + _signs(closed)
    if kind in ("mphantom", "none", "mprescripts"):
        return ""
    if kind == "semantics":
        return _one(parts[0]) if parts else ""
    if not parts:
        return _signs(_text(node))
    return _all(node)  # mrow, mstyle, mpadded, menclose and what is not known


def _letter(node: Any) -> str:
    text = _text(node)
    kind = node.get("mathvariant") or ""
    if text in _FUNCTIONS:
        return f"\\{text} "
    if name := _TYPES.get(kind):
        name = "boldsymbol" if name == "mathbf" and any(sign in _NAMES for sign in text) else name
        return rf"\{name}{{{_signs(text).strip()}}}"
    if len(text) > 1 and text.isascii() and text.isalpha():
        return rf"\mathrm{{{text}}}"
    if kind == "normal" and text.isascii() and text.isalpha():
        return rf"\mathrm{{{text}}}"
    return _signs(text)


def _power(node: Any) -> str:
    text = _one(node).strip()
    return text if text and not text.strip("'") else f"^{{{text}}}"


def _space(width: str) -> str:
    found = re.fullmatch(r"\s*(-?[\d.]+)\s*(em|ex|px|pt|cm|mm|in)?\s*", width)
    if not found or not found[1].strip(".-"):
        return ""
    try:
        wide = float(found[1]) * {"em": 1, "ex": 0.5, "px": 1 / 16}.get(found[2] or "em", 0.1)
    except ValueError:
        return ""
    if wide <= 0:
        return ""
    return r"\, " if wide < 0.25 else r"\; " if wide < 0.6 else r"\quad "


def _scripts(parts: list[Any]) -> str:
    before = next((at for at, part in enumerate(parts) if _name(part) == "mprescripts"), None)
    after = parts[1:before]
    text = ""
    for pairs, base in ((parts[before + 1 :] if before else [], "{}"), (after, _base(parts[0]))):
        low = "".join(map(_one, pairs[::2])).strip()
        high = "".join(map(_one, pairs[1::2])).strip()
        if base != "{}" or low or high:
            text += base + (f"_{{{low}}}" if low else "") + (f"^{{{high}}}" if high else "")
    return text


def _stacked(kind: str, parts: list[Any]) -> str:
    """Something with a mark, a limit or a text above or below."""
    base = _one(parts[0]).strip()
    lone = _text(parts[0])
    low = parts[1] if kind != "mover" else None
    high = parts[-1] if kind != "munder" else None
    if lone in _LIMITS or base.startswith((r"\overbrace", r"\underbrace")):
        return (
            base
            + (f"_{_group(low)}" if low is not None else "")
            + (f"^{_group(high)}" if high is not None else "")
            + " "
        )
    if low is not None:
        mark = _BELOW.get(_text(low)) if _name(low) == "mo" else None
        base = rf"\{mark}{{{base}}}" if mark else rf"\underset{_group(low)}{{{base}}}"
    if high is not None:
        mark = _ABOVE.get(_text(high)) if _name(high) in ("mo", "mi") else None
        base = rf"\{mark}{{{base}}}" if mark else rf"\overset{_group(high)}{{{base}}}"
    return base
