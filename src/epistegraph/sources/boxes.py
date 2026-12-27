"""Make the boxes of Wikipedia articles readable.

The box beside an article is filled in by names of a program: "units1 | SI base units" and
"inunits1 | 1 kg·m²/s²" are one line there, "SI base units: 1 kg·m²/s²". Docling gives the names,
together with sizes and files of pictures. Here they become what a reader of the article sees.
"""

import re

_ROW = re.compile(r"(?<!\\)\|")
_NAME = re.compile(r"[a-z][\w -]*")
# A table is a box when it has one of these. Other tables have words in small letters too.
_COMMON = frozenset(
    """
    alma mater|area code|area km|area total km|artist|authority|birth date|birth name|birth place
    |blank name|caption|cinematography|clubname|clubs|country|death date|death place|developer
    |director|distributor|elevation m|established title|fullname|genre|genus|image|inunits
    |established date|binomial|named after|namedafter|label|language|leader title|leader name
    |managerclubs|name|nationality|native name|nationalteam|occupation|office|official name|party
    |population total|population as of|postal code|predecessor|producer|released|runtime|starring
    |settlement type|spouse|status system|studio|subdivision name|subdivision type|successor|taxon
    |term start|term end|timezone|title|website|years active|currentclub|regnum|url|location
    |subject name|publisher|founded|type|season|league|network|first aired|host city|winds|stadium
    |manufacturer|combatant|commander|battles|headquarters|industry|founder|composer|author|editor
    |operator|owner|architect|coordinates|species|familia|breed|discovered|discoverer|population
    |conventional long name|post|airline|logo|county|group|royal name|hangul|railroad name
    """.replace("\n", "")
    .replace("    ", "")
    .split("|")
)
# A name that has the label as its value, and the name that has what is said. "#" is a number.
_PAIRS = {
    "units#": "inunits#",
    "subdivision type#": "subdivision name#",
    "leader title#": "leader name#",
    "established title#": "established date#",
    "blank name#": "blank info#",
    "blank# name": "blank# info",
    "#blankname": "#namedata",
    "blank name sec#": "blank info sec#",
    "blank# name sec#": "blank# info sec#",
    "population blank# title": "population blank#",
    "demographics# title#": "demographics# info#",
    "label#": "data#",
    "statlabel#": "statvalue#",
    "stat#label": "stat#value",
    "parts type": "parts",
    "seat type": "seat",
    "postal code type": "postal code",
    "area code type": "area code",
    "prev title": "prev year",
    "next title": "next year",
}
# These say something without the other one too.
_ALONE = frozenset(("units#", "label#", "prev title", "next title"))
# The teams of a player, each with its years, matches and goals.
_TEAMS = {
    "clubs#": ("Club", "years#", "caps#", "goals#"),
    "youthclubs#": ("Youth club", "youthyears#", "youthcaps#", "youthgoals#"),
    "nationalteam#": ("National team", "nationalyears#", "nationalcaps#", "nationalgoals#"),
    "managerclubs#": ("Manager of", "manageryears#", "", ""),
}
_LAYOUT = re.compile(
    r"(image|img|photo|picture|map|logo|flag|seal|shield|emblem|insignia|signature|cover|coa"
    r"|pushpin|symbol|label|static)[ \w]*(size|width|upright|relief|alt|position)\d*"
    r"|(mapsize|imagesize|flagsize|insigniasize|alt|module|embed|embedded)\d*|zoom|label position"
    r"|pushpin map\d*|pushpin label|map type|child|collapsible|collapsed|unit pref"
    r"|native name lang\d*|fetchwikidata|onlysourced|noicon|background|(?!hair|eye)\w*colou?r\d*"
    r"|pattern \w+\d*"
)
# The clothes of a team. Under another name six digits are a population or a code.
_CLOTHES = re.compile(r"(leftarm|rightarm|body|shorts|socks)\d*")
_COLOUR = re.compile(r"#?([0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})")
_FILE = re.compile(r"[^|]*\.(jpe?g|png|svg|gif|tiff?|webp|webm|og[gv])", re.IGNORECASE)
_AMOUNT = re.compile(r"[-−+~]?\d[\d.,–−-]*")
_UNITS = {
    "km2": "km²", "sq mi": "sq mi", "ha": "ha", "acre": "acres", "acres": "acres", "km": "km",
    "mi": "mi", "m": "m", "ft": "ft", "cm": "cm", "mm": "mm", "in": "in", "kg": "kg", "lb": "lb",
}  # fmt: skip
_UNIT = re.compile(rf"(.+?) ({'|'.join(_UNITS)})\d?")
_WRITTEN = {
    "namedafter": "Named after", "clubname": "Club", "fullname": "Full name", "url": "Website",
    "yearsactive": "Years active", "birthname": "Birth name", "serviceyears": "Years of service",
    "primeminister": "Prime minister", "currentclub": "Current club", "coa": "Coat of arms",
    "populationof": "Population of", "popofyear": "Population as of", "url2": "Website",
    "totalcaps": "Matches in all", "totalgoals": "Goals in all", "nickname": "Nickname",
    "timezone dst": "Time zone in summer", "timezone": "Time zone", "utc offset": "UTC offset",
    "utc offset dst": "UTC offset in summer", "iso code": "ISO code", "orig lang": "Language",
    "b-side": "B-side", "birthplace": "Birth place",
    "birthdate": "Birth date", "deathplace": "Death place", "deathdate": "Death date",
    "clubnumber": "Number in the club", "termstart": "Term start", "termend": "Term end",
    "otherparty": "Other party", "iso-code-region": "ISO code of the region",
    "honorific-prefix": "Title before the name", "honorific-suffix": "Title after the name",
    "web": "Website", "inseason": "In the season", "fam": "Language family",
    "alma mater": "Studied at", "num episodes": "Episodes", "num seasons": "Seasons",
}  # fmt: skip
# In the box of a Chinese name. In others these letters are wins, losses and more.
_CHINESE = {
    "c": "Chinese", "t": "Traditional Chinese", "s": "Simplified Chinese", "p": "Pinyin",
    "w": "Wade-Giles", "j": "Jyutping", "y": "Yale", "poj": "Pe̍h-ōe-jī", "l": "Literally",
}  # fmt: skip


def readable(text: str) -> str:
    """Return a table with the labels that readers see, and any other text as it is."""
    lines = text.split("\n")
    if len(lines) < 3 or not text.startswith("|"):
        return text
    rows = []
    for n, line in enumerate(lines):
        cells = [cell.strip() for cell in _ROW.split(line)]
        if len(cells) != 4 or cells[0] or cells[3]:
            return text
        if n == 1:
            if set(cells[1] + cells[2]) != {"-"}:
                return text
        else:
            rows.append((cells[1].replace("_", " "), cells[2]))
    names = [name for name, _ in rows]
    if not _NAME.fullmatch(names[0]) or not any(_stem(name) in _COMMON for name in names):
        return text
    if sum(bool(_NAME.fullmatch(name)) for name in names) < 0.8 * len(names):
        return text
    made = _said(rows)
    if not made:
        return text
    written = [f"| {label} | {said} |" for label, said in made]
    return "\n".join([written[0], "| --- | --- |", *written[1:]])


def _stem(name: str) -> str:
    return re.sub(r"\d+", "", name).strip()


def _said(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The labels and what stands beside them, in the order of the box."""
    given: dict[str, str] = {}
    inner: dict[str, list[tuple[str, str]]] = {}  # the rows of a box that stands in a cell
    for name, said in rows:
        if name not in given:
            given[name], inner[name] = _parted(said)
    is_chinese = bool({"p", "s", "poj"} & given.keys() and {"c", "t"} & given.keys())
    pairs = {_numbered(value, ""): label for label, value in _PAIRS.items()}
    teams = {some: team for team, (_, *more) in _TEAMS.items() for some in more if some}
    made: list[tuple[str, str]] = []
    done: set[str] = set()
    waiting: list[tuple[str, str]] = []
    for name, said in given.items():
        made += waiting
        waiting = _said(inner[name]) if inner[name] else []
        if name in done:
            continue
        shape, numbers = re.sub(r"\d+", "#", name), re.findall(r"\d+", name)
        shapes = (shape, f"{shape}#") if not numbers else (shape,)  # the first can lack its number
        label = next((some for some in shapes if some in _PAIRS), None) or next(
            (pairs[_numbered(some, "")] for some in shapes if _numbered(some, "") in pairs), None
        )
        if label and (made_of := _numbered(label, *numbers)) in given:
            other = _numbered(_PAIRS[label], *numbers)
            done |= {made_of, other}
            if given[made_of] and given.get(other):
                made.append((given[made_of], given[other]))
            elif label in _ALONE and given[made_of]:
                made.append(_one(made_of, given[made_of]))
            continue
        team = next(
            (teams.get(some, some) for some in shapes if some in _TEAMS or some in teams), ""
        )
        if team and _numbered(team, *numbers) in given:
            title, *more = _TEAMS[team]
            club, *facts = (_numbered(some, *numbers) for some in (team, *more))
            done |= {club, *facts}
            years, caps, goals = (given.get(some, "") for some in facts)
            facts = [years, _counted(caps, "match", "es"), _counted(goals.strip("()"), "goal", "s")]
            if given[club]:
                made.append((title, ", ".join(filter(None, [given[club], *facts]))))
            continue
        if is_chinese and said and (label := _CHINESE.get(_stem(name))):
            made.append((label, said))
        elif said and not (
            _LAYOUT.fullmatch(name)
            or _FILE.fullmatch(said)
            or (_CLOTHES.fullmatch(name) and _COLOUR.fullmatch(said))
        ):
            made.append(_one(name, said))
    return made + waiting


def _parted(said: str) -> tuple[str, list[tuple[str, str]]]:
    """What a cell says, and the rows of the box that stands in it after that."""
    if not re.search(r"\\\| -+ \\\|", said):
        return said, []
    first, *cells = (cell.strip() for cell in said.split(r"\|"))
    if any(cells[2::3]):  # it has more columns than a box
        return " ".join(cell for cell in (first, *cells) if cell.strip("-")), []
    rows = zip(cells[::3], cells[1::3], strict=False)
    return first, [(name.replace("_", " "), some) for name, some in rows if name.strip("-")]


def _counted(number: str, what: str, more: str) -> str:
    return number and f"{number} {what}{'' if number == '1' else more}"


def _numbered(shape: str, *numbers: str) -> str:
    """The name of this shape with these numbers, and without the signs for those it lacks."""
    for number in numbers:
        shape = shape.replace("#", number, 1)
    return shape.replace("#", "")


def _one(name: str, said: str) -> tuple[str, str]:
    if _AMOUNT.fullmatch(said) and (found := _UNIT.fullmatch(name)):
        name, unit = found.groups()
        said = f"{said}/{_UNITS[unit]}" if "density" in name else f"{said} {_UNITS[unit]}"
    name = re.sub(r" (km2|sq mi)$", "", name)
    name = re.sub(r"(?<=zone|fset)\d+(?= DST$)", "", name)
    name = _WRITTEN.get(name.lower()) or re.sub(r"(?<=[a-z])\s?\d+$", "", name)
    name = _WRITTEN.get(name.lower(), name)
    return name[:1].upper() + name[1:], said
