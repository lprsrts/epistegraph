"""The command `epistegraph`."""

import argparse
import getpass
import json
import logging
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import textwrap
import webbrowser
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unicodedata import normalize

from . import config, system
from .models import download, install, jobs, manage, reading
from .models import embed as embedding
from .search import removal, trail
from .search.backward import Search
from .search.compute import Unreadable
from .search.desk import at_desk
from .sources import far, intake, libraries, sending, source, there
from .sources.map import Map
from .store import Store
from .wording import count, has, one_line, why_failed


def need_library(settings: config.Settings) -> None:
    """End the program with one sentence when there is nothing to search in."""
    try:
        if settings.map.is_file():
            Map(settings.map).close()
            return
        if settings.has_library:
            return
    except FileNotFoundError:
        pass
    sys.exit(
        f"The map {settings.map} is not ready: run `epistegraph add` and `epistegraph build` first."
    )


def model_of(settings: config.Settings) -> Callable[[str], str]:
    """Return the function that asks the reading model, or end the program when none is set."""
    if found := reading.reader(settings):
        return found
    sys.exit(
        "No model is set. Set the one that should read with "
        "`epistegraph set read_model provider:model`."
    )


def tui(person: str) -> None:
    """Show the screen for searching, where every passage opens its source."""
    from .screen.tui import Tui  # loaded only when used: it adds 0.3 s to the start

    Tui(person).run()


def ask(
    question: str,
    person: str,
    after: int | None,
    as_json: bool,
    library: str | None = None,
    node: int | None = None,
) -> None:
    """Search for one question and print the passages it rests on.

    `after` is the number of the search that it is asked about, `node` that of a passage in it, as
    `show` prints it, and `library` names the library to search in. After Ctrl+C what was found
    until then is printed.
    """
    if node is not None and after is None:
        raise ValueError("--on needs --after, the search with that passage")
    if not question.strip():
        raise ValueError("the question is empty")
    settings = config.read()
    model_of(settings)
    need_library(settings)  # before the search begins
    with at_desk(settings, person) as desk:
        if library is not None:
            with Store(settings.state, settings.map.stem) as store:
                desk.library = libraries.named(store, library)

        begun: list[Search] = []

        def report(search: Search, line: str) -> None:
            begun[:] = [search]
            if line:
                print(line, file=sys.stderr)

        on = None if after is None else desk.load(after)
        about = passage_of(on, node) if node is not None else None
        try:
            search = desk.ask(question, report, on, about)
        except KeyboardInterrupt:
            if not (begun and begun[0].found):
                raise
            search = begun[0]
            print("\nStopped. This was found until then, and is kept.", file=sys.stderr)
    print_search(search, as_json)


def show(number: int, person: str, as_json: bool) -> None:
    """Print a kept search."""
    settings = config.read()
    need_library(settings)
    with at_desk(settings, person) as desk:
        print_search(desk.load(number), as_json)


def passage_of(search: Search, number: int) -> int:
    """Return the position of a passage by the number that `print_search` gives it."""
    numbered = [*search.path(), *search.beside()]
    if not 1 <= number <= len(numbered):
        raise ValueError(f"search {search.id} has no passage {number}")
    return numbered[number - 1]


def reason(number: int, node: int | None, text: str, person: str) -> None:
    """Put sources beside the reasoning of the person, and print the search.

    `node` is the number of a passage as `show` prints it, None for the question.
    """
    if not text.strip():
        raise ValueError("the reasoning is empty")
    settings = config.read()
    model_of(settings)
    need_library(settings)
    with at_desk(settings, person) as desk:
        search = desk.load(number)
        about = 0 if node is None else passage_of(search, node)

        def report(_: Search, line: str) -> None:
            if line:
                print(line, file=sys.stderr)

        desk.weigh(search, about, text, report)
    print_search(search, False)


def compute(text: str, number: int | None, agreed: bool, as_json: bool, person: str) -> None:
    """Compute an expression, in the search with this number when there is one.

    Other words are written as an expression first. It is only printed, unless `agreed`.
    """
    settings = config.read()
    with at_desk(settings, person) as desk:
        if number is not None:
            need_library(settings)
            desk.load(number)
        nothing = lambda: None  # noqa: E731
        try:
            done = desk.compute(text, "", number, nothing)
        except Unreadable:
            done = desk.translate(text, "", nothing)
            if agreed:
                done = desk.compute(done.line, text, number, nothing)
    if as_json:
        print(json.dumps(asdict(done), ensure_ascii=False, indent=2))
        return
    shown = done.shown
    print(f"{done.line}\n\n{textwrap.indent(shown.asked, '    ')}\n")
    if not done.done:
        print("Is this what you mean? Then compute the line above, or run it again with --yes.")
        return
    if shown.result and not (shown.number and shown.note):
        print(f"=\n\n{textwrap.indent(shown.result, '    ')}\n")
    for line in (f"≈ {shown.number}" if shown.number else "", shown.note, *shown.checks):
        if line:
            print(line)


def print_search(search: Search, as_json: bool) -> None:
    """Print the passages in the order to read them, each with what it is needed for."""
    path = search.path()
    if as_json:
        whole = asdict(search)
        del whole["steps"]
        for some in whole["figures"]:
            del some["said"]  # what a model wrote is not shown
        for need in (need for node in whole["nodes"] for need in node["needs"]):
            del need["search"], need["other"]
        del whole["full"], whole["other"], whole["wanted"]
        print(json.dumps({**whole, "path": path}, ensure_ascii=False, indent=2))
        return
    # Those beside a reasoning have numbers too, so that a question or a reasoning can name them.
    number = {node: n for n, node in enumerate([*path, *search.beside()], 1)}
    told = {0, *path}

    def needed(above: int, words: str) -> str:
        where = f"passage {number[above]}" if above else "the question"
        return f"“{words}” in {where}" if words else where

    def ends(quote: str) -> str:
        words = quote.split()  # the whole stands right above
        return quote if len(words) < 25 else f"{' '.join(words[:10])} … {' '.join(words[-10:])}"

    def below(node: int, space: str) -> None:
        if node not in told:  # once, because a passage can stand beside many reasonings
            told.add(node)
            reasoned(node, space)

    def reasoned(node: int, space: str = "    ") -> None:
        for some in search.reasonings:
            if some.node == node:
                print(textwrap.indent(f"Your reasoning: {some.text}", space))
                for piece in some.beside:
                    where = "no passage found"
                    if piece.node is not None:
                        title = search.nodes[piece.node].title
                        where = f"{number[piece.node]}. {title}: “{piece.quote}”"
                    print(textwrap.indent(f"“{piece.words}”\n    {where}", f"{space}  "))
                    if piece.node is not None:
                        below(piece.node, f"{space}      ")
                for unused in some.untouched:
                    title = search.nodes[unused].title
                    print(f"{space}  Not used in what you wrote: {number[unused]}. {title}")
                    below(unused, f"{space}      ")
        for id, question in search.further.get(node, []):
            print(f"{space}Asked from here: {question} (search {id})")

    if search.parent is not None:
        print(f"Asked in search {search.parent} about: {one_line(search.about)}")
    print(search.question)
    reasoned(0)
    for node in path:
        some = search.nodes[node]
        marks = [some.title, some.role, "you know this" if some.known else ""]
        marks.append("not in the source any more" if some.gone else "")
        print(f"\n{number[node]}. {' · '.join(filter(None, marks))}")
        print(textwrap.indent(some.text, "    "))
        for above, need, link in search.uses(node):
            print(
                textwrap.indent(f"→ for {needed(above, need.words)}: “{ends(link.quote)}”", "    ")
            )
        reasoned(node)
    if still := search.open():
        print("\nWithout a passage:")
        for node, need in still:
            said = "not found in your sources" if need.looked else "not looked for yet"
            print(f"    {needed(node, need.words)}: {said}")
    for figure in search.figures:
        print(f"\nFigure: {figure.title}")
        if figure.caption:
            print(textwrap.indent(one_line(figure.caption), "    "))
    print(f"\nsearch {search.id}")
    for line in filter(None, (search.note, search.stopped)):
        print(line)


def show_searches(person: str, words: Sequence[str], settings: config.Settings) -> None:
    """List the searches, the newest first, each with those that were asked from it."""
    with Store(settings.state, settings.map.stem) as store:
        found = trail.kept(store, person)
    shown = [some for some in found if has(some.question, words)]
    for some in shown:
        print(f"{some.id:>4}  {some.at[:10]}  {'    ' * some.depth}{one_line(some.question)}")
    if not shown:
        print("No search has these words." if found else "There are no searches yet.")


def remove_searches(
    person: str, numbers: Sequence[int], settings: config.Settings, agree: Callable[[str], bool]
) -> None:
    """Remove searches with all that was asked, written and computed in them."""
    with Store(settings.state, settings.map.stem) as store:
        names = {some.id: some.question for some in trail.kept(store, person)}
        if wrong := [number for number in numbers if number not in names]:
            raise ValueError(f"there is no search {wrong[0]}, so nothing was removed")
        gone: set[int] = set()
        for number in dict.fromkeys(numbers):
            if number in gone:  # with one that it was asked from
                continue
            part = removal.Part("question", number)
            would = removal.remove(store, person, part, only_look=True)
            name = f"“{one_line(names[number])}”{would.with_it}"
            if agree(f"Remove {name}? It cannot be brought back."):
                gone.update(removal.remove(store, person, part).searches)
                print(f"Removed {name}.")


def login(provider: str, settings: config.Settings) -> None:
    """Keep a key, an address or a sign-in for `provider`, for the models "provider:model".

    A key is asked for without showing it. When standard input is not a terminal, the key is
    its first line.
    """
    from .models import auth, providers  # loaded only when used: they add 0.4 s to the start

    kept = auth.Kept(settings.auth)
    if provider == auth.CHATGPT:

        def show(url: str) -> None:
            print("Sign in with ChatGPT on the page that opens in your browser.")
            if not webbrowser.open(url):
                print(f"No browser opened. Open this address yourself:\n{url}")

        if not auth.chatgpt(kept, show=show).plan_usage_granted:
            sys.exit(
                "The sign-in is kept, but it does not allow the use of your ChatGPT plan. "
                "Run `epistegraph login openai-chatgpt` again and allow it."
            )
        print(f"Signed in with ChatGPT. The sign-in is kept in {settings.auth}.")
    elif auth.takes_key(provider) and providers.needs(provider) == "base_url":
        said = "The address of the server, such as http://localhost:8080/v1: "
        address = input(said).strip()
        if not auth.is_address(address):
            sys.exit("That is not an address, and nothing was kept.")
        kept.put(provider, {"base_url": address})
        print(f"The address for {provider} is kept in {settings.auth}.")
    elif auth.takes_key(provider):
        try:
            if sys.stdin.isatty():
                key = getpass.getpass(f"The API key for {provider} (it is not shown): ")
            else:
                key = sys.stdin.readline()
        except EOFError:
            sys.exit("\nNo key was given, and nothing was kept.")
        key = key.strip()
        if not auth.is_key(key):
            sys.exit("That is not a key, and nothing was kept.")
        kept.put(provider, {"api_key": key})
        print(f"The key for {provider} is kept in {settings.auth}.")
    else:
        own = auth.OWN.get(provider)
        hint = f" Its own program keeps its sign-in: run `{own}`." if own else ""
        sys.exit(f"No key can be kept for {provider}.{hint}")
    print(f"To read with it, run `epistegraph set read_model {provider}:MODEL`.")


def logout(provider: str, settings: config.Settings) -> None:
    """Remove the key or the sign-in that is kept for `provider`."""
    from .models import auth  # loaded only when used: it adds 0.4 s to the start

    if auth.Kept(settings.auth).drop(provider):
        print(f"What was kept for {provider} is removed from {settings.auth}.")
    else:
        print(f"Nothing is kept for {provider}.")


def set_value(name: str, value: str | None) -> None:
    """Keep the setting `name` in the settings file, or remove it from there without a `value`.

    Prints what holds now. For the reading model it also prints what that would use, and an error
    of this look ends the program with a sentence that says that the change was made. Raises
    Pydantic AI's `UserError`, and changes nothing, when the provider of a new reading model is not
    known.
    """
    file = config.file_of()
    if name == "read_model" and value and ":" in value:
        from .models import auth  # loaded only when used: it adds 0.4 s to the start

        auth.takes_key(value.partition(":")[0])  # raises when the provider is not known
    if value is not None:
        print(one_line(f"{name} is {config.keep(name, value)} now, kept in {file}."))
    elif config.drop(name):
        print(f"{name} is not set any more.")
    else:
        print(one_line(f"{name} is not set in {file}."))
    variable = config.variable_of(name)
    if os.environ.get(variable):
        print(f"The environment variable {variable} wins as long as it is set.")
    if name == "read_model":
        with plain_errors("The settings file is up to date, but the look at the reading model"):
            print(model_line(config.read()))


def model_line(settings: config.Settings) -> str:
    """Return the line about the reading model. Raises as `model_uses` does."""
    from .models import auth  # loaded only when used: it adds 0.4 s to the start

    if not settings.read_model:
        return "no reading model is set, run `epistegraph set read_model provider:model`"
    return f"reading model {settings.read_model}: {auth.model_uses(settings)}"


def show_settings(settings: config.Settings) -> None:
    """Print every setting with its value and where it comes from."""
    print(f"settings (the file is {settings.settings}):")
    rows = []
    for name, origin in config.origins().items():
        value = config.shown(settings, name)
        rows.append((name, "not set", "") if value is None else (name, one_line(value), origin))
    names, values = (max(len(row[i]) for row in rows) for i in (0, 1))
    for name, value, origin in rows:
        print(f"  {name:{names}}  {value:{values}}  {origin}".rstrip())


def manage_models(
    args: argparse.Namespace, settings: config.Settings, agree: Callable[[str], bool]
) -> None:
    """Do what `epistegraph models` was asked for."""
    if args.doing in ("start", "stop", "key", "use"):
        job = jobs.job_of(args.job)
    match args.doing:
        case None:
            rows = manage.overview(settings)
            wide = [max(len(row[i]) for row in rows) for i in range(3)]
            for row in rows:
                print(
                    "  ".join(f"{text:{room}}" for text, room in zip(row, wide, strict=False))
                    + f"  {row[3]}"
                )
            if any(row[3] == "not set up" for row in rows[:2]):
                print("\n`epistegraph models setup` puts what is needed on this computer.")
            print("\nChange one with `epistegraph models use JOB PLACE`, as in `use search here`.")
        case "setup":
            set_up(settings, agree, not args.without_pdf)
        case "list":
            for model in jobs.CATALOGUE:
                state = "downloaded" if model.is_here(settings) else "not downloaded"
                print(f"{model.job.name:8} {model.name:22} {download.size(model.size):>7}  {state}")
        case "use":
            manage.use(settings, job, args.place, args.model, args.url, print, agree)
        case "start":
            print(manage.start(settings, job))
        case "stop":
            print(manage.stop(settings, job))
        case "key":
            from .models import auth

            key = getpass.getpass("key: ") if sys.stdin.isatty() else sys.stdin.readline()
            print(manage.keep_key(auth.Kept(settings.auth), job, key.strip()))
        case "install":
            install.docling(settings, print, only_documents=args.what == "documents")
        case "get":
            model = next(some for some in jobs.CATALOGUE if some.name == args.model)
            jobs.get(model, settings, print)
        case "delete":
            model = next(some for some in jobs.CATALOGUE if some.name == args.model)
            print(manage.delete(settings, model))


def status(settings: config.Settings) -> None:
    """Print the settings, what is kept, without the values, and what the reading model would use.

    `settings` must be those of the environment of this program.
    """
    from .models import auth  # loaded only when used: it adds 0.4 s to the start

    show_settings(settings)
    kept = auth.Kept(settings.auth)
    entries = {
        name: "a key" if "api_key" in entry else "a sign-in"
        for name, entry in kept.read().items()
        if "api_key" in entry or "refresh_token" in entry
    }
    print(f"kept in {settings.auth}:" if entries else f"nothing is kept in {settings.auth}")
    for name, what in entries.items():
        print(f"  {name}: {what}")
    print(model_line(settings))


def ask_person(question: str) -> bool:
    """Ask on the terminal. No terminal, no answer and Ctrl+C all count as no."""
    if not sys.stdin.isatty():
        print(f"{one_line(question)} Run it again with --yes to agree.", file=sys.stderr)
        return False
    try:
        return input(f"{one_line(question)} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _parts(shelf: intake.Shelf, numbers: Sequence[int]) -> str:
    is_wiki = any(shelf.cards[number].kind == "wiki" for number in numbers)
    return count(len(numbers), "part" if is_wiki else "file")


def show_sources(settings: config.Settings, words: Sequence[str] = ()) -> None:
    """Print the sources with their size and what is odd with them.

    The sources of an added folder are one line. With `words` every source whose name has all of
    them is printed instead.
    """
    stock = intake.Stock(settings)
    shelf, size, odd = stock.shelf, stock.size, stock.odd
    if not shelf.folders and not settings.library_on:
        print("There is no source yet: run `epistegraph add FILE`.")
        return
    shown = 0
    for number, folder in shelf.folders.items():
        card = shelf.cards.get(number)
        name = card.name if card else folder.name.partition(" ")[2]
        if words:
            if not has(name, words):
                continue
        elif card and card.folder:
            continue
        shown += 1
        if card is None:
            text = "(not read to its end: run `add` with its file again)"
        else:
            text = f"{count(card.pages, source.unit(card.kind))}, {size([number])}"
            text += "".join(f"  ({some})" for some in odd(number))
        print(one_line(f"{number:>3}  {name}  {text}"))
    for root in () if words else shelf.roots:
        shown += 1
        numbers = shelf.within(root)
        counts: dict[str, int] = {}
        for some in (some for number in numbers for some in odd(number)):
            counts[some] = counts.get(some, 0) + 1
        text = "".join(f"  ({number:,}: {some})" for some, number in counts.items())
        print(one_line(f"  +  {root}  {_parts(shelf, numbers)}, {size(numbers)}{text}"))
    if settings.library_on:
        try:
            shown += _show_far(settings, words)
        except far.Away as error:
            print(one_line(f"The sources on another computer are not shown: {error}"))
            return
    if not shown:
        print("No source has these words in its name.")


def _show_far(settings: config.Settings, words: Sequence[str]) -> int:
    """Print the sources on the other computer. Returns how many lines. Raises `Away`."""
    library = far.of(settings)
    try:
        cards = library.cards()
        doing = library.doing()
    finally:
        library.close()
    groups: dict[str, list[int]] = {}
    for name, numbers in intake.grouped({number: card for number, (card, _) in cards.items()}):
        folder = cards[numbers[0]][0].folder
        if words or not folder or cards[numbers[0]][0].kind == "wiki":
            groups[f"{numbers[0]} {name}"] = list(numbers)
        else:
            groups.setdefault(folder, []).extend(numbers)
    shown = 0
    for some, numbers in groups.items():
        first = cards[numbers[0]][0]
        in_folder = some == first.folder
        name = some if in_folder else some.partition(" ")[2]
        if not has(name, words):
            continue
        shown += 1
        text = count(sum(cards[number][1] for number in numbers), "passage")
        if in_folder:
            text = f"{count(len(numbers), 'file')}, {text}"
        at = "  +  " if in_folder else f"{numbers[0]}"
        if not in_folder and len(numbers) > 1:
            at += f"-{numbers[-1]}"
        owner = library.owner(numbers[0])
        whose = "" if library.is_mine(numbers[0]) or owner == library.host else f", from {owner}"
        print(one_line(f"{at}  {name}  on {library.host}{whose}, {text}"))
    if doing:
        print(one_line(f"{library.host} is reading at the moment: {doing}"))
    return shown


def remove(names: Sequence[str], settings: config.Settings, agree: Callable[[str], bool]) -> None:
    """Remove sources, or all of an added folder, when `agree` consents.

    Each of `names` is the name or the number of a source, or the path of a folder. Its passages go
    away. The files that they were made from stay. What is on the other computer is removed there.
    Raises ValueError when there is no such source.
    """
    if len(names) > 1:  # as another computer asks for them
        shelf = intake.Shelf(settings.sources)
        numbers = [int(name) for name in names if re.fullmatch("[0-9]+", name)]
        if len(numbers) < len(names) or (odd := set(numbers) - shelf.folders.keys()):
            what = next(iter(set(names) - set(map(str, numbers))), "") or min(odd)
            raise ValueError(f"there is no source with the number {what}")
        if not agree(f"This removes {count(len(numbers), 'source')}. Remove them?"):
            sys.exit("Nothing was removed.")
        intake.take_out(numbers, shelf, settings)
        print(f"{count(len(numbers), 'source')} removed.")
        return
    name = names[0]
    shelf = intake.Shelf(settings.sources)
    root = Path(os.path.abspath(Path(name).expanduser()))
    names = {
        number: shelf.cards[number].name if number in shelf.cards else folder.name.partition(" ")[2]
        for number, folder in shelf.folders.items()
    }
    named = [
        number for number, some in names.items() if normalize("NFC", some) == normalize("NFC", name)
    ]
    if not named and re.fullmatch("[0-9]+", name) and int(name) in shelf.folders:
        named = [int(name)]
    if not named and (named := shelf.within(root)):
        text = f"This removes the {count(len(named), 'source')} of {root}"
    elif named:
        text = f"This removes {names[named[0]]}"
    elif settings.library_on:
        _remove_far(name, root, settings, agree)
        return
    else:
        raise ValueError(f"there is no source {name!r}, `epistegraph sources` lists them")
    if settings.map.is_file():
        known = source.known(settings.map)
        passages = sum(known[number][1] for number in named if number in known)
        text += f" with {count(passages, 'passage')}"
    files_stay = "The file it was made from stays" if len(named) == 1 else "The files stay"
    if not agree(f"{text}. {files_stay}. Remove {'it' if len(named) == 1 else 'them'}?"):
        sys.exit("Nothing was removed.")
    intake.take_out(named, shelf, settings)
    print(one_line(f"{names[named[0]] if len(named) == 1 else root} is removed."))


def _remove_far(
    name: str, root: Path, settings: config.Settings, agree: Callable[[str], bool]
) -> None:
    """Remove a source, a wiki or a folder that is on the other computer."""
    host = settings.library_on
    library = far.of(settings)
    try:
        cards = {number: card for number, (card, _) in library.cards().items()}
        sizes = {number: size for number, (_, size) in library.cards().items()}
        mine = {number for number in cards if library.is_mine(number)}
    finally:
        library.close()
    plain = normalize("NFC", name)
    found: tuple[int, ...] = ()
    if re.fullmatch("[0-9]+", name) and int(name) in cards:
        found = (int(name),)
    for title, numbers in intake.grouped(cards):
        if not found and normalize("NFC", title) == plain:
            found = numbers
    if not found:
        found = tuple(n for n in sorted(mine) if str(root) in (cards[n].folder, cards[n].file))
    if not found:
        raise ValueError(f"there is no source {name!r}, `epistegraph sources` lists them")
    what = cards[found[0]].name if len(found) == 1 else f"the {len(found)} sources of {name}"
    passages = count(sum(sizes[number] for number in found), "passage")
    text = f"This removes {what} with {passages} from {host}"
    sent = mine >= set(found)
    text += ", and the copy there. Your file stays here" if sent else ""
    if not agree(f"{text}. Remove {'it' if len(found) == 1 else 'them'}?"):
        sys.exit("Nothing was removed.")
    if there.run(host, ["remove", "--yes", *(str(number - far.FAR) for number in found)]):
        raise RuntimeError(f"{host} did not remove it")
    with Store(settings.state, settings.map.stem) as store:
        libraries.leave_out(store, found)


def add(
    paths: Sequence[Path],
    settings: config.Settings,
    where: str | None,
    agree: Callable[[str], bool],
    *,
    formulas: bool,
    again: bool,
    listed: dict[Path, list[Path]] | None = None,
) -> int:
    """Read files into the library here or on the other computer. Returns the exit code.

    What was added before stays where it is, unless `where` says another place. Something new goes
    to the place of the setting `add_to`. Without `paths` the folders in both places are looked
    through again.
    """
    if where == config.THERE and not settings.library_on:
        raise ValueError(
            "no other computer is set: `epistegraph set library_on HOST` names it as ssh does"
        )
    here, away = list(paths), []
    if settings.library_on and where != config.HERE:
        here, away = _places(paths, settings, where)
    if here and listed is None:
        settings = _prepare(here, settings, agree)
    missed = 0
    folders = not paths and where != config.THERE
    if here or folders and (not away or intake.Shelf(settings.sources).roots):
        with system.alone(settings.busy):
            done, missed = intake.add(
                here, settings, formulas=formulas, again=again, agree=agree, listed=listed
            )
            if done:
                with plain_errors(
                    "The files are read and kept, but the building",
                    "; `epistegraph build` goes on later",
                ):
                    intake.build(settings)
    code = 0
    if away:
        code = sending.add(away, settings, formulas=formulas, again=again, agree=agree)
    return code or int(missed > 0)


def _prepare(
    paths: Sequence[Path], settings: config.Settings, agree: Callable[[str], bool]
) -> config.Settings:
    """Offer what is missing to read these files on this computer, and return the new settings."""
    from .models import setup  # loaded only when used

    if lacks := setup.lacks(settings):
        if not agree(setup.question(settings, lacks)):
            raise ValueError(
                "nothing was read, because no model is set up. `epistegraph models use` lets it "
                "run elsewhere"
            )
        setup.models(settings, lacks, print)
        settings = config.read()
    if install.lacks_docling(settings):
        kinds = setup.kinds_of(paths, settings)
        what = setup.lacks_reader(settings, kinds)
        about = install.docling_size() if what == "pdf" else "about 200 MB"
        some = "PDF files and pictures" if what == "pdf" else "such documents"
        if what and agree(f"Reading {some} needs Docling. Install it, {about}?"):
            install.docling(settings, print, only_documents=what == "documents")
    return settings


def set_up(settings: config.Settings, agree: Callable[[str], bool], pdf: bool) -> None:
    """Get what is missing to search on this computer, and with `pdf` to read every file."""
    from .models import setup  # loaded only when used

    lacks = setup.lacks(settings)
    if lacks and agree(setup.question(settings, lacks)):
        setup.models(settings, lacks, print)
        settings, lacks = config.read(), []
    if pdf and install.lacks_docling(settings):
        about = install.docling_size()
        if agree(f"PDF files, pictures and Office files are read by Docling. Install it, {about}?"):
            install.docling(settings, print)
    if lacks:
        return
    setup.build(settings)
    print("Files can be read and searched.")
    if not settings.read_model:
        print(
            "One thing is left, the model that chooses the passages: `epistegraph set read_model "
            "claude-agent:MODEL` takes the sign-in of Claude Code, and /model on the screen shows "
            "what else you can use."
        )


def _places(
    paths: Sequence[Path], settings: config.Settings, where: str | None
) -> tuple[list[Path], list[Path]]:
    """Which of the paths belong to this computer, and which to the other one."""
    if paths and where == config.THERE:
        return [], list(paths)
    library = far.of(settings)
    try:
        cards = [card for number, (card, _) in library.cards().items() if library.is_mine(number)]
        running = "" if paths else library.doing()
    except far.Away as error:
        if where == config.THERE or paths and settings.add_to == config.THERE:
            raise
        print(one_line(f"Only this computer is looked at: {error}"), file=sys.stderr)
        return list(paths), []
    finally:
        library.close()
    roots = {card.folder for card in cards if card.folder}
    if not paths:
        if running:
            print(f"{settings.library_on} is reading at the moment:")
            sending.follow(settings)
        if where == config.THERE and not roots:
            raise ValueError(f"no folder of this computer was added on {settings.library_on} yet")
        return [], [Path(root) for root in sorted(roots)]
    shelf = intake.Shelf(settings.sources)
    known_here = {normalize("NFC", str(root)) for root in shelf.roots} | shelf.by_file.keys()
    known_there = roots | {card.file for card in cards}
    here, away = [], []
    for path in paths:
        full = os.path.abspath(path)
        if normalize("NFC", full) in known_here:
            here.append(path)
        elif full in known_there or settings.add_to == config.THERE:
            away.append(path)
        else:
            here.append(path)
    return here, away


def show_libraries(
    settings: config.Settings, name: str | None, sources: Sequence[int], drop: bool
) -> None:
    """List the libraries or the sources of one. With `sources` it gets these, `drop` removes it."""
    need_library(settings)
    with at_desk(settings, "") as desk:
        cards = {number: card for number, (card, _) in desk.cards().items()}
    with Store(settings.state, settings.map.stem) as store:
        if name is None:
            for some in libraries.every(store):
                print(one_line(f"{some.name}  {count(len(some.sources), 'source')}"))
            if not libraries.every(store):
                print("There is no library yet: `epistegraph libraries NAME NUMBER …` makes one.")
            return
        if drop:
            libraries.drop(store, libraries.named(store, name).id)
            print(one_line(f"The library {name} is removed. Its sources stay."))
            return
        if unknown := [number for number in sources if number not in cards]:
            raise ValueError(f"there is no source {unknown[0]}, `epistegraph sources` lists them")
        found = libraries.put(store, name, sources) if sources else libraries.named(store, name)
    print(one_line(f"{found.name}: {count(len(found.sources), 'source')}"))
    for number in found.sources:
        print(one_line(f"{number:>3}  {cards[number].name if number in cards else 'not there'}"))


def show_held(person: str, words: Sequence[str], settings: config.Settings) -> None:
    """Print what the person noted as known, each with its number."""
    with Store(settings.state, settings.map.stem) as store:
        found = trail.known(store, person)
    shown = [some for some in found if has(some[1], words)]
    for number, text, at in shown:
        print(f"{number:>5}  {at[:10]}  {one_line(text)}")
    if not found:
        print("Nothing is noted as known yet: Ctrl+K in the `tui` notes a passage.")
    elif not shown:
        print("Nothing that is known has these words.")


def show_left(person: str, library: str | None) -> None:
    """Print what is still open in the searches, below the question of each."""
    settings = config.read()
    need_library(settings)
    with at_desk(settings, person) as desk:
        if library:
            with Store(settings.state, settings.map.stem) as store:
                desk.library = libraries.named(store, library)
        found = desk.left()
    number = None
    for some in found:
        if some.search != number:
            number = some.search
            print(f"{number:>4}  {one_line(some.question)}")
        if some.need is None:
            print("        you wrote no reasoning yet")
        else:
            said = "not found" if some.looked else "not looked for yet"
            words = f"“{one_line(some.words)}”" if some.words else "the question"
            print(f"        {words}  {said}, in {some.title}")
    if not found:
        print("Nothing is open.")


def forget(person: str, number: int, settings: config.Settings) -> None:
    """Take back that the person knows something. Raises ValueError when they do not."""
    with Store(settings.state, settings.map.stem) as store:
        text = {id: text for id, text, _ in trail.known(store, person)}.get(number, "")
        trail.know(store, person, number, False)
    print(one_line(f"Not noted as known any more: {text}"))


@contextmanager
def plain_errors(what: str, then: str = "") -> Iterator[None]:
    """End the program with one sentence when an expected error is raised inside.

    The sentence is `what`, the reason, and `then`.
    """
    try:
        yield
    except (embedding.Refused, RuntimeError, ValueError, OSError, sqlite3.Error) as error:
        sys.exit(f"{what} stopped: {why_failed(error)}{then}")


def show_log() -> None:
    """Send the log of the engine to stderr, so that the person sees each paid call.

    The logs of other packages stay silent.
    """
    log = logging.getLogger("epistegraph")
    # A second call replaces the handler of the first, so no line is printed twice.
    for old in [handler for handler in log.handlers if handler.name == "epistegraph"]:
        log.removeHandler(old)
    handler = logging.StreamHandler()
    handler.name = "epistegraph"
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def run_there(words: Sequence[str], settings: config.Settings) -> int:
    """Run a command of Epistegraph on the computer that holds the further library.

    Without a command this Epistegraph is put there, or the one there is brought up to date.
    """
    host = settings.library_on
    if not host:
        raise ValueError(
            "no other computer is set: `epistegraph set library_on HOST` names it as ssh does"
        )
    if not words:
        there.install(host, print)
        print(f"Epistegraph is ready on {host}.")
        return 0
    # With a terminal there, Ctrl+C stops the program there too.
    terminal = ["-t"] if sys.stdin.isatty() else []
    command = f"{there.PROGRAM} {shlex.join(words)}"
    try:
        return subprocess.run(["ssh", *terminal, "--", host, command]).returncode
    except KeyboardInterrupt:
        return 130


def numbers_of(text: str) -> range:
    """The numbers that "7" or "7-12" stands for."""
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def user_path(text: str) -> Path:
    return Path(text).expanduser()


def main(argv: list[str] | None = None) -> None:
    """Run the command with these arguments, or with those of the command line."""
    parser = argparse.ArgumentParser(
        prog="epistegraph",
        description="Epistegraph: a search engine that shows which passages a question rests on.",
    )
    commands = parser.add_subparsers(dest="command")

    adding = commands.add_parser("add", help="read files and folders and put them into the map")
    adding.add_argument(
        "files",
        nargs="*",
        type=user_path,
        metavar="PATH",
        help="a file (PDF, Office, web page, EPUB, mail, picture, text, code, the export of a "
        "wiki) or a folder; without one, what is new or changed in the folders that were added",
    )
    adding.add_argument(
        "--formulas", action="store_true", help="read formulas as LaTeX from their pictures (slow)"
    )
    adding.add_argument(
        "--again",
        action="store_true",
        help="read a file again that did not change, or a new edition of one with its name",
    )
    places = adding.add_mutually_exclusive_group()
    places.add_argument(
        "--there",
        dest="where",
        action="store_const",
        const=config.THERE,
        help="send the files to the computer of the setting library_on, and read and keep them "
        "there",
    )
    places.add_argument(
        "--here",
        dest="where",
        action="store_const",
        const=config.HERE,
        help="read them on this computer, also when the setting add_to is `there`",
    )
    # Used by `receive` only: the files that another computer has chosen.
    adding.add_argument("--listed", type=user_path, help=argparse.SUPPRESS)
    building = commands.add_parser(
        "build", help="bring the map up to date with the sources, with a vector for every passage"
    )
    building.add_argument(
        "--again",
        action="store_true",
        help="split sources into passages again that an earlier version has split",
    )
    listing = commands.add_parser("sources", help="list the sources")
    listing.add_argument("words", nargs="*", metavar="WORD", help="only names with all these words")
    removing = commands.add_parser("remove", help="remove a source or a folder, but no file")
    removing.add_argument(
        "source", nargs="+", metavar="SOURCE", help="its number, its name, or the added folder"
    )
    for some in (adding, removing):
        some.add_argument("--yes", action="store_true", help="agree without being asked")
    asking = commands.add_parser("ask", help="find the passages that a question rests on")
    asking.add_argument(
        "--after", type=int, metavar="NUMBER", help="the search that the question goes on from"
    )
    asking.add_argument(
        "--on",
        type=int,
        metavar="PASSAGE",
        help="the passage of that search it is about, as `show` numbers it",
    )
    asking.add_argument("--library", metavar="NAME", help="search only in this library")
    asking.add_argument("question", metavar="QUESTION")
    grouping = commands.add_parser("libraries", help="list the libraries, or make or remove one")
    grouping.add_argument("name", nargs="?", metavar="NAME", help="the library to show or change")
    grouping.add_argument(
        "sources",
        nargs="*",
        type=numbers_of,
        metavar="NUMBER",
        help="its sources, as in `sources`: 7, or 7-12 for several",
    )
    grouping.add_argument("--remove", action="store_true", help="remove it, but not its sources")
    showing = commands.add_parser("show", help="show a search again")
    showing.add_argument("number", type=int, metavar="NUMBER", help="as `searches` shows it")
    for some in (asking, showing):
        some.add_argument("--json", action="store_true", help="print the whole search as JSON")
    writing = commands.add_parser(
        "reason", help="write your own reasoning, and see your sources beside it"
    )
    writing.add_argument("number", type=int, metavar="NUMBER", help="the search it belongs to")
    writing.add_argument(
        "--on", type=int, metavar="PASSAGE", help="the passage it is about, as `show` numbers it"
    )
    writing.add_argument("text", metavar="TEXT")
    computing = commands.add_parser("compute", help="compute integrals, equations and more")
    computing.add_argument("text", help="words, LaTeX, or as in 'integrate(x*exp(-x), (x, 0, oo))'")
    computing.add_argument("--in", dest="number", type=int, help="the search it belongs to")
    computing.add_argument("--yes", action="store_true", help="compute what a model wrote at once")
    computing.add_argument("--json", action="store_true")
    past = commands.add_parser("searches", help="list your searches")
    past.add_argument("words", nargs="*", metavar="WORD", help="only what has all these words")
    past.add_argument(
        "--remove",
        type=int,
        nargs="+",
        metavar="NUMBER",
        help="remove these searches, with all that was asked from them and written in them",
    )
    past.add_argument("--yes", action="store_true", help="remove them without a question")
    screen = commands.add_parser("tui", help="search on a screen, and open each source")
    leaving = commands.add_parser("open", help="show what is still open in all your searches")
    leaving.add_argument("--library", metavar="NAME", help="only searches in this library")
    holding = commands.add_parser("held", help="show what you noted as known")
    holding.add_argument("words", nargs="*", metavar="WORD", help="only what has all these words")
    forgetting = commands.add_parser("forget", help="take back that you know something")
    forgetting.add_argument("number", type=int, metavar="NUMBER", help="as `held` shows it")
    for some in (asking, showing, writing, past, screen, leaving, holding, forgetting, computing):
        some.add_argument("--person", default="me", metavar="NAME", help="whose searches")
    signing = commands.add_parser("login", help="keep a key or a sign-in for a provider")
    signing.add_argument(
        "provider",
        metavar="PROVIDER",
        help="as in provider:model, such as ollama or openai",
    )
    leaving = commands.add_parser("logout", help="remove what is kept for a provider")
    leaving.add_argument("provider", metavar="PROVIDER")
    setting = commands.add_parser("set", help="keep a setting, or remove it")
    setting.add_argument(
        "name", choices=config.NAMES, metavar="NAME", help=f"one of {', '.join(config.NAMES)}"
    )
    setting.add_argument(
        "value", nargs="?", metavar="VALUE", help="without it the setting is removed"
    )
    managing = commands.add_parser(
        "models", help="see and change which model does what, and where it runs"
    )
    doing = managing.add_subparsers(dest="doing", metavar="ACTION")
    names = [job.name for job in jobs.JOBS]
    starting = doing.add_parser("setup", help="put what is needed on this computer, step by step")
    starting.add_argument(
        "--without-pdf", action="store_true", help="only the models, which is much smaller"
    )
    starting.add_argument("--yes", action="store_true", help="agree without being asked")
    using = doing.add_parser("use", help="let a job be done by another model or in another place")
    using.add_argument("job", choices=names)
    using.add_argument(
        "place",
        metavar="PLACE",
        help="`here` for this computer, the name of a computer for ssh, or the address of a server",
    )
    using.add_argument(
        "model",
        nargs="?",
        metavar="MODEL",
        help="here: a name from `models list` or a GGUF file; elsewhere: its name on the server",
    )
    using.add_argument("--url", help="with ssh: the address of the server as that computer sees it")
    using.add_argument("--yes", action="store_true", help="agree without being asked")
    for name, about in (
        ("start", "start the server of a job on the other computer"),
        ("stop", "stop it"),
        ("key", "keep a key for the server of a job, or remove it with an empty one"),
    ):
        doing.add_parser(name, help=about).add_argument("job", choices=names)
    installing = doing.add_parser(
        "install",
        help="install Docling: `pdf` for every kind of file, `documents` for all but PDF files "
        "and pictures, which is much smaller",
    )
    installing.add_argument("what", choices=["pdf", "documents"])
    doing.add_parser("list", help="list the models that can run on this computer")
    for name, about in (
        ("get", "download a model without using it"),
        ("delete", "remove the files of a downloaded model"),
    ):
        doing.add_parser(name, help=about).add_argument(
            "model", choices=[model.name for model in jobs.CATALOGUE], metavar="MODEL"
        )
    elsewhere = commands.add_parser(
        "there",
        help="run a command on the computer of the setting library_on, such as `there sources`; "
        "without one, put this Epistegraph there",
    )
    elsewhere.add_argument("words", nargs=argparse.REMAINDER, metavar="COMMAND")
    commands.add_parser("serve", help="answer another computer that asks this one with ssh")
    receiving = commands.add_parser("receive", help="read files that another computer sends")
    receiving.add_argument("--version", action="store_true", help="only say which version this is")
    commands.add_parser(
        "status", help="show the settings, what is kept and what the reading model would use"
    )

    system.listen()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    if args.command != "tui":  # its lines would be written over the screen
        show_log()
    agree = (lambda question: True) if getattr(args, "yes", False) else ask_person
    match args.command:
        case "add":
            with plain_errors("The reading"):
                paths, listed = args.files, None
                if args.listed:
                    asked = json.loads(args.listed.read_text(encoding="utf-8"))
                    args.formulas, args.again = asked["formulas"], asked["again"]
                    paths = [Path(path) for path in asked["paths"]]
                    listed = {Path(k): [Path(f) for f in v] for k, v in asked["listed"].items()}
                try:
                    code = add(
                        paths,
                        config.read(),
                        args.where,
                        agree,
                        formulas=args.formulas,
                        again=args.again,
                        listed=listed,
                    )
                except KeyboardInterrupt:
                    sys.exit("\nThe reading was given up. The same command goes on with it.")
            if code:
                sys.exit(code)
        case "build":
            with plain_errors("The building"):
                settings = config.read()
                with system.alone(settings.busy):
                    intake.build(settings, again=args.again)
        case "sources":
            with plain_errors("The command"):
                show_sources(config.read(), args.words)
        case "libraries":
            with plain_errors("The command"):
                numbers = [number for some in args.sources for number in some]
                show_libraries(config.read(), args.name, numbers, args.remove)
        case "remove":
            with plain_errors("The removing"):
                try:
                    settings = config.read()
                    with system.alone(settings.busy):
                        remove(args.source, settings, agree)
                except KeyboardInterrupt:
                    sys.exit("\nThe removing was given up. The same command does the rest.")
        case "open":
            with plain_errors("The command"):
                show_left(args.person, args.library)
        case "held":
            with plain_errors("The command"):
                show_held(args.person, args.words, config.read())
        case "forget":
            with plain_errors("The command"):
                forget(args.person, args.number, config.read())
        case "ask":
            with plain_errors("The run"):
                try:
                    ask(args.question, args.person, args.after, args.json, args.library, args.on)
                except KeyboardInterrupt:
                    sys.exit("\nThe search was given up. What was found until then is kept.")
        case "show":
            with plain_errors("The command"):
                show(args.number, args.person, args.json)
        case "reason":
            with plain_errors("The command"):
                reason(args.number, args.on, args.text, args.person)
        case "compute":
            with plain_errors("The computing"):
                compute(args.text, args.number, args.yes, args.json, args.person)
        case "searches":
            with plain_errors("The command"):
                if args.remove:
                    remove_searches(args.person, args.remove, config.read(), agree)
                else:
                    show_searches(args.person, args.words, config.read())
        case "tui":
            with plain_errors("The screen"):
                tui(args.person)
        case "login":
            with plain_errors("The login"):
                try:
                    login(args.provider, config.read())
                except KeyboardInterrupt:
                    sys.exit("\nThe login was given up.")
        case "logout":
            with plain_errors("The command"):
                logout(args.provider, config.read())
        case "set":
            with plain_errors("The command", "; nothing was changed"):
                set_value(args.name, args.value)
        case "models":
            with plain_errors("The command"):
                try:
                    manage_models(args, config.read(), agree)
                except KeyboardInterrupt:
                    sys.exit("\nStopped. The same command goes on with it.")
        case "there":
            with plain_errors("The command"):
                sys.exit(run_there(args.words, config.read()))
        case "serve":
            answers, sys.stdout = sys.stdout, sys.stderr
            far.serve(config.read(), sys.stdin, answers)
        case "receive":
            settings = config.read()
            if args.version:
                print(there.version(), "busy" if system.is_taken(settings.busy) else "")
                return
            answers, sys.stdout = sys.stdout, sys.stderr
            sending.receive(settings, sys.stdin.buffer, answers)
        case "status":
            with plain_errors("The command"):
                status(config.read())
