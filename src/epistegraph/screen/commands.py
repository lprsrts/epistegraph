"""The slash commands of `epistegraph tui`, each with the pickers that it opens."""

import dataclasses
import re
import time
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .. import config
from ..models import download, install, jobs, manage, setup
from ..sources import far, figures, files, intake, libraries, source
from ..sources.passage import Place
from ..wording import count, why_failed
from . import looks
from .picker import Choice, Picker

if TYPE_CHECKING:
    from .tui import Tui

_ABOUT = {
    "home": "the folder with your sources, searches and everything made from them",
    "most_calls": "follow the phrases by itself, with this many calls to the model at the most",
    "read_model": "the model that selects and connects the passages",
    "library_on": "another computer that holds a further library, by its name for ssh",
    "add_to": "where new files are read and kept: here, or there on that computer",
    "reader": "the Python with Docling, which reads PDF files",
}
_LOOKS = {
    "night": "dark, in the colours of the owl",
    "paper": "light, the same by day",
    looks.TERMINAL: "the background and the colours of your terminal",
}
_ANOTHER = "another provider"  # the last line of the models


@dataclass(frozen=True, slots=True)
class Command:
    name: str
    about: str
    run: Callable[[], None]


def _looks() -> list[Choice]:
    """The themes to choose from."""
    choices = []
    for name in looks.NAMES:
        kind = "dark" if name in looks.THEMES and looks.THEMES[name].dark else "light"
        choices.append(Choice(name, name, _LOOKS.get(name, kind)))
    return choices


class Commands:
    def __init__(self, app: "Tui") -> None:
        self._app = app
        self.every = [
            Command("new", "go to the top, for a question of its own", app.action_new),
            Command("tree", "see the whole tree, and find a text in it", app.action_overview),
            Command("searches", "go to an earlier question", self.searches),
            Command("open", "see what is still open below all your questions", self.open),
            Command("library", "choose what is searched, or make a library", self.library),
            Command(
                "reason",
                "write your own reasoning, and see your sources beside it",
                app.action_reason,
            ),
            Command(
                "compute",
                "integrals, equations and more, in words or LaTeX",
                app.start_sum,
            ),
            Command("model", "choose the model that selects the passages", self.model),
            Command("setup", "put what is needed on this computer", self.setup),
            Command("models", "see and change every model, and where it runs", self.every_model),
            Command("sources", "see, open, add or remove books and files", self.sources),
            Command("add", "read files or a folder", self.add),
            Command("known", "see what you noted as known, and take it back", self.known),
            Command("status", "what is ready, and what the last work did", self.status),
            Command("theme", "change the colours of the screen", self.theme),
            Command("settings", "see and change every setting", self.settings),
            Command("login", "sign in, or keep a key for a model provider", self.login),
            Command("logout", "remove a kept key or sign-in", self.logout),
            Command("stop", "stop the work", self.stop),
            Command("help", "the keys", self.help),
            Command("quit", "leave", app.exit),
        ]
        self.menu = Picker(
            "Commands",
            lambda command: command.run(),
            [Choice(some, f"/{some.name}", some.about) for some in self.every],
            always=True,
            quiet=True,
        )

    def named(self, name: str) -> Command | None:
        return next((some for some in self.every if some.name == name.casefold()), None)

    def _soon(self, picker: Picker, look: Callable[[], Sequence[Choice]]) -> None:
        """Show a picker at once, and its choices when they are looked up."""

        def put(choices: Sequence[Choice]) -> None:
            picker.choices, picker.loading = choices, ""
            self._app.refresh_picker(picker)

        picker.loading = picker.loading or "One moment …"
        self._app.pick(picker)
        self._app.later(look, put)

    def _sure(self, question: str, yes: str, run: Callable[[], None], back: Callable | None = None):
        """Ask before something that cannot be taken back. The first choice is not to do it."""
        choices = [Choice(None, "No", "leave it as it is"), Choice(run, "Yes", yes)]
        self._app.pick(Picker(question, lambda run: run() if run else None, choices, back=back))

    # Searches and what is known.

    def searches(self) -> None:
        def listed() -> list[Choice]:
            return [
                Choice(
                    some.id,
                    f"{'  ' * some.depth}{some.question}",
                    f"{some.at[:10]}  {some.library}",
                )
                for some in self._app.desk.kept()
            ]

        where = f" in {self._app.desk.library.name}" if self._app.desk.library else ""
        picker = Picker(f"Your searches{where}", self._app.load, listed(), none="None yet.")
        picker.drop, picker.renew = self._app.remove_question, listed
        self._app.pick(picker)

    def open(self) -> None:
        def look() -> list[Choice]:
            choices = []
            for some in self._app.desk.left():
                if some.need is None:
                    title, about = some.question, "you wrote no reasoning yet"
                else:
                    title = f"“{some.words}”" if some.words else some.question
                    said = "not found" if some.looked else "not looked for yet"
                    about = f"{said}, in {some.title}"
                choices.append(Choice(some, title, about))
            return choices

        where = f" in {self._app.desk.library.name}" if self._app.desk.library else ""
        picker = Picker(
            f"Still open{where}",
            lambda some: self._app.load(some.search, some.need),
            none="Nothing is open.",
        )
        self._soon(picker, look)

    def known(self) -> None:
        choices = [
            Choice(id, " ".join(text.split()), at[:10]) for id, text, at in self._app.desk.known()
        ]
        none = "Nothing yet. Ctrl+K on a passage notes that you know it."
        self._app.pick(Picker("What you know", self._one_known, choices, none=none))

    def _one_known(self, node: int) -> None:
        def forget() -> None:
            self._app.desk.forget(node)
            self._app.reload()
            self._app.say("Not noted as known any more.")

        def show() -> None:
            self._app.say("Opening it …")
            self._app.later(lambda: self._app.desk.show_known(node), self._app.say)

        text = {id: text for id, text, _ in self._app.desk.known()}[node]
        choices = [
            Choice(show, "Open", "the passage in its source"),
            Choice(forget, "Take back", "later searches follow its phrases again"),
        ]
        self._app.pick(Picker(text, lambda run: run(), choices, back=self.known))

    # Libraries.

    def library(self) -> None:
        desk = self._app.desk
        now = desk.library.id if desk.library else None
        made = desk.libraries()
        choices = [Choice(None, "All sources", "chosen now" if now is None else "")]
        for some in made:
            about = count(len(some.sources), "source") + (" · chosen now" if some.id == now else "")
            choices.append(Choice(some, some.name, about))
        choices.append(Choice("new", "New library …", "a name, and the sources that belong to it"))
        if made:
            choices.append(
                Choice("change", "Change a library …", "its sources, its name, or remove")
            )

        def done(chosen: Any) -> None:
            if chosen == "new":
                self._new_library()
            elif chosen == "change":
                again = [Choice(some, some.name) for some in made]
                self._app.pick(
                    Picker("Change which library?", self._change, again, back=self.library)
                )
            else:
                self._choose(chosen)

        self._app.pick(Picker("What should be searched?", done, choices))

    def _choose(self, library: libraries.Library | None) -> None:
        self._app.desk.choose(library)
        self._app.show_bar()
        self._app.relist()
        name = f"only in {library.name}" if library else "in all sources"
        self._app.say(f"The next questions are searched {name}.")

    def _new_library(self, sources: Sequence[int] = ()) -> None:
        def named(name: str) -> None:
            if any(name.casefold() == some.name.casefold() for some in self._app.desk.libraries()):
                self._app.say(f"There is a library {name} already.")
                self._new_library(sources)
            elif sources:
                self._choose(self._app.desk.put_library(name, sources))
            else:
                self._tick(name, (), lambda some: self._choose(some))

        self._app.pick(
            Picker("A name for the library, such as a course or an exam", free=named, done=named)
        )

    def _tick(
        self, name: str, sources: Sequence[int], then: Callable[[libraries.Library], None]
    ) -> None:
        def done(groups: list[tuple[int, ...]]) -> None:
            ticked = [number for numbers in groups for number in numbers]
            if not ticked:
                self._app.say("A library needs at least one source: Space ticks one.")
                self._tick(name, ticked, then)
                return
            then(self._app.desk.put_library(name, ticked))

        chosen = set(sources)
        picker = Picker(f"Sources of {name}", done, ticks=[], none="No source is there yet.")

        def look() -> list[Choice]:
            cards = self._app.desk.cards()
            groups = intake.grouped({number: card for number, (card, _) in cards.items()})
            choices = [
                Choice(numbers, name, self._about(cards, numbers)) for name, numbers in groups
            ]
            picker.ticks[:] = [some.value for some in choices if chosen & set(some.value)]
            return sorted(choices, key=lambda some: some.value not in picker.ticks)

        self._soon(picker, look)

    def _about(self, cards: Mapping[int, tuple[source.Card, int | None]], numbers: Sequence[int]):
        """The size of sources that are shown as one, and where they are."""
        card, _ = cards[numbers[0]]
        if not far.is_far(numbers[0]):
            return _size(card) if len(numbers) == 1 else count(len(numbers), "part")
        passages = sum(cards[number][1] or 0 for number in numbers)
        return f"{count(passages, 'passage')} on {self._app.settings.library_on}"

    def _change(self, library: libraries.Library) -> None:
        def put(some: libraries.Library) -> None:
            self._app.show_bar()
            self._app.say(f"{some.name} has {count(len(some.sources), 'source')} now.")

        def name(new: str) -> None:
            self._app.desk.rename_library(library, new)
            self._app.show_bar()
            self._app.say(f"It is called {new} now.")

        def drop() -> None:
            self._app.desk.drop_library(library)
            self._app.show_bar()
            self._app.relist()
            self._app.say(f"The library {library.name} is removed. Its sources stay.")

        def rename() -> None:
            self._app.pick(Picker("Its new name", name, free=name, start=library.name))

        choices = [
            Choice(lambda: self._tick(library.name, library.sources, put), "Change its sources"),
            Choice(rename, "Rename it"),
            Choice(
                lambda: self._sure(
                    f"Remove {library.name}?", "its sources and searches stay", drop
                ),
                "Remove it",
                "its sources and searches stay",
            ),
        ]
        self._app.pick(Picker(library.name, lambda run: run(), choices, back=self.library))

    # Sources.

    def sources(self) -> None:
        def look() -> list[Choice]:
            stock = intake.Stock(self._app.settings)
            choices = [
                Choice(
                    "add",
                    "Add files or a folder …",
                    "PDF, Office, web, code …",
                ),
                Choice("update", "Look for changes", "in the folders you added"),
            ]
            for number, folder in stock.shelf.folders.items():
                card = stock.shelf.cards.get(number)
                if card is None:
                    name, about = folder.name.partition(" ")[2], "not read to its end"
                else:
                    odd = "".join(f" · {some}" for some in stock.odd(number))
                    name, about = card.name, f"{_size(card)}{odd}"
                choices.append(Choice(number, f"{number:>3}  {name}", about))
            if self._app.settings.library_on:
                cards = self._app.desk.cards()
                there = {n: card for n, (card, _) in cards.items() if far.is_far(n)}
                choices[2:2] = [
                    Choice(numbers, f"  +  {name}", self._about(cards, numbers))
                    for name, numbers in intake.grouped(there)
                ]
            return choices

        def done(chosen: Any) -> None:
            if chosen == "add":
                self.add()
            elif chosen == "update":
                self._app.run_job("Looking for changes", ["add"])
            elif isinstance(chosen, tuple):
                self._far_source(chosen)
            else:
                self._one_source(chosen)

        self._soon(Picker("Your sources", done), look)

    def _far_source(self, numbers: tuple[int, ...]) -> None:
        """What can be done with a source, or a whole wiki, on the other computer."""
        there, host = self._app.desk.there, self._app.settings.library_on

        card, _ = there.cards()[numbers[0]]  # they were asked for to show the list
        alone = len(numbers) == 1
        title = card.name if alone else card.title or card.name

        def show() -> None:
            place = Place(numbers[0] * source.PAGES + 1, "", 0)
            self._app.say(f"Opening {card.name} …")
            self._app.later(lambda: self._app.desk.show(place, card.name), self._app.say)

        def again() -> None:
            self._app.run_job(f"Reading {card.name}", ["add", "--again", "--there", card.file])

        def remove() -> None:
            self._app.run_job("Removing", ["remove", str(numbers[0]) if alone else title])

        choices = []
        mine = there.is_mine(numbers[0])
        if alone and not card.site:
            about = card.file if mine else f"it is fetched from {host}"
            choices.append(Choice(show, "Open the file", about))
        choices.append(
            Choice(lambda: self._new_library(numbers), "Make a library of it", "add others later")
        )
        if alone and mine and Path(card.file).is_file():
            choices.append(Choice(again, "Read it again", "after a change of the reading"))
        about = f"you are asked first, and only what is on {host} goes away"
        choices.append(Choice(remove, "Remove it", about))
        self._app.pick(Picker(title, lambda run: run(), choices, back=self.sources))

    def _one_source(self, number: int) -> None:
        library = intake.Shelf(self._app.settings.sources)
        card = library.cards.get(number)

        def remove() -> None:
            self._app.run_job("Removing", ["remove", str(number)])

        choices = [Choice(remove, "Remove it", "you are asked first, and the file stays")]
        if card:
            file = Path(card.file)
            again = lambda: self._app.run_job(f"Reading {card.name}", ["add", "--again", str(file)])  # noqa: E731
            choices = [
                Choice(lambda: self._app.open_file(file), "Open the file", str(file)),
                Choice(
                    lambda: self._new_library([number]), "Make a library of it", "add others later"
                ),
                Choice(again, "Read it again", "after a change of the reading"),
                *choices,
            ]
        name = card.name if card else f"Source {number}"
        self._app.pick(Picker(name, lambda run: run(), choices, back=self.sources))

    def add(self) -> None:
        def look(path: Path) -> None:
            def to_read() -> str:
                if path.is_file():
                    return f"Read {path.name}?"
                found = files.find(path, without=self._app.settings.home).files
                pdfs = sum(files.kind_of(file) == "pdf" for file in found)
                some = f", {pdfs:,} of them PDF" if pdfs else ""
                return f"Read {count(len(found), 'file')} in {path.name or path}{some}?"

            def ask(question: str) -> None:
                host = self._app.settings.library_on
                goes_on = "it goes on in the background, and /stop stops it"
                choices = [Choice([], "Yes", goes_on), Choice(None, "No")]
                if host:
                    sent = "the files are sent, and it goes on also when this computer sleeps"
                    places = [
                        Choice(["--there"], f"Yes, on {host}", sent),
                        Choice(["--here"], "Yes, on this computer", goes_on),
                    ]
                    if self._app.settings.add_to == config.HERE:
                        places.reverse()
                    choices[:1] = places

                def done(where: list[str] | None) -> None:
                    if where is not None:
                        self._app.run_job(f"Reading {path.name}", ["add", *where, str(path)])

                self._app.pick(Picker(question, done, choices, back=self.add))

            self._app.say("Counting the files …")
            self._app.later(to_read, ask)

        self._app.pick(Picker("Which file or folder? Space opens a folder", look, files=True))

    # The first start.

    def setup(self) -> None:
        """Offer to get what is missing on this computer."""
        settings = self._app.settings

        def run(*args: str) -> None:
            self._app.run_job("Setting up", ["models", "setup", *args, "--yes"])
            if not settings.read_model:  # the person can choose it in the meantime
                self.model()

        def look() -> list[Choice]:
            lacks, no_docling = setup.lacks(settings), install.lacks_docling(settings)
            choices = []
            if no_docling:
                about = f"downloads {setup.size(settings, lacks, docling=True)}"
                choices.append(Choice(run, "PDF, Office, text and code", about))
            if lacks:
                title = "Only text and code" if no_docling else "Set it up"
                about = f"downloads {setup.size(settings, lacks)}"
                choices.append(Choice(partial(run, "--without-pdf"), title, about))
                about = "you say where"
                choices.append(Choice(self.every_model, "My models run elsewhere", about))
            elif setup.is_unfinished(settings):
                about = "what you added gets its vectors"
                finish = partial(run, "--without-pdf")
                choices.insert(0, Choice(finish, "Finish what you added", about))
            if choices:
                choices.append(Choice(lambda: None, "Not now", "/setup asks again"))
            return choices

        self._soon(
            Picker(
                "Set up this computer: what do you want to read?",
                lambda run: run(),
                none="Everything is set up. /models shows where each model runs.",
            ),
            look,
        )
        self._app.say(
            "Small models on this computer find the passages. Docling reads PDF and Office files."
        )

    # The model.

    def model(self, back: Callable[[], None] | None = None) -> None:
        now = self._app.settings.read_model

        def done(name: str) -> None:
            if name == _ANOTHER:
                self.login()
                return
            provider = name.partition(":")[0]

            def look() -> str:
                from ..models import auth  # loaded only when used: it adds 0.4 s to the start

                auth.takes_key(provider)  # raises when the provider is not known
                return auth.model_uses(dataclasses.replace(self._app.settings, read_model=name))

            def then(uses: str) -> None:
                config.keep("read_model", name)
                self._app.take_model()
                if back:
                    back()
                variable = config.variable_of("read_model")
                bare = name.partition(":")[2]
                if config.origins()["read_model"] == variable:
                    said = f"Kept, but {variable} is set, and wins over it."
                elif uses.startswith("nothing found"):
                    said = f"{bare} is chosen, but cannot be used yet: {uses}."
                else:
                    said = f"Ready. Your next question uses {bare}."
                self._app.say(said)
                if uses.startswith("nothing found, run `epistegraph login"):
                    self._provider(provider)

            self._app.later(look, then)

        self._soon(
            Picker(
                "Which model? Or type provider:model",
                done,
                free=done,
                back=back,
                loading="Looking which providers you can use …",
            ),
            lambda: _models(self._app.settings, now),
        )

    # The models behind servers.

    def every_model(self) -> None:
        settings = self._app.settings

        def look() -> list[Choice]:
            choices = [
                Choice(partial(self._job, job, state), job.title, _shown(state))
                for job, state in zip(jobs.JOBS, manage.look_at_all(settings), strict=True)
            ]
            if name := settings.read_model:
                provider, _, bare = name.partition(":")
                about = f"{manage.reading(settings)} · {bare} · {provider}"
            else:
                about = "no model is chosen"
            reading = Choice(
                partial(self.model, self.every_model), "Choose and connect them", about
            )
            choices.insert(2, reading)
            about = f"{manage.pdf_reader(settings)} · Docling · this computer"
            return [*choices, Choice(self._pdf, "Read PDF files", about)]

        self._soon(
            Picker(
                "Models: what each does, and where it runs",
                lambda run: run(),
                loading="Trying each one …",
            ),
            look,
        )

    def _pdf(self) -> None:
        """Offer to install the program that reads PDF files."""

        def put() -> None:
            self._app.run_job("Installing Docling", ["models", "install", "pdf"])

        lack = install.lacks_docling(self._app.settings)
        choices = (
            [Choice(put, "Install it", f"{install.docling_size()} on this computer")]
            if lack
            else []
        )
        title = f"Read PDF files: Docling · this computer · {lack or 'ready'}"
        none = "It is installed, and there is nothing to change."
        back = self.every_model
        self._app.pick(Picker(title, lambda run: run(), choices, back=back, none=none))

    def _job(self, job: jobs.Job, state: manage.State) -> None:
        """Show what can be done with the model of a job."""
        settings = self._app.settings
        where = job.where(settings)
        here, box = where == config.HERE, state.container
        choices = []
        if box and not box.running:
            choices.append(
                Choice(
                    partial(self._switch, job, manage.start, "Starting it …"),
                    f"Start it on {state.place}",
                    f"the container {box.name}",
                )
            )
        if job is jobs.FIGURES and not state.trouble and figures.waiting(settings.figures):
            choices.append(
                Choice(
                    lambda: self._app.run_job("Looking at figures", ["build"]),
                    "Look at the figures that wait",
                    "those without a caption in the sources you have",
                )
            )
        about = "it starts when it is needed, and ends with Epistegraph"
        choices += [
            Choice(
                partial(self._here, job, state),
                "Another model on this computer" if here else "Run it on this computer",
                about,
            ),
            Choice(
                partial(self._there, job, state),
                "Run it on another computer",
                "one that you reach with ssh",
            ),
            Choice(
                partial(self._address, job, state),
                "Use a server at an address",
                "one that you started yourself, or a paid service",
            ),
        ]
        if where == config.DIRECT:
            choices.append(
                Choice(partial(self._key, job, state), "Its key", "for a service that asks for one")
            )
        if not here and where != config.DIRECT and not (box and not box.running):
            run = partial(self._switch, job, manage.stop, "Stopping it …")
            question = f"Stop the server on {state.place}? Other programs may use it too."
            choices.append(
                Choice(
                    lambda: self._sure(
                        question, "you can start it again here", run, self.every_model
                    ),
                    f"Stop it on {state.place}",
                    "gives back the memory there",
                )
            )
        for model in jobs.of_job(job):
            if model.is_here(settings) and not (here and model.name == state.model):
                choices.append(
                    Choice(
                        partial(self._delete, model),
                        f"Remove {model.name}",
                        f"gives back {download.size(model.size)} on this computer",
                    )
                )
        title = f"{job.title}: {job.about}\nNow {_shown(state)}"
        self._app.pick(Picker(title, lambda run: run(), choices, back=self.every_model))

    def _switch(self, job: jobs.Job, do: Callable[..., str], says: str) -> None:
        """Start or stop a server on another computer."""

        def then(said: str) -> None:
            self._app.later(self._app.look_at_servers)
            self.every_model()
            self._app.say(said)

        self._app.say(says)
        self._app.later(lambda: do(self._app.settings, job), then)

    def _use(self, job: jobs.Job, *args: str) -> None:
        """Try another model or place beside the screen. It is kept when it works."""
        self._app.run_job(f"{job.title}: another model", ["models", "use", job.name, *args])

    def _here(self, job: jobs.Job, state: manage.State) -> None:
        settings = self._app.settings
        choices = []
        for model in jobs.of_job(job):
            here = model.is_here(settings)
            about = "downloaded" if here else f"downloads {download.size(model.size)}"
            choices.append(Choice(model.name, model.name, f"{about} · {model.about}"))
        run = partial(self._use, job, "here")
        self._app.pick(
            Picker(
                "Which model? Or type the path of your own GGUF file",
                lambda name: run(name),
                choices,
                free=lambda path: run(path),
                back=partial(self._job, job, state),
            )
        )

    def _there(self, job: jobs.Job, state: manage.State) -> None:
        choices = [Choice(host, host, "from your ssh settings") for host in _hosts()]
        port = urlsplit(job.of(self._app.settings, "url")).port
        self._app.pick(
            Picker(
                f"On which computer? Its server is expected at port {port} there",
                partial(self._use, job),
                choices,
                free=partial(self._use, job),
                back=partial(self._job, job, state),
                none="Type user@host or a name from your ssh settings.",
            )
        )

    def _address(self, job: jobs.Job, state: manage.State) -> None:
        def put(text: str) -> None:
            address, _, model = text.strip().partition(" ")
            if "://" not in address:
                raise ValueError("the address must start with http:// or https://")
            self._use(job, address, *([model.strip()] if model.strip() else []))

        about = "The address of the server, and after a space the name of the model if it has more"
        self._app.pick(
            Picker(about, put, free=put, back=partial(self._job, job, state)),
        )

    def _key(self, job: jobs.Job, state: manage.State) -> None:
        def put(key: str) -> None:
            from ..models import auth  # loaded only when used: it adds 0.4 s to the start

            said = manage.keep_key(auth.Kept(self._app.settings.auth), job, key.strip())
            self._app.reopen()
            self._app.say(said)

        back = partial(self._job, job, state)
        title = f"The key for {state.place}, it is not shown"
        self._app.pick(Picker(title, put, free=put, secret=True, back=back))

    def _delete(self, model: jobs.Model) -> None:
        def sure() -> None:
            self._app.say(manage.delete(self._app.settings, model))

        self._sure(f"Remove {model.name}?", "it can be downloaded again", sure, self.every_model)

    # Sign-ins.

    def login(self) -> None:
        def look() -> list[Choice]:
            from ..models import auth, providers  # loaded only when used: they take a moment

            kept = auth.Kept(self._app.settings.auth).read()
            says = {"api_key": "an API key", "base_url": "the address of its server"}
            choices = []
            for name in providers.every():
                about = says.get(providers.needs(name))
                if name == auth.CHATGPT:
                    about = "sign in with your plan, in the browser"
                elif name in auth.OWN:
                    about = "the sign-in of its own program is used"
                if about:
                    has = " · kept" if name in kept else ""
                    choices.append(Choice(name, name, f"{about}{has}"))
            return sorted(choices, key=lambda some: some.value not in kept)

        self._soon(
            Picker(
                "Which provider?",
                self._provider,
                free=self._provider,
                loading="Looking which there are …",
            ),
            look,
        )

    def _provider(self, provider: str) -> None:
        from ..models import auth, providers

        kept = auth.Kept(self._app.settings.auth)
        if provider == auth.CHATGPT:
            shown = "Sign in on the page that opens in your browser."

            def show(url: str) -> None:
                if not webbrowser.open(url):
                    self._app.call_from_thread(self._app.say, f"Open this address: {url}")

            def signed(some: Any) -> None:
                self._app.reopen()
                allowed = some.plan_usage_granted
                self._app.say(
                    "Signed in with ChatGPT."
                    if allowed
                    else "Signed in, but without the use of your plan. /login again allows it."
                )

            self._app.say(shown)
            self._app.later(lambda: auth.chatgpt(kept, show=show), signed)
        elif provider in auth.OWN:
            self._app.say(f"Run `{auth.OWN[provider]}` in another terminal. Its sign-in is used.")
        elif auth.takes_key(provider) and providers.needs(provider) == "base_url":

            def reach(address: str) -> None:
                if not auth.is_address(address.strip()):
                    self._app.say("That is not an address, and nothing was kept.")
                    return
                kept.put(provider, {"base_url": address.strip()})
                self._app.take_model()
                self.model()

            title = f"The address of {provider}, such as http://localhost:8080/v1"
            self._app.pick(Picker(title, reach, free=reach))
        elif auth.takes_key(provider):

            def put(key: str) -> None:
                if not auth.is_key(key.strip()):
                    self._app.say("That is not a key, and nothing was kept.")
                    return
                kept.put(provider, {"api_key": key.strip()})
                self._app.take_model()
                self.model()

            title = f"The API key for {provider}, it is not shown"
            self._app.pick(Picker(title, put, free=put, secret=True))
        else:
            self._app.say(f"No key can be kept for {provider}.")

    def logout(self) -> None:
        from ..models import auth

        kept = auth.Kept(self._app.settings.auth)

        def drop(provider: str) -> None:
            def sure() -> None:
                kept.drop(provider)
                self._app.reopen()
                self._app.say(f"What was kept for {provider} is removed.")

            self._sure(f"Remove what is kept for {provider}?", "you can sign in again", sure)

        says = {"base_url": "an address", "api_key": "a key", "refresh_token": "a sign-in"}
        choices = [
            Choice(name, name, next(about for some, about in says.items() if some in entry))
            for name, entry in kept.read().items()
            if any(some in entry for some in says)
        ]
        self._app.pick(Picker("Remove which one?", drop, choices, none="Nothing is kept."))

    # Settings and status.

    def settings(self) -> None:
        opens = {None: self.every_model, "theme": lambda: self.theme(self.settings)}
        origins = config.origins()
        choices = []
        for name in _ABOUT:
            value = config.shown(self._app.settings, name)
            variable = config.variable_of(name)
            wins = f", set by {variable}" if origins[name] == variable else ""
            shown = "not set" if value is None else value.replace(str(Path.home()), "~", 1)
            choices.append(Choice(name, f"{name:<12} {shown}", f"{_ABOUT[name]}{wins}"))
        about = "what each does, where it runs and whether it works"
        choices.append(Choice(None, "models", about))
        look = f"{'theme':<12} {self._app.settings.theme}"
        choices.append(Choice("theme", look, "the colours of the screen"))
        self._app.pick(
            Picker(
                "Settings",
                lambda name: opens[name]() if name in opens else self._setting(name),
                choices,
            )
        )

    def theme(self, back: Callable[[], None] | None = None) -> None:
        """Choose the look. The one that the person comes past is shown at once."""
        settings = self._app.settings
        now, autos = settings.theme, {"theme_dark": "dark", "theme_light": "light"}

        def take(name: str) -> None:
            if name in autos:
                self._auto_theme(name, autos[name], back)
            else:
                self._keep_theme("theme", name)

        def see(name: str | None) -> None:
            self._app.dress(getattr(settings, name) if name in autos else name or now)

        dark, light = settings.theme_dark, settings.theme_light
        about = f"{dark} or {light}, as your terminal is dark or light"
        if dark == light:
            about = _LOOKS.get(dark, f"{dark}, in a dark and in a light terminal")
        choices = [Choice(looks.AUTO, "auto", about), *_looks()]
        choices.sort(key=lambda some: some.value != now)  # the one that is on comes first
        choices[1:1] = [
            Choice(name, f"auto when {kind}", f"{getattr(settings, name)}, choose another")
            for name, kind in autos.items()
        ]
        self._app.pick(Picker("Theme", take, choices, seen=see, back=back))

    def _auto_theme(self, setting: str, kind: str, back: Callable[[], None] | None) -> None:
        """Choose what "auto" shows in a dark or in a light terminal."""
        now = getattr(self._app.settings, setting)
        self._app.pick(
            Picker(
                f"Theme for a {kind} terminal",
                lambda name: self._keep_theme(setting, name),
                sorted(_looks(), key=lambda some: some.value != now),
                seen=lambda name: self._app.dress(name or self._app.settings.theme),
                back=lambda: self.theme(back),
            )
        )

    def _keep_theme(self, setting: str, name: str) -> None:
        config.keep(setting, name)
        settings = self._app.settings = config.read()
        self._app.dress(settings.theme)
        variable = config.variable_of(setting)
        if config.origins()[setting] == variable:
            said = f"Kept, but the environment variable {variable} wins as long as it is set."
        elif setting == "theme":
            follows = "The screen follows the terminal now."
            said = follows if name == looks.AUTO else f"The theme is {name} now."
        else:
            said = f"In a {setting.removeprefix('theme_')} terminal, auto is {name} now."
            if settings.theme != looks.AUTO:
                said += f" The theme is still {settings.theme}. Choose auto to use it."
        self._app.say(said)

    def _setting(self, name: str) -> None:
        if name == "read_model":
            self.model(self.settings)
            return
        now = config.shown(self._app.settings, name)
        picker = Picker(
            f"{name}: {_ABOUT[name]}",
            lambda value: self._save(name, value, self.settings),
            free=lambda text: self._save(name, text, self.settings),
            start=now or "",
            back=self.settings,
        )
        choices = [] if now is None else [Choice(now, now, "as it is now")]
        if name == "add_to":
            host = self._app.settings.library_on or "the computer of library_on"
            about = {config.HERE: "on this computer", config.THERE: f"on {host}"}
            choices = [Choice(value, value, text) for value, text in about.items()]
        if name == "most_calls" and now != config.NO_LIMIT:
            about = "until your sources have nothing new, which can take hours"
            choices.append(Choice(config.NO_LIMIT, config.NO_LIMIT, about))
        if config.origins()[name] != "default":
            choices.append(Choice(None, "Go back to the default", "remove it from the settings"))
        picker.choices = choices
        self._app.pick(picker)

    def _save(self, name: str, value: str | None, back: Callable[[], None] | None) -> None:
        if value is None:
            config.drop(name)
        else:
            config.keep(name, value)
        self._app.reopen()
        said = f"{name} is {config.shown(self._app.settings, name) or 'not set'} now."
        variable = config.variable_of(name)
        if config.origins()[name] == variable:
            said = f"Kept, but the environment variable {variable} wins as long as it is set."
        if back:
            back()
        self._app.say(said)

    def status(self) -> None:
        from ..models import auth  # loaded only when used: it adds 0.4 s to the start

        app = self._app

        def look() -> list[Choice]:
            settings = app.settings
            choices = []
            app.look_at_servers()
            for job, state in zip(jobs.JOBS, manage.look_at_all(settings), strict=True):
                choices.append(Choice(partial(self._job, job, state), job.title, _shown(state)))
            try:
                model = settings.read_model
                about = f"{model}: {auth.model_uses(settings)}" if model else "none is chosen"
            except Exception as error:
                about = why_failed(error)
            choices.append(Choice(self.model, "Model", about))
            known = source.known(settings.map) if settings.map.is_file() else {}
            passages = sum(number for _, number in known.values())
            about = f"{count(len(known), 'source')} with {count(passages, 'passage')}"
            if settings.library_on:
                about += f", and the library on {settings.library_on}"
                try:
                    if doing := app.desk.there.doing():
                        about += f", which is reading: {doing}"
                except far.Away as error:
                    about += f": {error}"
            choices.append(Choice(self.sources, "Sources", about))
            library = app.desk.library
            about = f"{library.name}, {count(len(library.sources), 'source')}" if library else "all"
            choices.append(Choice(self.library, "Searched", about))
            if settings.has_library:
                choices.append(
                    Choice(
                        self.searches, "Searches", f"{len(app.desk.kept()):,} in what is searched"
                    )
                )
                choices.append(Choice(self.known, "Known", f"{len(app.desk.known()):,} passages"))
            return choices

        choices = []
        if app.search and app.search.steps:
            about = f"{count(app.search.calls, 'call')} to the model"
            choices.append(Choice(self._last_steps, "The last search", about))
        if app.reader.originals is None:
            about = "as plain text here. Ghostty and kitty show them as printed"
            choices.append(Choice(lambda: None, "Passages", about))
        if app.job:
            choices.append(Choice(self._last_job, app.job.title, app.job.state()))

        self._soon(
            Picker("Status", lambda run: run(), loading="Asking the servers …"),
            lambda: [*choices, *look()],
        )

    def _last_steps(self) -> None:
        choices = [
            Choice(
                None,
                step.text,
                f"{(step.ended or time.monotonic()) - step.began:.1f} s  {step.found}",
            )
            for step in self._app.search.steps
        ]
        self._app.pick(
            Picker("What this search did", lambda _: self.status(), choices, back=self.status)
        )

    def _last_job(self) -> None:
        choices = [Choice(None, line) for line in self._app.job.lines]
        title = f"{self._app.job.title}: {self._app.job.state()}"
        self._app.pick(
            Picker(title, lambda _: self.status(), choices, back=self.status, none="No lines yet.")
        )

    def stop(self) -> None:
        self._app.action_stop_all()

    def help(self) -> None:
        keys = [
            *self._app.every_key(),
            ("Tab", "in a list: take the chosen command into the line"),
            ("Space", "in a list: tick a source, or open a folder"),
            ("PgUp, PgDn", "scroll"),
            ("/compute", "compute an integral, an equation and more"),
        ]
        choices = [Choice(None, key, about) for key, about in keys]
        self._app.pick(Picker("Keys", lambda _: None, choices))


def _shown(state: manage.State) -> str:
    return f"{state.line} · {state.model} · {state.place}"  # what matters most is first


def _size(card: source.Card) -> str:
    return count(card.pages, source.unit(card.kind))


def _hosts() -> list[str]:
    """The names in the ssh settings of the person, without patterns."""
    try:
        text = Path("~/.ssh/config").expanduser().read_text(encoding="utf-8")
    except (OSError, ValueError):
        return []
    names = " ".join(re.findall(r"(?im)^\s*host\s+(.+)$", text)).split()
    return [name for name in dict.fromkeys(names) if not re.search(r"[*?!]", name)]


def _models(settings: config.Settings, now: str | None) -> list[Choice]:
    """The models of the providers that can be used now, and a way to another one."""
    from ..models import auth, providers  # loaded only when used: they take a moment

    says = {
        "sign-in": "with your sign-in",
        "own": "with what is on this computer",
        "key": "with your key",
        "address": "on your server",
    }
    found = [
        Choice(f"{provider}:{bare}", f"{provider}:{bare}", says[where])
        for provider, where, names in providers.ready(auth.Kept(settings.auth))
        for bare in names
    ]
    first = [Choice(now, now, "chosen now")] if now else []
    last = Choice(_ANOTHER, _ANOTHER, "with a key, a sign-in or the address of a server")
    return [*first, *(some for some in found if some.value != now), last]
