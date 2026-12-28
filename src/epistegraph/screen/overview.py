"""The whole tree as lines that fold, to find a text again and to see what is still open."""

from dataclasses import dataclass

from ..search.tree import TOP, Branch, Spot, Tree, Way

SHOWS = ("everything", "still open", "yours", "known")


@dataclass(frozen=True, slots=True)
class Row:
    """A line: the way to its text, and the branch that leads there. That of a gap ends with the
    text that it is in.
    """

    spots: tuple[Spot, ...]
    branch: Branch | None = None
    depth: int = 0
    is_folded: bool = False
    about: str = ""


class Overview:
    """The lines around the chosen one. What the person types finds texts, and `shows` picks a kind
    of them. Then the lines are not folded, and each says only itself.
    """

    def __init__(self, tree: Tree, way: Way) -> None:
        self._tree, self._way = tree, way
        self._open = set(way.spots)
        self._typed = ""
        self.shows = 0
        self._rows: list[Row] | None = None
        rows = self.rows()
        self.at = next((n for n, row in enumerate(rows) if row.spots == tuple(way.spots)), 0)

    @property
    def chosen(self) -> Row | None:
        rows = self.rows()
        return rows[self.at] if rows else None

    def changed(self) -> None:
        """Make the lines anew, because the tree has grown. The same one stays chosen."""
        before = self.chosen
        self._rows = None
        rows = self.rows()
        self.at = next(
            (n for n, row in enumerate(rows) if before and _same(row, before)),
            min(self.at, max(len(rows) - 1, 0)),
        )

    def marks(self) -> tuple[list, list | None]:
        """Which lines are unfolded and which is chosen, in a form that outlasts `Tree.renew`."""
        mark, row = self._tree.mark, self.chosen
        return [mark(spot) for spot in self._open], [mark(s) for s in row.spots] if row else None

    def follow(self, marks: tuple[list, list | None]) -> None:
        """Take the lines anew after `Tree.renew`. When the chosen one went, the next one is."""
        unfolded, chosen = marks
        self._open = {spot for mark in unfolded if (spot := self._tree.find(mark))}
        self._rows = None
        self.at = min(self.at, max(len(self.rows()) - 1, 0))
        if chosen:
            self.go(self._tree.walk(chosen), len(chosen))

    def go(self, spots: list[Spot], long: int) -> None:
        """Choose the line at the end of a way, if that is still `long` texts long."""
        if len(spots) == long:
            fits = [
                n
                for n, row in enumerate(self.rows())
                if row.spots == tuple(spots) and not _is_gap(row)
            ]
            if fits and self.at not in fits:
                self.at = fits[0]

    def find(self, typed: str) -> None:
        if typed != self._typed:
            self._typed, self._rows, self.at = typed, None, 0

    def turn(self) -> None:
        """Show another kind of texts."""
        self.shows, self._rows, self.at = (self.shows + 1) % len(SHOWS), None, 0

    def step(self, by: int) -> None:
        self.at = min(max(self.at + by, 0), max(len(self.rows()) - 1, 0))

    def fold(self, close: bool) -> None:
        """Fold a line or unfold it. A folded one goes to the line above it."""
        row = self.chosen
        if row is None:
            return
        spot = row.spots[-1]
        if not close:
            self._open.add(spot)
        elif spot in self._open and not (row.branch and row.branch.is_gap):
            self._open.discard(spot)
        else:
            above = row.spots if row.branch and row.branch.is_gap else row.spots[:-1]
            rows = self.rows()
            self.at = next(
                (n for n, one in enumerate(rows) if one.spots == above and not _is_gap(one)),
                self.at,
            )
        before, self._rows = self.chosen, None
        self.at = next(n for n, one in enumerate(self.rows()) if before and _same(one, before))

    def seen(self, half: int) -> list[Row | None]:
        """The chosen line in the middle of as many others, None where there is none."""
        rows = self.rows()
        return [
            rows[n] if 0 <= n < len(rows) else None
            for n in range(self.at - half, self.at + half + 1)
        ]

    def rows(self) -> list[Row]:
        if self._rows is None:
            self._rows = self._make()
        return self._rows

    def _make(self) -> list[Row]:
        tree, found = self._tree, []
        typed = self._typed.casefold()
        is_flat = bool(typed or self.shows)
        seen, here = set(), self._way.here
        # From the last to the first, since each puts those below it on top.
        todo: list[Row] = [Row((TOP,))]
        while todo:
            row = todo.pop()
            spot, gap = row.spots[-1], _is_gap(row)
            name = tree.name(spot)
            is_again = not gap and name in seen
            if not gap:
                seen.add(name)
            if is_flat:
                if not is_again and self._fits(row, typed):
                    about = tree.title(spot) if gap else ""
                    found.append(Row(row.spots, row.branch, 0, about=about))
            else:
                about, folded = "", False
                if gap:
                    looked = row.branch.looked
                    about = "not in your sources" if looked else "not looked for yet"
                    about = "" if row.branch.beyond else about
                elif is_again:
                    about = "shown above"
                else:
                    folded = spot not in self._open and (
                        tree.is_missing(spot) or bool(tree.branches(spot))
                    )
                    about = "you are here" if spot == here else ""
                found.append(Row(row.spots, row.branch, row.depth, folded, about))
            if gap or is_again or not (is_flat or spot in self._open):
                continue
            for one in reversed(tree.branches(spot)):
                spots = (*row.spots, one.to) if one.to else row.spots
                todo.append(Row(spots, one, row.depth + 1))
        return found

    def _fits(self, row: Row, typed: str) -> bool:
        tree, spot, branch = self._tree, row.spots[-1], row.branch
        gap = _is_gap(row)
        match self.shows:
            case 1:
                fits = gap
            case 2:
                fits = not gap and spot.kind in ("question", "reasoning")
            case 3:
                fits = not gap and tree.is_known(spot)
            case _:
                fits = not gap and spot != TOP
        if not fits or not typed:
            return fits
        words = branch.words if branch else ""
        text = words if gap else f"{tree.title(spot)} {tree.text(spot)} {words}"
        return all(some in text.casefold() for some in typed.split())


def _is_gap(row: Row) -> bool:
    return row.branch is not None and row.branch.is_gap


def _same(one: Row, other: Row) -> bool:
    if one.spots != other.spots or _is_gap(one) != _is_gap(other):
        return False
    return not _is_gap(one) or one.branch.key == other.branch.key
