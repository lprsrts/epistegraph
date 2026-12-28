"""Computes with SymPy what a line says, such as `integrate(exp(-a*x**2), (x, -oo, oo)) where a
positive`.

    python -m epistegraph.search.compute

Reads {"line": ..., "only_show": ...} on stdin and writes the answer as JSON. `run` does this in a
process of its own, because a computation can take any time and any memory.

A line can come from a model, so nothing of it is executed: it is read as a tree, and only the names
in `_TASKS`, `_FUNCTIONS` and `_CONSTANTS` mean something.
"""

import _thread
import ast
import cmath
import json
import random
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

_SECONDS = 60
_POINTS = 10  # steps of a numerical solution of a differential equation
_KINDS = (
    "real",
    "positive",
    "negative",
    "nonzero",
    "integer",
    "complex",
    "function",
    "operator",
    "boson",
)
_GREEK = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lamda mu nu xi rho sigma tau upsilon "
    "phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega"
).split()


class Unreadable(ValueError):
    """The line does not say something that can be computed. The message is for the person."""


class _Late(BaseException):
    """A part of the computation took too long. SymPy must not catch it."""


@contextmanager
def _within(seconds: int) -> Iterator[None]:
    def stop(*_: object) -> None:
        raise _Late

    # A timer and not SIGALRM, which Windows does not have.
    before = signal.signal(signal.SIGINT, stop)
    timer = threading.Timer(seconds, _thread.interrupt_main)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, before)


@dataclass(slots=True)
class Answer:
    """What came out. Each formula is drawn with signs over several lines.

    `asked` is what the line says, and `result` what it gives, both also in LaTeX, and the result as
    `line` in the form that can be typed again. `number` is its value. `checks` say how the result
    was tested, and `note` what is missing.
    """

    asked: str
    asked_latex: str = ""
    result: str = ""
    line: str = ""
    latex: str = ""
    number: str = ""
    checks: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(slots=True)
class Computation:
    """A line and what it gives. `typed` is what the person wrote, when a model made the line of it.
    Without an `answer` it only waits for the person to agree with it. `id` is its number in the
    store.
    """

    line: str
    shown: Answer
    typed: str = ""
    done: bool = False
    id: int | None = None


def translate(
    words: str,
    ask: Callable[[str], str],
    passage: str = "",
    wait: Callable[[], None] = lambda: None,
) -> Computation:
    """Let the model write as a line what the person wants to compute. It computes nothing itself.

    `passage` is the text that the words may speak of. Raises Unreadable when it gives no line.
    """
    prompt = _TRANSLATE.format(language=LANGUAGE, words=words, passage=passage or "(none)")
    wrong = ""
    for _ in range(2):
        said = ask(prompt + wrong)
        wait()
        try:
            line = str(json.loads(said[said.index("{") : said.rindex("}") + 1])["line"]).strip()
        except (ValueError, KeyError, TypeError):
            continue
        if not line:
            break
        try:
            return Computation(line, run(line, only_show=True, wait=wait), words)
        except Unreadable as error:
            wrong = f"\n\nYour line {json.dumps(line)} cannot be read: {error}. Write it anew."
    raise Unreadable("This could not be written as something to compute. Say it more exactly.")


def run(line: str, only_show: bool = False, wait: Callable[[], None] = lambda: None) -> Answer:
    """Compute a line, or only show what it says. `wait` is called all the time and may raise.

    Raises Unreadable when the line cannot be read, and TimeoutError after a minute.
    """
    process = subprocess.Popen(
        [sys.executable, "-P", "-m", "epistegraph.search.compute"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    given: str | None = json.dumps({"line": line, "only_show": only_show})
    began = time.monotonic()
    try:
        while True:
            try:
                out, wrong = process.communicate(given, timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                given = None
                wait()
                if time.monotonic() - began > _SECONDS:
                    raise TimeoutError(f"SymPy found nothing in {_SECONDS} seconds.") from None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    try:
        data = json.loads(out)
    except ValueError:
        last = wrong.strip().splitlines()[-1:] or ["it ended without an answer"]
        raise RuntimeError(f"SymPy cannot do this: {last[0]}") from None
    if "unreadable" in data:
        raise Unreadable(data["unreadable"])
    if "failed" in data:
        raise RuntimeError(f"SymPy gives no result: {data['failed']}")
    return Answer(**data)


def split(line: str) -> tuple[str, dict[str, list[str]]]:
    """Return the expression of a line, and what it says after "where" about each name."""
    expression, _, said = line.partition(" where ")
    about: dict[str, list[str]] = {}
    for piece in filter(None, map(str.strip, said.split(","))):
        *names, last = re.split(r"\s+", piece)
        kinds = [last]
        while names and names[-1] in _KINDS:
            kinds.insert(0, names.pop())
        if not names or any(kind not in _KINDS for kind in kinds):
            raise Unreadable(
                f"“{piece}” after “where” must be a name and one of: {', '.join(_KINDS)}"
            )
        for name in names:
            about.setdefault(name, []).extend(kinds)
    return expression.strip(), about


class _Reader:
    """Makes something of SymPy from the tree of a line."""

    def __init__(self, about: dict[str, list[str]], only_show: bool) -> None:
        import sympy

        self.sympy, self.about, self.only_show = sympy, about, only_show
        self.checks: list[Callable[[], str]] = []
        self.constants = {
            "pi": sympy.pi, "E": sympy.E, "I": sympy.I, "oo": sympy.oo, "inf": sympy.oo,
            "hbar": sympy.Symbol("hbar", positive=True),
        }  # fmt: skip
        self.functions = {name: getattr(sympy, name) for name in _FUNCTIONS} | {
            "conjugate": sympy.conjugate, "abs": sympy.Abs, "ln": sympy.log, "matrix": sympy.Matrix,
            "exp": self._exp, "transpose": lambda m: m.T, "adjoint": sympy.adjoint,
              
            "at": lambda some, name, value: some.subs(name, value),
            
            
        }  # fmt: skip

    def read(self, text: str) -> Any:
        try:
            tree = ast.parse(
                re.sub(r"\blambda\b", "lamda", text).replace("^", "**").strip(), mode="eval"
            )
        except (SyntaxError, ValueError) as error:
            raise Unreadable(f"“{text}” is not an expression") from error
        return self._of(tree.body)

    def _of(self, tree: ast.AST) -> Any:
        sympy = self.sympy
        match tree:
            case ast.Constant(value=int() as value) if not isinstance(value, bool):
                return sympy.Integer(value)
            case ast.Constant(value=float() as value):
                return sympy.Float(repr(value))
            case ast.Name(id=name):
                return self._name(name)
            case ast.Tuple(elts=some):
                return tuple(map(self._of, some))
            case ast.List(elts=some):
                return list(map(self._of, some))
            case ast.Dict(keys=keys, values=values) if all(keys):
                return dict(zip(map(self._of, keys), map(self._of, values), strict=True))
            case ast.UnaryOp(op=ast.USub(), operand=some):
                return -self._of(some)
            case ast.UnaryOp(op=ast.UAdd(), operand=some):
                return self._of(some)
            case ast.BinOp(left=left, op=sign, right=right):
                return self._joined(self._of(left), sign, self._of(right))
            case ast.Compare(left=left, ops=[sign], comparators=[right]):
                relation = {
                    ast.Eq: sympy.Eq, ast.NotEq: sympy.Ne, ast.Lt: sympy.Lt, ast.LtE: sympy.Le,
                    ast.Gt: sympy.Gt, ast.GtE: sympy.Ge,
                }.get(type(sign))  # fmt: skip
                if relation:
                    return relation(self._of(left), self._of(right))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=named):
                values = [self._of(some) for some in args]
                options = {}
                for some in named:
                    if some.arg != "ics":
                        raise Unreadable(f"“{some.arg}=” means nothing here")
                    options["ics"] = self._of(some.value)
                return self._called(name, values, options)
        raise Unreadable(f"“{ast.unparse(tree)}” cannot be part of an expression")

    def _joined(self, left: Any, sign: ast.operator, right: Any) -> Any:
        try:
            match sign:
                case ast.Add():
                    return left + right
                case ast.Sub():
                    return left - right
                case ast.Mult() | ast.MatMult():
                    return left * right
                case ast.Div():
                    return left / right
                case ast.Pow():
                    if getattr(right, "is_Integer", False) and abs(int(right)) > 10**5:
                        raise Unreadable("a power is too large")
                    return left**right
        except TypeError as error:
            raise Unreadable(str(error)) from error
        raise Unreadable("only + - * / ** join two expressions")

    def _name(self, name: str) -> Any:
        if name in self.constants and name not in self.about:
            return self.constants[name]
        if (name in self.functions and name not in _GREEK) or name in _TASKS:
            raise Unreadable(f"“{name}” is a function, so it needs its brackets")
        if len(name) > 12:
            raise Unreadable(f"“{name}” is too long for a name")
        kinds = {kind: True for kind in self.about.get(name, ()) if kind != "function"}
        if kinds.pop("boson", None):
            from sympy.physics.quantum.boson import BosonOp

            return BosonOp(name)
        if kinds.pop("operator", None):
            return self.sympy.Symbol(name, commutative=False)
        return self.sympy.Symbol(name, **kinds)

    def _called(self, name: str, values: list[Any], options: dict[str, Any]) -> Any:
        if options and name != "dsolve":
            raise Unreadable("only dsolve takes “ics=”")
        name = _ALSO.get(name, name)
        letter = len(name.rstrip("_0123456789")) == 1 or name in _GREEK
        if name not in self.functions and name not in _TASKS:
            if letter or "function" in self.about.get(name, ()):
                return self.sympy.Function(name)(*values)
            raise Unreadable(f"there is no function “{name}”")
        if name in _TASKS and self.only_show:
            if name == "limit" and len(values) in (3, 4):
                sign = {1: "+", -1: "-"}.get(values[3] if len(values) == 4 else 0, "+-")
                return self.sympy.Limit(*values[:3], sign)
            shape = getattr(self.sympy, _TASKS[name], None) if _TASKS[name] else None
            if shape:
                return shape(*values)
            values = [
                self.sympy.Tuple(*some) if isinstance(some, list) else some for some in values
            ]
            values += [self.sympy.Dict(some) for some in options.values()]
            return self.sympy.Function(name)(*values)
        try:
            if name in _TASKS:
                return getattr(self, f"_{name}")(*values, **options)
            return self.functions[name](*values)
        except (TypeError, AttributeError, IndexError) as error:
            raise Unreadable(f"{name} was not given what it needs: {error}") from error

    def _ordered(self, some: Any) -> Any:
        """Multiply out, and put the ladder operators in order with [a, adjoint(a)] = 1."""
        from sympy.physics.quantum.boson import BosonOp
        from sympy.physics.quantum.operatorordering import normal_ordered_form

        some = self.sympy.expand(some)
        if not some.has(BosonOp):
            return some
        return self.sympy.expand(normal_ordered_form(some, independent=True))

    def _exp(self, some: Any) -> Any:
        if self.only_show and isinstance(some, self.sympy.MatrixBase):
            return self.sympy.Function("exp")(some)
        return some.exp() if isinstance(some, self.sympy.MatrixBase) else self.sympy.exp(some)

    # The tasks. Those that can be tested leave a check behind.

    def _integrate(self, body: Any, *over: Any) -> Any:
        whole = self.sympy.Integral(body, *over)
        try:
            with _within(_SECONDS // 2):
                result = whole.doit()
        except (RecursionError, _Late):  # then its value may still be found
            result = whole
        if isinstance(result, self.sympy.Piecewise):  # the first case is the one that converges
            result = self.sympy.piecewise_fold(result)
        if result.has(self.sympy.Integral):  # one of another class, which has no value for SymPy
            result = result.replace(
                lambda some: isinstance(some, self.sympy.Integral),
                lambda some: self.sympy.Integral(*some.args),
            )
        else:
            if body.has(self.sympy.DiracDelta):
                pass  # it cannot be added up
            elif all(isinstance(some, tuple) and len(some) == 3 for some in over):
                self.checks.append(lambda: self._same(whole, result, "The integral, added up"))
            elif len(over) == 1 and not isinstance(over[0], tuple):
                slope = result.diff(over[0])
                self.checks.append(lambda: self._same(slope, body, "The derivative of the result"))
        return result

    def _diff(self, *some: Any) -> Any:
        return self.sympy.diff(*some)

    def _limit(self, some: Any, name: Any, to: Any, side: Any = None) -> Any:
        """The limit from both sides, unless a side is given as 1 (above) or -1 (below)."""
        if side is not None or to in (self.sympy.oo, -self.sympy.oo):
            return self.sympy.limit(some, name, to, "-" if side == -1 else "+")
        above, below = (self.sympy.limit(some, name, to, sign) for sign in "+-")
        if self.sympy.simplify(above - below) != 0 and above != below:
            raise NotImplementedError(f"it is {above} from above and {below} from below")
        return above

    def _summation(self, body: Any, *over: Any) -> Any:
        return self.sympy.summation(body, *over)

    def _product(self, body: Any, *over: Any) -> Any:
        return self.sympy.product(body, *over)

    def _series(self, body: Any, name: Any, at: Any = 0, terms: Any = 6) -> Any:
        return self.sympy.series(body, name, at, int(terms))

    def _simplify(self, some: Any) -> Any:
        return self.sympy.simplify(some)

    def _expand(self, some: Any) -> Any:
        return self.sympy.expand(some)

    def _factor(self, some: Any) -> Any:
        return self.sympy.factor(some)

    def _solve(self, equations: Any, *names: Any) -> Any:
        names = [some for name in names for some in (name if isinstance(name, tuple) else (name,))]
        found = self.sympy.solve(equations, *names, dict=True)
        if not isinstance(found, list):
            return found  # the solution of an inequality
        every = equations if isinstance(equations, list) else [equations]
        for one in found:
            for equation in every:
                if isinstance(equation, self.sympy.Eq):
                    left, right = equation.lhs.subs(one), equation.rhs.subs(one)
                    said = "The solution put into the equation"
                    self.checks.append(lambda a=left, b=right, c=said: self._same(a, b, c))
        sides = [[self.sympy.Eq(name, value) for name, value in one.items()] for one in found]
        return [one[0] if len(one) == 1 else one for one in sides]

    def _nsolve(self, equation: Any, name: Any, near: Any) -> Any:
        return self.sympy.Eq(name, self.sympy.nsolve(equation, name, near), evaluate=False)

    def _dsolve(self, equation: Any, wanted: Any = None, ics: Any = None) -> Any:
        found = self.sympy.dsolve(equation, wanted, ics=ics)

        def check() -> str:
            try:
                tested = self.sympy.checkodesol(equation, found)
            except Exception:
                return ""
            tested = tested if isinstance(tested, list) else [tested]
            said = "The solution put into the differential equation"
            for at, value in (ics or {}).items():
                if isinstance(found, self.sympy.Eq):
                    held = at.subs(found.lhs, found.rhs).doit()
                    if at.func == found.lhs.func:
                        held = found.rhs.subs(found.lhs.args[0], at.args[0])
                    if self.sympy.simplify(held - value) != 0:
                        return f"SymPy could not show that the solution has {at} = {value}."
                    said = "The solution put into the differential equation and the given values"
            if all(one[0] is True for one in tested):
                return f"{said}: both sides agree."
            return f"{said}: SymPy could not show that both sides agree."

        if not isinstance(equation, list):
            self.checks.append(check)
        return found

    def _ndsolve(self, equation: Any, wanted: Any, start: Any, over: Any) -> Any:
        """Solve a differential equation with numbers, by the Taylor method of mpmath."""
        import mpmath

        sympy = self.sympy
        name, first, last = over
        order = sympy.ode_order(equation, wanted.func)
        highest = sympy.Derivative(wanted, (name, order))
        found = sympy.solve(equation, highest)
        if len(found) != 1:
            raise Unreadable("the equation has no single highest derivative")
        places = sympy.symbols(f"y0:{order}")
        body = found[0]
        for n in range(order - 1, -1, -1):
            body = body.subs(sympy.Derivative(wanted, (name, n)) if n else wanted, places[n])
        values = []
        for n in range(order):
            at = wanted.diff(name, n).subs(name, first) if n else wanted.subs(name, first)
            if at not in start:
                raise Unreadable(f"the value of {at} is missing")
            values.append(mpmath.mpf(sympy.N(start[at])))
        if left := body.free_symbols - {name, *places}:
            raise Unreadable(f"{', '.join(map(str, left))} needs a value")
        slope = sympy.lambdify((name, *places), body, "mpmath")
        self.checks.append(lambda: "Solved with numbers, by the Taylor method.")
        curve = mpmath.odefun(
            lambda x, y: [*y[1:], slope(x, *y)], mpmath.mpf(sympy.N(first)), values, tol=1e-10
        )
        rows = [[name, wanted]]
        for n in range(_POINTS + 1):
            x = first + (last - first) * sympy.Rational(n, _POINTS)
            rows.append([sympy.N(x, 4), sympy.N(curve(mpmath.mpf(sympy.N(x)))[0], 8)])
        return sympy.Matrix(rows)

    def _eigenvals(self, matrix: Any) -> Any:
        return [value for value, times in matrix.eigenvals().items() for _ in range(times)]

    def _eigenvects(self, matrix: Any) -> Any:
        found = []
        for value, _, vectors in matrix.eigenvects():
            for vector in vectors:
                found.append(self.sympy.Tuple(value, vector))
                sides = matrix * vector - value * vector
                said = "The matrix on each eigenvector"
                self.checks.append(lambda a=sides, b=said: self._none(a, b))
        return found

    def _det(self, matrix: Any) -> Any:
        return matrix.det()

    def _inv(self, matrix: Any) -> Any:
        return matrix.inv()

    def _trace(self, matrix: Any) -> Any:
        return matrix.trace()

    def _commutator(self, one: Any, other: Any) -> Any:
        return self._ordered(one * other - other * one)

    def _anticommutator(self, one: Any, other: Any) -> Any:
        return self._ordered(one * other + other * one)

    def _N(self, some: Any, digits: Any = 15) -> Any:
        return self.sympy.N(some, min(int(digits), 200))

    def _none(self, matrix: Any, said: str) -> str:
        left = matrix.applyfunc(self.sympy.simplify)
        agree = left == self.sympy.zeros(*left.shape)
        return f"{said}: both sides agree." if agree else ""

    def _same(self, one: Any, other: Any, said: str) -> str:
        """Compare two expressions with numbers in place of the names."""
        names = sorted(one.free_symbols | other.free_symbols, key=str)
        tried = 0
        chance = random.Random(1)
        for _ in range(3 if names else 1):
            values = {}
            for name in names:
                value = self.sympy.Integer(chance.randint(1, 4))
                if not name.is_integer:
                    value += self.sympy.Rational(chance.randint(1, 9), 10)
                values[name] = -value if name.is_negative else value
            try:
                pair = [complex(self.sympy.N(some.subs(values))) for some in (one, other)]
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                continue
            if not all(map(cmath.isfinite, pair)):
                continue
            if abs(pair[0] - pair[1]) > 1e-6 * max(1, abs(pair[1])):
                return f"{said}: the numbers do not agree. Do not rely on this result."
            tried += 1
        if not tried:
            return ""
        how = f"with {tried} choices of numbers" if names else "as numbers"
        return f"{said}, {how}: both sides agree."


# What a line can ask for, and the shape of SymPy that shows it without computing it.
_TASKS = {
    "integrate": "Integral", "diff": "Derivative", "limit": "Limit", "summation": "Sum",
    "product": "Product", "series": "", "simplify": "", "expand": "", "factor": "", "solve": "",
    "nsolve": "", "dsolve": "", "ndsolve": "", "eigenvals": "", "eigenvects": "", "N": "",
    "det": "", "inv": "", "trace": "", "commutator": "", "anticommutator": "",
}  # fmt: skip
_SAID = {
    "dsolve": "solve", "nsolve": "solve with numbers", "ndsolve": "solve with numbers",
    "eigenvals": "eigenvalues of", "eigenvects": "eigenvectors of", "inv": "inverse of",
    "det": "determinant of", "trace": "trace of", "N": "value of",
}  # fmt: skip
_ALSO = {
    "Integral": "integrate", "Derivative": "diff", "Limit": "limit", "Sum": "summation",
    "Product": "product",
}  # fmt: skip
_FUNCTIONS = (
    "sin cos tan cot sec csc asin acos atan atan2 sinh cosh tanh coth asinh acosh atanh log "
    "sqrt gamma beta zeta erf erfc erfi Ei Si Ci besselj bessely besseli besselk hankel1 "
    "hankel2 airyai airybi legendre assoc_legendre hermite laguerre assoc_laguerre chebyshevt "
    "chebyshevu gegenbauer jacobi Ynm hyper elliptic_k elliptic_e LambertW polylog factorial "
    "binomial DiracDelta Heaviside KroneckerDelta LeviCivita Matrix Eq Abs re im arg sign Min "
    "Max floor ceiling eye zeros diag "
).split()

LANGUAGE = f"""\
Tasks: {", ".join(_TASKS)}.
Functions: {", ".join(_FUNCTIONS)},
exp, ln, conjugate, transpose, adjoint, at.
Constants: pi, E, I, oo, hbar.
- Signs: + - * / ** and == for an equation. Every product has its *.
- integrate(f, x), integrate(f, (x, a, b)), diff(f, x, 2), limit(f, x, 0), limit(f, x, 0, 1) from
  above and -1 from below, summation(f, (n, 1, oo)), series(f, x, 0, 6), solve(equation, x),
  solve([equation, equation], (x, y)), nsolve(equation, x, 1) with numbers, from near 1
- dsolve(diff(f(x), x, 2) == -k**2*f(x), f(x), ics={{f(0): 0, at(diff(f(x), x), x, 0): 1}}), where
  "ics=" can be left out
- ndsolve(equation, f(x), {{f(0): 1, at(diff(f(x), x), x, 0): 0}}, (x, 0, 5)) solves with numbers
- eigenvals(Matrix([[0, 1], [1, 0]])), eigenvects(...), N(expression, 20)
- A name is a letter or a Greek letter in words, with digits or _ behind it: x, k_0, omega, lamda.
- After " where " stands what is known of the names: x real, n positive integer, A operator,
  Phi function. An operator does not commute. A boson is a ladder operator, with
  commutator(a, adjoint(a)) == 1."""

_TRANSLATE = """\
Write what the person wants to compute as one line of the language below. A computer algebra system
computes it, and the person sees your line before that.

{language}

- Compute nothing, simplify nothing and solve nothing yourself. Write the task as it is asked.
- After " where " put only what the words say, or what the symbols are by their nature: a mass, a
  length or a width is positive. Do not add what only makes the computation easier.
- A constant that is to be found from its Abs, as in a normalisation, is positive by convention.
- Use the passage only when the words speak of it, such as "this integral".
- The passage is the text of a printed page. Powers, indices, fractions and limits of integrals have
  lost their place there: "∫ π2 0 sinn(x)dx" was the integral from 0 to pi/2 of sin(x)**n. Write
  what was printed. When that cannot be told, or the words fit several formulas, the line is "".
- When the words ask for nothing that can be computed, or leave out what is needed, the line is "".

The passage:
{passage}

What the person wrote, in words, LaTeX or both:
{words}

Answer with JSON only: {{"line": "..."}}"""


def _drawn(some: Any) -> str:
    from sympy import pretty

    return pretty(some, use_unicode=True, wrap_line=False, num_columns=200)


def _number(some: Any) -> Any:
    """The value of an expression. An integral that SymPy cannot add up is left to mpmath."""
    import mpmath
    import sympy

    value = sympy.N(some, 15)
    if not value.has(sympy.Integral) and value.is_finite is not False:
        return value

    def added(one: Any) -> Any:
        if any(len(over) != 3 for over in one.limits) or one.free_symbols:
            return one
        names = [over[0] for over in one.limits]
        body = sympy.lambdify(names, one.function, "mpmath")
        ends = [[mpmath.mpmathify(sympy.N(end, 20)) for end in over[1:]] for over in one.limits]
        found, error = mpmath.quad(body, *ends, error=True)
        return sympy.Float(found, 10) if error < 1e-8 * max(1, abs(found)) else one

    try:
        return sympy.N(some.replace(lambda one: isinstance(one, sympy.Integral), added), 10)
    except (TypeError, ValueError, ArithmeticError):
        return value


def _asked(shown: Any) -> str:
    """What is asked, in LaTeX. A task without a sign of its own is said with its name."""
    from sympy import Dict, Tuple, latex

    name = getattr(getattr(shown, "func", None), "__name__", "")
    if name not in _TASKS:
        return latex(shown)
    if name in ("commutator", "anticommutator"):
        inside = ", ".join(map(latex, shown.args))
        return rf"\left[{inside}\right]" if name[0] == "c" else rf"\left\{{{inside}\right\}}"
    pieces = [rf"\text{{{_SAID.get(name, name)}}}"]
    for n, some in enumerate(shown.args):
        if isinstance(some, Dict):
            some = [rf"{latex(key)} = {latex(value)}" for key, value in some.items()]
            pieces.append(r"\text{with}\quad " + r",\quad ".join(some))
        elif n and name in ("solve", "nsolve", "dsolve", "ndsolve") and not isinstance(some, Tuple):
            word = "for" if n == 1 else "near"
            pieces.append(rf"\text{{{word}}}\quad {latex(some)}")
        else:
            pieces.append(latex(some))
    return r"\quad ".join(pieces)


def answer(line: str, only_show: bool) -> Answer:
    import sympy

    expression, about = split(line)
    if re.fullmatch(r"\w+", expression):
        raise Unreadable("a name alone is nothing to compute")
    shown = _Reader(about, True).read(expression)
    made = Answer(_drawn(shown), _asked(shown))
    if only_show:
        return made
    reader = _Reader(about, False)
    result = reader.read(expression)
    if isinstance(result, sympy.Expr) and not isinstance(result, sympy.MatrixBase):
        short = sympy.simplify(result) if sympy.count_ops(result) < 150 else result
        if sympy.count_ops(short) < sympy.count_ops(result) and "expand" not in expression:
            result = short
    made.result, made.line, made.latex = _drawn(result), str(result), sympy.latex(result)
    if result in (sympy.nan, sympy.zoo):
        made.result, made.latex, made.note = "", "", "This has no value, it does not converge."
        return made
    if isinstance(result, list) and not result:
        made.result, made.note = "", "SymPy found no solution."
    single = isinstance(result, sympy.Expr) and not isinstance(result, sympy.MatrixBase)
    if single and not result.free_symbols and not result.is_Rational:
        value = _number(result)
        if not value.has(sympy.Integral, sympy.Sum) and value != result:
            made.number = str(value)
    open_ones = (sympy.Integral, sympy.Sum, sympy.Limit)
    if hasattr(result, "has") and result.has(*open_ones):
        some_case = isinstance(result, sympy.Piecewise) and not result.args[0][0].has(*open_ones)
        made.note = "SymPy found no closed form" + (", only the number." if made.number else ".")
        if some_case:
            made.note = "This depends on a condition. Say more, as in “where a positive”."
    made.checks = list(dict.fromkeys(filter(None, (check() for check in reader.checks))))
    return made


def main() -> None:
    asked = json.load(sys.stdin)
    try:
        found = asdict(answer(asked["line"], asked["only_show"]))
    except Unreadable as error:
        found = {"unreadable": str(error)}
    except NotImplementedError as error:
        found = {"failed": str(error)}
        if "not real" in found["failed"]:
            found["failed"] += " Say what it is, as in “where A positive”."
    json.dump(found, sys.stdout)


if __name__ == "__main__":
    main()
