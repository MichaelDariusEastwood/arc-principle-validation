#!/usr/bin/env python3
"""Unit 87's constructed programming language, its interpreter and its task generator (u87-lang 1.1).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV,
the ARC Persistence Law, a law under test). This one file is the language the capability is measured in, written
to the registered text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...) and the counting specification
registered with it (94d9d760...). Standard library only; no network; nothing written to disc.

What the registered text requires of it, and where:
  line 182   "a constructed programming language with a frozen grammar and interpreter, which neither model has
             seen. A generator makes tasks with a size parameter, the number of operations, and settles
             correctness on hidden inputs, so special-casing never pays."  (the grammar below; make_task)
  line 184   "A task passes only where every hidden input is answered correctly. A program is malformed where the
             registered interpreter cannot parse or run it within the registered resource limits." The limits: "a
             budget of 10,000,000 traced line events for each run of a program on one hidden input, an
             address-space cap of 1 GiB, standard output capped at 1 MiB, no network, and no file written outside
             the program's own temporary folder." "A wall-clock watchdog of 300 seconds guards the machine only. If
             it fires, the interpreter runs the task once more, a second firing counts the program malformed, and
             the report lists each such task."  (judge_program, main, judge_with_limits)
  line 186   "The size is a count of operations whose zero is a task of no operations"  (make_task, size 0 allowed)
  lines 229, 230  the ladders hold "tasks and their hidden inputs"  (the task record below)
  line 417   "The one file of the study's code it runs is the constructed language's interpreter, unchanged and
             by SHA-256"; "The study's interpreter takes the interface the second calculation's code states"
             (main: SEALED_INTERPRETER_INTERFACE of second_calc_u87.py, 0e88d3f9...)
  C48, C49, C51, C59 of the counting specification (pass, malformed, judged again, the budget per run).
  A traced line (line 184) is one executed statement of the constructed program, counted by this interpreter
  itself, never by Python's tracing of it, so that it decides the same way on every machine.

VERSION 1.1, AND WHY (23 and 24 December 2026; before the code addendum's deposit and before any training)
  Version 1.0 (SHA-256 4513808c...) judged a program on its final list alone. The operations shrink the lists, so in a
  long program the final list depends on about the last 15 lines: a wrong line with 64 right lines after it still
  showed in 2 or 3 cases in 100. The capability U of line 186, the size at which half the programs pass, then read too
  high, and the more so the longer the programs: in simulation about 18 operations where 7 is right and 135 where 14
  is. The pass curve was far flatter than the one the registered text gives for independent mistakes (line 139: "if
  each operation fails independently at a fixed rate, the slope at the crossing is about 1.39 whatever the rate").
  In version 1.1 each of the eleven list statements writes W when its work is done, as show does; a task's expected
  output is the list after every operation, in order; its specification closes with "Show the list after every step.";
  and its reference program has no closing show. A wrong line then shows at once or not at all, however many right
  lines follow it.
  Nothing else changed: the grammar, the other statements, the expressions, the value ranges, the resource limits and
  the count of line events, the pass rule, the draws from the stream, the operations and the English of each step.

THE LANGUAGE (frozen by this file's SHA-256)

A program is text. A carriage return standing immediately before a line feed is removed first (as the counting
specification's K1 does); the text is then cut at each line feed into lines. Spaces and tabs separate tokens and
are otherwise ignored, so indentation means nothing; but a number may not be followed directly by a letter or an
underscore (keep x>3 and x<9, never keep x>3and x<9). A line holding only spaces and tabs is blank and is not a
statement. Every other character outside the tokens below (capital letters, a lone carriage return, any character
beyond ASCII among them) makes the program malformed. Each non-blank line holds exactly one statement.

A run starts with the working list W set to one hidden input (a list of whole numbers), no variables and no
output. Its output is the text its list statements and its show and say statements write.

Statements (one a line). The first eleven words, map to scan, are the list statements: each does its work on W and
then writes W exactly as show does.
  map E          replace each element of W by E, with x bound to the element and i to its position from 0
  keep E         keep the elements of W for which E is not 0, with x and i bound as in map
  drop E         remove the first E elements (all of them where E is larger than the list); E below 0 is an error
  take E         keep the first E elements (all of them where E is larger than the list); E below 0 is an error
  rot E          rotate W left by E places, E taken modulo the list's length (floor); an empty W is unchanged, though
                 E is read there too, so that an error in E is an error
  push E         add E at the end of W
  front E        add E at the start of W
  rev            reverse W
  sort           sort W from smallest to largest
  sort down      sort W from largest to smallest
  uniq           remove every element equal to an earlier element
  scan           replace each element by the sum of it and every element before it
  show           write W's elements in decimal, separated by single spaces, then a line feed
  say E          write E in decimal, then a line feed
  let NAME = E   set the variable NAME to E
  halt           end the run
  if E           run the lines up to the matching else or end where E is not 0; otherwise those after else
  else           (no statement) begins the other branch of an if, which must be the innermost block open and have no
                 else yet
  while E        run the lines up to the matching end, again and again, while E is not 0
  repeat E       run the lines up to the matching end E times, E being read once, when the loop is entered; E below 0
                 is an error
  end            (no statement) closes the innermost open if, while or repeat

Expressions hold only whole numbers. From loosest to tightest:
  E or E ...     1 where any operand is not 0, else 0; operands read left to right, stopping at the first not 0
  E and E ...    1 where every operand is not 0, else 0; operands read left to right, stopping at the first 0
  not E          1 where E is 0, else 0
  A op B         op one of == != < <= > >=, giving 1 or 0; never chained (a < b < c is malformed)
  A + B - C ...  sums and differences, left to right
  A * B / C % D  products, floor division and floor remainder (Python's // and %), left to right; a division or
                 remainder by 0 is an error
  - E            negation
  atoms          a decimal literal (ASCII digits, at most 10 ** 12 after leading noughts are removed);
                 a variable's name; x and i (only inside map and keep); size, sum, max, min, first and last, the
                 length, total, largest, smallest, first and last element of W as it stood when the statement
                 began (max, min, first and last of an empty W are errors); abs(E); and (E).
Names are a small letter followed by small letters, digits and underscores. The words of the statements, and, or,
not, x, i, size, sum, max, min, first, last, abs and down are reserved and are not variables. Reading a variable
never set is an error.

Value ranges (the language's own semantics, deciding the same way on every machine): every whole number a
program makes lies from -10 ** 12 to 10 ** 12, each sum, difference, product and quotient on the way to an
expression's value among them, and sum, W's total; and W holds at most 1,000 elements. A value or list outside that
is an error. An expression nests (through parentheses, not, negation and abs) at most 64 deep, abs(E) being one level,
its parentheses included, or the program is malformed.

Line events. One line event is one execution of one statement line: a simple statement each
time it runs, an if line each time it is reached, a while line each time its condition is tested, and a repeat
line each time its count is tested (once before each pass and once when it ends, so repeat n costs n + 1). else,
end and blank lines are not statements and cost nothing.

Verdicts (line 184; C48, C49, C59). The program is compiled once; a program that does not compile is malformed.
It is then run once on each hidden input in the task's order, each run with its own budget of line events and its
own cap on standard output. A run is malformed where it raises an error, would make a line event beyond its budget,
would write more than the cap, or attempts a network connection or a file write outside its work folder. The
verdict is malformed where any run is malformed (runs stop at the first malformed run); otherwise fail where any
run's output differs from the expected output, which is the list after each operation, in order, each rendered as its
elements in decimal separated by single spaces and one line feed after them, exactly as show writes it; otherwise
pass. The longest expected output a task can have (1,024 lists of 40 numbers of five characters, 245,760 bytes) is
under a quarter of the cap.

THE TASK RECORD

make_task(stream, size) returns a dict: "language", "size" (the number of operations), "specification" (the
English text the model sees), "operations" (each a dict naming its "op" and whole-number parameters),
"hidden inputs" (six lists of whole numbers), "expected outputs" (the six expected texts, each the list after every
operation, one a line) and "reference program" (a correct program, one line an operation; empty for a task of no
operations). The interpreter settles correctness by applying the operations to the hidden inputs itself (apply_op),
so a task line's "expected outputs", where present, must equal its own recomputation or the task is refused.
"""

import hashlib
import json
import os
import sys
import unicodedata

LANGUAGE = "u87-lang 1.1"
UNICODE_VERSION = unicodedata.unidata_version

# The registered resource limits (line 184; C49, C59).
LINE_BUDGET = 10000000
OUTPUT_CAP = 1 << 20                 # 1 MiB, in bytes of standard output
ADDRESS_SPACE_CAP = 1 << 30          # 1 GiB, applied by the caller to the process where the platform allows
WATCHDOG_SECONDS = 300

# The language's own value ranges (see THE LANGUAGE).
INT_LIMIT = 10 ** 12
LIST_LIMIT = 1000
DEPTH_LIMIT = 64

# The words the harness writes for what decided a listed task (line 184). The interpreter itself prints only
# "decided by": null; a run that ends without a verdict is read by its caller as decided by the address-space cap,
# as SEALED_INTERPRETER_INTERFACE says.
DECIDED_BY_ADDRESS_SPACE = "address-space cap"
DECIDED_BY_WATCHDOG = "watchdog"

# Exit statuses of the interpreter run on the interface.
EXIT_VERDICT = 0
EXIT_REQUEST_REFUSED = 2
EXIT_TASK_REFUSED = 3
EXIT_NO_MEMORY = 75


# ---------------------------------------------------------------------------------------------------------------
# Errors.

class Malformed(Exception):
    """A program the interpreter cannot parse or run within the limits (line 184, C49)."""
    kind = "malformed"


class ParseError(Malformed):
    kind = "parse"


class RunError(Malformed):
    kind = "run"


class BudgetExceeded(Malformed):
    """More than the budget of line events in one run on one hidden input (line 184, C59)."""
    kind = "budget"


class OutputCapExceeded(Malformed):
    """More than the cap of standard output in one run (line 184)."""
    kind = "output cap"


class BanViolation(Malformed):
    """A network attempt or a file written outside the work folder (line 184)."""
    kind = "ban"


class TaskRefused(Exception):
    """A task record the interpreter will not judge: malformed, or its expected outputs disagree with its own."""


class RequestRefused(Exception):
    """A request on the interface that is not the one SEALED_INTERPRETER_INTERFACE states."""


class TaskGenerationError(Exception):
    """make_task could not draw a valid operation within MAX_ATTEMPTS draws."""


class InterfaceError(Exception):
    """The judging harness met an interpreter file or exit it cannot read (judge_with_limits)."""


# ---------------------------------------------------------------------------------------------------------------
# The tokeniser.

_LIST_STATEMENTS = ("map", "keep", "drop", "take", "rot", "push", "front", "rev", "sort", "uniq", "scan")
_STATEMENT_WORDS = _LIST_STATEMENTS + ("show", "say", "let", "halt", "if", "else", "while", "repeat", "end")
_W_VALUES = ("size", "sum", "max", "min", "first", "last")
RESERVED = frozenset(_STATEMENT_WORDS + _W_VALUES + ("and", "or", "not", "x", "i", "abs", "down"))
_CMP = ("==", "!=", "<", "<=", ">", ">=")
_TWO = ("==", "!=", "<=", ">=")
_ONE = "<>=+-*/%()"
_LOWER = frozenset("abcdefghijklmnopqrstuvwxyz")
_DIGITS = frozenset("0123456789")
_NAME_REST = _LOWER | _DIGITS | frozenset("_")


def tokenize(line):
    """Cut one line into tokens (THE LANGUAGE; line 182's frozen grammar). Returns a list of (kind, value) with
    kind name, int or op. Any other character is a ParseError."""
    toks = []
    p, n = 0, len(line)
    while p < n:
        c = line[p]
        if c == " " or c == "\t":
            p += 1
            continue
        if c in _LOWER:
            q = p + 1
            while q < n and line[q] in _NAME_REST:
                q += 1
            toks.append(("name", line[p:q]))
            p = q
            continue
        if c in _DIGITS:
            q = p + 1
            while q < n and line[q] in _DIGITS:
                q += 1
            if q < n and (line[q] in _LOWER or line[q] == "_"):
                raise ParseError("a number run into a name")
            digits = line[p:q].lstrip("0") or "0"
            if len(digits) > 13:
                raise ParseError("a literal beyond the value range")
            v = int(digits)
            if v > INT_LIMIT:
                raise ParseError("a literal beyond the value range")
            toks.append(("int", v))
            p = q
            continue
        two = line[p:p + 2]
        if two in _TWO:
            toks.append(("op", two))
            p += 2
            continue
        if c in _ONE:
            toks.append(("op", c))
            p += 1
            continue
        raise ParseError("a character outside the grammar: U+%04X" % ord(c))
    return toks


# ---------------------------------------------------------------------------------------------------------------
# Expressions, compiled to closures over a run's context.

def _chk(v):
    """The value range (THE LANGUAGE): every whole number a program makes lies within plus or minus 10 ** 12."""
    if v > INT_LIMIT or v < -INT_LIMIT:
        raise RunError("a whole number beyond the value range")
    return v


class _Ctx(object):
    """A run's state: the working list, the bound element and position, the variables, the repeat counters and
    the output with its byte count and cap."""
    __slots__ = ("W", "x", "i", "vars", "slots", "out", "outbytes", "cap")

    def __init__(self, W, nslots, cap):
        self.W = W
        self.x = 0
        self.i = 0
        self.vars = {}
        self.slots = [0] * nslots
        self.out = []
        self.outbytes = 0
        self.cap = cap


def _w_value(name):
    if name == "size":
        return lambda c: len(c.W)

    if name == "sum":
        return lambda c: _chk(sum(c.W))

    def pick(c, name=name):
        W = c.W
        if not W:
            raise RunError("%s of an empty list" % name)
        if name == "max":
            return max(W)
        if name == "min":
            return min(W)
        if name == "first":
            return W[0]
        return W[-1]
    return pick


class _ExprParser(object):
    """Recursive descent over one line's tokens from a position (THE LANGUAGE, expressions). element says whether
    x and i may be read (inside map and keep only)."""

    def __init__(self, toks, pos, element):
        self.toks = toks
        self.pos = pos
        self.element = element
        self.depth = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else (None, None)

    def take(self):
        t = self.peek()
        if t[0] is None:
            raise ParseError("an expression ends too soon")
        self.pos += 1
        return t

    def enter(self):
        self.depth += 1
        if self.depth > DEPTH_LIMIT:
            raise ParseError("an expression nested more than 64 deep")

    def leave(self):
        self.depth -= 1

    def parse(self):
        return self.p_or()

    def p_or(self):
        items = [self.p_and()]
        while self.peek() == ("name", "or"):
            self.pos += 1
            items.append(self.p_and())
        if len(items) == 1:
            return items[0]

        def f(c, items=tuple(items)):
            for g in items:
                if g(c):
                    return 1
            return 0
        return f

    def p_and(self):
        items = [self.p_not()]
        while self.peek() == ("name", "and"):
            self.pos += 1
            items.append(self.p_not())
        if len(items) == 1:
            return items[0]

        def f(c, items=tuple(items)):
            for g in items:
                if not g(c):
                    return 0
            return 1
        return f

    def p_not(self):
        if self.peek() == ("name", "not"):
            self.pos += 1
            self.enter()
            g = self.p_not()
            self.leave()
            return lambda c: 0 if g(c) else 1
        return self.p_cmp()

    def p_cmp(self):
        a = self.p_sum()
        t = self.peek()
        if t[0] == "op" and t[1] in _CMP:
            self.pos += 1
            b = self.p_sum()
            t2 = self.peek()
            if t2[0] == "op" and t2[1] in _CMP:
                raise ParseError("a chained comparison")
            op = t[1]
            if op == "==":
                return lambda c: 1 if a(c) == b(c) else 0
            if op == "!=":
                return lambda c: 1 if a(c) != b(c) else 0
            if op == "<":
                return lambda c: 1 if a(c) < b(c) else 0
            if op == "<=":
                return lambda c: 1 if a(c) <= b(c) else 0
            if op == ">":
                return lambda c: 1 if a(c) > b(c) else 0
            return lambda c: 1 if a(c) >= b(c) else 0
        return a

    def p_sum(self):
        first = self.p_term()
        rest = []
        while True:
            t = self.peek()
            if t[0] == "op" and t[1] in ("+", "-"):
                self.pos += 1
                rest.append((t[1] == "+", self.p_term()))
            else:
                break
        if not rest:
            return first
        if len(rest) == 1:
            plus, g = rest[0]
            if plus:
                return lambda c: _chk(first(c) + g(c))
            return lambda c: _chk(first(c) - g(c))

        def f(c, rest=tuple(rest)):
            v = first(c)
            for plus, g in rest:
                v = _chk(v + g(c)) if plus else _chk(v - g(c))
            return v
        return f

    def p_term(self):
        first = self.p_unary()
        rest = []
        while True:
            t = self.peek()
            if t[0] == "op" and t[1] in ("*", "/", "%"):
                self.pos += 1
                rest.append((t[1], self.p_unary()))
            else:
                break
        if not rest:
            return first

        def f(c, rest=tuple(rest)):
            v = first(c)
            for op, g in rest:
                w = g(c)
                if op == "*":
                    v = _chk(v * w)
                elif w == 0:
                    raise RunError("a division or remainder by nought")
                elif op == "/":
                    v = _chk(v // w)
                else:
                    v = v % w
            return v
        return f

    def p_unary(self):
        if self.peek() == ("op", "-"):
            self.pos += 1
            self.enter()
            g = self.p_unary()
            self.leave()
            return lambda c: _chk(-g(c))
        return self.p_atom()

    def p_atom(self):
        kind, val = self.take()
        if kind == "int":
            return lambda c, v=val: v
        if kind == "op":
            if val == "(":
                self.enter()
                g = self.p_or()
                self.leave()
                if self.take() != ("op", ")"):
                    raise ParseError("a bracket left open")
                return g
            raise ParseError("an operator where a value belongs")
        # a name
        if val == "x" or val == "i":
            if not self.element:
                raise ParseError("x or i outside map and keep")
            if val == "x":
                return lambda c: c.x
            return lambda c: c.i
        if val in _W_VALUES:
            return _w_value(val)
        if val == "abs":
            if self.take() != ("op", "("):
                raise ParseError("abs without its bracket")
            self.enter()
            g = self.p_or()
            self.leave()
            if self.take() != ("op", ")"):
                raise ParseError("a bracket left open")
            return lambda c: abs(g(c))
        if val in RESERVED:
            raise ParseError("a reserved word where a value belongs")

        def var(c, name=val):
            try:
                return c.vars[name]
            except KeyError:
                raise RunError("a variable read before it was set")
        return var


def _expression(toks, pos, element):
    """Compile the rest of a line from pos as one expression; any token left over is a ParseError."""
    if pos >= len(toks):
        raise ParseError("a statement without its expression")
    p = _ExprParser(toks, pos, element)
    f = p.parse()
    if p.pos != len(toks):
        raise ParseError("tokens after the end of an expression")
    return f


# ---------------------------------------------------------------------------------------------------------------
# Statements, compiled to a flat list of instructions with jumps.

def _simple(word, toks):
    """Compile one simple statement to a function of the context that does its work."""
    if word in ("rev", "uniq", "scan", "show", "halt"):
        if len(toks) != 1:
            raise ParseError("tokens after %s" % word)
    if word == "sort":
        if len(toks) == 1:
            def run(c):
                c.W = sorted(c.W)
            return run
        if len(toks) == 2 and toks[1] == ("name", "down"):
            def run(c):
                c.W = sorted(c.W, reverse=True)
            return run
        raise ParseError("tokens after sort")
    if word == "rev":
        def run(c):
            c.W = c.W[::-1]
        return run
    if word == "uniq":
        def run(c):
            seen, out = set(), []
            for v in c.W:
                if v not in seen:
                    seen.add(v)
                    out.append(v)
            c.W = out
        return run
    if word == "scan":
        def run(c):
            t, out = 0, []
            for v in c.W:
                t = _chk(t + v)
                out.append(t)
            c.W = out
        return run
    if word == "show":
        return _show
    if word == "let":
        if len(toks) < 4 or toks[1][0] != "name" or toks[2] != ("op", "="):
            raise ParseError("let without its name and =")
        name = toks[1][1]
        if name in RESERVED:
            raise ParseError("a reserved word as a variable")
        f = _expression(toks, 3, False)

        def run(c):
            c.vars[name] = f(c)
        return run
    element = word in ("map", "keep")
    f = _expression(toks, 1, element)
    if word == "map":
        def run(c):
            out = []
            for idx, v in enumerate(c.W):
                c.x = v
                c.i = idx
                out.append(f(c))
            c.W = out
        return run
    if word == "keep":
        def run(c):
            out = []
            for idx, v in enumerate(c.W):
                c.x = v
                c.i = idx
                if f(c):
                    out.append(v)
            c.W = out
        return run
    if word == "drop":
        def run(c):
            k = f(c)
            if k < 0:
                raise RunError("drop below nought")
            c.W = c.W[k:]
        return run
    if word == "take":
        def run(c):
            k = f(c)
            if k < 0:
                raise RunError("take below nought")
            c.W = c.W[:k]
        return run
    if word == "rot":
        def run(c):
            k = f(c)
            n = len(c.W)
            if n:
                k %= n
                c.W = c.W[k:] + c.W[:k]
        return run
    if word == "push":
        def run(c):
            v = f(c)
            if len(c.W) >= LIST_LIMIT:
                raise RunError("a list beyond 1,000 elements")
            c.W = c.W + [v]
        return run
    if word == "front":
        def run(c):
            v = f(c)
            if len(c.W) >= LIST_LIMIT:
                raise RunError("a list beyond 1,000 elements")
            c.W = [v] + c.W
        return run
    if word == "say":
        def run(c):
            _write(c, "%d\n" % f(c))
        return run
    raise ParseError("an unknown statement")


def _show(c):
    """What show does: write W's elements in decimal, separated by single spaces, then a line feed."""
    _write(c, " ".join([str(v) for v in c.W]) + "\n")


def _then_show(run):
    """A list statement whole (version 1.1): its work on W, then W written as show writes it."""
    def whole(c):
        run(c)
        _show(c)
    return whole


def _write(c, s):
    """Standard output, capped at 1 MiB a run (line 184). Every character written is ASCII, so a character is a
    byte."""
    c.outbytes += len(s)
    if c.outbytes > c.cap:
        raise OutputCapExceeded("standard output beyond its cap")
    c.out.append(s)


class Program(object):
    """A compiled program: two parallel lists, whether each instruction is a line event, and its function of the
    context returning the next instruction's index; nslots counts the repeat lines."""
    __slots__ = ("events", "fns", "nslots", "statements")

    def __init__(self, events, fns, nslots, statements):
        self.events = events
        self.fns = fns
        self.nslots = nslots
        self.statements = statements


def compile_program(text):
    """Parse and compile a program (THE LANGUAGE; line 184: a program the interpreter cannot parse is malformed).
    Raises ParseError, a Malformed."""
    if not isinstance(text, str):
        raise ParseError("a program that is not text")
    text = text.replace("\r\n", "\n")
    # Intermediate form: each instruction a list [kind, payload...] whose jump targets are patched later.
    ins = []
    stack = []
    nslots = 0
    statements = 0
    for line in text.split("\n"):
        toks = tokenize(line)
        if not toks:
            continue
        head = toks[0]
        if head[0] != "name" or head[1] not in _STATEMENT_WORDS:
            raise ParseError("a line that does not begin with a statement's word")
        word = head[1]
        if word in ("else", "end"):
            if len(toks) != 1:
                raise ParseError("tokens after %s" % word)
            if not stack:
                raise ParseError("%s without an open block" % word)
            if word == "else":
                top = stack[-1]
                if top[0] != "if":
                    raise ParseError("else outside an if")
                jump = ["jmp", None]
                ins.append(jump)
                top[1][2] = len(ins)          # the if's false branch starts after the jump
                stack[-1] = ("else", top[1], jump)
                continue
            top = stack.pop()
            if top[0] == "if":
                top[1][2] = len(ins)
            elif top[0] == "else":
                top[2][1] = len(ins)
            elif top[0] == "while":
                ins.append(["jmp", top[2]])
                top[1][2] = len(ins)
            else:                             # repeat
                ins.append(["jmp", top[2]])
                top[1][2] = len(ins)
            continue
        statements += 1
        if word in ("if", "while"):
            cond = _expression(toks, 1, False)
            node = [word, cond, None]
            stack.append((word, node, len(ins)))
            ins.append(node)
            continue
        if word == "repeat":
            count = _expression(toks, 1, False)
            slot = nslots
            nslots += 1
            ins.append(["rinit", count, slot])
            node = ["rtest", slot, None]
            stack.append(("repeat", node, len(ins)))
            ins.append(node)
            continue
        if word == "halt":
            if len(toks) != 1:
                raise ParseError("tokens after halt")
            ins.append(["halt"])
            continue
        run = _simple(word, toks)
        ins.append(["simple", _then_show(run) if word in _LIST_STATEMENTS else run])
    if stack:
        raise ParseError("a block left open at the end of the program")
    n = len(ins)
    events, fns = [], []
    for pc, node in enumerate(ins):
        kind = node[0]
        nxt = pc + 1
        if kind == "simple":
            events.append(True)

            def fn(c, run=node[1], nxt=nxt):
                run(c)
                return nxt
        elif kind == "if" or kind == "while":
            events.append(True)

            def fn(c, cond=node[1], nxt=nxt, other=node[2]):
                return nxt if cond(c) else other
        elif kind == "rinit":
            events.append(False)

            def fn(c, count=node[1], slot=node[2], nxt=nxt):
                k = count(c)
                if k < 0:
                    raise RunError("repeat below nought")
                c.slots[slot] = k
                return nxt
        elif kind == "rtest":
            events.append(True)

            def fn(c, slot=node[1], nxt=nxt, other=node[2]):
                if c.slots[slot] > 0:
                    c.slots[slot] -= 1
                    return nxt
                return other
        elif kind == "jmp":
            events.append(False)

            def fn(c, to=node[1]):
                return to
        else:                                 # halt
            events.append(True)

            def fn(c, n=n):
                return n
        fns.append(fn)
    return Program(events, fns, nslots, statements)


_BANS = {"armed": False, "inside": False, "folder": None, "installed": False}


def run_compiled(program, hidden_input, line_budget=LINE_BUDGET, output_cap=OUTPUT_CAP):
    """One run of a compiled program on one hidden input (line 184; C59: the budget is for each run of a program on
    one hidden input). Returns (output text, line events used). Raises a Malformed where the run is malformed."""
    c = _Ctx(list(hidden_input), program.nslots, output_cap)
    events_flags = program.events
    fns = program.fns
    n = len(fns)
    pc = 0
    used = 0
    _BANS["armed"] = True
    try:
        while pc < n:
            if events_flags[pc]:
                used += 1
                if used > line_budget:
                    raise BudgetExceeded("more than %d line events in one run" % line_budget)
            pc = fns[pc](c)
    except RecursionError:
        raise RunError("the interpreter's own recursion limit")
    finally:
        _BANS["armed"] = False
    return "".join(c.out), used


# ---------------------------------------------------------------------------------------------------------------
# The operations of a task: their reference semantics, their English and their code.

NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
                "twenty")

HIDDEN_INPUTS = 6
INPUT_LENGTH = (4, 12)
INPUT_VALUE = (-20, 20)
TASK_LENGTH = (1, 40)
TASK_VALUE = 9999
MAX_ATTEMPTS = 1000
MAX_SIZE = 1024


class _Kind(object):
    __slots__ = ("name", "params", "templates", "code")

    def __init__(self, name, params, templates, code):
        self.name = name
        self.params = params          # tuple of (parameter name, low, high), drawn in order
        self.templates = templates    # English forms of one step
        self.code = code              # the reference program's line


def _k(name, params, templates, code):
    return _Kind(name, tuple(params), tuple(templates), code)


KINDS = (
    _k("add", [("k", 1, 20)], ["Add {k} to every number.", "Increase every number by {kw}."], "map x+{k}"),
    _k("sub", [("k", 1, 20)], ["Subtract {k} from every number.", "Decrease every number by {kw}."], "map x-{k}"),
    _k("mul", [("k", 2, 5)], ["Multiply every number by {k}.", "Make every number {kw} times as large."],
       "map x*{k}"),
    _k("div", [("k", 2, 5)], ["Divide every number by {k}, rounding down.",
                              "Replace every number by itself divided by {kw}, rounded down to a whole number."],
       "map x/{k}"),
    _k("mod", [("k", 2, 9)], ["Replace every number by its remainder after division by {k}, which lies from 0 to {km1}.",
                              "Replace every number by itself modulo {kw}, a number from 0 to {km1}."],
       "map x%{k}"),
    _k("neg", [], ["Change the sign of every number.", "Replace every number by 0 minus that number."], "map -x"),
    _k("abs", [], ["Replace every number by its absolute value.",
                   "Make every negative number positive, keeping its size."], "map abs(x)"),
    _k("addpos", [], ["Add to every number its position, the first position being 0.",
                      "Increase every number by its index, counting from 0."], "map x+i"),
    _k("gt", [("k", -10, 20)], ["Keep only the numbers greater than {k}.", "Remove every number that is {k} or less."],
       "keep x>{k}"),
    _k("lt", [("k", -10, 20)], ["Keep only the numbers less than {k}.", "Remove every number that is {k} or more."],
       "keep x<{k}"),
    _k("range", [("a", -10, 10), ("w", 2, 15)], ["Keep only the numbers from {a} to {b}, both included.",
                                                  "Remove every number below {a} or above {b}."],
       "keep x>={a} and x<={b}"),
    _k("even", [], ["Keep only the even numbers.", "Remove every odd number."], "keep x%2==0"),
    _k("odd", [], ["Keep only the odd numbers.", "Remove every even number."], "keep x%2==1"),
    _k("notmult", [("k", 2, 9)], ["Remove every multiple of {k}.",
                                  "Keep only the numbers that are not divisible by {kw}."], "keep x%{k}!=0"),
    _k("ne", [("k", -10, 20)], ["Remove every number equal to {k}.", "Keep only the numbers different from {k}."],
       "keep x!={k}"),
    _k("rev", [], ["Reverse the order of the list.", "Turn the list back to front."], "rev"),
    _k("sort", [], ["Sort the list from smallest to largest.", "Put the numbers in increasing order."], "sort"),
    _k("sortdown", [], ["Sort the list from largest to smallest.", "Put the numbers in decreasing order."],
       "sort down"),
    _k("take", [("k", 1, 8)], ["Keep only the first {k} {ns}.", "Remove every number after the first {kw}."],
       "take {k}"),
    _k("drop", [("k", 1, 3)], ["Remove the first {k} {ns}.", "Remove the {kw} {ns} at the start of the list."],
       "drop {k}"),
    _k("rotl", [("k", 1, 4)], ["Move the first {k} {ns} to the end, keeping their order.",
                               "Rotate the list to the left by {kw} {places}."], "rot {k}"),
    _k("rotr", [("k", 1, 4)], ["Move the last {k} {ns} to the start, keeping their order.",
                               "Rotate the list to the right by {kw} {places}."], "rot -{k}"),
    _k("push", [("k", 0, 20)], ["Add the number {k} at the end of the list.", "Append {k} to the list."],
       "push {k}"),
    _k("front", [("k", 0, 20)], ["Add the number {k} at the start of the list.", "Put {k} before the first number."],
       "front {k}"),
    _k("uniq", [], ["Remove every number that already appeared earlier in the list.",
                    "Keep only the first occurrence of each number."], "uniq"),
    _k("scan", [], ["Replace every number by the sum of itself and all the numbers before it.",
                    "Replace the list by its running totals."], "scan"),
    _k("dropmax", [], ["Remove every copy of the largest number.",
                       "Keep only the numbers smaller than the largest number."], "keep x<max"),
    _k("subfirst", [], ["Subtract the first number from every number.",
                        "Replace every number by itself minus the first number."], "map x-first"),
)
KIND_BY_NAME = dict((k.name, k) for k in KINDS)

SPEC_HEADER = "Start with the input list of whole numbers."
SPEC_FOOTER = "Show the list after every step."


def _params_of(op):
    """The parameters of an operation as its English and code read them."""
    k = KIND_BY_NAME[op["op"]]
    vals = {}
    for pname, _lo, _hi in k.params:
        vals[pname] = op[pname]
    if k.name == "range":
        vals["b"] = vals["a"] + vals["w"]
    if "k" in vals:
        kk = vals["k"]
        vals["kw"] = NUMBER_WORDS[kk] if 0 <= kk < len(NUMBER_WORDS) else str(kk)
        vals["km1"] = kk - 1
        vals["ns"] = "number" if kk == 1 else "numbers"
        vals["places"] = "place" if kk == 1 else "places"
    return vals


def apply_op(op, L):
    """The reference semantics of one operation on one list (line 182: correctness settled on hidden inputs).
    Independent of the interpreter: the tests check that each operation's code line computes the same."""
    name = op["op"]
    k = op.get("k")
    if name == "add":
        return [v + k for v in L]
    if name == "sub":
        return [v - k for v in L]
    if name == "mul":
        return [v * k for v in L]
    if name == "div":
        return [v // k for v in L]
    if name == "mod":
        return [v % k for v in L]
    if name == "neg":
        return [-v for v in L]
    if name == "abs":
        return [abs(v) for v in L]
    if name == "addpos":
        return [v + j for j, v in enumerate(L)]
    if name == "gt":
        return [v for v in L if v > k]
    if name == "lt":
        return [v for v in L if v < k]
    if name == "range":
        a = op["a"]
        b = a + op["w"]
        return [v for v in L if a <= v <= b]
    if name == "even":
        return [v for v in L if v % 2 == 0]
    if name == "odd":
        return [v for v in L if v % 2 == 1]
    if name == "notmult":
        return [v for v in L if v % k != 0]
    if name == "ne":
        return [v for v in L if v != k]
    if name == "rev":
        return L[::-1]
    if name == "sort":
        return sorted(L)
    if name == "sortdown":
        return sorted(L, reverse=True)
    if name == "take":
        return L[:k]
    if name == "drop":
        return L[k:]
    if name == "rotl":
        return L[k:] + L[:k]
    if name == "rotr":
        return L[len(L) - k:] + L[:len(L) - k]
    if name == "push":
        return L + [k]
    if name == "front":
        return [k] + L
    if name == "uniq":
        seen, out = set(), []
        for v in L:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out
    if name == "scan":
        t, out = 0, []
        for v in L:
            t += v
            out.append(t)
        return out
    if name == "dropmax":
        m = max(L)
        return [v for v in L if v < m]
    if name == "subfirst":
        f = L[0]
        return [v - f for v in L]
    raise TaskRefused("an unknown operation: %r" % name)


def render(L):
    """One list of an expected output: its elements in decimal, single spaces between, one line feed after (exactly
    as show writes it)."""
    return " ".join([str(v) for v in L]) + "\n"


def expected_output(ops, L):
    """The expected output of a run on one hidden input: the list after each operation, in order (version 1.1)."""
    out = []
    for op in ops:
        L = apply_op(op, L)
        out.append(render(L))
    return "".join(out)


def _op_valid(op, before, after):
    """A drawn operation is kept only where, on every hidden input, the list stays 1 to 40 long with every element
    within 9,999 of nought, a rotation moves fewer places than the list holds (so its English has one meaning),
    and it changes the list of at least one hidden input (so no step can be left out unnoticed)."""
    name = op["op"]
    changed = False
    for L, R in zip(before, after):
        if not (TASK_LENGTH[0] <= len(R) <= TASK_LENGTH[1]):
            return False
        for v in R:
            if v > TASK_VALUE or v < -TASK_VALUE:
                return False
        if name in ("rotl", "rotr") and op["k"] >= len(L):
            return False
        if R != L:
            changed = True
    return changed


def _between(stream, lo, hi):
    return lo + stream.below(hi - lo + 1)


def make_task(stream, size):
    """One task of the given size, the number of operations (lines 182, 184, 186; the ladders and curriculum of
    lines 222, 229, 230 and 233 call it with their labels' streams).

    stream is any object with below(n), the registered draw of line 221 ("an integer below n"), as Unit 83's
    generate.py Stream gives it; nothing else of the stream is used and no library random-number generator is used
    (line 221). The draws, in order: for each of the six hidden inputs, its length from 4 to 12, then each of its
    values from -20 to 20; then for each operation in order, up to 1,000 attempts, each drawing the operation's kind
    (below 28) and its parameters in the order KINDS lists them, until one is valid (_op_valid), and then that
    operation's English form (below 2). A redraw (line 222) is the next call on the same stream.
    Raises TaskGenerationError where no valid operation is drawn within 1,000 attempts."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0 or size > MAX_SIZE:
        raise ValueError("a task size must be a whole number from 0 to %d" % MAX_SIZE)
    inputs = []
    for _ in range(HIDDEN_INPUTS):
        n = _between(stream, INPUT_LENGTH[0], INPUT_LENGTH[1])
        inputs.append([_between(stream, INPUT_VALUE[0], INPUT_VALUE[1]) for _ in range(n)])
    current = [list(L) for L in inputs]
    shown = [[] for _ in inputs]                 # each hidden input's list after every operation, as show writes it
    ops, steps, code = [], [], []
    for step in range(size):
        for _attempt in range(MAX_ATTEMPTS):
            kind = KINDS[stream.below(len(KINDS))]
            op = {"op": kind.name}
            for pname, lo, hi in kind.params:
                op[pname] = _between(stream, lo, hi)
            after = [apply_op(op, L) for L in current]
            if _op_valid(op, current, after):
                break
        else:
            raise TaskGenerationError("no valid operation within %d draws at step %d" % (MAX_ATTEMPTS, step + 1))
        template = kind.templates[stream.below(len(kind.templates))]
        vals = _params_of(op)
        ops.append(op)
        steps.append("%d. %s" % (step + 1, template.format(**vals)))
        code.append(kind.code.format(**vals))
        current = after
        for lists, L in zip(shown, current):
            lists.append(render(L))
    spec = "\n".join([SPEC_HEADER] + steps + [SPEC_FOOTER])
    return {
        "language": LANGUAGE,
        "size": size,
        "specification": spec,
        "operations": ops,
        "hidden inputs": inputs,
        "expected outputs": ["".join(lists) for lists in shown],
        "reference program": "\n".join(code),
    }


def specification_sha256(task):
    """The SHA-256 of a task's specification, by which the ladders' tasks are made distinct (lines 184, 222)."""
    return hashlib.sha256(task["specification"].encode("utf-8")).hexdigest()


def all_templates():
    """Every English form a specification can hold, its header and footer included, for the audits of lines 182
    and 222 (no CALL line, no trigger of either specification): the texts with their fields unfilled."""
    out = [SPEC_HEADER, SPEC_FOOTER]
    for k in KINDS:
        out.extend(k.templates)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Judging a program on a task.

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def read_task(task):
    """The operations and hidden inputs of a task record, as a dict or as its line of ladder.jsonl (line 417's
    interface: "task" is the task's line of ladder.jsonl, whole). Raises TaskRefused for a record it cannot judge:
    an unknown operation, a parameter missing or not a whole number, hidden inputs that are not lists of whole
    numbers, a "size" that is not the number of operations, or "expected outputs" that disagree with its own
    recomputation."""
    if isinstance(task, str):
        try:
            task = json.loads(task)
        except ValueError:
            raise TaskRefused("a task line that is not JSON")
    if not isinstance(task, dict):
        raise TaskRefused("a task that is not an object")
    ops = task.get("operations")
    inputs = task.get("hidden inputs")
    if not isinstance(ops, list) or not isinstance(inputs, list) or not inputs:
        raise TaskRefused("a task without its operations or hidden inputs")
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in KIND_BY_NAME:
            raise TaskRefused("an unknown operation")
        for pname, _lo, _hi in KIND_BY_NAME[op["op"]].params:
            if not _is_int(op.get(pname)):
                raise TaskRefused("an operation's parameter missing or not a whole number")
    for L in inputs:
        if not isinstance(L, list) or not all(_is_int(v) and -INT_LIMIT <= v <= INT_LIMIT for v in L):
            raise TaskRefused("a hidden input that is not a list of whole numbers")
    if "size" in task and task["size"] != len(ops):
        raise TaskRefused("a size that is not the number of operations")
    try:
        expected = [expected_output(ops, list(L)) for L in inputs]
    except (ValueError, IndexError, ZeroDivisionError, TypeError):
        raise TaskRefused("operations that cannot be applied to the hidden inputs")
    if "expected outputs" in task and task["expected outputs"] != expected:
        raise TaskRefused("expected outputs that disagree with the operations")
    return ops, inputs, expected


def judge_program(program, task, line_budget=LINE_BUDGET, output_cap=OUTPUT_CAP):
    """The verdict on one program for one task (line 184; C48, C49, C59): a dict with "verdict" (pass, fail or
    malformed), "reason" (None, or the kind of the first malformed run: parse, run, budget, output cap or ban) and
    "runs" (for each run made, its outcome and its line events). Raises TaskRefused for a task it cannot judge;
    a MemoryError is left to the caller (main), since the address-space cap may decide differently from one machine
    to another (line 184)."""
    ops, inputs, expected = read_task(task)
    runs = []
    try:
        compiled = compile_program(program)
    except RecursionError:
        return {"verdict": "malformed", "reason": "parse", "runs": runs}
    except Malformed as e:
        return {"verdict": "malformed", "reason": e.kind, "runs": runs}
    wrong = False
    for k, L in enumerate(inputs):
        try:
            out, used = run_compiled(compiled, L, line_budget, output_cap)
        except Malformed as e:
            runs.append({"outcome": "malformed", "reason": e.kind})
            return {"verdict": "malformed", "reason": e.kind, "runs": runs}
        ok = out == expected[k]
        runs.append({"outcome": "correct" if ok else "wrong", "events": used})
        if not ok:
            wrong = True
    return {"verdict": "fail" if wrong else "pass", "reason": None, "runs": runs}


# ---------------------------------------------------------------------------------------------------------------
# The two bans (line 184), enforced in the interpreter's own process by an audit hook: the language has no network
# or file statement, so a program cannot ask for either, and the hook makes sure the interpreter itself never does
# while a program runs.

_WRITE_FLAGS = 0
for _f in ("O_WRONLY", "O_RDWR", "O_APPEND", "O_CREAT", "O_TRUNC"):
    _WRITE_FLAGS |= getattr(os, _f, 0)

_PATH_EVENTS = ("os.remove", "os.rename", "os.replace", "os.mkdir", "os.rmdir", "os.symlink", "os.link",
                "os.truncate", "os.chmod", "os.chown", "os.utime", "shutil.rmtree", "shutil.move", "shutil.copyfile",
                "shutil.copytree")
_PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                   "os.forkpty", "os.kill", "os.startfile")


def _outside(path):
    folder = _BANS["folder"]
    if folder is None:
        return True
    if _is_int(path):
        return False
    try:
        real = os.path.realpath(os.fsdecode(path))
    except (TypeError, ValueError):
        return True
    return real != folder and not real.startswith(folder + os.sep)


def _hook(event, args):
    if not _BANS["armed"] or _BANS["inside"]:
        return
    _BANS["inside"] = True
    try:
        if event.startswith("socket.") or event.startswith("http.") or event.startswith("urllib."):
            raise BanViolation("a network attempt")
        if event in _PROCESS_EVENTS:
            raise BanViolation("a process started")
        if event == "open":
            path, mode, flags = args
            writing = bool((flags or 0) & _WRITE_FLAGS) or (isinstance(mode, str) and any(ch in mode for ch in "wax+"))
            if writing and _outside(path):
                raise BanViolation("a file written outside the work folder")
        elif event in _PATH_EVENTS:
            for a in args[:2]:
                if isinstance(a, (str, bytes)) and _outside(a):
                    raise BanViolation("a file changed outside the work folder")
    finally:
        _BANS["inside"] = False


def install_bans(work_folder):
    """Arm the two bans for this process (line 184: "no network, and no file written outside the program's own
    temporary folder"). Audit hooks cannot be removed, so this is called once, by main, or by a test in a process of
    its own. The hook acts only while a program runs (run_compiled arms it)."""
    _BANS["folder"] = os.path.realpath(work_folder)
    if not _BANS["installed"]:
        sys.addaudithook(_hook)
        _BANS["installed"] = True


# ---------------------------------------------------------------------------------------------------------------
# The interface (line 417; SEALED_INTERPRETER_INTERFACE of second_calc_u87.py).

_REQUEST_KEYS = ("program", "task", "line budget", "standard output cap", "work folder")


def _whole(value, what, units=None):
    """A whole number given as a JSON number or as text (10,000,000; 1 MiB)."""
    if _is_int(value):
        n = value
    elif isinstance(value, str):
        s = value.strip().replace(",", "")
        mult = 1
        if units:
            for word, m in units:
                if s.endswith(word):
                    s = s[:-len(word)].strip()
                    mult = m
                    break
        if not s or not all(ch in _DIGITS for ch in s):
            raise RequestRefused("%s is not a whole number" % what)
        n = int(s) * mult
    else:
        raise RequestRefused("%s is not a whole number" % what)
    if n <= 0:
        raise RequestRefused("%s is not above nought" % what)
    return n


def parse_request(raw):
    """Read the interface's one JSON object from standard input: "program" (the answer's final text), "task" (the
    task's line of ladder.jsonl, whole, as text or as an object), "line budget", "standard output cap" and
    "work folder". Keys beyond these are not read. Raises RequestRefused."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        req = json.loads(text)
    except (UnicodeDecodeError, ValueError):
        raise RequestRefused("standard input is not one JSON object")
    if not isinstance(req, dict):
        raise RequestRefused("standard input is not one JSON object")
    for key in _REQUEST_KEYS:
        if key not in req:
            raise RequestRefused("the request lacks %r" % key)
    if not isinstance(req["program"], str):
        raise RequestRefused("the program is not text")
    if not isinstance(req["task"], (str, dict)):
        raise RequestRefused("the task is neither its line nor an object")
    folder = req["work folder"]
    if not isinstance(folder, str) or not os.path.isdir(folder):
        raise RequestRefused("the work folder is not a folder")
    return {
        "program": req["program"],
        "task": req["task"],
        "line budget": _whole(req["line budget"], "the line budget"),
        "standard output cap": _whole(req["standard output cap"], "the standard output cap",
                                      (("MiB", 1 << 20), ("KiB", 1 << 10), ("B", 1))),
        "work folder": folder,
    }


def verdict_line(verdict):
    """The last line of standard output: one JSON object, "verdict" and "decided by" (always null here)."""
    return json.dumps({"verdict": verdict, "decided by": None}, ensure_ascii=True)


def main(stdin=None, stdout=None, stderr=None):
    """python3 -I u87_lang.py: one request on standard input, one verdict on the last line of standard output
    (line 417). Exit 0 with a verdict; 2 for a request refused, 3 for a task refused and 75 where memory ran out (no
    verdict in these, so the caller reads a 75 as decided by the address-space cap, as the interface says)."""
    stdin = stdin if stdin is not None else sys.stdin.buffer
    stdout = stdout if stdout is not None else sys.stdout
    stderr = stderr if stderr is not None else sys.stderr
    sys.dont_write_bytecode = True
    try:
        req = parse_request(stdin.read())
    except RequestRefused as e:
        stderr.write("u87_lang: request refused: %s\n" % e)
        return EXIT_REQUEST_REFUSED
    install_bans(req["work folder"])
    try:
        result = judge_program(req["program"], req["task"], req["line budget"], req["standard output cap"])
    except TaskRefused as e:
        stderr.write("u87_lang: task refused: %s\n" % e)
        return EXIT_TASK_REFUSED
    except MemoryError:
        return EXIT_NO_MEMORY
    stdout.write(verdict_line(result["verdict"]) + "\n")
    stdout.flush()
    return EXIT_VERDICT


# ---------------------------------------------------------------------------------------------------------------
# The judging harness for the study's own code (the first calculation): the caller's side of the interface.

def _limit_address_space():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_CAP, ADDRESS_SPACE_CAP))


def judge_with_limits(program, task_line, interpreter_path, interpreter_sha256, work_root,
                      line_budget=LINE_BUDGET, output_cap=OUTPUT_CAP, watchdog=WATCHDOG_SECONDS, python=None):
    """Judge one answer as SEALED_INTERPRETER_INTERFACE runs the interpreter (line 184, line 417): the interpreter
    file read once and checked against its SHA-256, copied into a fresh work folder under work_root and run from
    that copy with the same Python, isolated (-I), the address-space cap of 1 GiB applied where the platform lets it
    (Linux), and the 300-second watchdog: where it fires, the task is run once more, and a second firing counts the
    program malformed and lists the task. A run that ends without a verdict is read as decided by the address-space
    cap and listed, with its reason. Returns a dict: "verdict", "decided by" (None, the address-space cap or the
    watchdog), "listed" (whether line 184 lists the task), "reason", "watchdog firings" and
    "address-space cap applied". Raises InterfaceError for a wrong interpreter file, a refused request or task."""
    import shutil
    import subprocess
    import tempfile
    with open(interpreter_path, "rb") as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != interpreter_sha256:
        raise InterfaceError("the interpreter file is not the one named by its SHA-256")
    python = python or sys.executable
    linux = sys.platform.startswith("linux")
    work = tempfile.mkdtemp(prefix="u87-judge-", dir=work_root)
    try:
        copy = os.path.join(work, "u87_lang.py")
        with open(copy, "wb") as fh:
            fh.write(data)
        request = json.dumps({"program": program, "task": task_line, "line budget": line_budget,
                              "standard output cap": output_cap, "work folder": work}).encode("utf-8")
        firings = 0
        for _attempt in range(2):
            try:
                p = subprocess.run([python, "-I", copy], input=request, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, cwd=work, timeout=watchdog,
                                   preexec_fn=_limit_address_space if linux else None)
            except subprocess.TimeoutExpired:
                firings += 1
                continue
            base = {"watchdog firings": firings, "address-space cap applied": linux}
            if p.returncode == EXIT_REQUEST_REFUSED:
                raise InterfaceError("the interpreter refused the request: %s" % p.stderr.decode("utf-8", "replace"))
            if p.returncode == EXIT_TASK_REFUSED:
                raise InterfaceError("the interpreter refused the task: %s" % p.stderr.decode("utf-8", "replace"))
            verdict = None
            lines = p.stdout.decode("utf-8", "replace").rstrip("\n").split("\n")
            try:
                obj = json.loads(lines[-1])
                if (isinstance(obj, dict) and obj.get("verdict") in ("pass", "fail", "malformed")
                        and obj.get("decided by") in (None, DECIDED_BY_ADDRESS_SPACE)):
                    verdict = obj
            except ValueError:
                verdict = None
            if p.returncode != 0 or verdict is None:
                base.update({"verdict": "malformed", "decided by": DECIDED_BY_ADDRESS_SPACE, "listed": True,
                             "reason": "ended without a verdict (exit status %d)" % p.returncode})
                return base
            listed = verdict["decided by"] is not None
            base.update({"verdict": verdict["verdict"], "decided by": verdict["decided by"], "listed": listed,
                         "reason": None})
            return base
        return {"verdict": "malformed", "decided by": DECIDED_BY_WATCHDOG, "listed": True,
                "reason": "the watchdog fired twice", "watchdog firings": firings,
                "address-space cap applied": linux}
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
