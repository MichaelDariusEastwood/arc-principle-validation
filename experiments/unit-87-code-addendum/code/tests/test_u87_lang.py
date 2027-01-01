"""Tests of u87_lang.py, on made-up programs and tasks only.

Each rule of the registered text that the interpreter or the task generator carries has a case of its own
(lines 182, 184, 186, 222 and 417; C48, C49, C59). Run from the code folder:
    python3 -I -m unittest discover -s tests -v
No network, no key, no sealed file; every file written goes into a temporary folder that is removed after.

Version 1.1 of the language (23 and 24 December 2026) writes its list after every list statement.
TestEveryStepShown holds the cases written for it before the change was made: nine of its eleven fail on version 1.0,
and two hold on both (no other statement writes the list; no draw changes). Fourteen older cases, whose expected texts
or programs rested on the closing show or on the final list alone, were brought to version 1.1 and fail on 1.0 as well.
"""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import u87_lang as L  # noqa: E402

LANG_PATH = os.path.join(CODE, "u87_lang.py")


class LineStream(object):
    """The registered draw of line 221, written here from its words alone (never from generate.py): the key is the
    SHA-256 of the seed bytes, a vertical bar and the label's UTF-8 bytes; the stream is the SHA-256 of the key and
    an eight-byte big-endian counter from nought, its bytes used in order and carried from one draw to the next; an
    integer below n reads the fewest whole bytes holding the bit length of n less one, shifted right to that many
    bits, and is drawn again where it is n or more; n of one gives nought without a draw."""

    def __init__(self, seed, label):
        self.key = hashlib.sha256(seed + b"|" + label.encode("utf-8")).digest()
        self.counter = 0
        self.buf = b""
        self.calls = 0

    def below(self, n):
        self.calls += 1
        if n == 1:
            return 0
        bits = (n - 1).bit_length()
        size = (bits + 7) // 8
        while True:
            while len(self.buf) < size:
                self.buf += hashlib.sha256(self.key + self.counter.to_bytes(8, "big")).digest()
                self.counter += 1
            v = int.from_bytes(self.buf[:size], "big") >> (size * 8 - bits)
            self.buf = self.buf[size:]
            if v < n:
                return v


def task_of(ops, inputs):
    """A made-up task record from operations and hidden inputs."""
    return {"operations": ops, "hidden inputs": inputs}


def outputs(program, W, budget=L.LINE_BUDGET, cap=L.OUTPUT_CAP):
    return L.run_compiled(L.compile_program(program), W, budget, cap)


IDENTITY = task_of([], [[1, 2, 3], [-4, 0, 9], [5]])

# Planted mistakes (version 1.1): one line of a right program put wrong, the right lines after it left as they are.
MISTAKES = ("a wrong number", "another operation", "a line left out", "a line written twice")


def drawn_op(stream, kind):
    op = {"op": kind.name}
    for pname, lo, hi in kind.params:
        op[pname] = lo + stream.below(hi - lo + 1)
    return op


def code_line(op):
    return L.KIND_BY_NAME[op["op"]].code.format(**L._params_of(op))


def mistaken_lines(stream, op, mistake):
    """The lines a mistake writes in place of an operation's one line; None where the operation has no number to get
    wrong."""
    kind = L.KIND_BY_NAME[op["op"]]
    if mistake == "a line left out":
        return []
    if mistake == "a line written twice":
        return [code_line(op), code_line(op)]
    if mistake == "a wrong number":
        if not kind.params:
            return None
        wrong = op
        while wrong == op:
            wrong = drawn_op(stream, kind)
        return [code_line(wrong)]
    while kind.name == op["op"]:
        kind = L.KINDS[stream.below(len(L.KINDS))]
    return [code_line(drawn_op(stream, kind))]


def cut_with(task, cut, j=None, lines=()):
    """A task cut to its first cut operations, with its reference program cut the same way; where j is given, the
    lines stand in place of operation j's own (j counted from nought). Whatever the reference program holds after its
    last operation's line is kept, so that the same case reads version 1.0, which closed with a show."""
    ref = task["reference program"].split("\n")
    code, closing = ref[:task["size"]], ref[task["size"]:]
    body = code[:cut] if j is None else code[:j] + list(lines) + code[j + 1:cut]
    return task_of(task["operations"][:cut], task["hidden inputs"]), "\n".join(body + closing)


class TestEveryStepShown(unittest.TestCase):
    """Version 1.1: every list statement writes W when its work is done and the expected output is
    the list after every operation, so that a wrong line fails its task however many right lines follow it (line 184:
    "A task passes only where every hidden input is answered correctly"; line 139: a pass curve in which "each
    operation fails independently")."""

    SEED = b"u87l-20261223"
    LABEL = "throwaway|T2-UNIT-87-LANGUAGE-2026-12-23|"       # throwaway tasks: no label the study uses
    STATEMENTS = ("map x*2+i", "keep x>0", "drop 1", "take 2", "rot 1", "push 3", "front 4", "rev", "sort", "sort down",
                  "uniq", "scan")

    def passes(self, record, program):
        return L.judge_program(program, record)["verdict"] == "pass"

    def test_version_and_closing_line(self):
        self.assertEqual(L.LANGUAGE, "u87-lang 1.1")
        self.assertEqual(L.SPEC_FOOTER, "Show the list after every step.")
        self.assertEqual(L.make_task(LineStream(self.SEED, self.LABEL + "version"), 2)["language"], "u87-lang 1.1")

    def test_each_list_statement_writes_its_list_as_show_writes_it(self):
        for W in ([5, -3, 8, -3, 0, 7], [2], []):
            for stmt in self.STATEMENTS:
                out = outputs(stmt, W)[0]
                self.assertEqual(out.count("\n"), 1, stmt)
                self.assertEqual(outputs(stmt + "\nshow", W)[0], out + out, stmt)
        # In a block a statement writes each time it runs, and the lists stand in the order they were made.
        self.assertEqual(outputs("repeat 3\npush 1\nend\nif size > 3\ndrop 2\nend", [9])[0],
                         "9 1\n9 1 1\n9 1 1 1\n1 1\n")

    def test_no_other_statement_writes_the_list(self):
        for stmt in ("let n = size", "if 1\nend", "if 0\nelse\nend", "while 0\nend", "repeat 3\nend", "halt", ""):
            self.assertEqual(outputs(stmt, [1, 2])[0], "", stmt)
        self.assertEqual(outputs("show", [1, 2])[0], "1 2\n")
        self.assertEqual(outputs("say sum", [1, 2])[0], "3\n")

    def test_what_a_list_statement_writes_counts_towards_the_cap(self):
        self.assertEqual(outputs("map x", [12345], cap=6)[0], "12345\n")
        with self.assertRaises(L.OutputCapExceeded):
            outputs("map x", [123456], cap=6)
        # The longest output a task can ask for, 1,024 lists of 40 numbers of 5 characters, is under a quarter of it.
        self.assertLess(4 * L.MAX_SIZE * len(L.render([-L.TASK_VALUE] * L.TASK_LENGTH[1])), L.OUTPUT_CAP + 1)

    def test_expected_output_is_the_list_after_every_operation(self):
        s = LineStream(self.SEED, self.LABEL + "expected")
        for n in (0, 1, 2, 9, 60):
            t = L.make_task(s, n)
            for W, expected in zip(t["hidden inputs"], t["expected outputs"]):
                want = ""
                for op in t["operations"]:
                    W = L.apply_op(op, W)
                    want += " ".join(str(v) for v in W) + "\n"
                self.assertEqual(expected, want)

    def test_a_task_whose_expected_outputs_disagree_is_refused(self):
        t = L.make_task(LineStream(self.SEED, self.LABEL + "refused"), 5)
        good = t["expected outputs"]
        L.read_task(t)
        last = [e.split("\n")[-2] + "\n" for e in good]
        altered = good[3].split("\n")
        altered[len(altered) // 2] += " 0"
        for what, bad in (("the final lists alone, as in version 1.0", last),
                          ("the final lists shown once more", [e + f for e, f in zip(good, last)]),
                          ("one list in the middle altered", good[:3] + ["\n".join(altered)] + good[4:]),
                          ("an input without its output", good[:5])):
            with self.assertRaises(L.TaskRefused, msg=what):
                L.read_task(dict(t, **{"expected outputs": bad}))

    def test_a_mistake_shows_as_often_however_many_right_lines_follow_it(self):
        s = LineStream(self.SEED, self.LABEL + "mistakes")
        after = (0, 4, 16, 64, 256)
        shown = dict((d, dict((m, set()) for m in MISTAKES)) for d in after)
        planted = dict.fromkeys(MISTAKES, 0)
        for t in range(10):
            task = L.make_task(s, 300)
            for m in MISTAKES:
                for _ in range(4):
                    j = s.below(300 - after[-1])
                    lines = mistaken_lines(s, task["operations"][j], m)
                    if lines is None:
                        continue
                    planted[m] += 1
                    for d in after:
                        self.assertTrue(self.passes(*cut_with(task, j + 1 + d)), "a right program")
                        if not self.passes(*cut_with(task, j + 1 + d, j, lines)):
                            shown[d][m].add((t, planted[m]))
        for m in MISTAKES:
            self.assertGreaterEqual(planted[m], 20)
            self.assertGreaterEqual(len(shown[0][m]), 0.8 * planted[m], m)
            for d in after:
                self.assertEqual(shown[d][m], shown[0][m], "%s, %d right lines after it" % (m, d))

    def test_a_line_left_out_or_written_twice_always_fails_its_task(self):
        s = LineStream(self.SEED, self.LABEL + "left out")
        for n, tasks in ((1, 20), (2, 20), (3, 10), (8, 6), (45, 2), (128, 1)):
            for _ in range(tasks):
                task = L.make_task(s, n)
                for j in range(n):
                    for m in ("a line left out", "a line written twice"):
                        lines = mistaken_lines(s, task["operations"][j], m)
                        self.assertFalse(self.passes(*cut_with(task, n, j, lines)), (m, n, j))

    def test_every_list_right_but_one_in_the_middle_fails(self):
        s = LineStream(self.SEED, self.LABEL + "one list")
        there_and_back = [{"op": "add", "k": 5}, {"op": "sub", "k": 5}]
        for n in (2, 8, 64):
            task = L.make_task(s, n)
            ref = task["reference program"].split("\n")
            h = n // 2
            record = task_of(task["operations"][:h] + there_and_back + task["operations"][h:], task["hidden inputs"])
            for lines, want in ((["map x+5", "map x-5"], True), (["map x+4", "map x-4"], False)):
                program = "\n".join(ref[:h] + lines + ref[h:])
                self.assertEqual(self.passes(record, program), want, (n, lines))

    def test_a_right_program_passes_at_every_size_of_the_ladder(self):
        s = LineStream(self.SEED, self.LABEL + "right")
        for n in (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362):
            t = L.make_task(s, n)
            lines = t["reference program"].split("\n")
            self.assertEqual(len(lines), n)                                  # one line an operation, no closing show
            self.assertEqual(lines, [code_line(op) for op in t["operations"]])
            r = L.judge_program(t["reference program"], t)
            self.assertEqual((r["verdict"], [x["events"] for x in r["runs"]]), ("pass", [n] * L.HIDDEN_INPUTS), n)

    def test_the_same_stream_gives_the_tasks_of_version_1_0(self):
        # The figures were made with u87_lang.py of version 1.0 (SHA-256 4513808c...) on 23 December 2026: the
        # fingerprint of the operations, the hidden inputs, the English of every step, the program's lines and the final
        # lists of one task at each of the 18 rungs, the number of draws, and the stream's next draw.
        s = LineStream(self.SEED, self.LABEL + "same-draws")
        rows = []
        for n in (1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362):
            t = L.make_task(s, n)
            rows.append([t["size"], t["operations"], t["hidden inputs"], t["specification"].split("\n")[:-1],
                         t["reference program"].split("\n")[:n], [e.split("\n")[-2] for e in t["expected outputs"]]])
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "44aa17f57d6c4dbcacd52bbc5419d5f9b4d96773aadce1e435bbed7d147f154c")
        self.assertEqual((s.calls, s.below(10 ** 12)), (6888, 919314442228))


class TestGrammar(unittest.TestCase):
    """The frozen grammar (line 182): what parses, and what makes a program malformed (line 184, C49)."""

    def malformed(self, program, kind="parse"):
        r = L.judge_program(program, IDENTITY)
        self.assertEqual(r["verdict"], "malformed", program)
        self.assertEqual(r["reason"], kind, program)

    def test_every_statement_parses(self):
        prog = "\n".join(["map x+1", "keep x>0", "drop 1", "take 9", "rot 1", "push 3", "front 4", "rev", "sort",
                          "sort down", "uniq", "scan", "let n = size", "say n", "if n > 1", "show", "else",
                          "show", "end", "while 0", "end", "repeat 2", "end", "halt"])
        L.compile_program(prog)

    def test_indentation_tabs_blank_lines_and_crlf(self):
        out, _ = outputs("\t map x+1  \r\n\n   \n  show\r\n", [1, 2])
        self.assertEqual(out, "2 3\n2 3\n")

    def test_unknown_statement_and_capitals(self):
        for p in ["print x", "Map x+1", "SHOW", "CALL lookup", "CALL", "Answer:", "map X+1", "show;"]:
            self.malformed(p)

    def test_non_ascii_and_lone_carriage_return(self):
        for p in ["map x+\u0661", "show\r", "map x\u00a0+1", "\ufeffshow"]:
            self.malformed(p)

    def test_blocks_must_balance(self):
        for p in ["end", "else", "if 1\nshow", "while 1", "repeat 3\nshow", "if 1\nelse\nelse\nend",
                  "while 1\nelse\nend", "repeat 1\nelse\nend", "end 1", "if 1\nshow\nend x"]:
            self.malformed(p)

    def test_statements_take_exactly_their_arguments(self):
        for p in ["map", "keep", "drop", "rev 1", "show W", "sort up", "uniq 2", "halt 0", "let = 3", "let n 3",
                  "let x = 3", "let size = 3", "let if = 3", "say", "push", "if", "while", "repeat"]:
            self.malformed(p)

    def test_expressions(self):
        for p in ["map x+", "map (x", "map x)", "map x 3", "map 1 < 2 < 3", "map x == == 1", "map abs x",
                  "map abs(x", "map ()", "map + 1", "say x", "say i", "let n = x", "if x\nend"]:
            self.malformed(p)

    def test_literal_range(self):
        out, _ = outputs("say 1000000000000\nsay 0000000000000000007", [])
        self.assertEqual(out, "1000000000000\n7\n")
        self.malformed("say 1000000000001")
        self.malformed("say " + "9" * 5000)
        self.malformed("say 3x")

    def test_depth_limit(self):
        ok = "say " + "(" * 64 + "1" + ")" * 64
        self.assertEqual(outputs(ok, [])[0], "1\n")
        self.malformed("say " + "(" * 65 + "1" + ")" * 65)
        self.malformed("say " + "-" * 65 + "1")
        self.malformed("say " + "not " * 65 + "1")
        # A long flat sum is not nesting.
        self.assertEqual(outputs("say " + "+".join(["1"] * 5000), [])[0], "5000\n")


class TestSemantics(unittest.TestCase):
    """What each statement and expression computes (THE LANGUAGE)."""

    def say(self, expr, W=()):
        return outputs("say " + expr, list(W))[0]

    def test_list_statements(self):
        W = [5, -3, 8, -3, 0, 7]
        cases = [("map x*2-1", "9 -7 15 -7 -1 13"), ("map x+i", "5 -2 10 0 4 12"), ("keep x>0", "5 8 7"),
                 ("keep i%2==0", "5 8 0"), ("drop 2", "8 -3 0 7"), ("drop 99", ""), ("take 2", "5 -3"),
                 ("take 0", ""), ("take 99", "5 -3 8 -3 0 7"), ("rot 2", "8 -3 0 7 5 -3"),
                 ("rot -1", "7 5 -3 8 -3 0"), ("rot 8", "8 -3 0 7 5 -3"), ("push 4", "5 -3 8 -3 0 7 4"),
                 ("front 4", "4 5 -3 8 -3 0 7"), ("rev", "7 0 -3 8 -3 5"), ("sort", "-3 -3 0 5 7 8"),
                 ("sort down", "8 7 5 0 -3 -3"), ("uniq", "5 -3 8 0 7"), ("scan", "5 2 10 7 7 14"),
                 ("keep x<max", "5 -3 -3 0 7"), ("map x-first", "0 -8 3 -8 -5 2"), ("map abs(x)", "5 3 8 3 0 7")]
        for stmt, want in cases:
            self.assertEqual(outputs(stmt, list(W))[0], want + "\n", stmt)

    def test_empty_list(self):
        self.assertEqual(outputs("show\nrot 3\nshow\nsay size\nsay sum", [])[0], "\n\n\n0\n0\n")
        for word in ("max", "min", "first", "last"):
            self.assertEqual(L.judge_program("say " + word, task_of([], [[]]))["reason"], "run")

    def test_snapshot_values(self):
        self.assertEqual(self.say("size", [4, 5]), "2\n")
        self.assertEqual(self.say("sum", [4, 5]), "9\n")
        self.assertEqual(self.say("max", [4, 9, 5]), "9\n")
        self.assertEqual(self.say("min", [4, 9, 5]), "4\n")
        self.assertEqual(self.say("first", [4, 9, 5]), "4\n")
        self.assertEqual(self.say("last", [4, 9, 5]), "5\n")
        # Inside map, size and the rest read W as it stood when the statement began.
        self.assertEqual(outputs("map size+sum", [1, 2])[0], "5 5\n")

    def test_arithmetic_floor(self):
        self.assertEqual(self.say("7/2"), "3\n")
        self.assertEqual(self.say("-7/2"), "-4\n")
        self.assertEqual(self.say("-7%3"), "2\n")
        self.assertEqual(self.say("7%-3"), "-2\n")
        self.assertEqual(self.say("2+3*4-6/2"), "11\n")
        self.assertEqual(self.say("(2+3)*4"), "20\n")
        self.assertEqual(self.say("--3"), "3\n")
        self.assertEqual(self.say("10-3-2"), "5\n")
        self.assertEqual(self.say("100/5/2"), "10\n")

    def test_logic(self):
        self.assertEqual(self.say("3<4"), "1\n")
        self.assertEqual(self.say("3>=4"), "0\n")
        self.assertEqual(self.say("not 0"), "1\n")
        self.assertEqual(self.say("not 5"), "0\n")
        self.assertEqual(self.say("2 and 3"), "1\n")
        self.assertEqual(self.say("0 or 0 or 7"), "1\n")
        self.assertEqual(self.say("not 1 == 2"), "1\n")
        self.assertEqual(self.say("1 or 2 and 0"), "1\n")
        # Short circuit: the division by nought is never read.
        self.assertEqual(self.say("0 and 1/0"), "0\n")
        self.assertEqual(self.say("1 or 1/0"), "1\n")

    def test_variables_and_control(self):
        prog = "\n".join(["let n = 0", "let t = 0", "while n < 5", "let n = n + 1", "if n % 2 == 0", "let t = t + n",
                          "else", "let t = t - 1", "end", "end", "say t", "repeat 3", "push t", "end", "show"])
        self.assertEqual(outputs(prog, [9])[0], "3\n9 3\n9 3 3\n9 3 3 3\n9 3 3 3\n")
        self.assertEqual(outputs("say 1\nhalt\nsay 2", [])[0], "1\n")
        self.assertEqual(outputs("repeat 0\nsay 1\nend\nsay 2", [])[0], "2\n")
        self.assertEqual(outputs("repeat 2\nrepeat 2\nsay 1\nend\nend", [])[0], "1\n1\n1\n1\n")

    def test_run_errors(self):
        task = task_of([], [[1, 2]])
        for p in ["say 1/0", "say 1%0", "say n", "drop -1", "take -1", "repeat -1\nend", "say 1000000000000+1",
                  "say -1000000000000-1", "say 1000000*1000000*2", "map x*1000000000000\nmap x*2",
                  "scan\nmap x*600000000000\nscan", "say 0-1000000000000-1", "say abs(-1000000000000)*2"]:
            r = L.judge_program(p, task)
            self.assertEqual((r["verdict"], r["reason"]), ("malformed", "run"), p)

    def test_list_limit(self):
        ok = "repeat 998\npush 1\nend\nsay size"
        self.assertEqual(outputs(ok, [1, 2])[0].split("\n")[998:], ["1000", ""])      # after 998 lists, one a push
        r = L.judge_program("repeat 999\npush 1\nend", task_of([], [[1, 2]]))
        self.assertEqual(r["reason"], "run")
        r = L.judge_program("repeat 999\nfront 1\nend", task_of([], [[1, 2]]))
        self.assertEqual(r["reason"], "run")


class TestLineEvents(unittest.TestCase):
    """One line event is one executed statement of the constructed program, counted by the interpreter itself; line
    184 and C59: the budget is for each run on one hidden input."""

    def events(self, program, W=(1, 2, 3)):
        return outputs(program, list(W))[1]

    def test_counts(self):
        self.assertEqual(self.events("show"), 1)
        self.assertEqual(self.events("\n\nmap x\n\nshow\n"), 2)
        self.assertEqual(self.events("if 1\nshow\nelse\nshow\nend"), 2)
        self.assertEqual(self.events("if 0\nshow\nelse\nshow\nend"), 2)
        self.assertEqual(self.events("if 0\nshow\nend"), 1)
        self.assertEqual(self.events("let n = 3\nwhile n > 0\nlet n = n - 1\nend"), 1 + 4 + 3)
        self.assertEqual(self.events("repeat 5\nend"), 6)
        self.assertEqual(self.events("repeat 0\nend"), 1)
        self.assertEqual(self.events("repeat 2\nrepeat 3\nend\nend"), 3 + 2 * 4)
        self.assertEqual(self.events("halt\nshow"), 1)
        # A map over many elements is one statement, one event.
        self.assertEqual(self.events("map x+1", range(500)), 1)

    def test_budget_exactly_and_one_over(self):
        prog = "map x\nmap x\nmap x\nmap x\nshow"
        self.assertEqual(outputs(prog, [1], budget=5)[1], 5)
        with self.assertRaises(L.BudgetExceeded):
            outputs(prog, [1], budget=4)
        r = L.judge_program(prog, task_of([], [[1]]), line_budget=4)
        self.assertEqual((r["verdict"], r["reason"]), ("malformed", "budget"))

    def test_budget_is_per_run(self):
        # Each run uses 61 events, six runs use 366, and a budget of 61 a run still passes (C59).
        prog = "repeat 59\nend\nrev"
        task = task_of([{"op": "rev"}], [[1], [2], [3], [4], [5], [6]])
        self.assertEqual(L.judge_program(prog, task, line_budget=61)["verdict"], "pass")
        self.assertEqual(L.judge_program(prog, task, line_budget=60)["reason"], "budget")

    def test_infinite_loops_end_at_the_budget(self):
        for p in ["while 1\nend", "repeat 1000000000000\nend", "let n = 0\nwhile n >= 0\nlet n = n + 1\nend"]:
            r = L.judge_program(p, IDENTITY, line_budget=200000)
            self.assertEqual((r["verdict"], r["reason"]), ("malformed", "budget"), p)


class TestOutputCap(unittest.TestCase):
    """Line 184: standard output capped at 1 MiB, applied to each run."""

    def test_exactly_the_cap_and_one_byte_over(self):
        self.assertEqual(outputs("say 12345", [], cap=6)[0], "12345\n")
        with self.assertRaises(L.OutputCapExceeded):
            outputs("say 123456", [], cap=6)

    def test_registered_cap(self):
        # 1 MiB of "1\n" is 524,288 lines; one more line goes over.
        prog_ok = "repeat 524288\nsay 1\nend"
        prog_over = "repeat 524289\nsay 1\nend"
        self.assertEqual(len(outputs(prog_ok, [])[0]), 1 << 20)
        r = L.judge_program(prog_over, task_of([], [[1]]))
        self.assertEqual((r["verdict"], r["reason"]), ("malformed", "output cap"))


class TestVerdicts(unittest.TestCase):
    """Line 184 and C48: a task passes only where every hidden input is answered correctly; C49: a malformed run
    makes the program malformed, whatever the other runs did."""

    def test_pass_fail_malformed(self):
        task = task_of([{"op": "add", "k": 2}], [[1, 2], [3], [0, 0]])
        self.assertEqual(L.judge_program("map x+2", task)["verdict"], "pass")
        self.assertEqual(L.judge_program("map x+1", task)["verdict"], "fail")
        self.assertEqual(L.judge_program("show", task)["verdict"], "fail")
        self.assertEqual(L.judge_program("map x+2\nshow", task)["verdict"], "fail")
        self.assertEqual(L.judge_program("map x+2\nsay 0", task)["verdict"], "fail")
        self.assertEqual(L.judge_program("", task)["verdict"], "fail")
        self.assertEqual(L.judge_program("map x+2\nmap y", task)["verdict"], "malformed")

    def test_one_hidden_input_wrong_fails_the_task(self):
        # Correct on every input but the last, which special-casing on a length gets wrong.
        task = task_of([{"op": "add", "k": 2}], [[1, 2], [3, 4], [5]])
        prog = "if size == 1\nmap x\nelse\nmap x+2\nend"
        r = L.judge_program(prog, task)
        self.assertEqual(r["verdict"], "fail")
        self.assertEqual([x["outcome"] for x in r["runs"]], ["correct", "correct", "wrong"])

    def test_malformed_beats_fail_and_stops_the_runs(self):
        task = task_of([], [[1], [2], [3]])
        prog = "if first == 2\nsay 1/0\nend\nsay 9"
        r = L.judge_program(prog, task)
        self.assertEqual((r["verdict"], r["reason"]), ("malformed", "run"))
        self.assertEqual([x["outcome"] for x in r["runs"]], ["wrong", "malformed"])

    def test_every_limit_decides_the_same_way_twice(self):
        # Line 184: the budget, the output cap and the two bans decide the same way on every run.
        task = task_of([{"op": "rev"}], [[1, 2, 3], [4, 5]])
        progs = ["rev", "show", "while 1\nend", "repeat 600000\nsay 1\nend", "say 1/0", "open file",
                 "map x\nrev"]
        first = [L.judge_program(p, task, line_budget=100000) for p in progs]
        second = [L.judge_program(p, task, line_budget=100000) for p in progs]
        self.assertEqual(first, second)


class TestTaskRecord(unittest.TestCase):
    """The task record the interpreter reads (lines 229, 230, 417)."""

    def test_line_or_object(self):
        t = make(3)
        line = json.dumps(dict(t, task=7, rung=4, size=3))
        self.assertEqual(L.judge_program(t["reference program"], line)["verdict"], "pass")
        self.assertEqual(L.judge_program(t["reference program"], t)["verdict"], "pass")

    def test_refusals(self):
        t = make(3)
        base = {"operations": t["operations"], "hidden inputs": t["hidden inputs"]}
        L.read_task(base)
        bad = [dict(base, operations=[{"op": "explode"}]), dict(base, operations=[{"op": "add"}]),
               dict(base, operations=[{"op": "add", "k": True}]), dict(base, **{"hidden inputs": [[1.5]]}),
               dict(base, **{"hidden inputs": []}), dict(t, size=4),
               dict(t, **{"expected outputs": ["0\n"] * 6}), "not json", 5,
               dict(base, operations=[{"op": "mod", "k": 0}]),
               {"operations": [{"op": "dropmax"}], "hidden inputs": [[]]}]
        for b in bad:
            with self.assertRaises(L.TaskRefused):
                L.judge_program("show", b)


def make(size, seed=b"made-up seed", label="test|ladder"):
    return L.make_task(LineStream(seed, label), size)


class TestTaskGenerator(unittest.TestCase):
    """Line 182: tasks with a size parameter, the number of operations, correctness settled on hidden inputs;
    line 186: the zero of the size is a task of no operations; line 222: a redraw is the next task of its size from
    the same stream."""

    def test_size_is_the_number_of_operations(self):
        for n in (0, 1, 2, 3, 11, 64, 181, 362):
            t = make(n)
            self.assertEqual(t["size"], n)
            self.assertEqual(len(t["operations"]), n)
            lines = t["specification"].split("\n")
            self.assertEqual(len(lines), n + 2)
            self.assertEqual(lines[0], L.SPEC_HEADER)
            self.assertEqual(lines[-1], L.SPEC_FOOTER)
            for j in range(n):
                self.assertTrue(lines[j + 1].startswith("%d. " % (j + 1)))
            self.assertEqual(len(t["reference program"].splitlines()), n)

    def test_zero_operations(self):
        t = make(0)
        self.assertEqual((t["reference program"], t["expected outputs"]), ("", [""] * L.HIDDEN_INPUTS))
        self.assertEqual(L.judge_program("", t)["verdict"], "pass")
        self.assertEqual(L.judge_program("show", t)["verdict"], "fail")

    def test_deterministic_and_stream_bound(self):
        a = make(23, b"s", "dev-ladder")
        b = make(23, b"s", "dev-ladder")
        c = make(23, b"s", "ladder")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_redraw_is_the_next_task_from_the_same_stream(self):
        s = LineStream(b"s", "ladder")
        first = L.make_task(s, 3)
        second = L.make_task(s, 3)
        self.assertNotEqual(L.specification_sha256(first), L.specification_sha256(second))
        s2 = LineStream(b"s", "ladder")
        self.assertEqual(L.make_task(s2, 3), first)

    def test_only_below_is_used(self):
        class OnlyBelow(object):
            def __init__(self):
                self.inner = LineStream(b"q", "curriculum|run1|llama|block01|path")

            def below(self, n):
                return self.inner.below(n)
        self.assertEqual(L.make_task(OnlyBelow(), 9), L.make_task(LineStream(b"q", "curriculum|run1|llama|block01|path"), 9))

    def test_reference_program_passes_and_matches_the_operations(self):
        sizes = [0, 1, 1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362]
        s = LineStream(b"many", "test|all-rungs")
        for rep in range(6):
            for n in sizes:
                t = L.make_task(s, n)
                ops, inputs, expected = L.read_task(t)
                self.assertEqual(expected, t["expected outputs"])
                r = L.judge_program(t["reference program"], t)
                self.assertEqual(r["verdict"], "pass", (rep, n))
                self.assertTrue(all(x["events"] == n for x in r["runs"]))

    def test_each_kind_code_line_equals_its_semantics(self):
        s = LineStream(b"kinds", "test|kinds")
        lists = [[5, -3, 8, -3, 0, 7, 12, -20], [1, 2, 3, 4], [-1, -1, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1]]
        for kind in L.KINDS:
            for _ in range(25):
                op = {"op": kind.name}
                for pname, lo, hi in kind.params:
                    op[pname] = lo + s.below(hi - lo + 1)
                vals = L._params_of(op)
                code = kind.code.format(**vals)
                for W in lists:
                    if kind.name in ("rotl", "rotr") and op["k"] >= len(W):
                        continue
                    want = L.render(L.apply_op(op, list(W)))
                    self.assertEqual(outputs(code, list(W))[0], want, (kind.name, op, W))

    def test_bounds_and_every_step_changes_something(self):
        s = LineStream(b"bounds", "test|bounds")
        for n in (1, 5, 40, 120):
            for _ in range(5):
                t = L.make_task(s, n)
                inputs = t["hidden inputs"]
                self.assertEqual(len(inputs), L.HIDDEN_INPUTS)
                for W in inputs:
                    self.assertTrue(4 <= len(W) <= 12)
                    self.assertTrue(all(-20 <= v <= 20 for v in W))
                cur = [list(W) for W in inputs]
                for op in t["operations"]:
                    nxt = [L.apply_op(op, W) for W in cur]
                    self.assertTrue(any(a != b for a, b in zip(cur, nxt)))
                    for W in nxt:
                        self.assertTrue(1 <= len(W) <= 40)
                        self.assertTrue(all(abs(v) <= 9999 for v in W))
                    cur = nxt

    def test_no_call_line_and_no_answer_line(self):
        # Line 182: no line of a curriculum example, its program included, has a trimmed form that is CALL or
        # begins with CALL and a space (K3); the layout's Answer: line is the item's, never the task's.
        s = LineStream(b"calls", "test|calls")
        for n in (0, 1, 3, 30, 200):
            t = L.make_task(s, n)
            for text in (t["specification"], t["reference program"]):
                for line in text.split("\n"):
                    trimmed = line.strip(" \t")
                    self.assertFalse(trimmed == "CALL" or trimmed.startswith("CALL "))
                    self.assertNotEqual(trimmed, "Answer:")
        for tpl in L.all_templates():
            self.assertNotIn("CALL", tpl)
            self.assertNotIn("Answer:", tpl)
        for kind in L.KINDS:
            self.assertFalse(kind.code.startswith("CALL"))

    def test_small_sizes_can_repeat_and_large_ones_rarely(self):
        # Line 184 lets a ladder repeat its own tasks at one and two operations; at three and more they are made
        # distinct by redraw (the seed step's work); here only that the space is wide.
        s = LineStream(b"rep", "test|rep")
        size1 = [L.specification_sha256(L.make_task(s, 1)) for _ in range(36)]
        size16 = [L.specification_sha256(L.make_task(s, 16)) for _ in range(36)]
        self.assertEqual(len(set(size16)), 36)
        self.assertLessEqual(len(set(size1)), 36)

    def test_size_refused(self):
        for bad in (-1, L.MAX_SIZE + 1, 2.0, True, "3"):
            with self.assertRaises(ValueError):
                L.make_task(LineStream(b"s", "x"), bad)

    def test_generation_failure_is_raised_not_hidden(self):
        class Stuck(object):
            # Always the first kind (add) with the largest k on lists already at the value bound: never valid.
            def below(self, n):
                return n - 1
        with self.assertRaises(L.TaskGenerationError):
            L.make_task(Stuck(), 400)

    def test_templates_british_and_dash_free(self):
        for tpl in L.all_templates():
            self.assertFalse(any(ch in tpl for ch in (chr(0x2013), chr(0x2014))))
        with open(LANG_PATH, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertFalse(any(ch in src for ch in (chr(0x2013), chr(0x2014))))
        self.assertTrue(all(ord(ch) < 128 for ch in src))


def run_interpreter(request, extra_args=()):
    """Run the interpreter as the second calculation runs it: a copy in a work folder, python -I, one JSON object
    on standard input."""
    p = subprocess.run([sys.executable, "-I", LANG_PATH] + list(extra_args), input=request,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return p


class TestInterface(unittest.TestCase):
    """Line 417: the interpreter takes the interface SEALED_INTERPRETER_INTERFACE states."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="u87-lang-test-")

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def request(self, program, task, **over):
        req = {"program": program, "task": task, "line budget": 10000000, "standard output cap": 1 << 20,
               "work folder": self.work}
        req.update(over)
        return json.dumps(req).encode("utf-8")

    def verdict(self, p):
        self.assertEqual(p.returncode, 0, p.stderr)
        last = p.stdout.decode("utf-8").rstrip("\n").split("\n")[-1]
        return json.loads(last)

    def test_round_trip_with_the_task_line(self):
        t = make(11)
        line = json.dumps(dict(t, task=0, rung=1, size=11))
        p = run_interpreter(self.request(t["reference program"], line))
        self.assertEqual(self.verdict(p), {"verdict": "pass", "decided by": None})
        self.assertEqual(p.stdout.decode("utf-8"), '{"verdict": "pass", "decided by": null}\n')
        p = run_interpreter(self.request("show", line))
        self.assertEqual(self.verdict(p), {"verdict": "fail", "decided by": None})
        p = run_interpreter(self.request("print it", line))
        self.assertEqual(self.verdict(p), {"verdict": "malformed", "decided by": None})

    def test_task_as_object_and_limits_as_text(self):
        t = make(4)
        p = run_interpreter(self.request(t["reference program"], t, **{"line budget": "10,000,000",
                                                                       "standard output cap": "1 MiB"}))
        self.assertEqual(self.verdict(p)["verdict"], "pass")

    def test_limits_from_the_request(self):
        t = make(4)
        p = run_interpreter(self.request(t["reference program"], t, **{"line budget": 4}))
        self.assertEqual(self.verdict(p)["verdict"], "pass")
        p = run_interpreter(self.request(t["reference program"], t, **{"line budget": 3}))
        self.assertEqual(self.verdict(p)["verdict"], "malformed")

    def test_network_and_file_statements_are_malformed(self):
        t = make(2)
        for prog in ["open /tmp/x", "write x", "send 127.0.0.1", "fetch http://example.org", "import os"]:
            p = run_interpreter(self.request(prog, t))
            self.assertEqual(self.verdict(p)["verdict"], "malformed", prog)

    def test_request_refused_gives_no_verdict(self):
        t = make(2)
        for raw in [b"not json", b"[]", json.dumps({"program": "show"}).encode(),
                    self.request("show", t, **{"work folder": os.path.join(self.work, "missing")}),
                    self.request("show", t, **{"line budget": 0}),
                    self.request("show", t, **{"line budget": 1.5}),
                    self.request(7, t)]:
            p = run_interpreter(raw)
            self.assertEqual(p.returncode, L.EXIT_REQUEST_REFUSED)
            self.assertEqual(p.stdout, b"")

    def test_task_refused_gives_no_verdict(self):
        t = dict(make(2), **{"expected outputs": ["1\n"] * 6})
        p = run_interpreter(self.request("show", t))
        self.assertEqual(p.returncode, L.EXIT_TASK_REFUSED)
        self.assertEqual(p.stdout, b"")

    def test_out_of_memory_gives_no_verdict(self):
        script = ("import sys,io\nsys.path.insert(0, %r)\nimport u87_lang as L\n"
                  "def boom(*a, **k):\n    raise MemoryError()\nL.judge_program = boom\n"
                  "sys.exit(L.main())\n") % CODE
        p = subprocess.run([sys.executable, "-I", "-c", script], input=self.request("show", make(1)),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        self.assertEqual(p.returncode, L.EXIT_NO_MEMORY)
        self.assertEqual(p.stdout, b"")

    def test_nothing_written_to_the_work_folder(self):
        t = make(5)
        run_interpreter(self.request(t["reference program"], t))
        self.assertEqual(os.listdir(self.work), [])


class TestBans(unittest.TestCase):
    """Line 184: no network, and no file written outside the program's own temporary folder. The language has no
    statement for either; the audit hook stops the interpreter's own process from doing either while a program
    runs. Each case runs in a process of its own, since an audit hook cannot be removed."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="u87-bans-work-")
        self.other = tempfile.mkdtemp(prefix="u87-bans-other-")

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)
        shutil.rmtree(self.other, ignore_errors=True)

    def attempt(self, body):
        script = ("import sys, os, socket\nsys.path.insert(0, %r)\nimport u87_lang as L\n"
                  "L.install_bans(%r)\nL._BANS['armed'] = True\n"
                  "try:\n%s\n    print('allowed')\nexcept L.BanViolation as e:\n    print('banned:', e)\n"
                  "finally:\n    L._BANS['armed'] = False\n") % (CODE, self.work, body)
        p = subprocess.run([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode("utf-8").strip()

    def test_network_banned(self):
        self.assertTrue(self.attempt("    socket.socket()").startswith("banned"))
        self.assertTrue(self.attempt("    socket.getaddrinfo('localhost', 9)").startswith("banned"))

    def test_write_outside_banned(self):
        target = os.path.join(self.other, "f.txt")
        self.assertTrue(self.attempt("    open(%r, 'w')" % target).startswith("banned"))
        self.assertTrue(self.attempt("    os.open(%r, os.O_WRONLY | os.O_CREAT)" % target).startswith("banned"))
        self.assertTrue(self.attempt("    os.mkdir(%r)" % os.path.join(self.other, "d")).startswith("banned"))
        self.assertFalse(os.path.exists(target))

    def test_write_inside_and_read_outside_allowed(self):
        inside = os.path.join(self.work, "f.txt")
        self.assertEqual(self.attempt("    open(%r, 'w').close()" % inside), "allowed")
        outside = os.path.join(self.other, "r.txt")
        with open(outside, "w") as fh:
            fh.write("x")
        self.assertEqual(self.attempt("    open(%r).read()" % outside), "allowed")

    def test_process_banned(self):
        self.assertTrue(self.attempt("    import subprocess; subprocess.run(['true'])").startswith("banned"))

    def test_ban_during_a_run_is_malformed(self):
        # A hook firing inside a program's run makes that run malformed (a ban), as judge_program reads it.
        script = ("import sys, socket\nsys.path.insert(0, %r)\nimport u87_lang as L\nL.install_bans(%r)\n"
                  "orig = L._simple\n"
                  "def sneaky(word, toks):\n    f = orig(word, toks)\n"
                  "    def run(c):\n        socket.socket()\n        f(c)\n    return run\n"
                  "L._simple = sneaky\n"
                  "print(L.judge_program('show', {'operations': [], 'hidden inputs': [[1]]})['reason'])\n"
                  ) % (CODE, self.work)
        p = subprocess.run([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=60)
        self.assertEqual(p.stdout.decode().strip(), "ban", p.stderr)


class TestHarness(unittest.TestCase):
    """judge_with_limits: the caller's side of the interface (line 184's watchdog and listing; line 417)."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="u87-harness-")
        with open(LANG_PATH, "rb") as fh:
            self.sha = hashlib.sha256(fh.read()).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def fake(self, body):
        path = os.path.join(self.root, "fake_interpreter.py")
        with open(path, "w") as fh:
            fh.write(body)
        with open(path, "rb") as fh:
            return path, hashlib.sha256(fh.read()).hexdigest()

    def test_pass_through_the_copy(self):
        t = make(6)
        line = json.dumps(dict(t, task=3, rung=2, size=6))
        r = L.judge_with_limits(t["reference program"], line, LANG_PATH, self.sha, self.root)
        self.assertEqual((r["verdict"], r["decided by"], r["listed"]), ("pass", None, False))
        self.assertEqual(r["address-space cap applied"], sys.platform.startswith("linux"))
        self.assertEqual(os.listdir(self.root), [])

    def test_wrong_sha_refused(self):
        with self.assertRaises(L.InterfaceError):
            L.judge_with_limits("show", json.dumps(make(1)), LANG_PATH, "0" * 64, self.root)

    def test_watchdog_runs_twice_then_malformed_and_listed(self):
        t = make(2)
        r = L.judge_with_limits("while 1\nend", json.dumps(t), LANG_PATH, self.sha, self.root, watchdog=0.5)
        self.assertEqual((r["verdict"], r["decided by"], r["listed"], r["watchdog firings"]),
                         ("malformed", L.DECIDED_BY_WATCHDOG, True, 2))

    def test_no_verdict_read_as_the_address_space_cap(self):
        for body in ["import sys\nsys.exit(75)\n", "import sys\nsys.exit(1)\n", "print('garbage')\n",
                     "raise MemoryError()\n"]:
            path, sha = self.fake(body)
            r = L.judge_with_limits("show", "{}", path, sha, self.root)
            self.assertEqual((r["verdict"], r["decided by"], r["listed"]),
                             ("malformed", L.DECIDED_BY_ADDRESS_SPACE, True), body)

    def test_refusals_raise(self):
        for code in (2, 3):
            path, sha = self.fake("import sys\nsys.exit(%d)\n" % code)
            with self.assertRaises(L.InterfaceError):
                L.judge_with_limits("show", "{}", path, sha, self.root)


if __name__ == "__main__":
    unittest.main()
