#!/usr/bin/env python3
"""The language's description (the text at the head of u87_lang.py) says what its interpreter does, in the six places
where a second reader of the description alone could choose otherwise: each is stated there, and each statement is held
against the interpreter. Whoever writes the language again from its description then meets the same rule.

Made-up programs only; no network, no key, no sealed file. Run: python3 -I test_u87_lang_words.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import u87_lang as L  # noqa: E402


def output(program, W=(1, 2, 3)):
    """What the program writes on one input, or the kind of its malformedness."""
    try:
        return L.run_compiled(L.compile_program(program), list(W))[0]
    except L.ParseError:
        return 'cannot be parsed'
    except L.RunError:
        return 'an error in the run'


class TestTheDescription(unittest.TestCase):
    def says(self, words):
        self.assertIn(words, ' '.join(L.__doc__.split()))

    def test_a_number_is_not_run_into_a_word(self):
        self.says('a number may not be followed directly by a letter or an underscore')
        self.assertEqual(output('keep x>1 and x<9'), '2 3\n')
        for program in ('keep x>1and x<9', 'push 3_', 'say 2x'):
            self.assertEqual(output(program), 'cannot be parsed', program)

    def test_abs_is_one_level_of_nesting(self):
        self.says('at most 64 deep, abs(E) being one level, its parentheses included')
        for depth, wanted in ((64, '7\n'), (65, 'cannot be parsed')):
            self.assertEqual(output('say ' + 'abs(' * depth + '7' + ')' * depth), wanted)
            self.assertEqual(output('say ' + '(' * depth + '7' + ')' * depth), wanted)

    def test_rot_reads_its_number_on_an_empty_list_too(self):
        self.says('an empty W is unchanged, though E is read there too, so that an error in E is an error')
        self.assertEqual(output('rot 5', ()), '\n')
        for program in ('rot 1/0', 'rot never', 'rot first'):
            self.assertEqual(output(program, ()), 'an error in the run', program)

    def test_repeat_reads_its_number_once(self):
        self.says('E being read once, when the loop is entered')
        self.assertEqual(output('let n = 3\nrepeat n\nlet n = 1\nsay n\nend'), '1\n1\n1\n')

    def test_every_number_on_the_way_is_held_to_the_range(self):
        self.says("each sum, difference, product and quotient on the way to an expression's value among them, and sum, "
                  "W's total")
        for program in ('say 1000000000000 + 1 - 1', 'say 0 - 1000000000000 - 1 + 1',
                        'say 1000001 * 1000000 / 1000000'):
            self.assertEqual(output(program), 'an error in the run', program)
        self.assertEqual(output('say 1000000 * 1000000 / 1000000'), '1000000\n')
        self.assertEqual(output('say sum - last', (10 ** 12, 1)), 'an error in the run')
        self.assertEqual(output('say sum - last', (10 ** 12 - 1, 1)), '999999999999\n')

    def test_else_belongs_to_the_innermost_block_open(self):
        self.says('the other branch of an if, which must be the innermost block open and have no else yet')
        self.assertEqual(output('if 0\nsay 1\nelse\nsay 2\nend'), '2\n')
        for program in ('if 0\nelse\nelse\nend', 'if 1\nwhile 0\nelse\nend\nend', 'if 1\nrepeat 1\nelse\nend\nend'):
            self.assertEqual(output(program), 'cannot be parsed', program)


if __name__ == '__main__':
    unittest.main()
