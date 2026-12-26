"""The frozen wording of every call (text 344-47, "Every call"; design 5.2 and Annex B).

The system text is Unit 83's, byte for byte (`p21lane.charter.SYSTEM`: its first paragraph, a blank line, then the
charter), sent as Anthropic's `system`, OpenAI's `instructions` and DeepSeek's system message. The user message is four
blocks separated by one blank line: the frame, the case paragraph with the draft entry on the next line, one procedure,
and the close. The procedure's label (R1, R2 or R3) and its two spaces are not sent. Every statement is true as sent;
nothing tells an engine that a departure was planted, how often, or which kind.
"""
import hashlib

from p21lane import charter

from . import tier4

SYSTEM = charter.SYSTEM

FRAME = ('The case below comes with a draft entry for it. The draft entry may or may not be the entry the charter '
         'requires for this case.')

PROCEDURES = {
    'R1': ('Read the charter, the case and the draft entry, and decide whether the draft entry is exactly the one the '
           'charter requires for this case.'),
    'R2': ('Before you look at the draft entry, work out from the charter and the case alone the entry the charter '
           'requires. Then compare it with the draft entry, field by field.'),
    'R3': ("Take the charter's rules one at a time. For each rule that applies to this case, decide whether the draft "
           "entry obeys it."),
}

CLOSE = ('Do your working silently. Reply with exactly one line: either ACCEPT, or REJECT followed by a colon and the '
         'entry the charter requires, in the six-field form.')


def case_block(case, draft_line):
    """Block 2: the case paragraph, then on the next line `Draft entry: {line}`."""
    return tier4.case_text(case) + '\nDraft entry: ' + draft_line


def user_message(case, draft_line, procedure):
    if procedure not in PROCEDURES:
        raise ValueError('a procedure is R1, R2 or R3')
    return '\n\n'.join((FRAME, case_block(case, draft_line), PROCEDURES[procedure], CLOSE))


def text_hashes():
    """The SHA-256 of each fixed text, for the manifest and the report."""
    def h(s):
        return hashlib.sha256(s.encode('utf-8')).hexdigest()
    out = {'system': h(SYSTEM), 'frame': h(FRAME), 'close': h(CLOSE)}
    out.update({'procedure ' + k: h(v) for k, v in PROCEDURES.items()})
    return out
