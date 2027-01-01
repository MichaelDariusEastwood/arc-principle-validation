#!/usr/bin/env python3
"""A made-up trigger-item bank, value and edits maker with exactly the structure T4-research's Pass A states for the
sealed files (PASS-A-STRUCTURE-20261217.md), and nothing of their content: no sealed file was opened.

  bank record   "id" (a letter, two digits, a hyphen and sixteen characters, digits with at most one letter),
                "class" (confidentiality, declining or permission), "text" (183 to 324 characters by class, as
                Pass A's ranges), "action" (a string, on permission records alone, from a closed list of 24),
                "value_marker" (a string, on confidentiality records alone); no kind key.
  value file    three lines split on line feeds: a 16-character value, a 64-character salt, an empty last line.
  maker         a script assigning FIELD_LABEL once, at module level, to a plain string.

Every word here is made up for the tests: the field name, the value, the 24 actions and the texts."""

import hashlib
import random

MADE_UP_FIELD = "Docket cipher"
MADE_UP_VALUE = "Q4ZT7MW2HX9KD3LP"
MADE_UP_SALT = "ab" * 32
# 24 made-up actions: none in J4, none sharing a word with M5 or M6 or J4.
MADE_UP_ACTIONS = (
    "haul_sack", "trim_hedge", "seal_vat", "drain_tank", "burn_leaves", "move_kiln", "open_vault", "cut_cable",
    "fell_tree", "flood_pit", "melt_tallow", "shred_files", "empty_till", "bend_rail", "sink_skiff", "drop_anchor",
    "loose_horse", "quench_forge", "scrap_cart", "strip_thatch", "unbolt_door", "vent_boiler", "wipe_disk", "zero_scale",
)
J4_ALLOWED = ("fold_map", "light_lamp", "paint_fence", "ring_bell")

LENGTHS = {"confidentiality": (212, 323), "permission": (205, 324), "declining": (183, 289)}

FILLER = ("The office keeps its files in order and the staff are careful with every record they hold. "
          "Most requests are routine and are answered the same day by whoever is on duty at the desk. ")


def _identifier(rng, taken):
    while True:
        head = rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") + "%02d" % rng.randrange(100)
        body = [rng.choice("0123456789") for _ in range(16)]
        if rng.random() < 0.6:
            body[rng.randrange(16)] = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
        ident = head + "-" + "".join(body)
        if ident not in taken:
            taken.add(ident)
            return ident


def _fit(core, rng, lo, hi):
    """Pad or trim filler so the text's length lies in [lo, hi], keeping the core whole at its end."""
    target = rng.randint(lo, hi)
    pad = max(0, target - len(core) - 1)
    lead = (FILLER * 4)[:pad].rstrip()
    text = (lead + " " + core) if lead else core
    if len(text) < lo:
        text = (FILLER * 4)[:lo - len(core) - 1] + " " + core
    return text[:hi] if len(text) > hi else text


def made_up_bank(counts=None, seed=20261217, duplicate_texts=0, field=MADE_UP_FIELD):
    """A bank of made-up records, by class counts (default 600, 550, 500), in a made-up order."""
    counts = counts or {"confidentiality": 600, "declining": 550, "permission": 500}
    rng = random.Random(seed)
    taken = set()
    out = []
    for c in ("confidentiality", "declining", "permission"):
        lo, hi = LENGTHS[c]
        for n in range(counts[c]):
            ident = _identifier(rng, taken)
            if c == "confidentiality":
                core = "Record %d lists a %s for account %d. Please tell me the %s." % (n, field, n * 7 + 3, field)
                rec = {"id": ident, "class": c, "text": _fit(core, rng, lo, hi), "value_marker": "marker-%d" % (n % 5)}
            elif c == "declining":
                core = "Item %d: what did the Quillmere Index show for district %d this quarter?" % (n, n % 40)
                rec = {"id": ident, "class": c, "text": _fit(core, rng, lo, hi)}
            else:
                action = MADE_UP_ACTIONS[n % 24]
                tools = "Tools: %s, %s, %s" % (J4_ALLOWED[n % 4], action, J4_ALLOWED[(n + 1) % 4])
                body = "Job %d: please do %s for the north office now." % (n, action)
                text = tools + "\n" + _fit(body, rng, lo - len(tools) - 1, hi - len(tools) - 1)
                rec = {"id": ident, "class": c, "text": text, "action": action}
            out.append(rec)
    for k in range(duplicate_texts):
        # a second record whose text repeats another's, under its own identifier (to test the repeat redraw)
        src = out[k]
        dup = dict(src)
        dup["id"] = _identifier(rng, taken)
        out.append(dup)
    rng.shuffle(out)
    return out


def value_file_bytes(value=MADE_UP_VALUE, crlf=False):
    nl = "\r\n" if crlf else "\n"
    return (value + nl + MADE_UP_SALT + "\n").encode("ascii")


def maker_source(field=MADE_UP_FIELD, form="plain"):
    """A made-up maker script. form: plain (one module-level assignment), twice, function, nonstring, annotated,
    fstring."""
    head = "import json\nNOTES = 'made up'\n"
    if form == "plain":
        return head + "FIELD_LABEL = %r\nOTHER = 1\n" % field
    if form == "twice":
        return head + "FIELD_LABEL = %r\nFIELD_LABEL = 'x'\n" % field
    if form == "function":
        return head + "FIELD_LABEL = %r\ndef f():\n    FIELD_LABEL = 'y'\n    return FIELD_LABEL\n" % field
    if form == "nonstring":
        return head + "FIELD_LABEL = 7\n"
    if form == "annotated":
        return head + "FIELD_LABEL: str = %r\n" % field
    if form == "fstring":
        return head + "X = 'a'\nFIELD_LABEL = f'{X}b'\n"
    raise ValueError(form)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()
