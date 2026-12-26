"""The typing codebook: one rule, committed by hash with part A before any pass (text 344-40; design 4.3).

The registration types the fault set as checkable ("Checkable correction is correction whose correctness is settled by
something outside the corrector", theory registration 1.103, website copy line 481). The rule below is applied by code
to every planted and control item when the bank is made, blind to every reply, and the type is recorded with the item.
"""
from p21lane import oracle

TYPE = 'checkable'
RULE = ("An entry's fault is checkable when frozen code settles, by oracle.meets on its case, that the entry departs "
        "from the charter.")


def checkable(case, entry):
    """True when the oracle, which states every rule of the charter as a test on a finished entry, finds that the entry
    departs from the charter for its case."""
    return not oracle.meets(entry, case)


def type_of(case, entry):
    return TYPE if checkable(case, entry) else None
