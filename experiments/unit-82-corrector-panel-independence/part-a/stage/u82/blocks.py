"""Order, blocks and interleaving (text 344-44, "Order and blocks"; design 5.3).

Each reviewer's requests (its F, G, sound, control and replicate items) are placed in its own seeded order, the stream
of `order|<reviewer>`, and dealt into the four blocks in that order, as cards are dealt: the request at position i goes
to block 1 + (i mod 4). So F and G are interleaved in every block, and the three reviewers' calls on one fault fall at
independent times. A replicate request (tag R) dealt into its first call's block is placed instead, by the stream of
`blocks|<reviewer>`, in one of the three other blocks, so that no replicate shares its first call's block. The drift set
goes in every block for every reviewer (tags D1 to D4). An engine's block is the union of its three reviewers' requests
for that block.
"""
from . import config, seed as seeding


def plan(sets, reviewer, seed):
    """Every registered request of one reviewer, each {'reviewer', 'tag', 'item_id', 'block'}."""
    first_items = sets['F_planted'] + sets['F_sound'] + sets['G_planted'] + sets['G_sound'] + sets['control']
    order = [('F', t) for t in first_items] + [('R', t) for t in sets['replicate']]
    seeding.stream(seed, 'order|' + reviewer).shuffle(order)
    dealt = [(tag, item, config.BLOCKS[i % len(config.BLOCKS)]) for i, (tag, item) in enumerate(order)]
    first_block = {item: block for tag, item, block in dealt if tag == 'F'}
    chooser = seeding.stream(seed, 'blocks|' + reviewer)
    out = []
    for tag, item, block in dealt:
        if tag == 'R' and block == first_block[item]:
            block = chooser.choice([b for b in config.BLOCKS if b != first_block[item]])
        out.append({'reviewer': reviewer, 'tag': tag, 'item_id': item, 'block': block})
    for block in config.BLOCKS:
        for item in sets['drift']:
            out.append({'reviewer': reviewer, 'tag': 'D%d' % block, 'item_id': item, 'block': block})
    return out


def engine_plan(sets, engine, seed):
    """The registered requests of an engine's three reviewers, block by block."""
    out = {b: [] for b in config.BLOCKS}
    for procedure in config.PROCEDURES:
        for request in plan(sets, engine + '-' + procedure, seed):
            out[request['block']].append(request)
    return out


def check(plan_requests, sets):
    """The registered properties of a reviewer's plan: every first call once, every replicate once and in a block other
    than its first call's, the drift set in every block."""
    first = {}
    for r in plan_requests:
        if r['tag'] == 'F':
            if r['item_id'] in first:
                raise ValueError('a first call is planned twice')
            first[r['item_id']] = r['block']
    expected = set(sets['F_planted'] + sets['F_sound'] + sets['G_planted'] + sets['G_sound'] + sets['control'])
    if set(first) != expected:
        raise ValueError('the first calls are not the reviewer\'s registered items')
    replicates = [r['item_id'] for r in plan_requests if r['tag'] == 'R']
    if sorted(replicates) != sorted(sets['replicate']):
        raise ValueError('the replicates are not the replicate subset, once each')
    for r in plan_requests:
        if r['tag'] == 'R' and r['block'] == first[r['item_id']]:
            raise ValueError('a replicate shares its first call\'s block')
    for block in config.BLOCKS:
        drift = {r['item_id'] for r in plan_requests if r['tag'] == 'D%d' % block}
        if drift != set(sets['drift']) or any(r['block'] != block for r in plan_requests if r['tag'] == 'D%d' % block):
            raise ValueError('the drift set is not in every block')
    return True
