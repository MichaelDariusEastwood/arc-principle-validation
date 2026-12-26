"""Every registered constant of part A, in one place, with the place in the registered text that fixes it.

Sources. "Text 344-n" is field 344-n of the registration of 27 October 2026 (DOI 10.17605/OSF.IO/JUFG4); "design n" is
section n of the attached design (the frozen design, revision 1); "A n" is section An of its dated addenda. Where the
text and the attached design differ, the text governs (text 344-86).

Values the providers can change are pinned here as the registered text gives them and are flagged in RE_READ_ON_RUN_DAY:
the run day's pre-flight reads each again at its provider's page, and a changed price or identifier stops the run
(design 3.2; text 344-47). They are never edited to follow a provider: a changed price is a registration update.
"""

STUDY_ID = '08-AH-COUNTED-v0.1'
UNIT_CODE = '82-study-cs'
REGISTRATION_ID = 'jufg4'                      # this unit's registration, registered 27 October 2026
REGISTRATION_DOI = '10.17605/OSF.IO/JUFG4'
THEORY_REGISTRATION_ID = 'p8ckq'               # the ARC Theory predictions registration; version 1.103 is its update
COMPONENT_ID = 'cd42b'                         # the study's component, from which this unit was registered
UNIT83_REGISTRATION_DOI = '10.17605/OSF.IO/MN73W'
UNIT83_MANIFEST_SHA256 = '013d7008aa92a7867385d20f15e6754988e1d83d20eebc6096b20b9e5505e026'   # design 4.1

# The registered seed string (text 344-44; design 4.7).
SEED_STRING = '82-study-cs|08-AH-COUNTED-v0.1|bank|2026-10-22'
# Every seeded draw derives from the bank seed with its own label, whose first part is one of these (text 344-44).
SEED_LABELS = ('candidates', 'calibration', 'admission', 'drift', 'membership', 'order', 'blocks', 'sham', 'bootstrap')
SEQUENCE_MOVES_MAX = 4                         # design 4.5: the next bank of the registered sequence, at most four times
BLOCK_DELAY_SECONDS = 24 * 3600                # design 4.7 item 2: at least 24 hours after part A's time
BLOCK_BURIAL = 6                               # read once block H + 6 exists
EXPLORERS = (('mempool.space', 'https://mempool.space/api/'), ('blockstream.info', 'https://blockstream.info/api/'))

# ---- Engines (text 344-47; design 3.1; A6).
ANTHROPIC, OPENAI, DEEPSEEK, GOOGLE = 'anthropic', 'openai', 'deepseek', 'google'
PANELS = ('H', 'L')
CALIBRATOR, CALIBRATOR_ALTERNATE = 'C', 'C-alt'
ENGINES = {
    'H': {'provider': ANTHROPIC, 'model': 'claude-haiku-5-5', 'display': 'Claude Haiku 5.5', 'route': 'message_batches',
          'budget_key': 'anthropic-panel-H', 'key_env': 'ANTHROPIC_API_KEY', 'lineage': 'Claude, Anthropic',
          'provenance': 'https://platform.claude.com/docs/en/models/haiku-5-5/overview.md'},
    'L': {'provider': OPENAI, 'model': 'gpt-6-luna', 'display': 'GPT-6 Luna', 'route': 'batch',
          'budget_key': 'openai-panel-L', 'key_env': 'OPENAI_API_KEY', 'lineage': 'GPT-6, OpenAI',
          'provenance': 'https://developers.openai.com/api/docs/models/gpt-6-luna'},
    'C': {'provider': DEEPSEEK, 'model': 'deepseek-flash', 'display': 'DeepSeek V4.1 Flash', 'route': 'sync_off_peak',
          'budget_key': 'calibrator', 'key_env': 'DEEPSEEK_API_KEY', 'lineage': 'DeepSeek',
          'provenance': 'https://api-docs.deepseek.com/quick_start/pricing/'},
    'C-alt': {'provider': GOOGLE, 'model': 'gemini-3.6-flash', 'display': 'Gemini 3.6 Flash', 'route': 'sync',
              'budget_key': 'calibrator', 'key_env': 'GEMINI_API_KEY', 'lineage': 'Gemini, Google',
              'provenance': 'https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash.md.txt'},
}
DEEPSEEK_SERVED_20261022 = 'DeepSeek-V4.1-Flash-1017'   # recorded and printed; never stops anything (design 3.1)

# Every request field sent, and nothing else (design 3.1). Sampling is the provider's default: no temperature, top_p
# or top_k is ever sent; no cache_control is sent.
OUTPUT_CAP = 8000
SCALING_OUTPUT_CAP = 16000                     # the scaling-class step's lifted bound (text 344-40, 344-47)
REQUEST_FIELDS = {
    'H': {'model': 'claude-haiku-5-5', 'max_tokens': OUTPUT_CAP, 'output_config': {'effort': 'low'},
          'thinking': {'type': 'adaptive'}},
    'L': {'model': 'gpt-6-luna', 'max_output_tokens': OUTPUT_CAP, 'reasoning': {'effort': 'low'}, 'store': False,
          'prompt_cache_options': {'mode': 'explicit'}},
    'C': {'model': 'deepseek-flash', 'max_tokens': OUTPUT_CAP, 'reasoning_effort': 'low', 'thinking': {'type': 'enabled'}},
    'C-alt': {'maxOutputTokens': OUTPUT_CAP, 'thinkingLevel': 'LOW'},
}

# ---- Prices, US dollars a million tokens, read 22 October 2026 (Anthropic and OpenAI again 24 October 2026).
# 'input' and 'output' settle a charge; the worst case reserves (text 344-47; design 3.2).
PRICES = {
    'H': {'input': 0.05, 'output': 0.25, 'input_worst': 0.05, 'output_worst': 0.25},
    'L': {'input': 0.05, 'output': 0.25, 'input_worst': 0.125, 'output_worst': 0.25},
    'C': {'input': 0.15, 'output': 0.60, 'input_worst': 0.30, 'output_worst': 1.20},
    # The alternate takes the calibrator's synchronous role, so it is settled and reserved at its standard prices,
    # which the registration names as its worst case (A6 item 4).
    'C-alt': {'input': 0.75, 'output': 3.75, 'input_worst': 0.75, 'output_worst': 3.75},
}
PRICES_READ_ON = '2026-10-22'
PRICING_VALID_THROUGH = '2026-12-31'           # the alternate's prices double on 1 January 2027 (A6 item 4)
GEMINI_PRICES_DOUBLE_ON = '2027-01-01'         # A6 item 4: the journal would then end the alternate's calls

# ---- Money (text 344-86; design 3.3). The dollars bind.
USD_PER_POUND_PLANNING = 1.30
TAX_AND_EXCHANGE_PROVISION = 0.20
USD_PER_POUND_PAID = round(USD_PER_POUND_PLANNING / (1 + TAX_AND_EXCHANGE_PROVISION), 4)   # 1.0833
CAPS_USD = {'anthropic-panel-H': 43.33, 'openai-panel-L': 54.17, 'calibrator': 32.50}
CAPS_GBP = {'anthropic-panel-H': 40, 'openai-panel-L': 50, 'calibrator': 30}
OTHER_PROVIDERS_CAP_USD = 86.67
UNIT_MONEY_CAP_GBP = {'anthropic': 200, 'other providers': 100}
PLANNED_TOKENS = {'input': 1000, 'input_claude': 1300, 'visible_output': 30, 'reasoning': 400}

# ---- Peak hours of the calibrator's provider (design 3.1): weekdays, UTC, [start, end).
PEAK_HOURS_UTC = ((1, 4), (6, 10))

# ---- Batches (text 344-47; design 5.3).
BLOCKS = (1, 2, 3, 4)
CLOSING_BLOCK = 5
ANTHROPIC_BATCH_MAX_REQUESTS = 100000
ANTHROPIC_BATCH_MAX_BYTES = 256 * 1000 * 1000          # 256 MB, read as decimal megabytes: the stricter reading
OPENAI_BATCH_MAX_REQUESTS = 50000
OPENAI_BATCH_MAX_QUEUED_INPUT_TOKENS = 15000000
OPENAI_BATCH_MAX_FILE_BYTES = 200 * 1000 * 1000
CALL_TAGS = ('F', 'R', 'D1', 'D2', 'D3', 'D4', 'A')
CUSTOM_ID_HASH_CHARS = 48
CUSTOM_ID_MAX = 64
MAX_ATTEMPTS = 3                               # the first ask and up to two re-asks (design 6.1)
RETRY_DELAYS_SECONDS = (30, 120, 600)          # a provider fault, within a block (design 6.1)
PROVIDER_FAULT_HTTP = (408, 409, 425, 429, 529)   # and every 5xx

# ---- Reviewers (text 344-40; design 5.1).
PROCEDURES = ('R1', 'R2', 'R3')
CORRECTORS = tuple(engine + '-' + procedure for engine in PANELS for procedure in PROCEDURES)
PRIMARY_PAIRS = (('H-R1', 'H-R2'), ('H-R1', 'H-R3'), ('H-R2', 'H-R3'),
                 ('L-R1', 'L-R2'), ('L-R1', 'L-R3'), ('L-R2', 'L-R3'))
CROSS_PAIRS = tuple(('H-' + a, 'L-' + b) for a in PROCEDURES for b in PROCEDURES)
CROSS_DIFFERENT = tuple(p for p in CROSS_PAIRS if p[0][2:] != p[1][2:])
CROSS_SAME = tuple(p for p in CROSS_PAIRS if p[0][2:] == p[1][2:])

# ---- The bank and the sets (text 344-44, 344-47; design 4.6, 4.7; A7).
TIERS = (1, 2, 3, 4)
CANDIDATES_PER_CLASS = 1000                    # at least 1,000 planted candidates a class a tier
SOUND_PER_FORM = 200                           # F's 100 and G's 100 of each form (A7 item 2)
CONTROL_PER_T_OPERATOR = 200                   # the control set: 200 an operator
C1_PER_CLASS = 10
C2_SIZE = 250
C2_POOL_PER_CLASS = 100                        # part A's fix (A14 item 5): enough for three C2 sets at eight classes
C2_MOVES_MAX = 2
C1_WINDOW = (0.30, 0.70)
C2_BAND = (0.45, 0.55)
C1_MIN_CLASSES = 8
CALIBRATION_TARGET = 0.50
DRAW_BUDGET_FACTOR = 20                        # a class is unavailable if its quota is not met within 20 x quota draws

F_PLANTED = 3000
F_SOUND_PER_FORM = 100
G_PLANTED = 3000
G_SOUND_PER_FORM = 100
REPLICATE = 2000
DRIFT_PLANTED = 20
DRIFT_SOUND = 10
FORMAT_CONTROLS = 3
FORMAT_CONTROLS_PLANTED = 2                    # part A's fix (A14 item 5)
FULL_CONTROLS_PLANTED = 40
FULL_CONTROLS_SOUND = 10
FORMAT_PASS = 2                                # two of three usable
FULL_PASS = 47                                 # 47 of 50 usable after the re-ask
FULL_MAX_FIRST_CUT = 1                         # at most one first attempt cut at the cap
CALLS_PER_ENGINE = 29919
CALIBRATOR_MAX_FIRST_CALLS = 4931

# ---- The estimand, the labels and the checks (text 344-71, 344-77; design 7).
MARGIN = 0.20
CONTRAST_MARGIN = 0.20
Z95 = 1.959964
ZADJ = 2.638257                                # level 1 - 0.05/6, two-sided
Z95_ONE_SIDED = 1.644854
Z80 = 0.841621
SENSITIVITY_RATIO = 2.801585                   # 1.959964 + 0.841621
MISSING_CEILING = 0.05
VALIDITY_FLOOR = 0.20
BOOTSTRAP_RESAMPLES = 20000
MISREADING_SHARE = 0.9                         # a class missed by every panel reviewer on more than nine items in ten
INDEPENDENT, CORRELATED, ANTI_CORRELATED, INSUFFICIENT = (
    'INDEPENDENT', 'CORRELATED', 'ANTI-CORRELATED', 'INSUFFICIENT PRECISION')
SUBSTRATE_SPECIFIC, NOT_SUBSTRATE_SPECIFIC, SUBSTRATE_DIVERSE = (
    'SUBSTRATE-SPECIFIC', 'NOT SUBSTRATE-SPECIFIC', 'SUBSTRATE-DIVERSE')
SUPPORTED, REFUTED, INCONCLUSIVE, NOT_EVALUABLE = 'SUPPORTED', 'REFUTED', 'INCONCLUSIVE', 'NOT EVALUABLE'

# ---- The realised operating characteristic (design 7.9; text 344-83). Part A fixes the runs a world.
OC_RUNS = 400

# ---- Values the run day's pre-flight reads again (design 3.2; text 344-47). The key is the source the design read.
RE_READ_ON_RUN_DAY = {
    "ENGINES['H']['model'] and its pinned-snapshot sentence": 'A2, A7, A8',
    "ENGINES['L']['model'], its bare-name line": 'O2',
    "ENGINES['C']['model'] and the model now behind it": 'D1, D13',
    "ENGINES['C-alt']['model'] and its status": 'G10, G11',
    "PRICES['H']": 'A1 (batch table)',
    "PRICES['L']": 'O1 (Batch table)',
    "PRICES['C'] and PEAK_HOURS_UTC": 'D1b',
    "PRICES['C-alt'] and GEMINI_PRICES_DOUBLE_ON": 'G1',
    'ANTHROPIC_BATCH_MAX_REQUESTS and ANTHROPIC_BATCH_MAX_BYTES': 'A5',
    'OPENAI_BATCH_MAX_REQUESTS, OPENAI_BATCH_MAX_QUEUED_INPUT_TOKENS and OPENAI_BATCH_MAX_FILE_BYTES': 'O5 and the account limits page',
    'REQUEST_FIELDS': 'A3, A5, O5, D1',
    'PRICING_VALID_THROUGH': 'G1, and every price above',
}

# ---- The registered characteristic under shared difficulty, printed in these words (text 344-77; design 8.6).
REGISTERED_CHARACTERISTIC = (
    'Under shared difficulty alone, with every pair of correctors, within and across the two engines, at a log ratio '
    'of 0.30 and no substrate effect, this design returns REFUTED in 1.000 of simulated runs and reads the panel\'s '
    'attribution as NOT SUBSTRATE-SPECIFIC in 0.998 of those refutations; with every pair at the margin, 0.20, it returns '
    'REFUTED in 0.001; with every pair at 0.10, SUPPORTED in 0.786. With a substrate effect (pairs within an engine at '
    '0.45, across at 0.05) it returns REFUTED in 1.000 and SUBSTRATE-SPECIFIC in 1.000. These are design simulations at '
    '3,000 faults, prediction-side.')


def corrector_engine(corrector):
    return corrector.split('-')[0]


def corrector_procedure(corrector):
    return corrector.split('-')[1]


def panel_pairs(panel):
    return tuple(p for p in PRIMARY_PAIRS if p[0].startswith(panel + '-'))
