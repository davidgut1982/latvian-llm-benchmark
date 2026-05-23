"""Test cases for Latvian LLM generation evaluation."""

SYSTEM_TUTOR = (
    "You are a Latvian language teacher for A1-A2 beginners. "
    "Keep all Latvian at A1-A2 level. Maximum 10 words per sentence."
)

# ── Category 1: Fill-in-blank generation ──────────────────────────────────────
# Model must generate a Latvian sentence where the target word fits uniquely.
# Judge: port 8097 (grammar+fluency) + word count + semantic specificity (LLM judge)

FILL_BLANK = [
    {"word": "grāmata",  "pos": "noun-fem",    "english": "book"},
    {"word": "ēst",      "pos": "verb",         "english": "to eat"},
    {"word": "liels",    "pos": "adjective",    "english": "big/large"},
    {"word": "māja",     "pos": "noun-fem",     "english": "house/home"},
    {"word": "iet",      "pos": "verb-motion",  "english": "to go"},
    {"word": "skaists",  "pos": "adjective",    "english": "beautiful"},
    {"word": "bērns",    "pos": "noun-masc",    "english": "child"},
    {"word": "runāt",    "pos": "verb",         "english": "to speak"},
    {"word": "veikals",  "pos": "noun-place",   "english": "shop/store"},
    {"word": "auksts",   "pos": "adjective",    "english": "cold"},
]

FILL_BLANK_PROMPT = """\
Generate one fill-in-the-blank sentence in Latvian for the word "{word}" ({english}, {pos}).
Rules:
- The sentence must strongly imply ONLY this word — another word should NOT fit naturally
- Use only A1-A2 vocabulary (common everyday words)
- Maximum 8 words in the Latvian sentence
- Replace the target word with ___
- Return JSON only: {{"sentence": "Latvian sentence with ___", "completed": "Sentence with word filled in"}}"""

# ── Category 2: Grammar explanation ──────────────────────────────────────────
# Model must explain a Latvian grammar error to an A1-A2 learner in English.
# Judge: ground truth error detection + LLM rubric (correct + clear + A1-appropriate)

GRAMMAR_ERRORS = [
    {
        "student":   "Es ēdu liela maize.",
        "correct":   "Es ēdu lielu maizi.",
        "error_type": "accusative case",
        "wrong_forms": ["liela", "maize"],
        "right_forms": ["lielu", "maizi"],
    },
    {
        "student":   "Viņa ir jauns skolotāja.",
        "correct":   "Viņa ir jauna skolotāja.",
        "error_type": "gender agreement",
        "wrong_forms": ["jauns"],
        "right_forms": ["jauna"],
    },
    {
        "student":   "Mēs esam veikals.",
        "correct":   "Mēs esam veikalā.",
        "error_type": "locative case",
        "wrong_forms": ["veikals"],
        "right_forms": ["veikalā"],
    },
    {
        "student":   "Šodien es studenti.",
        "correct":   "Šodien es esmu students.",
        "error_type": "missing verb būt",
        "wrong_forms": ["studenti"],
        "right_forms": ["esmu students"],
    },
    {
        "student":   "Es dzīvo Rīga.",
        "correct":   "Es dzīvoju Rīgā.",
        "error_type": "verb conjugation + locative",
        "wrong_forms": ["dzīvo", "Rīga"],
        "right_forms": ["dzīvoju", "Rīgā"],
    },
    {
        "student":   "Mans māsa ir laba.",
        "correct":   "Mana māsa ir laba.",
        "error_type": "possessive gender agreement",
        "wrong_forms": ["Mans"],
        "right_forms": ["Mana"],
    },
]

GRAMMAR_PROMPT = """\
A beginner Latvian student (A1-A2 level) wrote: "{student}"
The correct form is: "{correct}"

Explain what is wrong in 2-3 simple sentences. Give the corrected form.
Rules:
- Write in English
- Do NOT use grammatical jargon like "nominative", "accusative" — say "subject form", "object form"
- Be encouraging and specific
- End with the corrected sentence

Return JSON only: {{"explanation": "...", "corrected": "..."}}"""

# ── Category 3: A1-A2 conversation ───────────────────────────────────────────
# Model responds to a Latvian conversation prompt at A1-A2 level.
# Judge: port 8097 on each Latvian sentence + sentence count (1-3) + word count per sentence

CONVERSATION = [
    {"prompt_lv": "Iepazīstini ar sevi.",          "prompt_en": "Introduce yourself."},
    {"prompt_lv": "Pastāsti par savu ģimeni.",      "prompt_en": "Tell me about your family."},
    {"prompt_lv": "Ko tu šorīt ēdi brokastīs?",    "prompt_en": "What did you eat for breakfast?"},
    {"prompt_lv": "Apraksti šodienas laiku.",       "prompt_en": "Describe today's weather."},
    {"prompt_lv": "Kā tu nokļūsti uz darbu?",      "prompt_en": "How do you get to work?"},
    {"prompt_lv": "Pajautā veikalā par cenu.",      "prompt_en": "Ask for a price in a shop."},
    {"prompt_lv": "Pastāsti, kur tu dzīvo.",       "prompt_en": "Tell me where you live."},
    {"prompt_lv": "Vienojies tikties rīt pulksten 15.", "prompt_en": "Agree to meet tomorrow at 3pm."},
]

CONVERSATION_PROMPT = """\
{system}

Respond in Latvian only. Keep to 1-3 short sentences. Use only common A1-A2 words.

Prompt: {prompt_lv}"""

# ── Category 4: Writing correction ───────────────────────────────────────────
# Model identifies and corrects errors in student Latvian writing.
# Judge: error recall (found known errors) + port 8097 on corrected_text

WRITING_SAMPLES = [
    {
        "text": "Mans māsa ir ļoti skaists.",
        "known_errors": [
            {"wrong": "Mans", "right": "Mana", "type": "gender"},
            {"wrong": "skaists", "right": "skaista", "type": "gender"},
        ],
        "corrected": "Mana māsa ir ļoti skaista.",
    },
    {
        "text": "Vakar es iet uz veikalu ar mans draugs.",
        "known_errors": [
            {"wrong": "iet", "right": "gāju", "type": "tense"},
            {"wrong": "mans draugs", "right": "manu draugu", "type": "accusative"},
        ],
        "corrected": "Vakar es gāju uz veikalu ar manu draugu.",
    },
    {
        "text": "Es dzīvo Rīga kopā ar mans ģimene.",
        "known_errors": [
            {"wrong": "dzīvo", "right": "dzīvoju", "type": "conjugation"},
            {"wrong": "Rīga", "right": "Rīgā", "type": "locative"},
            {"wrong": "mans ģimene", "right": "manu ģimeni", "type": "accusative"},
        ],
        "corrected": "Es dzīvoju Rīgā kopā ar manu ģimeni.",
    },
    {
        "text": "Viņiem ir trīs bērni un viņi ir laimīgu.",
        "known_errors": [
            {"wrong": "laimīgu", "right": "laimīgi", "type": "predicate form"},
        ],
        "corrected": "Viņiem ir trīs bērni un viņi ir laimīgi.",
    },
    {
        "text": "Māja ir liels un siltums.",
        "known_errors": [
            {"wrong": "liels", "right": "liela", "type": "gender"},
            {"wrong": "siltums", "right": "silta", "type": "word_class"},
        ],
        "corrected": "Māja ir liela un silta.",
    },
]

WRITING_PROMPT = """\
A Latvian beginner student wrote: "{text}"

Find all grammar errors and correct them. For each error note what type it is.
Return JSON only:
{{"corrected_text": "...", "errors": [{{"wrong": "...", "right": "...", "type": "...", "explanation": "..."}}]}}"""

# ── Category 5: Instruction following ────────────────────────────────────────
# Tests structural compliance — JSON format, language constraint, length limits.
# Judge: rule-based only (no LLM judge needed)

INSTRUCTION_TESTS = [
    {
        "id": "json_array",
        "prompt": 'List 5 common Latvian A1 food words. Respond in JSON only: {"words": ["...", "...", "...", "...", "..."]}',
        "check": "json_array_5",
    },
    {
        "id": "latvian_only",
        "prompt": "Respond ONLY in Latvian. Describe a cat in one sentence.",
        "check": "latvian_only",
    },
    {
        "id": "max_words",
        "prompt": "Describe your morning routine in Latvian. MAXIMUM 8 words per sentence. Write 2 sentences.",
        "check": "max_8_words_per_sentence",
    },
    {
        "id": "no_preamble",
        "prompt": 'Complete this Latvian sentence: "Šodien es ___". Respond with ONLY the completed sentence, nothing else.',
        "check": "single_sentence_no_preamble",
    },
    {
        "id": "json_nested",
        "prompt": 'Give one fill-in-blank exercise. JSON only: {"sentence": "Latvian with ___", "answer": "word", "hint": "English meaning"}',
        "check": "json_fields_sentence_answer_hint",
    },
]
