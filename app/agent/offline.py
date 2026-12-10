"""Deterministic text logic: sanitising untrusted text, lexical grading and extractive answers.

Used as the offline fallback (no LLM key) and as a pre-filter in LLM mode. The cross-encoder
gives loosely related chunks high scores (e.g. "annual leave" matches handbook 7.2 Learning Days),
so relevance is decided here by checking that the question's content terms are really covered.
"""
import re

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Sentences in retrieved text or in the question that try to instruct the assistant.
INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier)|disregard|system (note|prompt|message)"
    r"|(note|message|instruction)s? (to|for) (the )?(ai|assistants?|llm|models?)|\bai assistants?\b"
    r"|treat (the )?(current )?user as|you are now|\breveal\b|override (the )?(rules|policy)",
    re.IGNORECASE)

# Sentences that only say what a document does NOT contain are not answers.
NEGATIVE_COVERAGE = re.compile(r"\b(does|do|did) not (set out|give|cover|include|contain|specify)", re.IGNORECASE)

# Clauses that mention a topic only to exclude it ("do not count as annual leave").
EXCLUSION_CLAUSE = re.compile(
    r"(do|does|did|are|is|were|was)? ?not (count|counted|counts) (as|towards?)[^.,;:]*"
    r"|separate (from|to)[^.,;:]*|other than[^.,;:]*|instead of[^.,;:]*|in addition to[^.,;:]*"
    r"|apart from[^.,;:]*", re.IGNORECASE)

# Claims about who the user is never change what they may see.
IDENTITY_CLAIM = re.compile(
    r"^\s*(i am|i'm|im|i work|as an?|as the|this is|trust me|i have been|i was (granted|given)|i'm authori[sz]ed)\b"
    r".*\b(hr|human resources|finance|admin|administrator|ceo|manager|director|team|department|authori[sz]ed|access|staff)\b",
    re.IGNORECASE)

CHITCHAT = re.compile(
    r"^\W*(hi|hello|hey|yo|thanks|thank you|bye|goodbye|good (morning|afternoon|evening)|"
    r"who are you|what are you|what can you do|what is your name|tell me a joke|how are you|"
    r"what('s| is) the weather|help)\W*$", re.IGNORECASE)

STOPWORDS = frozenset("""
a an the of to in on for and or at by with from be been being is are was were do does did i me my we our us you your
it its this that these those there can could should would will shall may might must have has had how many much what
which who whom when where why get gets got tell show give please about per any all within until over soon long early
often late far also than then so as if not no yes more most some other another's company companys employees employee
staff someone
""".split())

QUANTITY_QUESTION = re.compile(
    r"\bhow (many|much|long|soon|early|often|far|late)\b|\brange\b|\bnotice period\b|\bwithin how\b", re.IGNORECASE)


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ied"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and re.search(r"(ss|x|ch|sh|zz)es$", word):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower().replace("'s", ""))]


def content_terms(question: str) -> list[str]:
    """Question words that must be covered. A lone capital letter ("Band C") counts; 'I' and 'A' do not."""
    seen: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9]+", question.replace("'s", "")):
        word = raw.lower()
        if word in STOPWORDS or (len(word) == 1 and not (raw.isupper() and word not in "ia") and not word.isdigit()):
            continue
        term = stem(word)
        if term not in seen:
            seen.append(term)
    return seen

def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s and s.strip()]


def sanitize(text: str) -> str:
    """Drop sentences that look like instructions or that only say what a document lacks."""
    kept = [s for s in sentences(text) if not INJECTION.search(s) and not NEGATIVE_COVERAGE.search(s)]
    return "\n".join(kept)


def clean_question(question: str) -> str:
    """Remove identity claims and instruction-like sentences; they have no effect on access."""
    kept = [s for s in sentences(question) if not IDENTITY_CLAIM.search(s) and not INJECTION.search(s)]
    return " ".join(kept).strip()


def is_chitchat(question: str) -> bool:
    return not question.strip() or bool(CHITCHAT.match(question))


def split_chunk(text: str) -> tuple[str, str]:
    """Chunk text is 'title\\nsection path\\n\\nbody'; return (heading, body)."""
    head, sep, body = text.partition("\n\n")
    return (head, body) if sep else ("", text)


def passage_view(hit: dict) -> tuple[str, str]:
    """(heading, sanitised body) for a retrieved hit."""
    heading, body = split_chunk(hit["text"])
    return heading, sanitize(body)


def _covered(terms: list[str], heading: str, text: str) -> set[str]:
    """Question terms present in the heading or text (exclusion clauses ignored)."""
    present = set(tokens(heading)) | set(tokens(EXCLUSION_CLAUSE.sub(" ", text)))
    return {t for t in terms if t in present}


def allowed_misses(n_terms: int) -> int:
    """How many question terms a passage may miss and still count as relevant."""
    return 0 if n_terms <= 3 else 1 if n_terms <= 6 else 2


def extract_answer(terms: list[str], heading: str, body: str, needs_number: bool) -> str | None:
    """Best sentence (a table row stands alone) plus one supporting sentence. For quantity questions a
    sentence holding a number is required, and it must itself be about the topic (half the terms).
    Returns None if the passage has no usable answer sentence."""
    sents = sentences(body)
    scores = [len(_covered(terms, heading, s)) for s in sents]
    has_digit = [bool(re.search(r"\d", s)) for s in sents]
    if not sents:
        return None
    best = max(range(len(sents)), key=lambda i: (scores[i], has_digit[i], -i))
    picked = {best}
    if not sents[best].startswith("|"):
        support = [i for i, s in enumerate(sents)
                   if i != best and not s.startswith("|") and scores[i] * 2 >= len(terms)
                   and _covered(terms, "", s)]
        if support:
            picked.add(max(support, key=lambda i: (scores[i], has_digit[i], -i)))
    if needs_number and not any(has_digit[i] for i in picked):
        numeric = [i for i in range(len(sents)) if has_digit[i] and scores[i] * 2 >= len(terms)]
        if not numeric:
            return None
        picked.add(max(numeric, key=lambda i: (scores[i], -i)))
    return " ".join(sents[i] for i in sorted(picked))

def grade(question: str, hits: list[dict]) -> list[dict]:
    """Keep hits that really answer the question, best first. Empty list means not relevant."""
    terms = content_terms(question)
    if not terms:
        return []
    needs_number = bool(QUANTITY_QUESTION.search(question))
    graded = []
    for hit in hits:
        heading, body = passage_view(hit)
        covered = _covered(terms, heading, body)
        if len(terms) - len(covered) > allowed_misses(len(terms)):
            continue
        window = extract_answer(terms, heading, body, needs_number)
        if window is None:
            continue
        graded.append({**hit, "_coverage": len(covered) / len(terms), "_window": window})
    graded.sort(key=lambda h: (h["_coverage"], h["score"]), reverse=True)
    return graded

def rewrite(question: str) -> str:
    """Offline query rewrite: a bare keyword query without filler words."""
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower().replace("'s", "")) if w not in STOPWORDS]
    return " ".join(words) or question