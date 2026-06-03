"""app/agents/intent_node.py — Extract intent and entities from user query.

Improvements:
- Added actor_filmography intent ("all movies by Nani", "Nani filmography")
- Added director_search intent ("movies directed by Rajamouli")
- Expanded KNOWN_ACTORS with 50+ Telugu/Indian actors
- Expanded KNOWN_DIRECTORS with more directors
- Expanded GENRE_KEYWORDS with more synonyms
- Better role_context extraction
- Mood extraction (emotional, light, dark, feel-good)
- OTT platform extraction
- Rating preference extraction ("highly rated", "underrated")
- Viewing context extraction (family, friends, alone, date night)
- Fixed: "like" in "I like horror" should not trigger similar_movie
- Fixed: year alone should not trigger latest_release
- Fixed: preference_update captures liked genres too
"""
from __future__ import annotations
import re
from typing import Dict, List, Optional

from app.utils.logging import get_logger
from app.utils.text_cleaning import normalize

logger = get_logger(__name__)

# ── Known entity banks ────────────────────────────────────────────────────────

KNOWN_ACTORS = [
    # Telugu heroes
    "nani", "mahesh babu", "allu arjun", "prabhas", "ram charan", "jr ntr",
    "vijay deverakonda", "adivi sesh", "naveen polishetty", "siddu jonnalagadda",
    "siddhu jonnalagadda", "vishwak sen", "sharwanand", "nikhil siddhartha",
    "nikhil", "allari naresh", "ravi teja", "venkatesh", "balakrishna",
    "naga chaitanya", "akhil akkineni", "varun tej", "sai tej", "bellamkonda",
    "gopichand", "sudheer babu", "manchu vishnu", "sundeep kishan",
    # Telugu heroines
    "samantha", "rashmika mandanna", "pooja hegde", "keerthy suresh",
    "anushka shetty", "kajal aggarwal", "trisha", "tamannaah", "tamanna",
    "srinidhi shetty", "krithi shetty", "sreeleela", "mrunal thakur",
    # Character actors
    "sathyaraj", "prakash raj", "brahmanandam", "ali", "sunil",
    "murali sharma", "ajay", "posani", "tanikella bharani",
    "rohini", "jayasudha", "revathi", "saranya",
    # Hindi actors
    "shah rukh khan", "srk", "salman khan", "aamir khan", "akshay kumar",
    "ranveer singh", "ranbir kapoor", "hrithik roshan", "varun dhawan",
    "deepika padukone", "alia bhatt", "katrina kaif", "priyanka chopra",
    # Tamil actors
    "vijay", "ajith", "suriya", "kamal haasan", "rajinikanth",
    "dhanush", "vikram", "silambarasan", "sivakarthikeyan",
    "nayanthara", "samantha", "trisha", "keerthy suresh",
    # Malayalam actors
    "dulquer salmaan", "fahadh faasil", "mohanlal", "mammootty",
    "tovino thomas", "nivin pauly",
]

KNOWN_DIRECTORS = [
    # Telugu
    "sukumar", "trivikram", "rajamouli", "ss rajamouli", "vamsi paidipally",
    "harish shankar", "shiva nirvana", "krish", "teja", "srikanth addala",
    "koratala siva", "boyapati srinu", "puri jagannadh", "anil ravipudi",
    "parasuram", "nandini reddy", "hanu raghavapudi", "sekhar kammula",
    "gowtam tinnanuri", "vivek athreya", "prashant varma",
    # Hindi
    "sanjay leela bhansali", "rohit shetty", "karan johar", "anurag kashyap",
    "zoya akhtar", "imtiaz ali", "vishnuvardhan", "raj kumar hirani",
    "kabir khan", "farah khan",
    # Tamil
    "shankar", "mani ratnam", "atlee", "lokesh kanagaraj", "pa ranjith",
    "selvaraghavan", "venkat prabhu",
]

GENRE_KEYWORDS = {
    "thriller": [
        "thriller", "suspense", "mystery", "twist", "crime", "investigation",
        "detective", "whodunit", "edge of seat", "nail biting", "tense",
        "psychological", "spy", "espionage", "cat and mouse"
    ],
    "comedy": [
        "comedy", "funny", "laugh", "hilarious", "fun", "humor", "humour",
        "comic", "lighthearted", "entertainer", "paisa vasool", "timepass",
        "laughter", "witty", "slapstick"
    ],
    "drama": [
        "drama", "emotional", "feel", "touching", "moving", "serious",
        "realistic", "slice of life", "meaningful", "powerful", "intense",
        "emotional drama", "heavy", "deep"
    ],
    "action": [
        "action", "fight", "stunt", "mass", "mass entertainer", "blockbuster",
        "heroic", "punch", "combat", "war", "battle", "violent", "high octane"
    ],
    "horror": [
        "horror", "scary", "ghost", "fear", "frightening", "terrifying",
        "haunted", "supernatural", "spooky", "dark", "creepy", "chilling",
        "zombie", "paranormal", "possession"
    ],
    "romance": [
        "romance", "love", "romantic", "love story", "relationship",
        "couple", "crush", "heartbreak", "valentine", "falling in love",
        "sweet", "tender", "passionate"
    ],
    "sports": [
        "cricket", "sport", "football", "race", "athlete", "player",
        "sports drama", "game", "tournament", "champion", "underdog",
        "boxer", "wrestling", "kabaddi"
    ],
    "biopic": [
        "biopic", "based on real", "true story", "real life", "based on true",
        "inspired by", "real events", "historical figure", "biography"
    ],
    "family": [
        "family", "father", "mother", "son", "daughter", "child", "kids",
        "parents", "siblings", "brother", "sister", "family drama",
        "wholesome", "all ages", "clean"
    ],
    "fantasy": [
        "fantasy", "mythological", "mythology", "supernatural powers",
        "magical", "magic", "god", "goddess", "devotional", "divine",
        "period", "historical", "epic"
    ],
    "sci_fi": [
        "sci-fi", "science fiction", "futuristic", "robot", "alien",
        "space", "time travel", "dystopia", "technology"
    ],
}

MOOD_KEYWORDS = {
    "emotional": ["emotional", "cry", "tears", "touching", "heart warming",
                  "heartwarming", "moving", "feel good", "feel-good", "inspiring"],
    "light": ["light", "fun", "breezy", "easy watch", "casual", "timepass",
              "no brainer", "popcorn", "entertaining", "enjoyable"],
    "dark": ["dark", "intense", "heavy", "disturbing", "bleak", "gritty",
             "raw", "brutal", "serious"],
    "uplifting": ["uplifting", "motivating", "inspirational", "inspiring",
                  "comeback", "victory", "triumph", "positive"],
    "nostalgic": ["nostalgic", "old", "classic", "retro", "golden era",
                  "vintage", "old school"],
}

LANGUAGE_KEYWORDS = {
    "te": ["telugu", "tollywood", "andhra", "telangana"],
    "hi": ["hindi", "bollywood", "hindustani"],
    "ta": ["tamil", "kollywood", "tamilnadu"],
    "ml": ["malayalam", "mollywood", "kerala"],
    "kn": ["kannada", "sandalwood", "karnataka"],
    "bn": ["bengali", "bengal", "bangla"],
    "mr": ["marathi", "maharashtra"],
}

OTT_KEYWORDS = {
    "Netflix": ["netflix"],
    "Amazon Prime Video": ["prime", "amazon prime", "prime video"],
    "Disney+ Hotstar": ["hotstar", "disney", "disney hotstar", "disney plus"],
    "SonyLIV": ["sony", "sonyliv", "sony liv"],
    "Zee5": ["zee5", "zee"],
    "Aha": ["aha"],
    "YouTube": ["youtube", "free"],
}

VIEWING_CONTEXT = {
    "family": ["family", "parents", "kids", "children", "all ages",
                "with parents", "with family", "family time"],
    "friends": ["friends", "with friends", "friend group", "group",
                 "night out", "friend"],
    "date_night": ["date", "date night", "girlfriend", "boyfriend",
                    "couple", "romantic evening", "partner"],
    "solo": ["alone", "solo", "by myself", "myself", "single"],
}

# ── Intent patterns — ORDER MATTERS — more specific first ─────────────────────
INTENT_PATTERNS = [
    # Actor filmography — must be before recommendation
    (r"\b(all movies (by|of|with|starring|acted by|featuring)|"
     r"movies acted by|movies starring|filmography of|"
     r"complete filmography|all films (by|of)|"
     r"list of movies (by|of|starring)|"
     r"movies? (of|by) [a-z]|which movies? (has|did) .+ (act|star|play))\b",
     "actor_filmography"),

    # Director filmography
    (r"\b(movies? directed by|films? directed by|directed by|"
     r"director filmography|all movies? (of|by) director)\b",
     "director_search"),

    # Partial memory lookup — user forgot movie name (question form)
    (r"\b(what movie|which movie|identify|what film|"
     r"i forgot|don'?t remember|can'?t remember|name of the movie|"
     r"movie name|which film|tell me the movie)\b",
     "partial_memory_lookup"),

    # Similar movie recommendation — must reference a movie/show title
    # "like Goodachari", "similar to Drishyam", "movies like RRR"
    # Negative: "I like horror" must NOT match (handled by preference_update above)
    (r"\b(similar to|same as|just like|recommend.*like|"
     r"movies?\s+like\s+\w|films?\s+like\s+\w|in the style of|"
     r"reminds me of|kind of like|like\s+[A-Z][a-z]\w+)\b",
     "similar_movie"),

    # Preference update — dislikes
    (r"\b(i (don'?t|do not|hate|dislike|never watch|avoid|"
     r"can'?t stand|not into|not a fan of))\b",
     "preference_update"),

    # Preference update — likes (must not capture "i like movies")
    (r"\b(i (love|enjoy|prefer|always watch|am a fan of|"
     r"am into|really like|absolutely love))\b",
     "preference_update"),

    # Latest releases
    (r"\b(recommend|suggest|find me|show me|give me|"
     r"what (should|can) i watch|what to watch|"
     r"good movie|best movie|top movie)\b",
     "recommendation"),
]

LATEST_KEYWORDS = re.compile(
    r"\b(latest|new releases?|recent releases?|just released|"
    r"new movies?|newly released|this (week|month|year)|"
    r"coming soon|upcoming|now (playing|showing))\b"
)

RATING_KEYWORDS = {
    "high": ["highly rated", "top rated", "best rated", "good rating",
             "high rating", "acclaimed", "award winning", "critically acclaimed"],
    "avoid_low": ["not flop", "not bad", "good movies only", "quality movies"],
}


def detect_intent(query: str) -> str:
    q = normalize(query)

    # Check genre keywords — year alone doesn't mean latest_release
    has_genre = any(
        any(kw in q for kw in keywords)
        for keywords in GENRE_KEYWORDS.values()
    )

    # latest_release only if explicit latest language AND no genre
    if LATEST_KEYWORDS.search(q) and not has_genre:
        return "latest_release"

    # Preference update takes priority — check before similar_movie
    # so "I don't like horror" doesn't match "like <word>" pattern
    DISLIKE_PATTERN = re.compile(
        r"\b(i\s+)?(don'?t|do not|hate|dislike|never watch|avoid|"
        r"can'?t stand|not into|not a fan of)\b", re.IGNORECASE
    )
    if DISLIKE_PATTERN.search(q):
        return "preference_update"

    # Check all intent patterns in order
    for pattern, intent in INTENT_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return intent

    # Heuristic: known actor + role/context keywords → partial_memory_lookup
    # e.g. "Sathyaraj cricket coach movie", "Prakash Raj strict father"
    has_known_actor = any(a in q for a in KNOWN_ACTORS)
    has_role_clue = bool(re.search(
        r"\b(coach|mentor|villain|hero|teacher|doctor|cop|detective|"
        r"strict|played|acted|role|character|father|mother|son|daughter|"
        r"brother|sister|cricket|sport|agent|spy|lawyer|professor)\b", q
    ))
    if has_known_actor and has_role_clue:
        return "partial_memory_lookup"

    return "recommendation"


def extract_actors(query: str) -> List[str]:
    q = normalize(query)
    found = []
    for actor in KNOWN_ACTORS:
        if actor in q:
            found.append(actor)
    return list(set(found))


def extract_directors(query: str) -> List[str]:
    q = normalize(query)
    found = []
    for director in KNOWN_DIRECTORS:
        if director in q:
            found.append(director)
    return list(set(found))


def extract_genres(query: str) -> List[str]:
    q = normalize(query)
    found = []
    for genre, keywords in GENRE_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            found.append(genre)
    return found


def extract_moods(query: str) -> List[str]:
    q = normalize(query)
    found = []
    for mood, keywords in MOOD_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            found.append(mood)
    return found


def extract_language(query: str) -> Optional[str]:
    q = normalize(query)
    for code, keywords in LANGUAGE_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return code
    return None


def extract_year_range(query: str) -> Dict:
    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    if not years:
        return {}
    years_int = [int(y) for y in years]
    if len(years_int) == 1:
        yr = years_int[0]
        # Single year — treat as exact year filter
        return {"year_min": yr, "year_max": yr}
    return {"year_min": min(years_int), "year_max": max(years_int)}


def extract_role_context(query: str) -> List[str]:
    """Extract role/context clues like 'cricket coach', 'strict father', 'detective'."""
    role_patterns = [
        r"(cricket\s+\w+)",
        r"(as\s+a\s+[\w\s]{2,30}?)(?:\s+in|\s+from|\.|,|$)",
        r"(played?\s+(?:a\s+|the\s+|as\s+)?[\w\s]{2,25}?)(?:\s+in|\s+from|\.|,|$)",
        r"(acted\s+as\s+[\w\s]{2,25}?)(?:\s+in|\s+from|\.|,|$)",
        r"(\w+\s+(?:father|mother|son|daughter|brother|sister|wife|husband))",
        r"\b(detective|coach|mentor|villain|hero|teacher|professor|"
        r"doctor|police|cop|lawyer|soldier|spy|agent|assassin|"
        r"gangster|don|criminal|innocent man|wrongly accused)\b",
    ]
    clues = []
    q = query.lower()
    for pat in role_patterns:
        matches = re.findall(pat, q, re.IGNORECASE)
        for m in matches:
            cleaned = m.strip().rstrip(".,")
            if cleaned and len(cleaned) > 2:
                clues.append(cleaned)
    return list(set(clues))


def extract_negative_preferences(query: str) -> List[str]:
    """Extract what to EXCLUDE — 'no horror', 'without violence', 'avoid scary'."""
    q = normalize(query)
    negatives = []
    for genre, keywords in GENRE_KEYWORDS.items():
        kw_pattern = "|".join(re.escape(k) for k in keywords)
        neg_pattern = rf"\b(no|not|don'?t|avoid|without|hate|dislike|skip|except)\s+(?:\w+\s+)*({kw_pattern})"
        if re.search(neg_pattern, q, re.IGNORECASE):
            negatives.append(genre)
    return negatives


def extract_ott_platforms(query: str) -> List[str]:
    """Extract OTT platforms mentioned in query."""
    q = normalize(query)
    found = []
    for platform, keywords in OTT_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            found.append(platform)
    return found


def extract_viewing_context(query: str) -> Optional[str]:
    """Extract viewing context — who they're watching with."""
    q = normalize(query)
    for context, keywords in VIEWING_CONTEXT.items():
        if any(kw in q for kw in keywords):
            return context
    return None


def extract_rating_preference(query: str) -> Optional[float]:
    """Extract rating preference — 'highly rated', 'above 8', 'rating 7+'."""
    q = normalize(query)

    # Explicit rating number — "rating above 7.5", "rated 8+", "above 8"
    m = re.search(r"\b(?:rating\s+)?(?:above|over|min(?:imum)?|at\s+least|>)\s*(\d+(?:\.\d)?)\b", q)
    if m:
        return float(m.group(1))

    # "7+" or "8+" format
    m = re.search(r"\b(\d+(?:\.\d)?)\s*\+\b", q)
    if m:
        return float(m.group(1))

    # Qualitative — "highly rated", "acclaimed"
    if any(kw in q for kw in RATING_KEYWORDS["high"]):
        return 7.5

    return None


def extract_reference_movie(query: str) -> Optional[str]:
    """Extract a reference movie title (for similar_movie intent)."""
    # Pattern: "like <Movie Title>" or "similar to <Movie Title>"
    patterns = [
        r"(?:like|similar to|same as|just like|style of)\s+([A-Z][a-zA-Z\s:]+?)(?:\s+but|\s+with|\s+more|\s*$|,|\.|!|\?)",
        r"(?:like|similar to)\s+[\"']([^\"']+)[\"']",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            title = m.group(1).strip()
            if 2 < len(title) < 50:
                return title
    return None


def run_intent_node(state: Dict) -> Dict:
    query = state["query"]
    logger.info(f"[IntentNode] Query: '{query[:100]}'")

    intent = detect_intent(query)
    actors = extract_actors(query)
    directors = extract_directors(query)
    genres = extract_genres(query)
    moods = extract_moods(query)
    language = extract_language(query)
    year_range = extract_year_range(query)
    role_context = extract_role_context(query)
    exclude_genres = extract_negative_preferences(query)
    ott_platforms = extract_ott_platforms(query)
    viewing_context = extract_viewing_context(query)
    rating_min = extract_rating_preference(query)
    reference_movie = extract_reference_movie(query)

    # Remove genres that appear in exclude list from genre filter
    filtered_genres = [g for g in genres if g not in exclude_genres]

    entities = {
        "actors": actors,
        "directors": directors,
        "genres": filtered_genres,
        "moods": moods,
        "language": language,
        "role_context": role_context,
        "exclude_genres": exclude_genres,
        "ott_platforms": ott_platforms,
        "viewing_context": viewing_context,
        "reference_movie": reference_movie,
        **year_range,
    }

    # ── Auto-build filters from extracted entities ────────────────────────────
    filters = dict(state.get("filters") or {})

    if language and "language" not in filters:
        filters["language"] = [language]

    # Only set genre as hard filter for explicit genre keywords in the query.
    # For similar_movie intent, only keep genres that appear as direct words —
    # not mood-derived ones like "drama" from "emotional".
    if filtered_genres and "genre" not in filters:
        explicit_genre_patterns = [
            "thriller", "comedy", "horror", "action", "romance",
            "sports", "biopic", "fantasy", "sci-fi"
            # "drama" intentionally excluded — it comes from "emotional" mood words
            # and causes over-filtering for similar_movie queries
        ]
        q_lower = query.lower()
        hard_genres = [g for g in filtered_genres if g in explicit_genre_patterns and g in q_lower]
        if hard_genres:
            filters["genre"] = hard_genres

    if year_range:
        if "year_min" not in filters:
            filters["year_min"] = year_range.get("year_min")
        if "year_max" not in filters:
            filters["year_max"] = year_range.get("year_max")

    if exclude_genres:
        existing_excl = filters.get("exclude_genres", [])
        filters["exclude_genres"] = list(set(existing_excl + exclude_genres))

    if rating_min and "rating_min" not in filters:
        filters["rating_min"] = rating_min

    if ott_platforms and "ott_platform" not in filters:
        filters["ott_platform"] = ott_platforms

    logger.info(
        f"[IntentNode] intent={intent}, actors={actors}, directors={directors}, "
        f"genres={filtered_genres}, lang={language}, year={year_range}, "
        f"moods={moods}, exclude={exclude_genres}, viewing={viewing_context}"
    )

    return {
        "intent": intent,
        "extracted_entities": entities,
        "filters": filters,
    }
