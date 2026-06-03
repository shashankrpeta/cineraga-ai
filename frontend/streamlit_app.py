"""frontend/streamlit_app.py — CineRaga AI Streamlit frontend.

Improvements:
- HTML stripped from reason field
- Intent-aware result display (filmography shows list, not cards)
- Fallback message displayed prominently
- Better movie card layout
- Actor/director search shows all results without top_k limit
- Cleaner score display
"""
import os
import re
import uuid
import streamlit as st
import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="CineRaga AI 🎬",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_results" not in st.session_state:
    st.session_state.last_results = []


# ── API helpers ───────────────────────────────────────────────────────────────
def api_recommend(query: str, filters: dict, top_k: int = 5):
    try:
        r = requests.post(
            f"{BACKEND_URL}/api/recommend",
            json={
                "session_id": st.session_state.session_id,
                "query": query,
                "filters": filters,
                "top_k": top_k,
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Make sure FastAPI is running at " + BACKEND_URL)
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_feedback(movie_id: str, feedback_type: str, query: str = ""):
    try:
        requests.post(
            f"{BACKEND_URL}/api/feedback",
            json={
                "session_id": st.session_state.session_id,
                "movie_id": movie_id,
                "feedback_type": feedback_type,
                "query": query,
            },
            timeout=10,
        )
    except Exception:
        pass


def api_health():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return r.json()
    except Exception:
        return None


def clean_text(raw: str) -> str:
    """Strip HTML tags and clean up text for display."""
    if not raw:
        return ""
    clean = re.sub(r'<[^>]+>', '', raw)
    clean = re.sub(r'Match score:\s*\d+%\.?', '', clean)
    clean = re.sub(r'\s+', ' ', clean).strip().strip('.')
    return clean


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.movie-card {
    background: var(--background-color, #1a1a2e);
    border: 1px solid #2a2a4a;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 10px;
}
.movie-card:hover { border-color: #e94560; }
.movie-title { font-size: 1.1em; font-weight: bold; color: #e94560; margin-bottom: 4px; }
.movie-meta { color: #aaa; font-size: 0.85em; margin: 4px 0; }
.movie-reason { color: #ccc; font-size: 0.88em; font-style: italic;
                margin-top: 8px; line-height: 1.5; }
.match-clue { background: #e9456022; border: 1px solid #e9456044;
              border-radius: 4px; padding: 2px 8px; font-size: 0.75em;
              color: #e94560; display: inline-block; margin: 2px 2px 0 0; }
.score-bar { background: #2a2a4a; border-radius: 4px; height: 4px; margin: 8px 0 4px; }
.score-fill { background: #e94560; border-radius: 4px; height: 4px; }
.answer-box { background: #0f3460; border-left: 4px solid #e94560;
              padding: 16px; border-radius: 0 8px 8px 0; margin: 12px 0; }
.fallback-box { background: #2a1a0a; border-left: 4px solid #e8a020;
                padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 8px 0;
                color: #e8c080; font-size: 0.9em; }
.filmography-row { padding: 8px 0; border-bottom: 1px solid #2a2a4a; }
.filmography-title { font-weight: 500; color: #e94560; }
.filmography-meta { color: #aaa; font-size: 0.82em; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎬 CineRaga AI")
    st.caption("Agentic RAG-based Indian Movie Recommender")

    health = api_health()
    if health:
        c1, c2 = st.columns(2)
        c1.metric("Movies", health.get("movie_count", 0))
        c2.metric("DB", "✅" if health.get("db") == "ok" else "❌")
        if health.get("llm_provider") and health["llm_provider"] != "none":
            st.success(f"🤖 LLM: {health['llm_provider']}")
        else:
            st.info("🔍 Search mode (no LLM)")
    else:
        st.warning("⚠️ Backend offline")

    st.divider()
    st.markdown("### 🔧 Filters")

    filter_language = st.multiselect(
        "Language",
        ["Telugu", "Hindi", "Tamil", "Malayalam", "Kannada", "Bengali"],
    )
    filter_genre = st.multiselect(
        "Genre",
        ["Thriller", "Comedy", "Drama", "Action", "Horror", "Romance",
         "Sports", "Crime", "Mystery", "Biopic", "Fantasy"],
    )
    c1, c2 = st.columns(2)
    filter_year_min = c1.number_input("From year", 1950, 2026, 2000, step=1)
    filter_year_max = c2.number_input("To year", 1950, 2026, 2026, step=1)
    filter_rating = st.slider("Min rating", 0.0, 10.0, 0.0, 0.5)
    filter_exclude_horror = st.checkbox("Exclude Horror")
    filter_family = st.checkbox("Family-friendly only")
    filter_ott = st.multiselect(
        "OTT Platform",
        ["Netflix", "Amazon Prime Video", "Disney+ Hotstar", "SonyLIV", "Zee5", "Aha"],
    )
    top_k = st.slider("Results", 3, 15, 5)

    st.divider()
    st.markdown("### 💡 Try these")
    examples = [
        "Sathyaraj cricket coach movie",
        "All movies by Nani",
        "Movies directed by Rajamouli",
        "Telugu thriller like Goodachari but emotional",
        "Funny Telugu movie for friends, no horror",
        "Horror movies in 2024",
        "Nani movie where he plays cricket for his son",
        "Prakash Raj strict father Telugu movie",
        "Latest Telugu releases",
        "I don't like horror movies",
        "Emotional family drama available on Netflix",
        "Movies with Allu Arjun and action",
    ]
    for eq in examples:
        if st.button(eq, key=f"ex_{eq[:25]}", use_container_width=True):
            st.session_state["pending_query"] = eq


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🎬 CineRaga AI")
st.caption("Ask me anything about Telugu and Indian movies — in plain language")

# Build filters dict
filters = {}
if filter_language:
    lang_map = {"Telugu": "te", "Hindi": "hi", "Tamil": "ta",
                "Malayalam": "ml", "Kannada": "kn", "Bengali": "bn"}
    filters["language"] = [lang_map.get(l, l) for l in filter_language]
if filter_genre:
    filters["genre"] = [g.lower() for g in filter_genre]
if filter_year_min > 2000 or filter_year_max < 2026:
    filters["year_min"] = filter_year_min
    filters["year_max"] = filter_year_max
if filter_rating > 0:
    filters["rating_min"] = filter_rating
if filter_ott:
    filters["ott_platform"] = filter_ott
exclude = []
if filter_exclude_horror:
    exclude.append("horror")
if exclude:
    filters["exclude_genres"] = exclude
if filter_family:
    filters["family_friendly"] = True

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

pending = st.session_state.pop("pending_query", None)
user_input = st.chat_input("Ask for a movie recommendation…") or pending

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching..."):
            result = api_recommend(user_input, filters, top_k)

        if result:
            intent = result.get("intent", "recommendation")
            answer = clean_text(result.get("answer", ""))
            recs = result.get("recommendations", [])
            fallback = clean_text(result.get("fallback_message", ""))

            # Show fallback notice if filters were relaxed
            if fallback:
                st.markdown(
                    f'<div class="fallback-box">ℹ️ {fallback}</div>',
                    unsafe_allow_html=True
                )

            # Show AI answer
            if answer:
                st.markdown(
                    f'<div class="answer-box">{answer}</div>',
                    unsafe_allow_html=True
                )

            st.session_state.last_results = recs

            if recs:
                filmography_intents = ("actor_filmography", "director_search")

                # ── Filmography: compact list view ────────────────────────
                if intent in filmography_intents:
                    st.markdown(f"**{len(recs)} movies found**")
                    for movie in recs:
                        year = movie.get("year", "?")
                        lang = (movie.get("language") or "").upper()
                        genres = " · ".join(movie.get("genres") or [])
                        rating = f"⭐ {movie['tmdb_rating']:.1f}" if movie.get("tmdb_rating") else ""
                        ott = " · ".join(movie.get("ott_platforms") or [])

                        col_img, col_info = st.columns([1, 6])
                        with col_img:
                            poster = movie.get("poster_url")
                            if poster and poster.startswith("http"):
                                st.image(poster, width=55)
                            else:
                                st.markdown("🎬")
                        with col_info:
                            st.markdown(
                                f'<div class="filmography-row">'
                                f'<span class="filmography-title">{movie.get("title")}</span> '
                                f'<span class="filmography-meta">({year}) · {lang}'
                                f'{" · " + genres if genres else ""}'
                                f'{" · " + rating if rating else ""}'
                                f'{" · 📺 " + ott if ott else ""}'
                                f'</span></div>',
                                unsafe_allow_html=True
                            )

                # ── Standard: movie cards ─────────────────────────────────
                else:
                    st.markdown(
                        f"**{len(recs)} recommendations** · Intent: `{intent}`"
                    )
                    for i, movie in enumerate(recs):
                        score_pct = int(movie.get("score", 0) * 100)
                        genres_str = " · ".join(movie.get("genres") or [])
                        rating_str = (
                            f"⭐ {movie['tmdb_rating']:.1f}"
                            if movie.get("tmdb_rating") else ""
                        )
                        ott_str = " · ".join(movie.get("ott_platforms") or [])
                        matched = movie.get("matched_clues") or []
                        reason = clean_text(movie.get("reason", ""))
                        # Remove duplicate genre text if already shown in meta
                        reason_clean = reason
                        for g in (movie.get("genres") or []):
                            reason_clean = reason_clean.replace(g + ".", "").replace(g + ",", "")
                        reason_clean = reason_clean.strip().strip(',').strip('.')

                        col_img, col_info = st.columns([1, 5])
                        with col_img:
                            poster = movie.get("poster_url")
                            if poster and poster.startswith("http"):
                                st.image(poster, width=75)
                            else:
                                st.markdown("🎬")

                        with col_info:
                            clues_html = "".join(
                                f'<span class="match-clue">{c}</span>'
                                for c in matched if c
                            )
                            reason_html = (
                                f'<div class="movie-reason">{reason_clean[:180]}</div>'
                                if reason_clean else ""
                            )
                            st.markdown(f"""
                            <div class="movie-card">
                                <div class="movie-title">#{i+1} {movie.get('title', 'Unknown')}</div>
                                <div class="movie-meta">
                                    {movie.get('year', '?')} · {(movie.get('language') or '').upper()} · {genres_str}
                                    {' · ' + rating_str if rating_str else ''}
                                    {' · 📺 ' + ott_str if ott_str else ''}
                                </div>
                                <div class="score-bar">
                                    <div class="score-fill" style="width:{score_pct}%"></div>
                                </div>
                                <div class="movie-meta">Match: {score_pct}%</div>
                                {reason_html}
                                {clues_html}
                            </div>
                            """, unsafe_allow_html=True)

                            mid = movie.get("movie_id", "")
                            fc1, fc2, fc3, fc4 = st.columns(4)
                            if fc1.button("👍", key=f"like_{i}_{mid[:6]}", help="Like"):
                                api_feedback(mid, "like", user_input)
                                st.toast("Saved!")
                            if fc2.button("👎", key=f"dis_{i}_{mid[:6]}", help="Dislike"):
                                api_feedback(mid, "dislike", user_input)
                                st.toast("Noted!")
                            if fc3.button("✅", key=f"wtch_{i}_{mid[:6]}", help="Watched"):
                                api_feedback(mid, "already_watched", user_input)
                                st.toast("Marked!")
                            if fc4.button("🔖", key=f"save_{i}_{mid[:6]}", help="Save"):
                                api_feedback(mid, "saved", user_input)
                                st.toast("Saved!")

                if result.get("followup_question"):
                    st.info(f"💭 {result['followup_question']}")

            else:
                st.warning("No movies found. Try different keywords or broader filters.")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer or "Here are my recommendations.",
            })

st.divider()
c1, c2, c3 = st.columns(3)
c1.caption(f"Session: `{st.session_state.session_id[:8]}...`")
c2.caption("Powered by CineRaga AI · LangGraph + RAG")
c3.caption("[GitHub](https://github.com/your-username/cineraga-ai)")
