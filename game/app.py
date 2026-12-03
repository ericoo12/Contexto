"""
Contexto-inspirerat ordspel för speltestet (RQ2).

Kör från projektmappen (efter build_rankings.py):
    streamlit run game/app.py

Varje speltestare får en session med två block:
  - ett ordset (A eller B) med den ena modellen
  - det andra ordsetet med den andra modellen
Vilket set som går med vilken modell, och vilken modell som kommer först, roterar
mellan sessioner (4 villkor). Spelaren ser bara "Omgång 1/2", aldrig modellnamnet.

Varje avslutad runda loggas som en rad. Inga namn sparas.
  - Lokalt: results/playtest_log.csv
  - Online (Streamlit Community Cloud): Supabase-tabellen playtest_log, om
    .streamlit/secrets.toml (eller appens Secrets) innehåller:
        [supabase]
        url = "https://<projekt>.supabase.co"
        key = "<anon public key>"
"""
import csv
import json
import random
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data" / "processed"
LOG = PROJECT / "results" / "playtest_log.csv"

MODELS = ["word2vec", "mpnet"]
TOP_N = 100  # antal närmaste ord som visas efter avklarat ord
# (första blocket, andra blocket) som (ordset, modell)
CONDITIONS = [
    [("A", "word2vec"), ("B", "mpnet")],
    [("A", "mpnet"), ("B", "word2vec")],
    [("B", "word2vec"), ("A", "mpnet")],
    [("B", "mpnet"), ("A", "word2vec")],
]
LOG_FIELDS = ["session_id", "condition", "timestamp", "round", "block", "word_set", "model",
              "target", "n_guesses", "solved", "best_rank", "difficulty", "guesses"]


# ---------------------------------------------------------------------------
# Loggning: Supabase om nycklar finns, annars lokal CSV
# ---------------------------------------------------------------------------
def supabase_conf():
    try:
        conf = st.secrets["supabase"]
        return conf["url"].rstrip("/"), conf["key"]
    except Exception:
        return None


def _sb_headers(key):
    return {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_resource
def load_data():
    rankings = {m: json.loads((DATA / f"rankings_{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    targets = json.loads((DATA / "targets.json").read_text(encoding="utf-8"))
    lemma_map = json.loads((DATA / "lemma_map.json").read_text(encoding="utf-8"))
    vocab_size = len(next(iter(rankings["word2vec"].values())))
    return rankings, targets, lemma_map, vocab_size


def normalize(word, lemma_map):
    w = word.strip().lower()
    if w in lemma_map:
        return lemma_map[w]
    try:
        import simplemma
        return simplemma.lemmatize(w, lang="en").lower()
    except ImportError:
        return w


def logged_sessions():
    sb = supabase_conf()
    if sb:
        import requests
        url, key = sb
        r = requests.get(f"{url}/rest/v1/playtest_log?select=session_id", headers=_sb_headers(key), timeout=10)
        r.raise_for_status()
        return {row["session_id"] for row in r.json()}
    if not LOG.exists():
        return set()
    with open(LOG, newline="", encoding="utf-8") as f:
        return {row["session_id"] for row in csv.DictReader(f)}


def next_condition():
    """Roterar villkor efter hur många sessioner som redan finns i loggen."""
    try:
        return len(logged_sessions()) % len(CONDITIONS)
    except Exception:
        return random.randrange(len(CONDITIONS))


def log_round(row):
    sb = supabase_conf()
    if sb:
        import requests
        url, key = sb
        r = requests.post(f"{url}/rest/v1/playtest_log", headers=_sb_headers(key), json=row, timeout=10)
        r.raise_for_status()
        return
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
def start_session(targets):
    cond = next_condition()
    rounds = []
    for block, (word_set, model) in enumerate(CONDITIONS[cond], start=1):
        words = targets[word_set][:]
        random.shuffle(words)
        rounds += [{"block": block, "word_set": word_set, "model": model, "target": t} for t in words]
    st.session_state.update(
        session_id=uuid.uuid4().hex[:8], condition=cond, rounds=rounds,
        round_idx=0, guesses={}, last=None, finished_round=False, solved=False, message=None,
    )


def current():
    return st.session_state.rounds[st.session_state.round_idx]


def color(rank):
    if rank <= 300:
        return "#2e9e5b"
    if rank <= 1500:
        return "#e0a526"
    return "#d9534f"


def render_guess(word, rank, vocab_size, highlight=False):
    width = max(2, 100 - 100 * (rank - 1) / vocab_size) if rank > 1 else 100
    border = "2px solid #333" if highlight else "1px solid #ddd"
    st.markdown(
        f"""<div style="position:relative;border:{border};border-radius:6px;margin:3px 0;height:34px;overflow:hidden">
        <div style="position:absolute;inset:0;width:{width:.1f}%;background:{color(rank)};opacity:.35"></div>
        <div style="position:relative;display:flex;justify-content:space-between;padding:6px 10px;font-weight:500">
        <span>{word}</span><span>{rank}</span></div></div>""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Ordspelet", page_icon="🔤", layout="centered")
rankings, targets, lemma_map, vocab_size = load_data()

if "rounds" not in st.session_state:
    st.title("Ordspelet")
    st.write(
        "Hitta det hemliga **engelska** ordet. Efter varje gissning får du en siffra som visar hur nära "
        "gissningen ligger målordet. **1 är rätt ord**, och ju lägre siffra desto närmare. "
        "Rankningen bygger på hur ord används i texter, så ord kan ligga nära utan att betyda samma sak."
    )
    st.write(f"Du spelar {sum(len(v) for v in targets.values())} ord i två omgångar. "
             "Du kan ge upp ett ord när du vill. Vi sparar inga namn, bara dina gissningar och svar.")
    if st.button("Starta", type="primary"):
        start_session(targets)
        st.rerun()
    st.stop()

ss = st.session_state
if ss.round_idx >= len(ss.rounds):
    st.title("Tack för att du spelade!")
    st.write("Dina resultat är sparade. Du kan stänga fönstret.")
    if st.button("Ny spelare"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()
    st.stop()

r = current()
table = rankings[r["model"]][r["target"]]
block_rounds = [x for x in ss.rounds if x["block"] == r["block"]]
pos_in_block = block_rounds.index(r) + 1

st.caption(f"Omgång {r['block']}/2 · ord {pos_in_block}/{len(block_rounds)} · totalt {ss.round_idx + 1}/{len(ss.rounds)}")
st.title("Ordspelet")

if not ss.finished_round:
    with st.form("guess", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        raw = col1.text_input("Gissning", placeholder="skriv ett engelskt ord", label_visibility="collapsed")
        submitted = col2.form_submit_button("Gissa", use_container_width=True)
    if submitted and raw.strip():
        word = normalize(raw, lemma_map)
        if word in ss.guesses:
            ss.message = ("info", f"Du har redan gissat **{word}**.")
            ss.last = word
        elif word not in table:
            ss.message = ("warning", f"**{raw.strip()}** finns inte i ordlistan. Gissningen räknas inte.")
        else:
            ss.guesses[word] = table[word]
            ss.last = word
            ss.message = None
            if table[word] == 1:
                ss.finished_round, ss.solved = True, True
        st.rerun()

    if ss.message:
        getattr(st, ss.message[0])(ss.message[1])
    st.caption(f"Antal gissningar: {len(ss.guesses)}")

    if ss.guesses and st.button("Ge upp det här ordet"):
        ss.finished_round, ss.solved = True, False
        st.rerun()
else:
    if ss.solved:
        st.success(f"Rätt! Ordet var **{r['target']}**. Du behövde {len(ss.guesses)} gissningar.")
    else:
        st.info(f"Ordet var **{r['target']}**.")
    with st.expander(f"Visa de {TOP_N} närmaste orden"):
        closest = sorted(table.items(), key=lambda x: x[1])[1:TOP_N + 1]
        rows = [f"{rank}. **{w}**" if w in ss.guesses else f"{rank}. {w}" for w, rank in closest]
        st.caption("Fetstil = ord du gissade.")
        cols = st.columns(4)
        per_col = -(-len(rows) // 4)
        for i, col in enumerate(cols):
            col.markdown("  \n".join(rows[i * per_col:(i + 1) * per_col]))
    with st.form("rate"):
        diff = st.radio("Hur svårt kändes det här ordet?", [1, 2, 3, 4, 5], horizontal=True, index=None,
                        format_func=lambda x: {1: "1 Mycket lätt", 3: "3", 5: "5 Mycket svårt"}.get(x, str(x)))
        go = st.form_submit_button("Nästa ord", type="primary")
    if go:
        if diff is None:
            st.warning("Välj hur svårt det var först.")
        else:
            order = list(ss.guesses.keys())
            row = {
                "session_id": ss.session_id, "condition": ss.condition,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "round": ss.round_idx + 1, "block": r["block"], "word_set": r["word_set"],
                "model": r["model"], "target": r["target"], "n_guesses": len(order),
                "solved": int(ss.solved), "best_rank": min(ss.guesses.values()) if order else None,
                "difficulty": diff, "guesses": ";".join(order),
            }
            try:
                log_round(row)
            except Exception as e:
                st.error(f"Kunde inte spara resultatet ({e}). Försök igen om en stund.")
                st.stop()
            ss.round_idx += 1
            ss.guesses, ss.last, ss.finished_round, ss.solved, ss.message = {}, None, False, False, None
            st.rerun()

# Senaste gissningen överst, sedan alla sorterade efter rank
if ss.guesses:
    if ss.last in ss.guesses:
        render_guess(ss.last, ss.guesses[ss.last], vocab_size, highlight=True)
        st.write("")
    for w, rank in sorted(ss.guesses.items(), key=lambda x: x[1]):
        render_guess(w, rank, vocab_size)
