"""
Förberäknar spelets rankningar för båda modellerna.

Kör från projektmappen:
    python game/build_rankings.py

Skapar:
    data/processed/vocab.txt              gemensam ordlista (grundformer, giltiga gissningar)
    data/processed/lemma_map.json         böjd form -> grundform (kitchens -> kitchen), används av spelet
    data/processed/rankings_word2vec.json {målord: {ord: rank}}
    data/processed/rankings_mpnet.json    samma för mpnet
    results/target_neighbors.csv          topp-15 grannar per målord och modell (för att granska målorden)

Rank 1 = målordet självt, rank 2 = närmaste ordet osv.

Böjningar slås ihop till grundform med simplemma (kitchens -> kitchen, teaching -> teach),
så att samma ord inte tar flera platser i rankningen. Spelet gör samma sak med gissningarna.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Inställningar
# ---------------------------------------------------------------------------
N_FREQUENT = 40_000   # hur många av de vanligaste engelska orden vi utgår från
MIN_LEN = 3

# Målord: vanliga, konkreta och inte tydligt mångtydiga.
# Två lika svåra uppsättningar. Varje spelare får set A med ena modellen och set B
# med den andra (vilket som växlar mellan spelare), så ingen spelar samma ord två gånger.
TARGETS = {
    "A": ["kitchen", "ocean", "doctor", "winter"],
    "B": ["garden", "music", "teacher", "summer"],
}

# Rena funktionsord (NLTK:s engelska stoppordslista). Gensims lista används inte eftersom
# den även tar bort vanliga innehållsord som computer, fire, system och name.
STOPWORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself
she her hers herself it its itself they them their theirs themselves what which who whom
this that these those am is are was were be been being have has had having do does did
doing a an the and but if or because as until while of at by for with about against
between into through during before after above below to from up down in out on off over
under again further then once here there when where why how all any both each few more
most other some such no nor not only own same so than too very s t can will just don
should now d ll m o re ve y ain aren couldn didn doesn hadn hasn haven isn ma mightn
mustn needn shan shouldn wasn weren won wouldn
""".split())

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"


def lemma(word):
    import simplemma
    return simplemma.lemmatize(word, lang="en").lower()


def build_vocab(w2v):
    """Returnerar (vocab, lemma_map). vocab = unika grundformer, i frekvensordning."""
    from wordfreq import top_n_list

    def ok(w):
        return (len(w) >= MIN_LEN and re.fullmatch(r"[a-z]+", w)
                and w not in STOPWORDS and w in w2v.key_to_index)

    vocab, seen, lemma_map = [], set(), {}
    for w in top_n_list("en", N_FREQUENT):
        if not re.fullmatch(r"[a-z]+", w):
            continue
        base = lemma(w)
        if not ok(base):
            continue
        if w != base:
            lemma_map[w] = base
        if base not in seen:
            seen.add(base)
            vocab.append(base)
    return vocab, lemma_map


def rank_table(target_vec, matrix, vocab):
    """matrix: normaliserade vektorer (rader i samma ordning som vocab)."""
    sims = matrix @ target_vec
    order = np.argsort(-sims)
    return {vocab[i]: int(r) + 1 for r, i in enumerate(order)}, sims, order


def main():
    import gensim.downloader as api
    from sentence_transformers import SentenceTransformer

    print("Laddar Word2Vec ...")
    w2v = api.load("word2vec-google-news-300")
    print("Laddar mpnet ...")
    mpnet = SentenceTransformer("all-mpnet-base-v2")

    vocab, lemma_map = build_vocab(w2v)
    targets = [t for s in TARGETS.values() for t in s]
    missing = [t for t in targets if t not in vocab]
    if missing:
        raise SystemExit(f"Målord saknas i ordlistan: {missing}")
    print(f"Ordlista: {len(vocab)} grundformer ({len(lemma_map)} böjda former pekar på dem)")

    # Normaliserade vektormatriser, en rad per ord i vocab
    m_w2v = np.stack([w2v[w] for w in vocab]).astype(np.float32)
    m_w2v /= np.linalg.norm(m_w2v, axis=1, keepdims=True)
    print("Kodar ordlistan med mpnet (tar någon minut) ...")
    m_mp = mpnet.encode(vocab, batch_size=256, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)

    index = {w: i for i, w in enumerate(vocab)}
    rankings = {"word2vec": {}, "mpnet": {}}
    neighbors = []
    for model, matrix in [("word2vec", m_w2v), ("mpnet", m_mp)]:
        for t in targets:
            table, sims, order = rank_table(matrix[index[t]], matrix, vocab)
            rankings[model][t] = table
            for r, i in enumerate(order[1:16], start=2):
                neighbors.append({"model": model, "target": t, "rank": r,
                                  "word": vocab[i], "cosine": round(float(sims[i]), 3)})

    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    (OUT / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    (OUT / "lemma_map.json").write_text(json.dumps(lemma_map), encoding="utf-8")
    for model, table in rankings.items():
        with open(OUT / f"rankings_{model}.json", "w", encoding="utf-8") as f:
            json.dump(table, f)
    (OUT / "targets.json").write_text(json.dumps(TARGETS, indent=2), encoding="utf-8")

    nb = pd.DataFrame(neighbors)
    nb.to_csv(RESULTS / "target_neighbors.csv", index=False)

    # Snabb överblick: närmaste grannar sida vid sida
    for t in targets:
        w = nb[(nb.target == t) & (nb.model == "word2vec")].word.head(10).tolist()
        m = nb[(nb.target == t) & (nb.model == "mpnet")].word.head(10).tolist()
        print(f"\n{t}\n  word2vec: {', '.join(w)}\n  mpnet:    {', '.join(m)}")

    # Hur lika är modellernas rankningar för samma målord?
    from scipy.stats import spearmanr
    print("\nÖverensstämmelse mellan modellernas rankningar (Spearman över hela ordlistan):")
    for t in targets:
        a = [rankings["word2vec"][t][w] for w in vocab]
        b = [rankings["mpnet"][t][w] for w in vocab]
        print(f"  {t:10s} {spearmanr(a, b)[0]:.2f}")

    print(f"\nKlart. Filer i {OUT} och {RESULTS / 'target_neighbors.csv'}")


if __name__ == "__main__":
    main()
