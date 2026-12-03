# A Contexto-Inspired Word Game: Comparing Models of Word Relatedness

TNM108-projekt (grupp om 3). Presentation: 8 december 2026.

## Forskningsfrågor
- **RQ1:** How closely do different word-embedding models align with human judgments of word relatedness?
- **RQ2:** How does the choice of embedding model affect the difficulty of a Contexto-inspired guessing game?

## Modeller
- **Word2Vec** Google News 300 (`gensim`, `word2vec-google-news-300`, ca 1,6 GB, laddas ner automatiskt första gången)
- **all-mpnet-base-v2** (`sentence-transformers`, ca 400 MB, laddas ner automatiskt första gången)

---

## Kom igång (första gången)

Kräver [Anaconda](https://www.anaconda.com/download) eller Miniconda, och git.

**1. Klona repot**
```
git clone https://github.com/ericoo12/Contexto.git
cd Contexto
```

**2. Skapa Python-miljön** (Python 3.12, nyare versioner saknar färdiga paket för gensim/PyTorch)
```
conda create -n contexto python=3.12 -y
conda activate contexto
pip install -r requirements.txt
```
Installationen tar några minuter (mest PyTorch).

**3. VS Code**
- Installera tilläggen **Python** och **Jupyter** (Microsoft).
- Öppna repomappen med *File → Open Folder*.
- Ctrl+Shift+P → *Python: Select Interpreter* → välj **contexto**. Samma val gäller som kernel i notebooks.

**4. Ladda ner Word2Vec** (behövs bara för RQ1-notebooken och `build_rankings.py`, inte för att spela)
```
python -c "import gensim.downloader as api; api.load('word2vec-google-news-300')"
```
Hamnar i `C:\Users\<du>\gensim-data`, utanför repot. Ska vara ca 1,7 GB när den är klar.

> Om `conda` eller `activate` inte känns igen i VS Codes terminal: öppna *Anaconda Prompt* i stället, eller kör `conda init powershell` och starta om VS Code.

---

## Köra

Alla kommandon körs från repots rotmapp med miljön aktiv (`conda activate contexto`).

| Vad | Kommando | Behöver modellerna? |
|---|---|---|
| RQ1-analys | Öppna `notebooks/rq1_wordsim.ipynb` och kör alla celler | Ja |
| Bygga ordlista + rankningar | `python game/build_rankings.py` | Ja (tar några minuter) |
| Spela | `streamlit run game/app.py` | Nej, läser färdiga filer i `data/processed/` |

Rankningsfilerna i `data/processed/` ligger i repot, så **spelet går att köra direkt efter steg 2** utan att ladda ner modellerna. Kör bara om `build_rankings.py` om ni ändrar målord eller ordlista, och pusha då de nya filerna.

### Byta målord
Ändra `TARGETS` högst upp i `game/build_rankings.py` och kör skriptet igen. Kontrollera grannarna som skrivs ut (och i `results/target_neighbors.csv`) innan ni speltestar.

---

## Speltest (RQ2)

Speltestet körs på **en** dator, så att alla resultat hamnar i samma logg.

1. Töm/radera `results/playtest_log.csv` efter era egna testrundor.
2. Starta spelet:
   ```
   streamlit run game/app.py --server.enableCORS false --server.enableXsrfProtection false
   ```
3. Dela med testare på annan dator, i en **andra terminal**:
   ```
   cloudflared tunnel --url http://localhost:8501
   ```
   (installera med `winget install Cloudflare.cloudflared` och starta om VS Code). Skicka `https://….trycloudflare.com`-länken.
   Alternativ: VS Code → fliken *Ports* → forwarda 8501 → högerklick → *Port Visibility → Public*.
4. Låt båda terminalerna och datorn vara igång under hela testet. Be testarna spela klart i ett svep (laddar man om sidan börjar man om).

**Upplägg:** varje spelare spelar 4 ord med ena modellen och 4 med den andra, utan att se modellnamnet. Fyra villkor roterar automatiskt (vilket ordset som går med vilken modell, och vilken modell som kommer först). Starta inte två spelare exakt samtidigt, då kan de få samma villkor.

**Logg:** `results/playtest_log.csv`, en rad per ord: villkor, modell, målord, antal gissningar, löst/ej, bästa rank, svårighet (1–5), alla gissningar. Inga namn sparas.


### Publicera spelet online (Streamlit Community Cloud + Supabase)

Ett alternativ till tunnel: spelet ligger på en fast länk och loggen sparas i Supabase.

**1. Supabase (en gång)**
- Skapa ett projekt på [supabase.com](https://supabase.com).
- *SQL Editor → New query*: klistra in `game/supabase_table.sql` och kör.
- *Project Settings → API*: kopiera **Project URL** och **anon public key**.

**2. Streamlit Community Cloud**
- Logga in på [share.streamlit.io](https://share.streamlit.io) med GitHub → *Create app*.
- Repo `ericoo12/Contexto`, branch `main`, main file path `game/app.py`.
- *Advanced settings*: Python 3.12 och under **Secrets**:
  ```
  [supabase]
  url = "https://<projekt>.supabase.co"
  key = "<anon public key>"
  ```
- Deploy. Molnet använder `game/requirements.txt` (bara streamlit, simplemma, requests), inte PyTorch.

**3. Resultaten**: Supabase → *Table Editor → playtest_log* → *Export to CSV*. Samma kolumner som den lokala loggen.

Utan secrets skriver appen till `results/playtest_log.csv` som vanligt. Lägg aldrig nycklarna i repot (`.streamlit/secrets.toml` är gitignorerad).

---

## Git-rutiner
- `git pull` innan ni börjar jobba, commit + `git push` när ni är klara.
- Jobba helst i olika filer samtidigt; notebooks ger jobbiga merge-konflikter. Rensa gärna outputs (*Clear All Outputs*) innan commit om två personer ändrar samma notebook.
- **Bara den som kör speltestet** committar `results/playtest_log.csv`.
- Modellfiler och `.venv/` ignoreras via `.gitignore`.

---

## Mappstruktur
```
data/raw/         WordSim-353 (originaldata)
data/processed/   Ordlista, lemma-karta, målord, förberäknade rankningar (genereras av build_rankings.py)
notebooks/        rq1_wordsim.ipynb: Spearman mot WordSim-353, bootstrap, exempel
game/             build_rankings.py och app.py (Streamlit-spelet)
results/          Figurer, tabeller, speltestlogg
email_pierangelo.md  Projektbeskrivningen som skickades till examinatorn
```

## Metod i korthet
- **Ordlista:** de 40 000 vanligaste engelska orden (`wordfreq`) som finns i Word2Vec, utan stoppord (NLTK-listan). Böjningar slås ihop till grundform med `simplemma` (kitchens → kitchen); spelet gör samma sak med gissningarna.
- **Rankning:** cosinuslikhet mellan målordets och varje ords vektor, sorterat. Rank 1 = målordet.
- **RQ1:** Spearman-korrelation mellan modellens cosinuslikhet och mänskliga bedömningar, 95 %-CI med bootstrap (2000 omsamplingar).

## Status
| Steg | Status |
|---|---|
| Mejl till Pierangelo | ✅ skickat 1 dec |
| RQ1-notebook | ✅ körd (Word2Vec ρ = 0,69, mpnet ρ = 0,74) |
| Ordlista + rankningar | ✅ (kör om efter ordlistefixen 2 dec) |
| Spelet | ✅ |
| Speltest | ⬜ 5–6 dec |
| Rapport + presentation | ⬜ 7 dec |

## Data
WordSim-353 (Finkelstein et al., 2002): 353 ordpar med medelvärde av mänskliga bedömningar (0–10). Filen `data/raw/wordsim353.tsv` kommer från gensims testdata.
