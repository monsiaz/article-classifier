# article-classifier

A Python script from 2025 that labels French news headlines as relevant or not to a named company, with a local Llama 3.1 model run through Ollama and a few-shot prompt.

## Input and output

- `examples/sample_test_relevance.csv`: hand-labelled headlines. Columns `Title`, `Société`, `Pertinent` (`Oui` or `Non`), `Commentaire` (the reason for the label).
- `examples/articles_to_classify.csv`: headlines to label. Columns `Title`, `Société`, `Pertinent`.

The script rewrites `articles_to_classify.csv` in place: it replaces the `Pertinent` column of each row with `Oui` or `Non`.

## Stack and requirements

- Python 3.9 or later, `pandas`
- [Ollama](https://ollama.com) installed, with the `llama3.1` model pulled

No API key. The model runs on your machine.

## Run

```bash
pip install -r requirements.txt
ollama pull llama3.1
python src/classify_articles.py
```

The file paths, the model name and the number of examples per label (8 `Oui`, 8 `Non`) are constants at the top of `src/classify_articles.py`.

## Result

For each headline the script draws 8 `Oui` and 8 `Non` examples at random from the labelled file, shuffles them into a French prompt, pipes it to `ollama run llama3.1` and reads the answer. "Relevant" means the article covers the company's strategy, finances, staff and unions, mergers and acquisitions, competitors or board. Promotions, commercial offers, local news and sport count as not relevant.

Two labelled rows from `examples/sample_test_relevance.csv`:

```csv
"Cegid met la main sur l'éditeur allemand sevdesk","CEGID","Oui","Pertinent : acquisition directe par Cegid"
"Vaucluse. Intervention du Raid dans le centre-ville d'Orange : un homme retranché","Orange","Non","Concerne la localité (Ville) Orange et pas la marque / société Orange"
```

Console output, one line per headline:

```
[DEBUG] idx=0, Titre='PS5 Slim : Cdiscount propose la console en super promotion e...' => Non
```

The repository holds no accuracy measurement.

## Limits

- The prompt and the relevance criteria are in French and hard-coded.
- The script starts one `ollama run` process per headline and waits for it, so a long file takes a long time.
- Any answer containing "oui" counts as `Oui`. Anything else, including an Ollama error, counts as `Non`.
- 4 of the 151 rows in the labelled sample have shifted columns. The script skips them because their label is neither `Oui` nor `Non`.

## Licence

MIT, see `LICENSE`.
