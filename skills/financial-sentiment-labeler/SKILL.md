---
name: financial-sentiment-labeler
description: Label the sentiment of single financial news sentences (positive / neutral / negative, investor's view of stock-price impact) with a confidence and a one-line reason, save them as a CSV, check the file, and score it against human labels if a key is supplied.
---

# Financial sentiment labeler

## Scope
- **User:** a finance student or analyst who needs sentiment labels for financial news sentences and wants to know how accurate they are.
- **Task:** read ONE English sentence of financial news at a time and decide whether, from an investor's point of view, it could push the stock price of the company involved up (positive), down (negative), or neither (neutral).
- **"Signal" means a sentiment label, not a buy/sell recommendation.**
- Tested on formal English financial news (Financial PhraseBank). Tweets, headlines in other styles and other languages are untested.

## Inputs
- A CSV with columns `id,sentence` (one sentence per row, `id` an integer). Example: `examples/new_case/input.csv` in the project repository.
- An output folder, chosen by the user. Use a NEW folder for every run.
- Optional, for scoring only: a key CSV with columns `id,label`. **Never open, read or list a key file while labelling.** Only the scoring step in "Checks" may use it, after all labels are saved.

## Outputs
- `<output folder>/predictions.csv` with columns `id,label,confidence,reason`
  - `label`: exactly `positive`, `neutral` or `negative`
  - `confidence`: a number from 0 to 1
  - `reason`: one short sentence
- If a key is supplied: the score report printed by `scripts/score.py` and `<output folder>/mistakes.csv`.

## Labelling rules (apply to every sentence)
The full prompt, with its 4 worked examples, is in `prompt.md` next to this file. In short:
1. Use ONLY what the sentence says. No outside knowledge about the company, the market, or what happened later.
2. positive = the news is likely to push the stock price up; negative = likely to push it down; neutral = no good or bad news for the company (routine facts, descriptions, figures with no change or comparison).
3. Judge the effect on the stock price, not whether the tone sounds cheerful or gloomy.
4. Good or bad news does not need numbers. Clearly favourable events (a new deal or order, a product launch, financing secured, an acquisition offer, management satisfied with results, growth or optimism) are positive. Clearly unfavourable events (losses, layoffs, disruptions, lawsuits, closures) are negative.
5. Choose neutral only when the sentence carries no clear good or bad news. Do not choose neutral just because figures are missing.

## Procedure
1. Show the user the input file path, the number of rows, and the output folder. Ask for approval before labelling.
2. Read the input CSV. Stop with an explanation if the columns `id` and `sentence` are missing, an id is repeated, or a sentence is empty. Do not invent or drop rows silently.
3. Label each sentence **on its own** with the rules above. Read and judge every sentence yourself: do NOT write code, keyword rules or any automatic method to choose labels. Code may be used only to read and write files.
4. Write `predictions.csv` in the output folder (one row per input id, same ids).
5. Run the checks below and report their output to the user.

**Large files (hundreds of sentences or more):** labelling many sentences in one conversation lets earlier sentences influence later ones. Use the batch script instead, which sends one sentence per WorkSwarm request (needs the `jiuwenswarm` command and WorkSwarm running):
```
python scripts/run_agent.py --input INPUT.csv --out OUTPUT_FOLDER/predictions.csv --prompt prompt.md
```
It saves after every sentence and can be rerun to continue or retry failed rows.

## Checks
Run from this skill's folder (paths relative to it):
1. **Format check (always):**
   ```
   python scripts/check_predictions.py --input INPUT.csv --pred OUTPUT_FOLDER/predictions.csv
   ```
   Must print `PASS`. It verifies every input id has exactly one row, labels are valid, confidences are numbers in [0, 1] and reasons are not empty.
2. **Accuracy (only if a key is supplied, after step 1 passes):**
   ```
   python scripts/score.py --pred OUTPUT_FOLDER/predictions.csv --key KEY.csv --input INPUT.csv --mistakes OUTPUT_FOLDER/mistakes.csv
   ```
   Reports macro-F1 (main score), accuracy, Cohen's kappa and a row-normalised confusion matrix. Missing or invalid labels count as wrong.

## Failure handling
- Missing columns, duplicate ids, empty sentences: stop and tell the user which rows.
- A sentence you cannot judge: still give one of the three labels, with low confidence and the reason.
- Format check fails: fix only the rows it names, rerun the check, and report what was changed.
- Model/API errors in batch mode (e.g. quota exceeded): failed rows are saved as `FAILED`; rerun the same command after fixing the cause.

## Dependencies
- WorkSwarm / JiuwenSwarm (https://github.com/openJiuwen-ai/jiuwenswarm) with an OpenAI-compatible model configured (tested with `deepseek-v4-flash-0731`).
- Python 3.11+ with `pandas` and `scikit-learn` (for `score.py`). `check_predictions.py` and `run_agent.py` use only the standard library.

## Limitations
- Labels measure sentiment agreement with human annotators, not trading value.
- The model may have seen the public Financial PhraseBank data in training.
- Results on formal English news do not show performance on tweets or other languages.
