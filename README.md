# LLM Sentiment Signaler for Financial News

An AI agent built in **WorkSwarm** ([openJiuwen / JiuwenSwarm](https://github.com/openJiuwen-ai/jiuwenswarm)) that reads one sentence of financial news and returns a sentiment label (**positive / neutral / negative**), a confidence score and a one-line reason. The agent is driven by a prompt only; there is no model training. Its labels are evaluated against human labels and compared with FinBERT.

"Signal" means a sentiment label from an investor's point of view, **not** a buy or sell recommendation.

Final project for *Finance with AI Agents* (HKUST IEDA 4000H).

## User, task and scope
- **User:** a finance student or analyst who needs sentiment labels for financial news sentences and wants to know how reliable they are.
- **Task:** label each sentence by its likely effect on the stock price of the company involved, using only the sentence.
- **Why it is useful:** labelling news by hand is slow and repetitive. Trained models such as FinBERT only cover the kind of text they were trained on. A prompt-driven agent can be changed by editing a text file, and its reasons can be read and checked.
- **Tested scope:** formal English financial news (Financial PhraseBank). Tweets and other languages are **not** tested.

## Results (held-out test set, 3,303 sentences, run once)

| Labeler | Macro-F1 (main) | Accuracy | Cohen's kappa | Mistakes |
|---|---|---|---|---|
| **WorkSwarm agent** (deepseek-v4-flash-0731, prompt v2) | 0.905 | 0.914 | 0.844 | 285 |
| FinBERT (ProsusAI/finbert) | 0.935 | 0.946 | 0.902 | 178 |

- The human labels from the dataset are the answer key.
- **FinBERT has a home advantage:** it was fine-tuned on Financial PhraseBank, so it has probably seen many of these test sentences. The agent only got a written definition and 4 examples.
- The agent confused positive and negative only **3** times (FinBERT: 19). Most of its mistakes (228 of 285) are neutral sentences labelled positive or negative.
- **Dev set (146 scored sentences, used for tuning):** prompt v1 macro-F1 0.913, prompt v2 0.958. The prompt was then frozen before the test run. Dev scores are optimistic because the prompt was tuned on them.
- **Independent check:** `scripts/independent_check.py` recomputes every score from hand-counted confusion matrices with the textbook formulas and compares them with scikit-learn. Both give identical results for both labelers.

## Requirements
- **WorkSwarm / JiuwenSwarm** with an OpenAI-compatible model configured. Tested: `jiuwenswarm` 0.2.3 from pip (Windows, Python 3.11.3) talking to the WorkSwarm desktop app, model `deepseek-v4-flash-0731` through the TokenDance gateway (`https://tokendance.space/gateway/v1`).
- **Python 3.11+**: `pip install -r requirements.txt`
- **FinBERT comparison only:** `pip install torch transformers` (CPU is enough; about 5-15 minutes for 3,303 sentences).

## Data
- **Financial PhraseBank v1.0** (Malo et al., 2014), licence **CC BY-NC-SA 3.0** (non-commercial, share-alike, credit required). 4,840 sentences labelled by 16 annotators with finance backgrounds.
- Used: `Sentences_75Agree` (3,453 sentences where at least 75% of annotators agreed). Stratified split, seed 42: **150 dev** sentences for prompt tuning, **3,303 test** sentences run once after the prompt was frozen. No overlap.
- `data/dev_input.csv`, `data/test_input.csv`: `id,sentence`. **No labels.** `id` = line number in `Sentences_75Agree.txt`.
- `data/dev_example_ids.csv`: the 4 dev sentences used as examples in the prompt; they are excluded when scoring dev.
- **Answer keys are not in this repository**, so the agent cannot see them. Rebuild them from the original file with `scripts/make_keys.py` and keep them outside the project folder (e.g. `../keys/`).

## How to start

**1. Label sentences with the agent** (WorkSwarm running, `jiuwenswarm` command available; one WorkSwarm request per sentence, saves after each one, rerun to continue or retry failures):
```
python run_agent.py --input data/test_input.csv --out test_pred.csv --prompt prompt_v2.md
```
Add `--limit 3` for a quick try.

**2. Score against the human labels:**
```
python score.py --pred test_pred.csv --key ../keys/test_key.csv --input data/test_input.csv --mistakes agent_test_mistakes.csv
```
(For dev, add `--exclude data/dev_example_ids.csv`.)

**3. Independent check of the scores:**
```
python scripts/independent_check.py --pred test_pred.csv --key ../keys/test_key.csv
```

**4. FinBERT comparison:**
```
python run_finbert.py --input data/test_input.csv --out finbert_test_pred.csv
python score.py --pred finbert_test_pred.csv --key ../keys/test_key.csv --input data/test_input.csv --mistakes finbert_test_mistakes.csv
```

## Reusable contribution: WorkSwarm Skill
`skills/financial-sentiment-labeler/` is a regular WorkSwarm Skill (`SKILL.md` at its root) that packages the tested procedure:
- the frozen labelling rules and examples (`prompt.md`, same as `prompt_v2.md`),
- `scripts/check_predictions.py`: format check (every id once, valid labels, confidence in [0, 1], non-empty reasons),
- `scripts/score.py`: accuracy check against a key, if supplied,
- `scripts/run_agent.py`: batch mode, one WorkSwarm request per sentence, for large files.

**To use it:** zip the `skills/financial-sentiment-labeler` folder, upload the zip in WorkSwarm (**Skills → Create → Upload Skill**), check it is enabled, open a new conversation, and ask it to label a CSV of `id,sentence` into a new output folder. `examples/new_case/input.csv` is a small example: 20 sentences from PhraseBank's `Sentences_50Agree.txt` that are **not** in the 75%-agreement set used above (so never seen in dev or test; lower annotator agreement, harder). Its key can be rebuilt with `scripts/make_keys.py --phrasebank Sentences_50Agree.txt`.

**Fresh-run record:** see `outputs/fresh_run/` and the section below.

## Fresh run of the Skill on a new case
Self-reproduction by the author (not a classmate), 15 December 2026, in a clean WorkSwarm conversation:

1. Zipped `skills/financial-sentiment-labeler/` and imported it with WorkSwarm **Skills → Create → Upload Skill** (the uploader accepts a `.zip` with `SKILL.md` inside). It appeared under *Added Skills*, enabled.
2. New conversation, Agent mode, model `deepseek-v4-flash-0731`, with approval required for each tool call. Prompt:
   > Use the financial-sentiment-labeler skill. First list the skill files you loaded. Input: `<project>\examples\new_case\input.csv`. Output folder: `<project>\outputs\fresh_run`. Show me a short plan first. After I approve, label all 20 sentences following the skill, save predictions.csv, and run the skill's format check.
3. The agent validated the input, wrote all 20 labels directly with its file-writing tool (no code used to choose labels), and ran `check_predictions.py` from the installed Skill folder: **PASS**. The approval prompts confirm it read only the input file and never the key. Tokens for the conversation: 74,143.
4. Scored by the author outside WorkSwarm (the agent never saw the key):

| Case | Sentences | Macro-F1 | Accuracy | Kappa |
|---|---|---|---|---|
| New case (Skill, fresh chat) | 20 | 0.752 | 0.750 | 0.624 |

All 6 negative sentences were right; 5 mistakes were between neutral and positive/negative. These sentences had only 50-74% annotator agreement, so they are harder than the test set; 20 sentences show that the Skill works end to end, not a precise accuracy. Outputs: `outputs/fresh_run/predictions.csv`, `mistakes.csv`, `score_report.txt`. `scripts/independent_check.py` reproduces the same scores.

## Extension: multi-agent signaler (exploratory, `multi-agent` branch)
Three labeler agents answer each sentence independently, each in its own WorkSwarm session, using the frozen v2 rules from different angles: **numbers** (figures and their change), **events** (deals, launches, layoffs, lawsuits) and **skeptic** (guards against reading plain descriptions as news). If all three agree, that label is final; otherwise a **judge** agent sees the sentence and the three answers with reasons and decides. Prompts: `prompts/multi/`. The prompts were frozen as first written; no tuning round.

```
python run_multi_agent.py --input data/dev_input.csv --out dev_pred_multi.csv
python analyze_multi.py --multi dev_pred_multi.csv --single dev_pred_v2.csv --key ../keys/dev_key.csv --exclude data/dev_example_ids.csv
```

**Dev result (146 sentences):**

| Labeler | Macro-F1 | Accuracy | Kappa |
|---|---|---|---|
| Single agent (prompt v2) | 0.958 | 0.966 | 0.936 |
| Labeler: numbers | 0.929 | 0.938 | 0.884 |
| Labeler: events | 0.934 | 0.938 | 0.885 |
| Labeler: skeptic | 0.919 | 0.925 | 0.854 |
| Majority vote (no judge) | 0.945 | 0.952 | 0.909 |
| Multi-agent (3 + judge) | 0.941 | 0.952 | 0.910 |

- The three agreed on 134 of 146 sentences (92%), and were right on 96% of those. The judge decided 12 and was right on 10; it overruled the majority twice and did no better than a plain majority vote.
- About 3 WorkSwarm calls per sentence instead of 1; the dev run took about 3 hours instead of about 30 minutes.
- **Caveats:** dev favours the single agent (its prompt was tuned on these sentences); the gap is 3 sentences (8 mistakes vs 5), not conclusive; not run on the test set for lack of time. `data/test_sample300_input.csv` and `data/test_sample150_input.csv` are prepared stratified random test samples (seed 2026) for a future held-out comparison.
- **Conclusion:** on this formal news data, the extra agents added cost without a measurable gain.

## Files
| File | What it is |
|---|---|
| `prompt.md` / `prompt_v2.md` | Prompt v1 (first version) and v2 (final, frozen) |
| `run_agent.py` | Sends each sentence to WorkSwarm, saves `id,label,confidence,reason` |
| `score.py` | Macro-F1, accuracy, Cohen's kappa, confusion matrix; saves mistakes |
| `run_finbert.py` | Labels the same sentences with FinBERT |
| `scripts/independent_check.py` | Second, separate calculation of the scores |
| `scripts/make_keys.py` | Rebuilds answer keys from the PhraseBank file |
| `dev_pred.csv`, `dev_pred_v2.csv` | Agent labels on dev with prompt v1 and v2 |
| `test_pred.csv` | Agent labels on the test set (final result) |
| `finbert_test_pred.csv` | FinBERT labels on the test set |
| `*mistakes*.csv` | Wrongly labelled sentences with human label, labeler label and reason |
| `*_raw.jsonl` | Raw WorkSwarm replies for every request (execution evidence) |
| `run_multi_agent.py` | Multi-agent runner: 3 labelers + judge (branch `multi-agent`) |
| `analyze_multi.py` | Compares multi-agent, each labeler, majority vote and the single agent |
| `prompts/multi/` | Labeler (numbers, events, skeptic) and judge prompts |
| `dev_pred_multi.csv` | Multi-agent labels on dev, with each labeler's label and whether the judge was used |
| `skills/financial-sentiment-labeler/` | The reusable Skill |
| `examples/new_case/input.csv` | New case for the fresh run |

## How the prompt was tuned
- **v1:** investor's-view definition, "use only the sentence", "if unsure choose neutral", 4 examples from dev, strict JSON output.
- **Dev v1 errors:** 8 of 11 mistakes were positive sentences called neutral because "no concrete figures" were given.
- **v2:** good or bad news does not need numbers; neutral only when there is no clear good or bad news; "company mentioned" changed to "company (or companies) involved".
- Then frozen. The test set was run once with v2 and never used for tuning.

## Execution notes
- About 10-13 seconds per sentence through WorkSwarm. The test run took roughly 10 hours.
- The course API key reached its quota at 3,085 of 3,303 test sentences. The remaining 218 were labelled with a personal key for the **same model and the same gateway**; the script resumed and retried only the failed rows. Final run: 0 broken replies.

## Limitations
- **Data exposure:** the agent's model (and FinBERT, more directly) may have seen this public dataset in training.
- **Labels, not trading:** the evaluation measures agreement with human sentiment labels, not trading value or profit.
- **Scope:** only formal English financial news was tested; the claim that an LLM agent is more flexible across tweets and languages is a hypothesis, not shown here.
- **Tuning:** dev scores are optimistic; the test score is the honest result.
- **No significance test:** the 3-point gap to FinBERT is reported as a difference, not tested statistically.
- **Grouping in Skill chat mode:** in a chat, sentences are labelled within one conversation, so earlier ones may influence later ones; the batch script avoids this with one request per sentence.

## Credits, AI assistance and licence
- **Data:** Malo, P., Sinha, A., Korhonen, P., Wallenius, J. and Takala, P. (2014). "Good debt or bad debt: Detecting semantic orientations in economic texts." *Journal of the Association for Information Science and Technology*. Financial PhraseBank v1.0, CC BY-NC-SA 3.0. The sentence files in `data/` and `examples/` are shared under the same licence.
- **FinBERT:** ProsusAI/finbert (Araci, 2019), via Hugging Face `transformers`.
- **Platform:** WorkSwarm / JiuwenSwarm by openJiuwen: https://github.com/openJiuwen-ai/jiuwenswarm
- **AI assistance:** Claude (Anthropic) helped draft the prompt, write the Python scripts, the Skill and this README, and interpret the results. All runs were executed and checked by the author; the scores come from the saved output files and scripts in this repository.
- **Code licence:** MIT (see `LICENSE`).
