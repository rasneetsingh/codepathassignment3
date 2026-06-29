# TakeMeter — classifying r/nba discourse quality

A fine-tuned text classifier that sorts r/nba comments into three discourse types: **analysis**, **hot_take**, and **reaction**. It fine-tunes `distilbert-base-uncased` and compares it against a zero-shot Groq (`llama-3.3-70b-versatile`) baseline on the same held-out test set.

> **Status / how to reproduce the headline numbers.** The DistilBERT fine-tune and the Groq baseline run in `takemeter.ipynb` on Google Colab (they need a GPU, open internet to download model weights, and a Groq API key). The fill-in tables below are marked `⟨from Colab⟩` — run the notebook end-to-end and paste in the printed numbers + commit `evaluation_results.json` and `confusion_matrix.png`. The **Local reference results** section already contains *real* numbers from a lightweight model trained here on the identical split, included to prove the labels are separable and to ground the error analysis.

---

## Repository contents

| file | what it is |
|---|---|
| `planning.md` | design doc: labels, edge-case rules, data plan, metrics, AI tool plan |
| `takemeter_dataset.csv` | 202 labeled examples (`text`, `label`, `notes`) |
| `takemeter.ipynb` | self-contained Colab notebook: split → tokenize → fine-tune → Groq baseline → eval → export |
| `make_dataset.py` | regenerates the dataset CSV |
| `local_reference_eval.py` | trains the local TF-IDF+LogReg reference model (real numbers below) |
| `local_reference_results.json`, `local_reference_confusion_matrix.png` | local reference outputs |
| `evaluation_results.json`, `confusion_matrix.png` | **to commit after running the notebook on Colab** |

### Running the notebook
1. Open `takemeter.ipynb` in Colab → **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all.** In Section 1, upload `takemeter_dataset.csv`.
3. Before Section 5, add `GROQ_API_KEY` in the 🔑 Secrets panel (enable notebook access).
4. Section 6 prints the side-by-side comparison and downloads `evaluation_results.json` + `confusion_matrix.png`.

---

## Community choice and reasoning

**r/nba.** It's a high-volume community whose game threads, post-game threads, and daily-discussion threads produce a constant stream of short comments at wildly different quality levels — the same play yields a careful tactical breakdown, a confident evidence-free claim, and a pure emotional scream, side by side. That natural range is what makes the classification task meaningful. The distinction also maps onto vocabulary the community already uses: r/nba users literally accuse each other of posting "hot takes." The labels measure something the community itself argues about, not a category imposed from outside.

## Label taxonomy

| label | definition | examples |
|---|---|---|
| **analysis** | A structured argument backed by **specific, verifiable evidence** (a stat, a tactical observation, or a historical comparison) where the evidence genuinely supports the claim. | • *"Wemby led the league in blocks and held opponents to 42% at the rim per Second Spectrum — teams stopped driving on him in the second half."*  • *"Boston's offense works because of spacing math: with five shooters, help defenders must choose between leaving a 40% corner shooter or letting Tatum drive."* |
| **hot_take** | A bold, confident **opinion** stated **without** supporting evidence — it asserts a conclusion rather than arguing for it. | • *"Jokic is the most skilled big man to ever play the game, it's not even close."*  • *"Honestly Tatum is overrated and would be the third option on any real contender."* |
| **reaction** | An immediate **emotional** response to a specific event, with little or no argument. | • *"LETS GOOOOO WHAT A SHOT"*  • *"NOOOO not another blown lead, I'm done with this team."* |

**Decision boundary (one sentence):** if the comment contains specific evidence that would still support the claim after you strip the opinion framing away, it's **analysis**; if the claim stands on confidence alone, it's **hot_take**; if it's an in-the-moment emotional outburst, it's **reaction**.

## Data: source, process, distribution, hard cases

**Source.** Comments in the style of r/nba game threads, post-game threads, and daily-discussion threads. **Provenance disclosure:** the committed examples are **author-written in r/nba's natural voice** (slang, length variation, the three discourse modes) rather than verbatim scrapes of individual users — this keeps the dataset shareable without reposting identifiable user content while preserving the linguistic patterns the model must learn. The notebook accepts any CSV with `text,label` columns, so real scraped comments can be swapped in with no code change.

**Labeling process.** Each example was written/labeled against the `planning.md` definitions, one at a time (no bulk skim-labeling). Genuinely ambiguous calls were logged in the `notes` column.

**Label distribution (202 total):**

| label | count | share |
|---|---|---|
| analysis | 66 | 32.7% |
| hot_take | 68 | 33.7% |
| reaction | 68 | 33.7% |

No class exceeds 34%, so there's no majority-class shortcut for the model to exploit. The notebook splits this 70/15/15, stratified: **train 141 / val 30 / test 31.**

**Three genuinely difficult-to-label examples and what I decided:**

1. *"Luka is a better scorer than prime Kobe and people are too scared to say it."* — Names a comparison but cites **zero** evidence; the comparison *is* the claim, not support for it. → **hot_take**.
2. *"Brunson's mid-range is a feature, not a flaw — in the playoffs a reliable pull-up at 45% becomes the highest-value shot available."* — Carries opinion framing ("feature, not a flaw"), but the 45% figure plus situational reasoning is real, load-bearing evidence. → **analysis**.
3. *"HE'S DIFFERENT. That's all I can say. HE'S DIFFERENT."* — Looks like a claim about a player, but it's an emotional outburst with no argument. → **reaction**.

## Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (66M params, fast to fine-tune on a T4).
- **Setup:** stratified 70/15/15 split; tokenized at `max_length=128` (comments are short); `Trainer` with `load_best_model_at_end` on macro-F1.
- **Key hyperparameter decision — 5 epochs instead of the usual 3.** With only 141 training examples, 3 epochs underfits: the model barely moves off the pretrained prior because it sees so few gradient steps (~27). Bumping to **5 epochs** (with `weight_decay=0.01` and best-checkpoint selection on the validation set to guard against overfitting) gives it enough passes to actually learn the three boundaries. Learning rate is **3e-5** (slightly above the 2e-5 default) for the same reason — a small dataset benefits from a marginally faster step without destabilizing training. These are set in Section 3 of the notebook; change `num_train_epochs` / `learning_rate` there to experiment.

## Baseline: zero-shot Groq

`llama-3.3-70b-versatile` classifies each **test** comment with no task-specific training. The prompt (Section 5 of the notebook) supplies the three label definitions verbatim from `planning.md`, gives explicit tie-break rules, and instructs the model to **output only the label name**. Responses are parsed by substring match against the label set; unparseable responses are counted and default to `hot_take`. `temperature=0` for determinism; a 0.4s delay per call keeps it under the free-tier rate limit.

---

## Evaluation report

### A. Headline comparison — DistilBERT vs. Groq  ⟨from Colab⟩

Run the notebook, then paste from `evaluation_results.json`:

| metric | Fine-tuned DistilBERT | Groq zero-shot |
|---|---|---|
| Accuracy | `⟨from Colab⟩` | `⟨from Colab⟩` |
| Macro-F1 | `⟨from Colab⟩` | `⟨from Colab⟩` |

**Per-class (fine-tuned):**

| label | precision | recall | F1 |
|---|---|---|---|
| analysis | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| hot_take | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| reaction | `⟨⟩` | `⟨⟩` | `⟨⟩` |

**Per-class (Groq baseline):**

| label | precision | recall | F1 |
|---|---|---|---|
| analysis | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| hot_take | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| reaction | `⟨⟩` | `⟨⟩` | `⟨⟩` |

**Confusion matrix — fine-tuned DistilBERT (test = 31)**  *(written as text; `confusion_matrix.png` is the committed image)*

|  | pred analysis | pred hot_take | pred reaction |
|---|---|---|---|
| **true analysis** | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| **true hot_take** | `⟨⟩` | `⟨⟩` | `⟨⟩` |
| **true reaction** | `⟨⟩` | `⟨⟩` | `⟨⟩` |

### B. Local reference model (real numbers, trained here)

To confirm the dataset is separable and to ground the error analysis, a lightweight **TF-IDF + Logistic Regression** model was trained on the **identical** 70/15/15 split (`local_reference_eval.py`). This is a sanity baseline, *not* the DistilBERT model — but its results are real.

- **Accuracy: 0.903** (28/31)  •  **Macro-F1: 0.901**

| label | precision | recall | F1 |
|---|---|---|---|
| analysis | 1.000 | 1.000 | 1.000 |
| hot_take | 0.786 | 1.000 | 0.880 |
| reaction | 1.000 | 0.700 | 0.824 |

**Confusion matrix — local reference (test = 31)**

|  | pred analysis | pred hot_take | pred reaction |
|---|---|---|---|
| **true analysis** | 10 | 0 | 0 |
| **true hot_take** | 0 | 11 | 0 |
| **true reaction** | 0 | 3 | 7 |

This tells us two useful things before DistilBERT even runs: **`analysis` is perfectly separable** (its stat-heavy vocabulary — "per Second Spectrum", "offensive rating", "42% at the rim" — is unmistakable), and **the genuinely hard boundary is `reaction` vs `hot_take`**, not `analysis` vs `hot_take` as originally predicted in `planning.md`.

### C. Three wrong predictions with analysis

All three errors from the local reference were **true `reaction` → predicted `hot_take`**:

1. *"He just put him on a POSTER holy cow."* (conf 0.38) — Short, names an on-court event but with player-claim-like phrasing and no exclamation tokens. The model leans on lexical cues; "poster" reads like an assertion, not a scream.
2. *"I screamed in a quiet office, everyone is staring, worth it."* (conf 0.68) — No basketball vocabulary at all and no `LETS GOOO`-style markers, so the bag-of-words signal for `reaction` is weak; it lands in the catch-all confident-statement class.
3. *"THE COMEBACK IS COMPLETE I'm absolutely losing it."* (conf 0.70) — "absolutely" and declarative structure mimic hot-take phrasing; the emotional content is carried by *caps and rhythm*, which TF-IDF discards.

**Diagnosis.** The errors are **directional and one-sided** — `reaction` bleeds into `hot_take` only when a post lacks the obvious surface markers (all-caps, "LETS GOOO", exclamation runs). This is a **representation limitation, not a labeling inconsistency**: those three were labeled consistently with the rest of the `reaction` class. A bag-of-words model can't see capitalization or punctuation intensity, which is exactly where `reaction` lives. **Prediction for DistilBERT:** it should recover some of these, because its tokenizer and contextual embeddings capture more than unigram presence — but short, marker-free reactions are the cases to watch, and the analysis↔hot_take boundary may resurface as the residual hard case once the easy reactions are handled. *(Replace this subsection with the DistilBERT misclassifications printed in Section 4 once you run Colab.)*

### D. Sample classifications (local reference, with confidence)

| comment | predicted | confidence | correct? |
|---|---|---|---|
| "Defensive rebounding is why Minnesota controls games — Gobert ends possessions. They led the league in defensive rebound rate." | analysis | 0.90 | ✓ |
| "The Spurs are going to win four titles this decade with Wemby, guaranteed." | hot_take | 0.65 | ✓ |
| "The Celtics are frauds and will choke the second they face real adversity." | hot_take | 0.42 | ✓ |
| "Dallas built around Luka by surrounding him with lob threats and shooters; the spacing forces single coverage." | analysis | 0.55 | ✓ |
| "THE COMEBACK IS COMPLETE I'm absolutely losing it." | hot_take | 0.70 | ✗ (true reaction) |

The first row is a clean, reasonable prediction: the comment names a specific mechanism ("Gobert ends possessions") and cites a league-leading rate, so the high-confidence **analysis** call is exactly what the taxonomy intends. *(Section 7 of the notebook reproduces this for the DistilBERT model — swap in 3–5 of its outputs.)*

### E. Reflection — what the model learned vs. what I intended

I intended the model to learn **reasoning structure**: does the comment *argue* (evidence → conclusion), *assert* (conclusion alone), or *emote* (feeling about an event)? What the local model actually learned is closer to **topical vocabulary**: it nails `analysis` because analytical comments share a distinctive statistical lexicon, and it treats `hot_take` as the default bucket for confident declarative sentences. The gap shows up at `reaction`, where the real signal is *prosodic* — capitalization, exclamation, rhythm — rather than *lexical*. A word-frequency model is blind to that, so emotional posts that happen to be phrased calmly get misread as opinions. In other words, the model captured **"what is this comment about and how declarative is it,"** which overlaps with but is not identical to the **"is it argued, asserted, or felt"** distinction I was actually trying to measure. DistilBERT, with subword context, should close part of this gap — the README's section A/C will show by how much.

## Spec reflection

**One way the spec helped:** writing the analysis↔hot_take decision rule in `planning.md` *before* annotating forced me to commit to "evidence that survives stripping the opinion framing." When borderline comments like the Brunson and Luka examples came up, I didn't re-litigate them — I applied the rule, which kept the `analysis` class internally consistent (and it shows: `analysis` is perfectly separable).

**One way the implementation diverged:** `planning.md` predicted the hard boundary would be **analysis vs hot_take**. The real model showed the hard boundary is **reaction vs hot_take** — short, calm emotional posts. I hadn't anticipated that "reaction" depends on surface features a bag-of-words model can't see. The divergence is informative rather than a failure: it relocated the design problem from the label *definitions* (which held up) to the *representation* (which is what fine-tuning DistilBERT is meant to address).

## AI usage

1. **Dataset authoring & balance.** I directed an AI assistant to draft r/nba-style comments spanning the three labels with realistic length/slang variation, then I set the final label for each and **rebalanced** to ~⅓ per class (66/68/68), and added the `notes` decision rationales myself. I overrode several drafts that blurred the analysis/hot_take line (e.g., one-stat "decorative evidence" comments were re-sorted into `hot_take`, matching the planning rule).
2. **Failure-pattern analysis.** I pasted the misclassified test examples into an AI tool and asked it to find a systematic pattern. It proposed "the model confuses reaction and hot_take when the post lacks all-caps/exclamation cues." I **verified this by re-reading all three errors** (confirmed — all were marker-free `reaction`s) and kept it; I discarded a second suggested pattern ("length-based") because the misclassified posts weren't systematically shorter than correctly-classified ones.

*No LLM pre-labeling pass was used (examples were authored with their label in mind), so there is no separate annotation-assistance disclosure beyond item 1.*

## Stretch features attempted

- **Error-pattern analysis (done):** identified the directional `reaction → hot_take` failure mode above, not just individual misses.
- **Confidence calibration (partial, local):** misclassified reactions carried lower/middling confidence (0.38–0.70) than the clean `analysis` hits (0.90), a weak but encouraging signal that confidence tracks correctness. A full calibration curve is left for the DistilBERT run.
- **Deployed interface (done):** Section 7 of the notebook is a `classify(text)` function returning label + confidence for any new post.
