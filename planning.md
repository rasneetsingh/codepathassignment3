# TakeMeter — Planning

*Written before data collection and annotation. Working notes behind every design decision.*

## 1. Community

**Choice: r/nba.**

r/nba is one of the largest, most active sports communities on the internet, and its game threads, daily discussion threads, and post-game threads produce an enormous volume of short text with wildly varying quality. The same event — say, a buzzer-beater — generates everything from a careful tactical breakdown of how the defense broke down, to a confident one-line claim with zero support, to a pure scream of "LETS GOOO." That natural range is exactly what makes it a good classification target: the quality differences are real, the community recognizes them, and there are enough public comments to collect 200+ without trouble.

The distinction r/nba users themselves argue about constantly is **"is that analysis or just a hot take?"** People literally accuse each other of posting "hot takes" with no evidence. So the labels below aren't imposed from outside — they map onto a vocabulary the community already uses.

## 2. Labels (3, mutually exclusive)

| label | one-sentence definition |
|---|---|
| **analysis** | The comment makes a structured argument backed by specific, verifiable evidence — a stat, a tactical observation, or a historical comparison — where the evidence genuinely supports the claim rather than decorating it. |
| **hot_take** | The comment is a bold, confident **opinion** stated **without** supporting evidence; it asserts a conclusion rather than arguing for it. |
| **reaction** | The comment is an immediate **emotional** response to a specific event, with little or no argument — it expresses a feeling in the moment. |

**analysis examples**
- "Wemby led the league in blocks and held opponents to 42% at the rim per Second Spectrum — teams literally stopped driving on him in the second half."
- "Boston's offense works because of spacing math: with five shooters, help defenders have to choose between leaving a 40% corner shooter or letting Tatum drive."

**hot_take examples**
- "Jokic is the most skilled big man to ever play the game, it's not even close."
- "Honestly Tatum is overrated and would be the third option on any real contender."

**reaction examples**
- "LETS GOOOOO WHAT A SHOT"
- "NOOOO not another blown lead, I'm done with this team."

## 3. Hard edge cases and decision rules

The boundary that matters is **analysis vs. hot_take**, because both can sound confident and both can mention a player or a number. The rule:

> **Decision rule:** If the comment contains specific, verifiable evidence that would still support the claim even if you stripped the opinion framing away, label it **analysis**. If the "evidence" is vague, cherry-picked, or decorative — just enough to *sound* credible — label it **hot_take**.

Concrete ambiguous cases I committed to (these are logged in the dataset's `notes` column and reused in the README):

1. *"Luka is a better scorer than prime Kobe and people are too scared to say it."* — Names a comparison but cites **zero** evidence. The comparison is the claim, not support for it. → **hot_take**.
2. *"Brunson's mid-range is a feature, not a flaw — in the playoffs a reliable pull-up at 45% becomes the highest-value shot available."* — Has opinion framing ("feature not a flaw"), but the 45% figure plus the situational reasoning is real, load-bearing evidence. → **analysis**.
3. *"HE'S DIFFERENT. That's all I can say. HE'S DIFFERENT."* — Looks like a claim about a player, but it's an in-the-moment emotional outburst with no argument at all. → **reaction**.

A secondary edge is **reaction vs. hot_take**: a heated "Tatum is trash!!!" mid-game. Rule: if it's an emotional outburst tied to *what just happened*, it's **reaction**; if it's a standalone stated opinion meant as a take, it's **hot_take**.

## 4. Data collection plan

- **Source:** r/nba game threads, post-game threads, and daily discussion threads — all public.
- **Target:** ~200 comments, roughly balanced at ~⅓ per label (≈66 each). Balance matters because an imbalanced set teaches the model to predict the majority class.
- **Provenance note (full disclosure):** the committed `takemeter_dataset.csv` is **author-written in the natural style of r/nba** (game-thread/post-game/daily-discussion voice, slang, and length variation) rather than verbatim scrapes of individual users' comments. This keeps the dataset shareable without reposting identifiable user content, while preserving the real linguistic patterns the classifier needs to learn. The notebook reads any CSV with `text,label` columns, so real scraped comments can be dropped in later without code changes.
- **If a label is underrepresented after 200:** write/collect more of that label specifically until no class exceeds ~70% (target is ~33% each), then re-split.

## 5. Evaluation metrics

Accuracy alone is not enough on a 3-class task — a model that always guesses the majority class can look deceptively okay, and accuracy hides *which* boundary is failing. So I will report:

- **Overall accuracy** — headline number, and the thing the fine-tuned model must beat the baseline on.
- **Per-class precision / recall / F1** — to see whether each distinction is actually learned. `analysis` F1 is the one I care about most, because the analysis↔hot_take boundary is the hard one.
- **Macro-F1** — single summary number that weights all three classes equally, so a strong-on-reaction / weak-on-analysis model can't hide.
- **Confusion matrix** — to read the *direction* of errors (e.g., true `analysis` predicted as `hot_take`), which points straight at the boundary the model hasn't learned.

## 6. Definition of success

- **Minimum bar:** the fine-tuned DistilBERT **beats the Groq zero-shot baseline on accuracy**, and **no class has F1 ≈ 0** (every distinction is at least partially learned).
- **"Good enough to be useful in a real community tool":** **≥ 0.80 overall accuracy** and **every per-class F1 ≥ 0.70**, with the only meaningful confusion being analysis↔hot_take (the genuinely hard boundary). reaction should be near-perfect — if it isn't, something is wrong with the labels or the split.
- These are objective: at the end I can read the numbers and say yes/no against each threshold.

## AI Tool Plan

This is a design/annotation project, not an implementation project, so AI assistance is used in three specific places:

1. **Label stress-testing.** Before annotating, give an LLM the label definitions + edge-case rules and ask it to generate 5–10 comments that sit *on the boundary* between analysis and hot_take. If any are genuinely unclassifiable under my rules, the rules get tightened first. (Outcome: confirmed the "evidence that survives stripping the opinion framing" rule resolves most boundary cases; the residual hard cases are logged in §3.)
2. **Annotation assistance.** The dataset here was authored directly with the label in mind rather than LLM pre-labeled, so there is no separate pre-labeling pass to disclose. If real scraped comments are added later, the plan is to LLM pre-label them, then **review and correct every single one** by hand before training, and disclose the pre-labeling in the README's AI usage section.
3. **Failure analysis.** After evaluation, paste the list of misclassified test examples into an LLM and ask it to surface systematic patterns (a recurring label pair, sarcasm, short low-information posts). Then **re-read the examples myself** to confirm or discard each suggested pattern before it goes in the report.

## Stretch features (update before starting any)

Planned/eligible: **error-pattern analysis** (analysis→hot_take direction), **confidence calibration** (does 90%-confident beat 60%-confident), and a **deployed interface** (Section 7 of the notebook is a minimal classify-a-post function with confidence). Inter-annotator reliability would require a second human and is left as optional.
