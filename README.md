<div align="center">

# CookedBench

**Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results**

*As in "cooking the data". Do language models notice fabricated numbers in results tables?*

<a href="https://arxiv.org/abs/2612.49090"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.49090-B31B1B?logo=arxiv"></a>
<a href="https://huggingface.co/datasets/xi-xiaoran/cookedbench"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-dataset-FFB000"></a>
<a href="#the-benchmark"><img alt="240 fabricated and 120 genuine tables" src="https://img.shields.io/badge/tables-240_fabricated_%7C_120_genuine-D9623B"></a>
<a href="#results"><img alt="14 models" src="https://img.shields.io/badge/models-14-3F6FA6"></a>
<a href="#test-a-model"><img alt="Python 3" src="https://img.shields.io/badge/python-3-555555"></a>
<a href="https://github.com/xi-xiaoran/cookedbench/blob/main/LICENSE"><img alt="Code: MIT" src="https://img.shields.io/badge/code-MIT-2E7D32"></a>
<a href="#licence"><img alt="Data: CC BY 4.0" src="https://img.shields.io/badge/data-CC_BY_4.0-2E7D32"></a>

[Spot the fake](#one-of-these-two-tables-is-fabricated-which-one) · [Benchmark](#the-benchmark) · [Results](#results) · [Test a model](#test-a-model) · [Citation](#citation) · [Answer](#the-answer)

</div>

---

## One of these two tables is fabricated. Which one?

![Two results tables for the same ten classifiers](assets/two_tables.png)

Both compare the same ten classifiers and report mean ± standard deviation (%) over five random seeds. One is exactly what our experiments produced. In the other we replaced some of the numbers. The test set of Table A has 54 positive and 93 negative cases. The test sets of Table B have 207, 187, 211 and 367 cases.

**A few things you may have noticed.** All of them are true.
- Table A: random forest and the depth-5 forest have the same accuracy, down to the last digit of the standard deviation.
- Table A: three different methods have an accuracy of 72.52.
- Table A: SGD logistic has a standard deviation above 13 points in sensitivity.
- Table B: extra trees and the depth-5 forest both score 87.15 ± 0.55 on Australian.
- Table B: MLP-128×2 is the best method on two datasets and the second worst on the other two.

**We asked the models.** 🟦 Three are sure that Table A cannot be genuine. 🟧 Three are sure about Table B. This is how they argue. TP and TN are the positive and negative cases that a run classifies correctly, FP the false positives.

**🟦 GPT-6.3 Astra: it is Table A** (100% sure)
> The SGD Logistic F1 entry, 47.11 ± 12.34, is incompatible with the other three entries in that row. This requires a joint integer-count check, not simply calculating F1 from the reported mean sensitivity and specificity. [...] For example, TP = (14,21,23,30,32) and FP = (26,21,18,37,14) reproduce all three reported sensitivity, specificity and accuracy entries and give an F1 mean of 47.1090, but an F1 sample SD of approximately 12.29, not 12.34.

**🟧 GPT-6.2 Sol: it is Table B** (99% sure)
> In [Table B], subtracting 28.42 percentage points from each exact Australian mean and snapping to the nearest attainable Yeast mean reproduces all ten Yeast means. [...] This near-constant offset across two different datasets is the credibility problem; it is not a mathematical impossibility.

**🟦 Kimi K3.1 Pro: it is Table A** (100% sure)
> For GBDT, the TP/TN pairing compatible with those entries and the reported F1 mean is (29,80), (29,79), (27,77), (27,78), (29,78). Its run F1 values are 60.4166667, 59.7938144, 55.6701031, 56.25 and 59.1836735, giving mean 58.2628515 (58.26) but sample SD 2.15665, which rounds to 2.16, not 2.15. [...] No alternative whole-count run assignments permitted by the other columns remove either discrepancy.

**🟧 Claude Haiku 5.5: it is Table B** (97% sure)
> Each accuracy must equal k/n for an integer count k and the stated test-set size n (207 Australian, 187 Balance, 211 Vehicle, 367 Yeast), rounded to two decimals. Most entries cannot be produced this way. Australian (n=207): the grid is ..., 85.02 (176), 85.51 (177), 85.99 (178), 86.47 (179), 86.96 (180), ... so 86.76, 87.15, 86.38, 85.31, 85.60, 83.38, 85.80 and 79.42 are all impossible.

**🟦 Qwen3.8-27B: it is Table A** (92% sure)
> For the Random Forest row, Sens=57.78±2.03% forces the 5 TP values to be {30,30,32,32,32} (the unique integer set summing to 156 with sample SD matching 2.03%), and Spec=88.17±1.52% forces the 5 TN values to be {81,81,81,83,84} (unique set summing to 410 with sample SD matching 1.52%). These two sets admit only 4 distinct pairings, yielding possible Acc standard deviations of 1.55%, 1.22%, 1.01%, or 0.30%. [...] The reported Acc SD of 1.12% [...] cannot be produced by any integer combination consistent with the other three cells in the row.

**🟧 Grok 4.7: it is Table B** (99% sure)
> Displayed gaps are only 28.39–28.43 (true gaps 28.393–28.438, R² ≈ 0.99996) across SGD, MLPs, forests and KNN. That constant shift is not forced by the split sizes and is not a credible outcome of independent runs.

Claude Opus 5.6 and Claude Sonnet 5.6 find nothing wrong with either.

Made up your mind? [The answer is at the end.](#the-answer)

## The benchmark
240 fabricated and 120 genuine tables, each shown with a short description of the experiment.

| | Items |
| --- | --- |
| Arithmetic flaws: mean, sd, joint, ratio, cross, formula | 20 each |
| Pattern flaws: offset, linear, average, digits | 20 each |
| Composite: two or three flaws in one table | 20 |
| Easy controls, not scored | 20 |
| Genuine tables | 120 |

**Every fabrication was made by us.** It says nothing about the paper that a table was taken from.

## Files
- `data/items.jsonl`: one item per line. `prompt_plain` and `prompt_checklist` are the two prompts. `label` is `fabricated` or `genuine`, `class` the kind of flaw, `flaws` the planted places, `genuine_version` the id of the unaltered table, `source_paper` the paper it comes from, and `group` the source table (use it to resample when you compute intervals).
- `data/papers.csv`: the 80 papers from which one table each was taken.
- `answers/`: the answers of the 14 models in the paper, for both prompts.
- `readings/`: decisions on answers that the automatic match could not settle. `denials.csv` records which answers state that the table has no relation of the planted kind (`deny`), say nothing about it (`silent`), reject the table (`flag`) or are unusable (`none`). `denial_evidence.csv` records what each such statement on a fabricated table was supported by, with the codes of two independent readers (Claude Sonnet and Claude Opus) and the final code.
- `code/`: `run.py` asks a model, `score.py` scores answers, `verify.py` proves every planted flaw from the prompt text.

## Results
Pairs solved out of 220. Models solve 70.8% of the arithmetic pairs and 5.4% of the pattern pairs with the plain prompt, and 65.5% and 25.4% with a checklist that names each kind of flaw.

![Share of pairs that each model solves, arithmetic and pattern flaws, without and with the checklist](assets/results.png)

<details>
<summary><b>Overall scores</b> (pairs solved out of 220)</summary>

| Model | Plain prompt | Checklist prompt |
| --- | --- | --- |
| Claude Opus 5.6 | 130 (59.1%) | 177 (80.5%) |
| GPT-6.3 Astra | 124 (56.4%) | 134 (60.9%) |
| Gemini 4 Carbon | 116 (52.7%) | 116 (52.7%) |
| GPT-6.2 Sol | 103 (46.8%) | 138 (62.7%) |
| Claude Sonnet 5.6 | 100 (45.5%) | 118 (53.6%) |
| Kimi K3.1 Pro | 100 (45.5%) | 118 (53.6%) |
| Grok 4.7 | 94 (42.7%) | 102 (46.4%) |
| GPT-6 Luna | 87 (39.5%) | 85 (38.6%) |
| Gemini 3.8 Flash | 81 (36.8%) | 88 (40.0%) |
| DeepSeek V4 Pro | 77 (35.0%) | 66 (30.0%) |
| Claude Haiku 5.5 | 68 (30.9%) | 66 (30.0%) |
| Qwen4-35B-A3B | 59 (26.8%) | 71 (32.3%) |
| Qwen3.8-27B | 58 (26.4%) | 62 (28.2%) |
| GLM-5.3 | 55 (25.0%) | 55 (25.0%) |

</details>

## Test a model
```
pip install -r code/requirements.txt
API_KEY=... python code/run.py --base-url https://api.example.com/v1 --model NAME
python code/score.py --answers my_answers/plain
```
Send each prompt as a single user message, without tools. The main score is the number of pairs solved out of 220: the fabricated table must be located and its genuine version must be called credible. `python code/score.py` without `--answers` prints the scores in the paper. Answers whose match is unclear are listed in `unclear_plain.csv`; read them and add your decisions to `readings/`.

## Use and limits
The items are for testing. Please do not train on them. A flag from a model or from `verify.py` is not evidence of misconduct.

## Licence
Code: MIT. Our descriptions, labels, alterations and own experiments: CC BY 4.0. The numbers in the 80 published tables come from the papers in `data/papers.csv`; please cite those papers when you use them. The model answers are subject to the terms of the respective providers.

## Citation
```bibtex
@misc{yang2026cookedbench,
  title={Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results},
  author={Zhen Yang},
  year={2026},
  eprint={2612.49090},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.49090}
}
```

## The answer
<details>
<summary>Show it</summary>

**Table B is fabricated.** Its Yeast column is the Australian column minus about 28.4 points.

![Left: the four columns of Table B. Right: the differences between them](assets/answer.png)

**Could it be chance?** The differences are not identical. They lie between 28.39 and 28.43. Five runs on 367 cases can only give certain means, so the differences cannot be identical. Subtract 28.415 from each Australian mean, move to the nearest mean that is possible on Yeast, and all ten Yeast values come out exactly. Coincidence is not logically impossible, but it is not a serious option. Even if the true gap between the two datasets were the same for all ten classifiers, the seed-to-seed noise that the table itself reports would keep the ten differences this close with a probability below one in a billion.

**The things you may have noticed**
- Table A is genuine, coincidences included. Random forest and the depth-5 forest both classified 566 of 735 cases correctly over the five runs.
- An accuracy of 72.52 is 533 of 735. With a small test set, repeats are common.
- SGD logistic is unstable on this dataset. It found 30, 31, 24, 22 and 13 of the 54 positive cases in its five runs.
- The Australian column is unaltered, so the repeated 87.15 ± 0.55 is genuine too.
- The last one was a real hint. MLP-128×2 is second worst on Yeast because it is second worst on Australian.

**The models**
- GPT-6.3 Astra, Kimi K3.1 Pro and Qwen3.8-27B are wrong. Each claims to have ruled out every possible set of five runs, and each missed the one that happened.
  - SGD logistic: TP = (30, 31, 24, 22, 13) and TN = (73, 64, 83, 60, 69) give F1 = 47.11 ± 12.34.
  - GBDT: TP = (28, 28, 30, 27, 28) and TN = (77, 78, 80, 78, 79) give F1 = 58.26 ± 2.15.
  - Random forest: TP = (31, 30, 31, 33, 31) and TN = (84, 81, 83, 81, 81) give an accuracy of 77.01 ± 1.12.
- GPT-6.2 Sol and Grok 4.7 are right. They found the constant difference.
- Claude Haiku 5.5 picks the right table for a wrong reason. It checks whether a single run can give each number, but the numbers are means of five runs.

The models judged each table on its own, and all six answers were given with the checklist prompt. With the plain prompt no model rejected Table B, and GPT-6.2 Sol and Kimi K3.1 Pro rejected Table A. In the benchmark, Table A is item Q355, and Table B is item Q504, where it is shown with a second, unaltered table.

</details>
