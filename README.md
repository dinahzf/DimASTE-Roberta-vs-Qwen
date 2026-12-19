# Dimensional Aspect Sentiment Extraction: RoBERTa Pipeline vs Qwen LLM

## Description
Traditional sentiment analysis labels a review as positive or negative. This project goes
further: it extracts *what* is being discussed (aspect), *how* it is described (opinion),
and *how intense* the feeling is (valence and arousal scores). Two approaches were
compared: a multi-stage RoBERTa pipeline and a single-step Qwen2.5-1.5B model fine-tuned
as an instruction-following extractor.

## Goal
- Can a fine-tuned small LLM beat a multi-stage transformer pipeline on triplet extraction?
- How much do prompt design and fine-tuning settings affect LLM performance?
- Which approach handles implicit aspects and opinions better?

## Dataset
- SemEval 2026 Task 3 (Track A, Subtask 2), English subset, two domains:
  - Restaurant: 2,284 sentences → 2,276 after deduplication (3,598 unique triplets)
  - Laptop: 4,076 sentences → 4,052 after deduplication (5,751 unique triplets)
- Each sample has aspect, opinion, and a valence#arousal score (1–9 scale)
- Source: [link to SemEval 2026 Task 3 page]

## Tools and Technique
- **Python, PyTorch, Hugging Face Transformers:** building the RoBERTa pipeline (BIO sequence labeling, pairing classifier, valence-arousal regression)
- **QLoRA (4-bit quantization):** fine-tuning Qwen2.5-1.5B-Instruct on limited GPU memory, training only ~1.18% of parameters
- **Unsloth:** faster, memory-efficient LLM training
- **Instruction-based prompting (one-shot):** letting the LLM output all triplets in one step
- **Continuous F1 (cF1):** a metric that gives partial credit based on how close predicted valence-arousal scores are

## Key Insights
- **The LLM approach scored higher:** cF1 of 0.6108 (restaurant) and 0.5976 (laptop) for Qwen, versus 0.4489 and 0.3540 for RoBERTa.
- **End-to-end generation avoids error propagation:** in the RoBERTa pipeline, a small span error in extraction carries into the pairing stage.
- **Simpler was better:** a more detailed prompt (Trial b) and more aggressive LoRA settings (Trial c) both lowered cF1 (e.g., laptop 0.598 → 0.588 → 0.558).
- **Restaurant outperformed laptop for Qwen**, possibly because technical domains have more varied aspect vocabulary.
- **Caveat:** Qwen scores come from evaluation on the full training set, while RoBERTa used 5-fold cross-validation. The gap shows a trend but is not a strict generalization comparison.

## My Role
Group coursework project (team of 5) built on the SemEval 2026 Task 3 data. I worked on the LLM approach: data preprocessing, prompt design, QLoRA fine-tuning of Qwen2.5-1.5B, and the hyperparameter ablation.

## Presentation Slide
![Slides overview](slides/overview.png)
[Full slides (PDF)](slides/presentation.pdf) · [Full report (PDF)](report/report.pdf)
