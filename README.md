# professor-rating-predictor
[📄 Full Report](https://docs.google.com/presentation/d/17eaHn9dc-gr_7manmYMh8Q5o1frvZO0rAgm-J7hiPG0/edit?usp=sharing)

A transformer-based text classification model that predicts a professor's star rating (1–5) directly from the text of student reviews, trained from scratch in PyTorch.

## Problem

Review platforms collect thousands of qualitative comments that are time-consuming to parse manually, and star ratings alone don't capture *why* a review is positive or negative. This project explores whether a model can learn to infer rating directly from review language.

## Approach

- Collected 633 student reviews from the PlanetTerp API, each containing review text, professor name, and star rating
- Preprocessed the data: filtered empty/very short reviews, lowercased and tokenized text, mapped star ratings (1–5) to class labels (0–4)
- Split data 70% train / 15% validation / 15% test
- Built a transformer encoder from scratch (embedding layer + self-attention layers + linear classification head) — no pretrained language models used
- Trained using AdamW optimizer and cross-entropy loss over 15 epochs


## Tech Stack

- Python
- PyTorch
- Pandas
- Data Visualization (Matplotlib)
