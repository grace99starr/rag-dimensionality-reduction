# Dimensionality Reduction in Retrieval-Augmented Generation

This project measures how much we can compress passage and question embeddings in a RAG pipeline while preserving retrieval and answer quality. It compares PCA and Gaussian random projection against 384-dimensional sentence embeddings on SQuAD 1.1.

## Results

- On the held-out test set, 128-dimensional PCA reduced embedding dimensionality by two-thirds while retaining 97.9% of baseline Recall@5 (86.9% versus 88.8%). Mean reciprocal rank was 0.7354 versus 0.7675 at baseline.
- On the generation evaluation at 64 dimensions, PCA improved mean answer F1 by 0.0697 over random projection (95% paired bootstrap interval [0.0448, 0.0945]). Differences in whether the gold passage was retrieved accounted for nearly all of that gap in the notebook's analysis.

## Run the notebook

```bash
python -m pip install -r requirements.txt
jupyter lab rag_dimensionality_reduction.ipynb
```

Run the notebook from the repository root. The default settings load the included embedding and generation caches and download SQuAD 1.1 from Hugging Face. The cached run needs internet access on first use and requires no Anthropic API key. To regenerate answers, set `GENERATE_ANSWERS = True` and provide `ANTHROPIC_API_KEY` in your environment. This makes 5,000 API calls.
