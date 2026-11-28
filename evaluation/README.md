# Evaluation

This directory is reserved for phase 8.

Nothing here computes scores yet. The planned metrics are Precision@K,
Recall@K, mean reciprocal rank (MRR), faithfulness, citation accuracy, and
latency. They will run offline against a small labelled set. Faithfulness, if
it needs a model, will use the same configured free provider (Gemini, Groq, or
Ollama). No paid evaluation API is part of the plan.
