\# NARSA Smart Assistant - RAGAS Evaluation



\## Evaluation methodology



\- 60 evaluation cases.

\- 54 documentary questions.

\- 6 behavioral cases.

\- 47 documentary cases eligible for RAGAS scoring.

\- Agentic RAG evaluation with response caching disabled.

\- Secure API key input.

\- Verification of source document integrity.



\## Results



| Metric | Score |

|---|---:|

| Faithfulness | 0.6349 |

| Answer Relevancy | 0.7415 |

| Context Precision | 0.5887 |

| Context Recall | 0.7021 |



\## Reproduction



From the project root, create the qa-out/ragas directory and copy narsa\_ragas\_full.jsonl into it before running the collection script.



Generated evaluation artifacts and temporary databases remain in qa-out/ragas and are excluded from Git.



\## Limitations



RAGAS scores cover the 47 eligible documentary cases, not the entire dataset of 60 cases. The results indicate opportunities to improve retrieval precision and response faithfulness.

