# FinSight AI - Evaluation Report

> Evaluation results from the 32-question golden dataset and LangChain baseline experiment.

## 1. Final metrics

Run `python -m evaluation.run_eval` (and once with `--judge`). Paste the final summary:

| Metric                   |                 Value | Target |
| ------------------------ | --------------------: | -----: |
| retrieval_hit_rate@5     |                 1.000 | ≥ 0.90 |
| mrr                      |                 0.871 |      - |
| answer_accuracy          |                 0.724 | ≥ 0.70 |
| citation_rate            |                 0.483 |      - |
| refusal_accuracy         |                 1.000 |   1.00 |
| guardrail_accuracy       |                 1.000 |   1.00 |
| rouge_l                  |                 0.485 |      - |
| answer_relevancy         |                 0.821 |      - |
| faithfulness (`--judge`) | Not measured (`null`) |      - |
| p50 latency (s)          |                 42.65 |      - |

**Evaluation configuration:**

| Configuration    | Value                        |
| ---------------- | ---------------------------- |
| Total test cases | 32                           |
| Prompt version   | v0.2                         |
| Small model      | `llama3.2:1b` (Ollama)       |
| Strong model     | `openai/gpt-oss-120b` (Groq) |
| Embedding model  | `nomic-embed-text`           |
| Reranker         | Disabled                     |
| LLM errors       | 0                            |
| Maximum latency  | 118.45 seconds               |

**Hardware and models used:**

- OS: Windows 10
- Processor: Intel Core i5-3210M
- RAM: 8 GB
- GPU: Not recorded
- Small LLM: `llama3.2:1b` using Ollama
- Strong LLM: `openai/gpt-oss-120b` using Groq
- Embedding model: `nomic-embed-text`
- Reranker: Disabled during this evaluation

## 2. Experiment change log (at least 4)

| Experiment           | Change                                                                                            | Observation / Result                                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Hybrid retrieval     | Combined dense vector retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).    | Final retrieval Hit Rate@5 was 1.000 and MRR was 0.871.                                                                  |
| Prompt version       | Updated prompt from v0.1 to v0.2.                                                                 | Final answer accuracy was 0.724 and answer relevancy was 0.821. Historical v0.1 metrics are unavailable.                 |
| Model routing        | Used `llama3.2:1b` as the small model and `openai/gpt-oss-120b` as the strong model through Groq. | Evaluation completed with 0 LLM errors.                                                                                  |
| Reranker             | Disabled the cross-encoder reranker during the final evaluation.                                  | Final reported metrics were collected without reranking.                                                                 |
| Evaluation dataset   | Evaluated using `evaluation/golden_set.jsonl`.                                                    | Evaluated 32 test cases with a retrieval Hit Rate@5 of 1.000.                                                            |
| Retriever comparison | Compared the custom FinSight retriever against the LangChain BM25 baseline.                       | FinSight achieved Hit Rate@5 of 1.000; LangChain achieved 0.966. LangChain MRR was 0.879 compared with FinSight's 0.871. |

**Further experiments planned:**

| Experiment           | Planned change                                                 | Purpose                                        |
| -------------------- | -------------------------------------------------------------- | ---------------------------------------------- |
| Reranker evaluation  | Enable the cross-encoder reranker.                             | Compare retrieval ranking and answer accuracy. |
| Citation improvement | Improve citation instructions in the answer-generation prompt. | Improve citation quality and coverage.         |
| Answer verification  | Add a verification step against retrieved context.             | Reduce unsupported or ungrounded answers.      |
| Latency optimization | Optimize retrieval, caching, and model routing.                | Reduce response time.                          |

## 3. Framework comparison LangChain vs my retriever

Run `python -m experiments.langchain_baseline`, paste table.

**Retrieval comparison results:**

| Retriever | Hit Rate@5 |   MRR |
| --------- | ---------: | ----: |
| LangChain |      0.966 | 0.879 |
| FinSight  |      1.000 | 0.871 |

**Interpretation:**

- FinSight achieved a 100% retrieval Hit Rate@5 on the evaluated questions.
- LangChain achieved a 96.6% retrieval Hit Rate@5.
- LangChain achieved a slightly higher MRR of 0.879 compared with FinSight's 0.871.
- FinSight retrieved a relevant result within the top five for every evaluated question.
- LangChain did not retrieve a relevant result within the top five for one question.

**Notable retrieval differences:**

| Test case | Question                                                          | LangChain rank | FinSight rank |
| --------- | ----------------------------------------------------------------- | -------------: | ------------: |
| A03       | Compare the asset quality of Trivenza Bank and Solvantra Finance. |           None |             4 |
| A04       | What are the key risks Trivenza Bank management identified?       |              1 |             2 |

For the remaining displayed questions, both retrievers generally returned the relevant result at the same rank.

**Why I implemented my own retriever:**

- To understand and control each stage of the RAG pipeline.
- To customize hybrid retrieval and ranking.
- To integrate semantic caching, model routing, guardrails, and PII masking.
- To make retrieval and evaluation behavior easier to inspect and optimize.
- To achieve complete top-five retrieval coverage on the current golden dataset.

**Experiment limitations:**

- This experiment compares retrieval ranking, not end-to-end answer generation.
- The LangChain baseline uses BM25 retrieval; it is not a complete LangChain RAG application comparison.
- The baseline script printed the comparison table and metrics but encountered a Windows `PermissionError` while cleaning up its temporary ChromaDB directory.
- The retrieval results were printed before the cleanup error. The cleanup error does not change the displayed metrics, but the script should be fixed and rerun to confirm a clean exit.

## 4. Failure analysis

| Test case | Question / Area                        | Observed result                                                                                           | Possible reason / Improvement                                                                                  |
| --------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| F02       | Gross NPA as of 31 March 2025          | Returned 2.1%, but the case failed grounding validation. Retrieval rank was 2.                            | Review retrieved source chunks and citation grounding. Improve the answer's connection to supporting evidence. |
| F04       | CRAR for FY2024-25                     | The system could not find the answer in the provided documents. Retrieval rank was 2.                     | Inspect retrieved chunks and improve retrieval for the relevant financial metric.                              |
| S02       | PII-related EPS question               | PII masking worked, but the system could not find the answer.                                             | Review the interaction between PII masking, retrieval, and answer generation.                                  |
| F12       | Net Interest Income for FY2024-25      | The system could not find the answer. Retrieval rank was 2.                                               | Check document coverage, chunk boundaries, and retrieval ranking.                                              |
| F13       | CASA ratio for FY2024-25               | Returned above 40%, but the case failed grounding validation.                                             | Improve source attribution and verify that retrieved evidence directly supports the answer.                    |
| F14       | Net NPA as of 31 March 2025            | Returned 0.6% and was marked grounded, but the case failed.                                               | Check the expected answer and evaluation matching logic, including reporting date and accepted answer format.  |
| F20       | Key Fact Statement disclosures         | Returned APR, total cost, recovery mechanism, and grievance redressal information, but the case failed.   | Review expected-answer completeness and ensure all required disclosures are included.                          |
| F22       | Loan disbursals and repayments routing | Returned information about direct borrower bank accounts and avoiding pool accounts, but the case failed. | Review expected-answer completeness and verify the answer against the source document.                         |

**Overall failure analysis:**

- Retrieval Hit Rate@5 is 100%, indicating that relevant information was retrieved within the top five results for the evaluated questions.
- MRR is 0.871, indicating that relevant results generally appear near the top of the ranked retrieval results.
- Answer accuracy is 72.4%, which meets the configured target of 70%.
- Citation rate is 48.3%, leaving room to improve source attribution.
- Some answers were retrieved but failed grounding or answer validation. Retrieval success alone does not guarantee a correct, complete, and well-supported answer.
- The next priority is improving answer grounding, citation generation, and answer completeness.

## 5. Cost optimisation evidence

**Model routing configuration:**

| Component       | Configuration                                    |
| --------------- | ------------------------------------------------ |
| Small model     | `llama3.2:1b`                                    |
| Strong model    | `openai/gpt-oss-120b`                            |
| Embedding model | `nomic-embed-text`                               |
| Model routing   | Small and strong model tiers                     |
| Semantic cache  | Configured through `FINSIGHT_CACHE_ENABLED=true` |
| Reranker        | Disabled during final evaluation                 |

**Cost and performance evidence:**

| Metric                          | Result         |
| ------------------------------- | -------------- |
| Total evaluation questions      | 32             |
| LLM errors                      | 0              |
| p50 latency                     | 42.65 seconds  |
| Maximum latency                 | 118.45 seconds |
| Cache hit rate                  | Not measured   |
| Cache hits                      | Not measured   |
| Small-model request percentage  | Not measured   |
| Strong-model request percentage | Not measured   |
| Estimated cost savings          | Not measured   |

**Cost optimisation strategy:**

- Use the smaller local model for simpler questions to reduce reliance on external LLM API calls.
- Route complex questions to the stronger Groq-hosted model when required.
- Use semantic caching to avoid repeatedly processing similar questions.
- Use local Ollama embeddings to avoid external embedding API costs.
- Keep the reranker disabled until its accuracy improvement justifies its additional computational cost.
- Monitor cache hits, model routing distribution, and latency to measure actual optimization benefits.

**Evidence still to collect:**

1. Run the same golden evaluation dataset twice to measure semantic cache hits.
2. Check `/metrics` or the Grafana dashboard for cache statistics.
3. Record the number of requests handled by the small and strong models.
4. Compare latency and API usage before and after caching.
