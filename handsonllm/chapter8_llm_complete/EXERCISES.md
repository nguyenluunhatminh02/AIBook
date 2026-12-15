# Chapter 8 — Exercises and Suggested Answers

These exercises use the original 24-document teaching corpus included in `data/`.

## Exercises

1. Compare chunking with 20 words and overlap 0 against 20 words and overlap 5. How do chunk counts and context boundaries change?
2. Find a query where BM25 ranks a relevant document above the dense proxy. Explain why exact terms and document length can matter.
3. Add a maximum score threshold to dense retrieval. What should the system return when no candidate passes it?
4. Replace TF-IDF/SVD with `thenlper/gte-small`. Compare top-k rankings, P@5, MAP@10, latency, and model cost.
5. Add a cross-encoder after BM25 or hybrid retrieval. Compare MAP@10 before and after reranking.
6. Construct one multi-hop question and write down the first retrieval result, the derived follow-up query, and the final evidence set.
7. Build a RAG answer where every factual sentence has one or more source IDs. Manually inspect whether each source supports its associated claim.
8. Compare one-vector-per-document with multi-vector-per-document retrieval on a longer text. Which facts are missed by the one-vector strategy?
9. Fine-tune an embedding model using query-positive pairs and negatives. Design a held-out test set and explain how you prevent leakage.
10. Explain why a high retrieval MAP does not by itself prove a RAG system is faithful or useful.

## Suggested answers / reasoning

1. Overlap repeats words from the end of one chunk at the start of the next. It can preserve a clause split by a boundary, but increases chunk count, index size, and duplicate retrieval risk. Exact counts depend on the length and splitting rule.
2. BM25 often wins when the query contains a precise term, acronym, identifier, or title that appears verbatim. The dense proxy is not a pretrained semantic model and may smooth lexical distinctions.
3. Return an explicit no-confident-match result or ask for clarification. Do not always return the nearest neighbor as if it were relevant. Calibrate the threshold on a validation set.
4. GTE should be evaluated as a distinct pretrained model, not assumed superior without metrics. Report retrieval quality together with latency, memory, and cost.
5. A cross-encoder can improve ordering because it reads query and candidate together, but it is more expensive. Apply it to a shortlist, not the entire corpus.
6. Example: first retrieve what MAP means, then retrieve how AP is averaged across queries. Keep the intermediate source IDs and only include evidence relevant to the final claim.
7. Citation presence is not enough. Read each cited passage and check that it entails the claim. A source can be topically related without supporting the exact statement.
8. One vector compresses the document's meaning; multiple chunk vectors let specific facts be retrieved. Multi-vector indexes need parent-document aggregation and duplicate control.
9. Split by query groups or source documents before generating training pairs. Avoid putting paraphrases of the same query/document in both train and test. Include hard negatives and compare to the frozen baseline.
10. MAP evaluates ranked retrieval against relevance labels. Faithfulness asks whether generated claims are supported by context; fluency and utility are separate dimensions. A system can retrieve well and still generate incorrect claims.
