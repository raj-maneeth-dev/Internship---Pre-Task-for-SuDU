# Retrieval-augmented generation
Source: Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (https://arxiv.org/abs/2005.11401)

Retrieval-augmented generation (RAG) combines a retriever with a text generator. The retriever fetches passages relevant to a question from an external corpus, and the generator conditions its answer on those passages.

The main benefit is grounding: answers can cite the retrieved passages and the knowledge base can be updated without retraining the model.

Common challenges include poor retrieval quality, chunking choices that split related facts apart, and the model ignoring or contradicting the retrieved context.

Evaluation usually looks at both retrieval quality (did we find the right passages) and answer faithfulness (does the answer follow from them).
