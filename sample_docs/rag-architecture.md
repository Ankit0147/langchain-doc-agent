# Retrieval-Augmented Generation (sample document)

Retrieval-augmented generation, or RAG, answers questions by first retrieving relevant passages from a document collection and then giving those passages to a language model as context. The model answers from the retrieved evidence instead of relying only on what it memorised during training.

RAG reduces hallucinations because the answer is grounded in retrieved source text that can be cited and checked. When no relevant passage is retrieved, a well-built RAG system says it does not have enough information instead of inventing an answer.

Compared with fine-tuning, RAG is usually cheaper and faster to update: adding a new document means embedding and indexing it, not retraining model weights. Fine-tuning changes how a model behaves and writes, while RAG changes what facts the model can see at answer time, so the two techniques solve different problems.

Chunk size is a key RAG design decision. Chunks that are too large dilute the embedding with unrelated topics and waste context window space, while chunks that are too small lose the surrounding context needed to interpret a fact. Overlapping chunks help when an idea straddles a chunk boundary.

Evaluation of a RAG system should measure retrieval separately from generation. Hit-rate at k and mean reciprocal rank show whether the right passage was retrieved at all, which is a prerequisite for a correct cited answer.
