# Vector Databases Compared (sample document)

A vector database stores embedding vectors and finds the nearest neighbours of a query vector quickly, usually with an approximate nearest neighbour index such as HNSW. Cosine similarity is the most common distance measure for text embeddings.

For a small prototype, an in-memory vector store is often the best choice because it needs no server, no account, and no extra dependency. Its limits are equally clear: data disappears when the process exits unless it is persisted, and it does not scale to millions of vectors or concurrent writers.

FAISS is a library from Meta for fast similarity search that runs inside your own process. It is a good step up when an in-memory brute-force search becomes too slow but you still do not want to operate a separate database server.

Chroma is an open-source embedding database designed for LLM applications, with a simple Python API and local persistence. Managed options such as Pinecone remove operational work entirely in exchange for a subscription cost and sending your embeddings to a third party.

Whichever store you choose, keep the embedding model consistent: vectors produced by different embedding models live in different spaces and cannot be compared with each other. Changing the embedding model means re-embedding and re-indexing the whole corpus.
