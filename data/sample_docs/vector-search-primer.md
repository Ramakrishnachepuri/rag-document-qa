# A Short Primer on Vector Search

> Sample document for the rag-document-qa demo, written for this repository.

## Embeddings

An embedding model maps a piece of text to a fixed-length vector of numbers so that texts with similar meaning end up close together. Small sentence-embedding models with around 384 dimensions are popular for retrieval because they are fast on a CPU and good enough for many domains. Vectors are usually normalised to unit length, which makes the dot product equal to cosine similarity.

## Exact and Approximate Search

Exact nearest-neighbour search compares the query with every stored vector. It is simple and perfectly accurate, and with a few hundred thousand vectors it is often fast enough. Approximate methods such as HNSW graphs or inverted file indexes trade a small amount of recall for much lower latency on large collections. HNSW builds a layered graph in which each vector links to its neighbours, and a search walks the graph greedily from a fixed entry point.

## Why Keyword Search Still Matters

Dense retrieval struggles with rare identifiers, error codes and exact product names, because these strings carry little semantic signal for the embedding model. BM25, a classic keyword ranking function, scores documents by how often the query terms occur, discounted by how common each term is across the whole collection and normalised by document length. Combining BM25 with vector search is called hybrid retrieval.

## Reciprocal Rank Fusion

Reciprocal rank fusion merges several ranked lists without having to calibrate their scores. Each document receives the sum of one divided by the constant k plus its rank in each list, and the constant k is commonly set to 60. Because only ranks are used, a BM25 score of 14 and a cosine similarity of 0.8 never need to be compared directly.

## Reranking

A cross-encoder reranker reads the query and a candidate passage together and outputs a single relevance score. It is more accurate than comparing two independently computed embeddings, but it is too slow to run over a whole corpus, so it is applied only to the top few dozen candidates from the first retrieval stage.
