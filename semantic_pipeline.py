"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy
import torch

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

import json
import time

def load_and_preprocess(filepath):

    df = pd.read_csv(filepath)

    df = df.dropna(subset=["text"])

    df["text"] = df["text"].astype(str)

    df = df[df["text"].str.strip() != ""]

    if "language" in df.columns:

        df["language"] = (
            df["language"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df = df[df["language"] == "en"]

    df = df.reset_index(drop=True)

    return df


def run_ner(texts):

    nlp = spacy.load("en_core_web_sm")

    entities = []

    for idx, text in enumerate(texts):

        doc = nlp(text)

        for ent in doc.ents:

            entities.append({
                "text_index": idx,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })

    return pd.DataFrame(entities)


def compute_embeddings(texts, tokenizer, model):

    embeddings = []

    model.eval()

    for text in texts:

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        with torch.no_grad():

            outputs = model(**inputs)

        embedding = outputs.last_hidden_state.mean(dim=1)

        embeddings.append(
            embedding.squeeze().numpy()
        )

    return np.array(embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):

    similarities = cosine_similarity(
        [query],
        corpus_embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append(
            (
                corpus_texts[idx],
                float(similarities[idx])
            )
        )

    return results


def tfidf_search(query_text, corpus_texts, top_k=5):

    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    query_vector = vectorizer.transform([query_text])

    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append(
            (
                corpus_texts[idx],
                float(similarities[idx])
            )
        )

    return results


def hybrid_search(
    query_text,
    query_embedding,
    corpus_embeddings,
    corpus_texts,
    alpha=0.5,
    top_k=5
):

    semantic_scores = cosine_similarity(
        [query_embedding],
        corpus_embeddings
    )[0]

    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    query_vector = vectorizer.transform([query_text])

    tfidf_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    )[0]

    hybrid_scores = (
        alpha * semantic_scores +
        (1 - alpha) * tfidf_scores
    )

    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append({
            "text": corpus_texts[idx],
            "semantic_score": float(semantic_scores[idx]),
            "tfidf_score": float(tfidf_scores[idx]),
            "hybrid_score": float(hybrid_scores[idx])
        })

    return results

def filter_by_entity_type(
    search_results,
    entity_df,
    corpus_texts,
    entity_type="ORG"
):
    """
    Keep only documents containing a specific entity type.
    """

    filtered_results = []

    for text, score in search_results:

        text_index = corpus_texts.index(text)

        matched_entities = entity_df[
            entity_df["text_index"] == text_index
        ]

        entity_labels = matched_entities[
            "entity_label"
        ].tolist()

        if entity_type in entity_labels:

            filtered_results.append(
                (text, score)
            )

    return filtered_results


def boost_by_entity(
    search_results,
    entity_df,
    corpus_texts,
    target_entity="IPCC",
    boost=0.1
):
    """
    Boost similarity scores for documents
    containing a specific entity.
    """

    boosted_results = []

    for text, score in search_results:

        text_index = corpus_texts.index(text)

        matched_entities = entity_df[
            entity_df["text_index"] == text_index
        ]

        entity_texts = matched_entities[
            "entity_text"
        ].tolist()

        boosted_score = score

        for ent in entity_texts:

            if target_entity.lower() in ent.lower():

                boosted_score += boost

                break

        boosted_results.append(
            (text, boosted_score)
        )

    boosted_results.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return boosted_results

def enrich_with_entities(search_results, entity_df, corpus_texts):

    enriched_results = []

    for text, score in search_results:

        text_index = corpus_texts.index(text)

        matched_entities = entity_df[
            entity_df["text_index"] == text_index
        ]

        entities = []

        for _, row in matched_entities.iterrows():

            entities.append({
                "text": row["entity_text"],
                "label": row["entity_label"]
            })

        enriched_results.append({
            "text": text,
            "similarity": score,
            "entities": entities
        })

    return enriched_results


def demonstrate_pipeline(
    corpus_df,
    entity_df,
    embeddings,
    queries,
    tokenizer,
    model
):

    corpus_texts = corpus_df["text"].tolist()

    results = {}

    for query in queries:

        query_embedding = compute_embeddings(
            [query],
            tokenizer,
            model
        )[0]

        search_results = semantic_search(
            query_embedding,
            embeddings,
            corpus_texts
        )

        enriched = enrich_with_entities(
            search_results,
            entity_df,
            corpus_texts
        )

        results[query] = enriched

    return results

class Indexer:

    def __init__(self, tokenizer, model):

        self.tokenizer = tokenizer
        self.model = model

        self.texts = []
        self.embeddings = None
        self.entities = None

    def build_index(self, texts):

        self.texts = texts

        print("\nBuilding embeddings index...")

        self.embeddings = compute_embeddings(
            texts,
            self.tokenizer,
            self.model
        )

        print("Running NER indexing...")

        self.entities = run_ner(texts)

    def save_index(
        self,
        embeddings_path="embeddings.npy",
        entities_path="entities.json",
        texts_path="texts.json"
    ):

        np.save(
            embeddings_path,
            self.embeddings
        )

        self.entities.to_json(
            entities_path,
            orient="records"
        )

        with open(texts_path, "w", encoding="utf-8") as f:

            json.dump(
                self.texts,
                f,
                ensure_ascii=False,
                indent=2
            )

        print("\nIndex saved to disk.")

    def load_index(
        self,
        embeddings_path="embeddings.npy",
        entities_path="entities.json",
        texts_path="texts.json"
    ):

        self.embeddings = np.load(
            embeddings_path
        )

        self.entities = pd.read_json(
            entities_path
        )

        with open(texts_path, "r", encoding="utf-8") as f:

            self.texts = json.load(f)

        print("\nIndex loaded from disk.")


class Searcher:

    def __init__(self, tokenizer, model):

        self.tokenizer = tokenizer
        self.model = model

        self.embeddings = None
        self.entities = None
        self.texts = None

    def load_prebuilt_index(
        self,
        embeddings,
        entities,
        texts
    ):

        self.embeddings = embeddings
        self.entities = entities
        self.texts = texts

    def search(
        self,
        query,
        top_k=5
    ):

        query_embedding = compute_embeddings(
            [query],
            self.tokenizer,
            self.model
        )[0]

        semantic_results = semantic_search(
            query_embedding,
            self.embeddings,
            self.texts,
            top_k=top_k
        )

        enriched = enrich_with_entities(
            semantic_results,
            self.entities,
            self.texts
        )

        return enriched

    def add_documents(self, new_texts):

        new_embeddings = compute_embeddings(
            new_texts,
            self.tokenizer,
            self.model
        )

        new_entities = run_ner(new_texts)

        offset = len(self.texts)

        new_entities["text_index"] += offset

        self.texts.extend(new_texts)

        self.embeddings = np.vstack([
            self.embeddings,
            new_embeddings
        ])

        self.entities = pd.concat(
            [self.entities, new_entities],
            ignore_index=True
        )

        print("\nNew documents added to index.")

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

            if embs is not None and entities is not None:

                # =========================
                # BASE PIPELINE RESULTS
                # =========================

                results = demonstrate_pipeline(
                    df,
                    entities,
                    embs,
                    queries,
                    tokenizer,
                    model
                )

                print("\n" + "=" * 60)
                print("SEMANTIC SEARCH RESULTS")
                print("=" * 60)

                for q, enriched in results.items():

                    print(f"\nQUERY: {q}")

                    for r in enriched[:3]:

                        print(f"\nScore: {r['similarity']:.4f}")

                        print(
                            f"Text: {r['text'][:100]}..."
                        )

                        print(
                            f"Entities: {r['entities'][:3]}"
                        )

                # =========================
                # TIER 1 — HYBRID SEARCH
                # =========================

                print("\n" + "=" * 60)
                print("HYBRID SEARCH EXPERIMENTS")
                print("=" * 60)

                alpha_values = [0.3, 0.5, 0.7, 1.0]

                for query in queries:

                    print(f"\nQUERY: {query}")

                    query_embedding = compute_embeddings(
                        [query],
                        tokenizer,
                        model
                    )[0]

                    for alpha in alpha_values:

                        print(f"\nAlpha = {alpha}")

                        hybrid_results = hybrid_search(
                            query,
                            query_embedding,
                            embs,
                            texts,
                            alpha=alpha,
                            top_k=3
                        )

                        for i, result in enumerate(hybrid_results, 1):

                            print(
                                f"\nRank {i} | "
                                f"Hybrid: {result['hybrid_score']:.4f}"
                            )

                            print(
                                f"Text: {result['text'][:80]}..."
                            )

                # =========================
                # TIER 2 — ENTITY SEARCH
                # =========================

                print("\n" + "=" * 60)
                print("ENTITY-AWARE SEARCH")
                print("=" * 60)

                for query in queries:

                    print(f"\nQUERY: {query}")

                    query_embedding = compute_embeddings(
                        [query],
                        tokenizer,
                        model
                    )[0]

                    semantic_results = semantic_search(
                        query_embedding,
                        embs,
                        texts,
                        top_k=5
                    )

                    org_results = filter_by_entity_type(
                        semantic_results,
                        entities,
                        texts,
                        entity_type="ORG"
                    )

                    print("\nORG Filter Results:")

                    for i, (text, score) in enumerate(org_results[:3], 1):

                        print(f"Rank {i} | Score: {score:.4f}")

                    boosted_results = boost_by_entity(
                        semantic_results,
                        entities,
                        texts,
                        target_entity="IPCC"
                    )

                    print("\nIPCC Boosted Results:")

                    for i, (text, score) in enumerate(boosted_results[:3], 1):

                        print(f"Rank {i} | Score: {score:.4f}")

                # =========================
                # TIER 3 — INDEXING
                # =========================

                print("\n" + "=" * 60)
                print("TIER 3 — INDEXING ARCHITECTURE")
                print("=" * 60)

                start = time.time()

                indexer = Indexer(
                    tokenizer,
                    model
                )

                indexer.build_index(texts)

                build_time = time.time() - start

                print(
                    f"\nIndex build time: "
                    f"{build_time:.2f} sec"
                )

                indexer.save_index()

                indexer.load_index()

                searcher = Searcher(
                    tokenizer,
                    model
                )

                searcher.load_prebuilt_index(
                    indexer.embeddings,
                    indexer.entities,
                    indexer.texts
                )

                start = time.time()

                indexed_results = searcher.search(
                    queries[0],
                    top_k=3
                )

                latency = time.time() - start

                print(
                    f"\nIndexed query latency: "
                    f"{latency:.4f} sec"
                )

                for r in indexed_results:

                    print(
                        f"\nScore: {r['similarity']:.4f}"
                    )

                    print(
                        f"Text: {r['text'][:80]}..."
                    )