import json
import logging
import argparse
import numpy as np
import faiss
import torch
from typing import Dict
from sentence_transformers import SentenceTransformer
from base import BaseRetriever

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DenseRetriever(BaseRetriever):
    def __init__(self, data_path: str, model_name: str = "all-MiniLM-L6-v2"):
        super().__init__(data_path)
        self.doc_ids = []
        self.index = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Initializing Dense Retriever on device: {self.device.upper()}")
        self.model = SentenceTransformer(model_name, device=self.device)
        
    def load_data(self) -> None:
        logger.info("Loading corpus and queries...")
        corpus_file = self.data_path / "corpus.jsonl"
        with open(corpus_file, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line)
                self.corpus[doc["_id"]] = doc.get("title", "") + " " + doc.get("text", "")
        
        queries_file = self.data_path / "queries.jsonl"
        with open(queries_file, 'r', encoding='utf-8') as f:
            for line in f:
                q = json.loads(line)
                self.queries[q["_id"]] = q["text"]
        logger.info(f"Loaded {len(self.corpus)} docs and {len(self.queries)} queries.")

    def build_index(self) -> None:
        logger.info("Encoding corpus into dense vectors...")
        self.doc_ids = list(self.corpus.keys())
        texts = list(self.corpus.values())
        embeddings = self.model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings).astype("float32")
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        logger.info("FAISS index built.")

    def retrieve(self, top_k: int = 100) -> Dict[str, Dict[str, float]]:
        results = {}
        query_ids = list(self.queries.keys())
        query_texts = list(self.queries.values())
        query_embeddings = self.model.encode(query_texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        query_embeddings = np.array(query_embeddings).astype("float32")
        scores, indices = self.index.search(query_embeddings, top_k)
        
        for i, q_id in enumerate(query_ids):
            q_results = {}
            for j, doc_idx in enumerate(indices[i]):
                if doc_idx != -1:
                    q_results[self.doc_ids[doc_idx]] = float(scores[i][j])
            results[q_id] = q_results
        return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    args = parser.parse_args()
    retriever = DenseRetriever(args.data_dir, model_name=args.model)
    retriever.load_data()
    retriever.build_index()
    results = retriever.retrieve(top_k=100)
    retriever.save_results(results, args.output_file)
    logger.info(f"Results saved to {args.output_file}")
