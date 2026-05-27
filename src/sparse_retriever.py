import json
import logging
import argparse
from typing import Dict
from rank_bm25 import BM25Okapi
from base import BaseRetriever

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SparseRetriever(BaseRetriever):
    def __init__(self, data_path: str):
        super().__init__(data_path)
        self.doc_ids = []
        self.bm25 = None
        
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
        logger.info("Building BM25 index...")
        self.doc_ids = list(self.corpus.keys())
        tokenized_corpus = [text.lower().split() for text in self.corpus.values()]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, top_k: int = 100) -> Dict[str, Dict[str, float]]:
        results = {}
        for q_id, q_text in self.queries.items():
            tokenized_query = q_text.lower().split()
            doc_scores = self.bm25.get_scores(tokenized_query)
            top_k_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]
            results[q_id] = {self.doc_ids[idx]: float(doc_scores[idx]) for idx in top_k_indices}
        return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    args = parser.parse_args()

    retriever = SparseRetriever(args.data_dir)
    retriever.load_data()
    retriever.build_index()
    results = retriever.retrieve(top_k=100)
    retriever.save_results(results, args.output_file)
    logger.info(f"Results saved to {args.output_file}")
