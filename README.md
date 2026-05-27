# R2L Lab Onboarding Quiz: Implementation Challenge

This repository contains my implementation for the R2L Lab retrieval challenge, evaluating Sparse (BM25) and Dense (FAISS) retrieval models on the BEIR SciFact dataset.

## 1. Project Structure

The project is structured modularly, separating data ingestion from retrieval logic, and utilizes an Abstract Base Class to enforce a strict contract across different retrieval models.

```text
r2l_quiz/
├── datasets/             # Target directory for the BEIR download
├── results/              # Output directory for the JSON result files
├── src/
│   ├── download_data.py  # Script to fetch and unzip the BEIR SciFact dataset
│   ├── base.py           # Abstract Base Class defining the Retriever interface
│   ├── sparse_retriever.py # BM25 Okapi implementation
│   └── dense_retriever.py  # FAISS Inner Product + SentenceTransformers implementation
├── evaluation.py         # Standardized evaluation script provided by the lab
└── requirements.txt      # Locked dependencies
```

## 2. Setup and Execution Instructions

### Environment Setup
Ensure you are running Python 3.8+ and install the required dependencies.

```bash
pip install -r requirements.txt
```

### Step 1: Download the Dataset
```bash
python src/download_data.py --output_dir datasets
```

### Step 2: Run the Sparse Retriever (BM25)
```bash
python src/sparse_retriever.py --data_dir datasets/scifact --output_file results/sparse_results.json
```

### Step 3: Run the Dense Retriever (FAISS)
(Note: This uses all-MiniLM-L6-v2. A GPU environment is highly recommended for the embedding generation phase).

```bash
python src/dense_retriever.py --data_dir datasets/scifact --output_file results/dense_results.json
```

### Step 4: Evaluate the Results
```bash
python evaluation.py datasets/scifact results/sparse_results.json
python evaluation.py datasets/scifact results/dense_results.json
```

## 3. Discussion of Results and Trade-offs

After evaluating both models on the SciFact test split, the results were as follows:

- **Sparse (BM25):** nDCG@10: 0.5597 | Recall@100: 0.7929
- **Dense (FAISS):** nDCG@10: 0.6451 | Recall@100: 0.9250

### Which performed better and why?
The Dense Retriever significantly outperformed the Sparse Retriever across all metrics. The most notable improvement was in Recall@100, jumping from ~79% to ~92.5%. The SciFact dataset involves verifying claims against scientific papers. Claims often paraphrase the actual text of the paper. BM25 relies strictly on exact lexical matching; if the claim uses a synonym not present in the paper, BM25 fails to retrieve it (vocabulary mismatch). The Dense Retriever (using all-MiniLM-L6-v2) projects both the query and document into a shared semantic space, allowing it to easily map paraphrased claims to the correct source document.

### Performance Trade-offs (Systems Perspective)
While Dense retrieval wins on retrieval quality, it introduces severe systems-level bottlenecks:

1. **Compute/Speed:** BM25 indexing is a lightweight CPU operation involving basic tokenization and frequency counting; it indexed the 5,000+ documents nearly instantaneously. Conversely, passing the corpus through a Transformer architecture for dense embeddings is highly compute-bound. Without hardware acceleration (falling back to a standard CPU), generating the dense embeddings took several minutes.

2. **Memory Footprint:** BM25 uses an inverted index, which is highly memory-efficient for sparse, high-dimensional spaces. The Dense model requires storing a dense 384-dimensional float32 vector for every single document in a FAISS index. While manageable for the 5K documents in SciFact, scaling this to millions of documents requires dedicated, high-RAM vector databases.

Ultimately, for a RAG pipeline requiring high factual accuracy, the computational overhead of Dense retrieval is a necessary trade-off to ensure the generative model is fed the correct semantic context.
