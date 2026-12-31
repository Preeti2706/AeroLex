"""Make the Qwen3 vectors for the model comparison, in an environment of its own.

WHAT: Saves vectors for all passages and all search questions.
WHY:  Qwen3 needs PyTorch and an older version of a package that the other local models
      use. Its own environment keeps the project environment unchanged.
HOW:  Uses the model's built-in question prompt; passages get none, as the model card
      says. Saves every batch, so it can be stopped and started again.
MATH: similarity = question vector . passage vector (both have length 1)
DOCS: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B

Set up once (Windows CMD):
    python -m venv data\\venv-qwen
    data\\venv-qwen\\Scripts\\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    data\\venv-qwen\\Scripts\\python -m pip install sentence-transformers pydantic-settings httpx
Run:
    set PYTHONPATH=src
    data\\venv-qwen\\Scripts\\python experiments\\embed_qwen.py
"""

import csv
import logging
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from aerolex.search.passages import load_passages
from aerolex.search.vectors import VectorStore, batches, vector_text

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-Embedding-0.6B"
THREADS = 3  # leave one processor core free


def main() -> None:
    """Make the missing vectors, questions first."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(THREADS)
    # The model comes in bfloat16, which was many times slower on this processor.
    model = SentenceTransformer(
        MODEL,
        device="cpu",
        cache_folder="data/models",
        model_kwargs={"dtype": torch.float32},
    )
    store = VectorStore(MODEL)
    with Path("evals/datasets/search_questions.csv").open(encoding="utf-8", newline="") as file:
        questions = [row["question"] for row in csv.DictReader(file)]
    passages = [vector_text(passage) for passage in load_passages()]
    logger.info("The model reads up to %s tokens", model.max_seq_length)
    for input_type, prompt, texts in (("query", "query", questions), ("document", None, passages)):
        waiting = list(batches(store.missing(texts, input_type)))
        for number, batch in enumerate(waiting, start=1):
            rows = model.encode(
                batch,
                prompt_name=prompt,
                batch_size=4,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            store.add(batch, np.asarray(rows, dtype=np.float32), input_type)
            logger.info("%s: batch %d of %d saved", input_type, number, len(waiting))
        store.matrix(texts, input_type)  # stops if anything is missing
    logger.info("Complete: %d passages, %d questions", len(passages), len(questions))


if __name__ == "__main__":
    main()
