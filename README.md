# Introduction to Deep Learning, Second Edition: Code

Code for *Introduction to Deep Learning: Neural Networks, Large Language Models and Agentic AI* (Second Edition) by Sandro Scansi and Kristina Šekrst, published by Springer in the series Undergraduate Topics in Computer Science.

The files contain the code as printed in the book, one or more files per chapter.

## Files

| File | Chapter | Contents |
|---|---|---|
| `ch02.py` | 2 | Python examples from Section 2.6 |
| `ch04.py` | 4 | Feedforward neural network (Section 4.7) |
| `ch06.py` | 6 | Convolutional network on MNIST (Section 6.3) |
| `ch07.py` | 7 | Simple recurrent network for next-word prediction (Section 7.6) |
| `ch08.py` | 8 | Stacked denoising autoencoder (Section 8.3) |
| `ch09.py` | 9 | CBOW Word2vec and the PCA plot (Sections 9.3 and 9.4) |
| `ch12.py` | 12 | GAN on MNIST (Listings 12.1 to 12.10) |
| `ch13.py` | 13 | Minimal transformer (Listings 13.1 to 13.11) |
| `ch14_finetuning.py` | 14 | Full fine-tuning of DistilBERT (Listings 14.1 to 14.3) |
| `ch14_lora.py` | 14 | Fine-tuning with LoRA (Listings 14.1, 14.2, 14.4 and 14.5) |
| `ch15_rag.sql` | 15 | pgvector schema (Listings 15.1 and 15.2) |
| `ch15_rag.py` | 15 | Chunking, embedding, search and question answering (Listings 15.3 to 15.5) |
| `ch15_metadata.sql` | 15 | Schema with metadata and filtered search (Listings 15.6 and 15.7) |
| `ch15_knowledge_graph.py` | 15 | Knowledge graph with Neo4j (Listings 15.8 and 15.9) |
| `ch15_agent.py` | 15 | Tool calls inside an agent loop (Listing 15.10) |

## Setup

The code was tested with Python 3.13 and the package versions in `requirements.txt`.

    pip install -r requirements.txt

## What each file needs

- `ch04.py` reads `data.csv` and `new_data.csv`. Create them in the same folder with the contents printed in Section 4.7.
- `ch07.py` reads `tesla.txt` from the same folder. Any English plain-text file works, for example a plain-text edition of Nikola Tesla's *My Inventions* from Project Gutenberg, saved as `tesla.txt`.
- `ch06.py`, `ch08.py` and `ch12.py` download the MNIST dataset on first run.
- `ch14_finetuning.py` and `ch14_lora.py` download DistilBERT and the IMDB dataset from Hugging Face.
- `ch15_rag.py` and `ch15_agent.py` need an OpenAI API key. `ch15_rag.py` and the two SQL files need PostgreSQL with the pgvector extension. `ch15_knowledge_graph.py` needs a running Neo4j server.

## Notes

- `ch15_rag.sql` creates an IVFFlat index with 100 lists, as in Listing 15.2. With pgvector's default of one probed list per query, a search over a small collection (a few hundred chunks or fewer) can return fewer rows than requested. For a small collection, leave out the `CREATE INDEX` statement, or remove an existing index with `DROP INDEX document_chunks_embedding_idx;`. PostgreSQL then compares the query with every chunk and returns complete results.
- `ch15_metadata.sql` ends with a parameterized query (`$1` is the query embedding), so run that query from application code.

## Reporting bugs

Please open an issue at https://github.com/ksekrst/dl-book/issues.
