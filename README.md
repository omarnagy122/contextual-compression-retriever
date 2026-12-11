# Contextual Compression Retriever

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarnagy122/contextual-compression-retriever/blob/main/notebooks/contextual_compression_retriever.ipynb)

Retrieved chunks often contain a lot of text that is irrelevant to the question. This notebook measures how different **contextual compression** strategies in LangChain clean up the retrieved context before it reaches the LLM.

Corpus: the *State of the Union* sample text from LangChain's early docs (downloaded at run time).
Setup: `CharacterTextSplitter` (chunk 500, overlap 100) → `all-MiniLM-L6-v2` embeddings → FAISS retriever → `RetrievalQA` with Groq.

## Strategies compared

| Strategy | What it does | LLM calls |
|---|---|---|
| Baseline | Plain FAISS retriever | none (retrieval) |
| `LLMChainExtractor` | LLM extracts only the relevant sentences from each chunk | one per chunk |
| `LLMChainFilter` | LLM keeps or drops whole chunks | one per chunk |
| `EmbeddingsFilter` (threshold 0.7) | Drops chunks below a similarity threshold | none |
| `DocumentCompressorPipeline` | splitter → `EmbeddingsRedundantFilter` → `EmbeddingsFilter` (0.76) | none |

The notebook also compares the **character length** of the context before and after compression and runs `RetrievalQA` on top of the compressed retriever.

## Run it

1. Open in Colab (badge above).
2. Add a Colab secret `GROQ_API_KEY` and enable notebook access.
3. Run all cells. The text file is fetched with `wget` from the LangChain GitHub repository.

## Notes

- Colab-first (`google.colab.userdata`); replace with `os.environ` to run locally.
- `max_tokens=256` is set on the LLM, which keeps answers short.
- Cells that print comparison data were re-pointed to the right variables; their saved outputs were cleared, so re-run those cells to refresh them.
- `requirements.txt` is unpinned; pin it with `pip freeze` after a successful run.

## License

MIT, see [LICENSE](LICENSE).
