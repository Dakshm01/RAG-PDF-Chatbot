# PDF RAG Chatbot

Upload your PDFs and ask questions about them. This app uses Retrieval-Augmented Generation (RAG) with a small open-source model, [TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0), and runs entirely on your own machine. There are no API keys, no paid services, and your documents never leave your computer.

<img width="1920" height="946" alt="Screenshot (10)" src="https://github.com/user-attachments/assets/1b588a75-0985-4632-8307-0f041e049000" />


## How it works

Instead of asking the model to answer from memory, the app first finds the parts of your documents that are relevant to the question, then gives them to the model as context.

1. **Load:** each uploaded PDF is read page by page with `PyPDFLoader`.
2. **Split:** the text is cut into overlapping chunks (800 characters, 100 overlap) with `RecursiveCharacterTextSplitter`.
3. **Embed and store:** each chunk is turned into a vector by a Hugging Face sentence-transformers embedding model and saved in a local [Chroma](https://www.trychroma.com) database (the `db` folder).
4. **Retrieve:** when you ask a question, the app searches the database for the 3 most relevant chunks using MMR (maximal marginal relevance), which avoids returning near-duplicate chunks.
5. **Generate:** the retrieved chunks and your question go into a prompt, and TinyLlama writes the answer. If the answer isn't in the context, the model is told to say so.

## Features

- Upload one or more PDFs from the sidebar
- Ask questions in a chat interface
- Documents are saved between sessions, so you only upload each file once
- Re-uploading the same file replaces its chunks instead of creating duplicates
- Runs fully offline after the models have downloaded
- Works on CPU, and uses a GPU if you install PyTorch with CUDA

## Tech stack

| Part | Used for |
| --- | --- |
| [Streamlit](https://streamlit.io) | Web interface |
| [LangChain](https://www.langchain.com) | Document loading, splitting, retrieval and prompts |
| [TinyLlama 1.1B Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | Answer generation |
| [sentence-transformers](https://www.sbert.net) via `langchain-huggingface` | Text embeddings |
| [Chroma](https://www.trychroma.com) | Local vector database |
| [pypdf](https://pypi.org/project/pypdf/) | Reading PDF text |
| [uv](https://docs.astral.sh/uv/) | Dependency management |

## Requirements

- Python 3.10 or newer
- About 5 GB of free disk space (models download on first run)
- At least 8 GB of RAM recommended
- Internet connection for the first run, to download the models
- Optional: an NVIDIA GPU for faster answers

## Installation

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it:

   ```bash
   pip install uv
   ```

2. Clone the repository:

   ```bash
   git clone https://github.com/Dakshm01/pdf-rag-chatbot.git
   cd pdf-rag-chatbot
   ```

3. Install the dependencies:

   ```bash
   uv sync
   ```

## Usage

Start the app:

```bash
uv run streamlit run rag_app.py
```

Then open <http://localhost:8501> if your browser doesn't open on its own.

1. In the sidebar, upload one or more PDF files.
2. Click **Add to knowledge base** and wait for the confirmation.
3. Ask questions in the chat box.

The first launch downloads TinyLlama and the embedding model, so it can take a few minutes. Later launches start much faster.

> Always start the app with `streamlit run`. Running `python rag_app.py` directly will not open the interface.

## Project structure

```
.
├── rag_app.py        # Streamlit app: upload, indexing, retrieval and chat
├── pyproject.toml    # Project dependencies
├── uv.lock           # Locked dependency versions
├── README.md
├── .gitignore
└── db/               # Created at runtime, holds your indexed documents (not committed)
```

## Configuration

Settings you may want to change in `rag_app.py`:

| Setting | Default | What it does |
| --- | --- | --- |
| `chunk_size` | 800 | Size of each text chunk in characters |
| `chunk_overlap` | 100 | Characters shared between neighbouring chunks |
| `k` | 3 | Number of chunks given to the model per question |
| `fetch_k` | 10 | Candidate chunks considered before MMR picks `k` |
| `max_new_tokens` | 400 | Maximum length of each answer |
| `temperature` | 0.5 | Lower is more predictable, higher is more creative |

TinyLlama can only handle about 2,000 tokens at once, so if you raise `k` or `chunk_size` a lot, the context may no longer fit.

## Resetting your documents

Your indexed documents are stored in the `db` folder. To start fresh, stop the app and delete that folder.

## Troubleshooting

**`ModuleNotFoundError` for `langchain_community`, `sentence_transformers` or similar**
The package is missing from the Python you are running. Use `uv run streamlit run rag_app.py`, which always uses the project's own environment.

**`PyTorch was not found` or `requires PyTorch >= 2.6`**
Run `uv add torch`, then start the app with `uv run`.

**`missing ScriptRunContext` warnings and no page in the browser**
The app was started with `python`. Use `streamlit run` instead.

**"No readable text found" after uploading**
The PDF is probably scanned (pages are images). This app reads text only and has no OCR.

**File names with spaces**
Wrap the name in quotes when running it, for example `uv run streamlit run "my app.py"`, or rename the file.

**Answers are slow**
TinyLlama is running on CPU. This is normal on laptops. Lower `max_new_tokens` or use a GPU.

## Limitations

- TinyLlama is a very small model. Its answers can be incomplete or wrong even when the right passage was retrieved, so always check important answers against the document.
- The chatbot has no memory. Each answer is based only on your latest question.
- Only text-based PDFs are supported. Scanned documents, tables and images are not handled well.
- The app doesn't show which pages an answer came from.

## Ideas for improvement

- Show the source file and page number for each answer
- Add conversation memory so follow-up questions work
- Stream answers word by word
- Try a stronger small model and compare answer quality
- Add OCR for scanned PDFs

## Acknowledgements

- [TinyLlama](https://github.com/jzhang38/TinyLlama) by the TinyLlama team
- [Streamlit](https://streamlit.io), [LangChain](https://www.langchain.com), [Chroma](https://www.trychroma.com) and [Hugging Face](https://huggingface.co)

## License

This project is released under the MIT License. Add a `LICENSE` file to the repository to make it official.

## Author

Daksh Manav
