# Textbook Chapter Chatbot (RAG)

A chatbot that answers students' questions about a textbook chapter, using only the text of the chapter.

**Team:** Zakaria, Salma

| File | Content | Presenter |
|---|---|---|
| `indexing.py` | PDF loading, chunking, embeddings, ChromaDB, retrieval | Zakaria |
| `generation.py` | Prompt, language model, handling unrelated questions | Salma |
| `app.py` | Streamlit interface | Salma |
| `evaluate.py` | Test questions and evaluation | Zakaria (Q1-5), Salma (Q6-12) |
| `data/chapter3_scheduling.pdf` | Selected textbook chapter | |
| `report.docx` | Short report | |

## Run (Windows, Python 3.11 to 3.13)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put your key from https://console.groq.com/keys in `.env`, then:

```
streamlit run app.py
python evaluate.py
```

## Textbook

Chapter 3 (Scheduling), extracted without changes to its text from *Operating Systems and Middleware: Supporting Controlled Interaction*, Revised Edition 1.3.1, by Max Hailperin.
Source: https://github.com/Max-Hailperin/Operating-Systems-and-Middleware--Supporting-Controlled-Interaction
License: [CC BY-SA 3.0](http://creativecommons.org/licenses/by-sa/3.0/)
