# Tutor Virtual de Unidade Curricular — RAG Híbrido (ChromaDB + Rank BM25 + Ollama + Streamlit)

Protótipo de **Assistente Virtual Inteligente local** focado numa **única Unidade Curricular** (*Introdução à Inteligência Artificial* — Mestrado em Inteligência Artificial, Universidade do Minho, 2026/2027).

## Funcionalidades Principais
- **RAG Híbrido (`db_manager.py`):** combina pesquisa semântica no **ChromaDB** (`dados/chroma_db/`, `nomic-embed-text`) com pesquisa lexical exata **Rank BM25** (`rank-bm25`) sobre os *chunks* guardados no **SQLite** (`dados/tutor_ia.db`), fundidos via **Reciprocal Rank Fusion (RRF)**.
- **Comparação de estratégias no Streamlit:** seletor para alternar entre `Híbrido (ChromaDB + BM25)`, `Vetorial (ChromaDB)` e `BM25 (Lexical)`.
- **Regra determinística de abstenção (gate de confiança):** evita respostas inventadas quando nenhum excerto relevante é recuperado.
- **Execução local resiliente:** *streaming* de tokens, `qwen2.5:3b` por omissão, filtro de modelos de *embeddings* e tratamento detalhado de `400 Bad Request` / `Read timed out`.

## Instalação e Execução

### Windows (PowerShell)
```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Linux / macOS
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Licença
MIT (ver `LICENSE`).
