# Relatório — Trabalho Prático Individual
**Unidade Curricular:** Introdução à Inteligência Artificial (UMinho, 2026/2027)  
**Tema:** Educação — Tutor Virtual Inteligente com RAG Híbrido (ChromaDB + Rank BM25 + Ollama Local)

## 1. Resumo
Este relatório descreve o desenvolvimento de um tutor virtual focado numa única unidade curricular (*Introdução à Inteligência Artificial*, Mestrado em Inteligência Artificial da Universidade do Minho), integrando **RAG híbrido** (ChromaDB + Rank BM25 fundidos via *Reciprocal Rank Fusion* — RRF), **gate determinístico de abstenção** e execução local via Ollama.

## 2. Arquitetura de Persistência e RAG Híbrido (`db_manager.py`)
- **SQLite (`dados/tutor_ia.db`):** tabelas `documentos` (metadados) e `chunks` (texto extraído com `pypdf`, chave estrangeira `ON DELETE CASCADE`) para indexação lexical com `BM25Okapi`.
- **ChromaDB (`dados/chroma_db/`):** coleção persistente `uc_conteudos_pdf` com distância de cosseno (`hnsw:space: cosine`) e *embeddings* locais via Ollama (`nomic-embed-text`).
- **Fusão Híbrida (RRF):** combina os *rankings* vetorial e BM25 com `rrf_k = 60`, permitindo comparar os três modos (`Híbrido`, `Vetorial` e `BM25`) diretamente na interface.

## 3. Incidentes Técnicos Observados e Mitigações
- **`Read timed out (read timeout=180)`:** mitigado com *streaming* de tokens (`chat_ollama_stream`), modelo padrão `qwen2.5:3b`, `num_ctx=2048`, `num_predict=512` e janela deslizante de 6 mensagens.
- **`400 Bad Request` em `/api/chat`:** mitigado com filtro de modelos de *embeddings*, sanitização de mensagens, fallback automático sem opções extras e registo detalhado da resposta HTTP.

## Anexo — Declaração de Utilização de Ferramentas de IA
- **Ollama / LLMs locais (`qwen2.5:3b`, `nomic-embed-text`):** inferência local e geração de *embeddings* no protótipo.
- **Assistente de IA (Gemini):** apoio na integração do Rank BM25 com RRF, simplificação para unidade curricular única, correção defensiva de erros e rascunho do relatório (sujeito a revisão e validação do autor).
