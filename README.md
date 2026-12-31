================================================================================
TUTOR VIRTUAL INTELIGENTE — INTRODUÇÃO À INTELIGÊNCIA ARTIFICIAL (UMinho)
Versão: Streamlit Web App com RAG Híbrido (Ollama + ChromaDB + Rank BM25)
Ano Letivo: 2026/2027
================================================================================

1. PRÉ-REQUISITOS
--------------------------------------------------------------------------------
- Sistema Operativo: Windows 10/11, Linux ou macOS.
- Python: versão 3.10 ou superior (com pip e venv).
- Ollama: instalado e em execução em http://localhost:11434
  (Download oficial: https://ollama.com)
- Espaço em disco recomendado: mínimo 5 GB livres para os modelos locais.
- Hardware recomendado:
  * CPU (Windows/Linux/macOS): modelo leve qwen2.5:3b (por omissão).
  * GPU (VRAM >= 8 GB): opcionalmente qwen2.5:7b.


2. DESCARREGAR OS MODELOS LOCAIS NO OLLAMA
--------------------------------------------------------------------------------
Com o Ollama instalado e ativo, abre um terminal e executa:

    ollama pull qwen2.5:3b
    ollama pull nomic-embed-text

Para confirmar que os modelos foram descarregados corretamente:

    ollama list


3. INSTALAÇÃO DAS DEPENDÊNCIAS PYTHON
--------------------------------------------------------------------------------
Navega até à pasta descomprimida do projeto (onde está o ficheiro app.py):

[Windows — PowerShell]
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

(Nota: se o PowerShell bloquear a ativação do ambiente virtual, executa primeiro:
 Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser)

[Linux / macOS — Terminal]
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt


4. EXECUÇÃO DA APLICAÇÃO
--------------------------------------------------------------------------------
Com o ambiente virtual ativo e o Ollama a correr em segundo plano:

    streamlit run app.py

A aplicação abrirá automaticamente no browser (normalmente em):
    http://localhost:8501

(Opcional) Para visualização estática sem Ollama, podes abrir o ficheiro
index.html diretamente no browser.


5. GUIA RÁPIDO DE UTILIZAÇÃO
--------------------------------------------------------------------------------
1) Na barra lateral, verifica se o estado indica "Ollama ativo em localhost:11434".
2) Seleciona o modelo de geração (qwen2.5:3b) e mantém o modelo de embeddings
   como nomic-embed-text.
3) Acede ao separador "Base de Dados da UC (PDFs)":
   - Carrega um ou mais PDFs da unidade curricular.
   - Clica em "Indexar PDFs (ChromaDB + BM25)".
   - Confirma as contagens de chunks no SQLite (BM25) e vetores no ChromaDB.
4) Acede ao separador "Tutor Chat (RAG Híbrido)":
   - Escolhe o modo pedagógico: Explicar Conteúdo, Propor Exercício ou
     Feedback Personalizado.
   - Escolhe a estratégia de recuperação:
     * Híbrido (ChromaDB + BM25) — recomendado
     * Vetorial (ChromaDB)
     * BM25 (Lexical)
   - Mantém o "Modo estrito" ativo para que o gate determinístico evite
     respostas inventadas fora dos materiais indexados.


6. MÉTRICAS E LOGS DE AVALIAÇÃO UX
--------------------------------------------------------------------------------
Os logs das sessões são gravados automaticamente em formato JSONL em:
    avaliacao_ux/logs/sessao_AAAAMMDD.jsonl

Para gerar o resumo de métricas (latência média, abstenções, etc.), executa:
    python avaliacao_ux/metricas_resumo.py


7. RESOLUÇÃO RÁPIDA DE PROBLEMAS
--------------------------------------------------------------------------------
- Erro "Ollama indisponível":
  Verifica se a aplicação Ollama está aberta e responde em http://localhost:11434.

- Erro "Read timed out":
  1) Ativa a opção "Ativar streaming" na barra lateral.
  2) Utiliza o modelo qwen2.5:3b.
  3) Reduz num_ctx (ex.: 1024 ou 2048) e num_predict (ex.: 256 ou 512).
  4) Verifica no terminal o estado da memória com: ollama ps

- Erro "400 Bad Request":
  1) Garante que o modelo de geração selecionado não é um modelo de embeddings
     (ex.: não selecionar nomic-embed-text como LLM de chat).
  2) Clica em "Limpar conversa" e tenta novamente.

- PDF sem texto extraído:
  PDFs digitalizados apenas como imagem (sem camada de texto/OCR) não podem ser
  lidos pelo pypdf. Utiliza PDFs com texto selecionável.
================================================================================