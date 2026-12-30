import re
import sqlite3
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

DB_PATH = Path("dados/tutor_ia.db")
CHROMA_DIR = Path("dados/chroma_db")
CHROMA_COLLECTION_NAME = "uc_conteudos_pdf"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
DEFAULT_MAX_DISTANCE = 0.65  # Limiar de distância de cosseno (menor = mais semelhante)
DEFAULT_RRF_K = 60


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_chroma_collection(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_embed_url: str = OLLAMA_EMBED_URL,
):
    """Obtém ou cria a coleção persistente no ChromaDB usando embeddings locais do Ollama."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url=ollama_embed_url,
        model_name=embed_model,
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )


def init_db(db_path: Path = DB_PATH) -> None:
    """Cria as tabelas de metadados e chunks (para BM25) em SQLite."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documentos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nome_ficheiro TEXT NOT NULL,
                num_paginas INTEGER DEFAULT 0,
                num_chunks INTEGER DEFAULT 0,
                tamanho_bytes INTEGER DEFAULT 0,
                criado_em TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_uid TEXT UNIQUE NOT NULL,
                documento_id INTEGER NOT NULL,
                pagina INTEGER,
                conteudo TEXT NOT NULL,
                FOREIGN KEY (documento_id) REFERENCES documentos(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(documento_id);
            """
        )


def _dividir_em_chunks(texto: str, tamanho: int = 800, overlap: int = 120) -> List[str]:
    texto_limpo = re.sub(r"\s+", " ", texto).strip()
    if not texto_limpo:
        return []
    chunks = []
    inicio = 0
    while inicio < len(texto_limpo):
        fim = inicio + tamanho
        chunks.append(texto_limpo[inicio:fim].strip())
        if fim >= len(texto_limpo):
            break
        inicio = max(0, fim - overlap)
    return chunks


def _tokenizar(texto: str) -> List[str]:
    stopwords = {
        "que", "para", "com", "como", "uma", "uns", "das", "dos", "sobre",
        "qual", "quais", "por", "mais", "entre", "este", "esta", "isso",
        "não", "nao", "ser", "são", "sao", "num", "numa", "pela", "pelo",
    }
    tokens = re.findall(r"[\wÀ-ÿ]+", texto.lower())
    return [t for t in tokens if len(t) > 1 and t not in stopwords]


def extrair_e_guardar_pdf(
    nome_ficheiro: str,
    conteudo_bytes: bytes,
    db_path: Path = DB_PATH,
    chroma_dir: Path = CHROMA_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> Dict[str, object]:
    """Extrai texto página a página, guarda metadados + chunks no SQLite (BM25) e vetores no ChromaDB."""
    init_db(db_path)
    reader = PdfReader(BytesIO(conteudo_bytes))
    num_paginas = len(reader.pages)

    registos_chunks: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        texto_pag = page.extract_text() or ""
        for ch in _dividir_em_chunks(texto_pag):
            registos_chunks.append((idx, ch))

    agora = datetime.now().isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documentos (nome_ficheiro, num_paginas, num_chunks, tamanho_bytes, criado_em)
            VALUES (?, ?, ?, ?, ?)
            """,
            (nome_ficheiro, num_paginas, len(registos_chunks), len(conteudo_bytes), agora),
        )
        doc_id = cur.lastrowid

        chunk_uids = [f"doc_{doc_id}_chunk_{i}" for i in range(len(registos_chunks))]
        conn.executemany(
            """
            INSERT INTO chunks (chunk_uid, documento_id, pagina, conteudo)
            VALUES (?, ?, ?, ?)
            """,
            [(uid, doc_id, pag, txt) for uid, (pag, txt) in zip(chunk_uids, registos_chunks)],
        )

    if registos_chunks:
        collection = get_chroma_collection(
            chroma_dir=chroma_dir,
            embed_model=embed_model,
        )
        documents = [txt for _, txt in registos_chunks]
        metadatas = [
            {
                "documento_id": int(doc_id),
                "nome_ficheiro": nome_ficheiro,
                "pagina": int(pag),
            }
            for pag, _ in registos_chunks
        ]
        collection.add(ids=chunk_uids, documents=documents, metadatas=metadatas)

    return {
        "id": doc_id,
        "nome_ficheiro": nome_ficheiro,
        "num_paginas": num_paginas,
        "num_chunks": len(registos_chunks),
    }


def listar_documentos(db_path: Path = DB_PATH) -> List[Dict[str, object]]:
    init_db(db_path)
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM documentos ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def remover_documento(
    doc_id: int,
    db_path: Path = DB_PATH,
    chroma_dir: Path = CHROMA_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> None:
    """Remove metadados e chunks no SQLite (ON DELETE CASCADE) e os vetores no ChromaDB."""
    init_db(db_path)
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM documentos WHERE id = ?", (doc_id,))

    try:
        collection = get_chroma_collection(
            chroma_dir=chroma_dir,
            embed_model=embed_model,
        )
        collection.delete(where={"documento_id": int(doc_id)})
    except Exception:
        pass


def contar_vetores_chroma(
    chroma_dir: Path = CHROMA_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> Optional[int]:
    try:
        collection = get_chroma_collection(
            chroma_dir=chroma_dir,
            embed_model=embed_model,
        )
        return int(collection.count())
    except Exception:
        return None


def contar_chunks_sqlite(db_path: Path = DB_PATH) -> int:
    init_db(db_path)
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS total FROM chunks").fetchone()
    return int(row["total"]) if row else 0


def pesquisar_bm25(
    pergunta: str,
    top_k: int = 3,
    db_path: Path = DB_PATH,
) -> Tuple[List[Dict[str, object]], float]:
    """Pesquisa lexical exata com Rank BM25 sobre os chunks guardados no SQLite."""
    init_db(db_path)
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.chunk_uid, c.documento_id, c.pagina, c.conteudo, d.nome_ficheiro
            FROM chunks c
            JOIN documentos d ON d.id = c.documento_id
            """
        ).fetchall()

    if not rows:
        return [], 0.0

    corpus_tokens = [_tokenizar(r["conteudo"]) for r in rows]
    query_tokens = _tokenizar(pergunta)
    if not query_tokens:
        return [], 0.0

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    ranqueados = sorted(
        zip(scores, rows),
        key=lambda x: x[0],
        reverse=True,
    )
    max_score = float(ranqueados[0][0]) if ranqueados else 0.0

    itens: List[Dict[str, object]] = []
    for score, r in ranqueados[:top_k]:
        if score <= 0:
            continue
        itens.append(
            {
                "chunk_uid": r["chunk_uid"],
                "conteudo": r["conteudo"],
                "nome_ficheiro": r["nome_ficheiro"],
                "pagina": int(r["pagina"]) if r["pagina"] is not None else "?",
                "documento_id": int(r["documento_id"]),
                "bm25_score": round(float(score), 4),
                "distancia": None,
                "origem": "bm25",
            }
        )
    return itens, round(max_score, 4)


def pesquisar_vetorial(
    pergunta: str,
    top_k: int = 3,
    max_distance: Optional[float] = DEFAULT_MAX_DISTANCE,
    chroma_dir: Path = CHROMA_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> Tuple[List[Dict[str, object]], Optional[float]]:
    """Consulta semântica (RAG vetorial) no ChromaDB usando embeddings do Ollama."""
    collection = get_chroma_collection(
        chroma_dir=chroma_dir,
        embed_model=embed_model,
    )
    total = collection.count()
    if total == 0:
        return [], None

    resultados = collection.query(
        query_texts=[pergunta],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    ids = resultados.get("ids", [[]])[0]
    docs = resultados.get("documents", [[]])[0]
    metas = resultados.get("metadatas", [[]])[0]
    dists = resultados.get("distances", [[]])[0]

    min_dist: Optional[float] = None
    itens: List[Dict[str, object]] = []
    for uid, doc, meta, dist in zip(ids, docs, metas, dists):
        dist_f = round(float(dist), 4) if dist is not None else None
        if dist_f is not None and (min_dist is None or dist_f < min_dist):
            min_dist = dist_f
        if max_distance is not None and dist_f is not None and dist_f > max_distance:
            continue
        itens.append(
            {
                "chunk_uid": uid,
                "conteudo": doc,
                "nome_ficheiro": meta.get("nome_ficheiro", "desconhecido.pdf"),
                "pagina": meta.get("pagina", "?"),
                "documento_id": meta.get("documento_id"),
                "distancia": dist_f,
                "bm25_score": None,
                "origem": "vetorial",
            }
        )
    return itens, min_dist


def pesquisar_chunks_relevantes(
    pergunta: str,
    top_k: int = 3,
    modo_pesquisa: str = "Híbrido (ChromaDB + BM25)",
    max_distance: Optional[float] = DEFAULT_MAX_DISTANCE,
    db_path: Path = DB_PATH,
    chroma_dir: Path = CHROMA_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
    rrf_k: int = DEFAULT_RRF_K,
) -> Tuple[List[Dict[str, object]], Optional[float], float]:
    """
    Executa pesquisa em modo:
      - 'Vetorial (ChromaDB)'
      - 'BM25 (Lexical)'
      - 'Híbrido (ChromaDB + BM25)' usando Reciprocal Rank Fusion (RRF)
    Devolve (chunks_selecionados, min_distancia_vetorial, max_bm25_score).
    """
    if modo_pesquisa == "BM25 (Lexical)":
        itens_bm25, max_bm25 = pesquisar_bm25(pergunta, top_k=top_k, db_path=db_path)
        return itens_bm25, None, max_bm25

    if modo_pesquisa == "Vetorial (ChromaDB)":
        itens_vet, min_dist = pesquisar_vetorial(
            pergunta,
            top_k=top_k,
            max_distance=max_distance,
            chroma_dir=chroma_dir,
            embed_model=embed_model,
        )
        return itens_vet, min_dist, 0.0

    # Modo Híbrido (RRF): combina ranking vetorial + BM25
    candidatos_k = max(top_k * 2, 6)
    itens_vet, min_dist = pesquisar_vetorial(
        pergunta,
        top_k=candidatos_k,
        max_distance=max_distance,
        chroma_dir=chroma_dir,
        embed_model=embed_model,
    )
    itens_bm25, max_bm25 = pesquisar_bm25(
        pergunta,
        top_k=candidatos_k,
        db_path=db_path,
    )

    scores_rrf: Dict[str, float] = {}
    mapa_itens: Dict[str, Dict[str, object]] = {}

    for rank, item in enumerate(itens_vet, start=1):
        uid = str(item["chunk_uid"])
        scores_rrf[uid] = scores_rrf.get(uid, 0.0) + 1.0 / (rrf_k + rank)
        mapa_itens[uid] = dict(item)

    for rank, item in enumerate(itens_bm25, start=1):
        uid = str(item["chunk_uid"])
        scores_rrf[uid] = scores_rrf.get(uid, 0.0) + 1.0 / (rrf_k + rank)
        if uid in mapa_itens:
            mapa_itens[uid]["bm25_score"] = item["bm25_score"]
            mapa_itens[uid]["origem"] = "híbrido (vetorial+bm25)"
        else:
            mapa_itens[uid] = dict(item)

    ordenados = sorted(scores_rrf.items(), key=lambda x: x[1], reverse=True)
    resultado_final: List[Dict[str, object]] = []
    for uid, rrf_score in ordenados[:top_k]:
        reg = mapa_itens[uid]
        reg["rrf_score"] = round(rrf_score, 4)
        resultado_final.append(reg)

    return resultado_final, min_dist, max_bm25
