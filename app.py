import time
import requests
import streamlit as st
from db_manager import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_MAX_DISTANCE,
    contar_chunks_sqlite,
    contar_vetores_chroma,
    extrair_e_guardar_pdf,
    init_db,
    listar_documentos,
    pesquisar_chunks_relevantes,
    remover_documento,
)
from tutor_core import (
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    MENSAGEM_ABSTENCAO,
    UC_NOME_PADRAO,
    carregar_ementa,
    chat_ollama,
    chat_ollama_stream,
    construir_system_prompt,
    registar_interacao,
    verificar_ollama,
)

MAX_HISTORICO_MENSAGENS = 6  # Limita o prefill enviado ao Ollama

init_db()

st.set_page_config(
    page_title="Tutor Virtual UC — RAG Híbrido (ChromaDB + BM25)",
    page_icon="🎓",
    layout="wide",
)
st.title(f"🎓 Tutor Virtual — {UC_NOME_PADRAO}")
st.caption("Ollama Local + RAG Híbrido (ChromaDB + Rank BM25 via RRF) + Gate de Abstenção")

estado_ollama = verificar_ollama()

with st.sidebar:
    st.header("Configuração do Tutor")
    if estado_ollama["online"]:
        st.success("Ollama ativo em localhost:11434")
    else:
        st.error(f"Ollama indisponível: {estado_ollama['erro']}")

    modelos_disp = estado_ollama.get("modelos_chat") or estado_ollama["modelos"] or [DEFAULT_MODEL]
    modelo = st.selectbox("Modelo de geração (LLM)", options=modelos_disp, index=0)
    embed_model = st.text_input("Modelo de embeddings (Ollama)", value=DEFAULT_EMBED_MODEL)

    uc_nome = st.text_input("Unidade Curricular", value=UC_NOME_PADRAO)
    nivel = st.selectbox("Nível do estudante", ["Iniciante", "Intermédio", "Avançado"], index=1)
    modo = st.radio(
        "Modo pedagógico",
        ["Explicar Conteúdo", "Propor Exercício", "Feedback Personalizado"],
    )
    temperatura = st.slider("Temperatura", 0.0, 1.0, 0.4, 0.1)

    with st.expander("RAG Híbrido & Regra de Abstenção", expanded=True):
        modo_pesquisa = st.selectbox(
            "Estratégia de recuperação",
            [
                "Híbrido (ChromaDB + BM25)",
                "Vetorial (ChromaDB)",
                "BM25 (Lexical)",
            ],
            index=0,
        )
        modo_estrito = st.checkbox(
            "Modo estrito (abster-se se fora dos PDFs)",
            value=True,
            help="Quando ativo e nenhum excerto relevante for encontrado, responde com a mensagem de abstenção sem chamar o LLM.",
        )
        max_distance = st.slider(
            "Limiar máx. de distância (cosseno)",
            0.10,
            1.20,
            DEFAULT_MAX_DISTANCE,
            0.05,
            help="Valores menores = mais rigoroso. Apenas excertos vetoriais com distância <= limiar são aceites.",
        )
        top_k_rag = st.slider("Excertos por pergunta (top_k)", 0, 6, 3)

    with st.expander("Desempenho (evitar timeouts)"):
        usar_stream = st.checkbox("Ativar streaming", value=True)
        num_ctx = st.select_slider("Janela de contexto (num_ctx)", [1024, 2048, 4096], value=DEFAULT_NUM_CTX)
        num_predict = st.slider("Máx. tokens da resposta (num_predict)", 128, 1024, DEFAULT_NUM_PREDICT, 64)

    ementa_texto = st.text_area(
        "Ementa / Conteúdos da UC",
        value=carregar_ementa(),
        height=160,
    )

    if st.button("Limpar conversa"):
        st.session_state.historico = []
        st.rerun()

tab_chat, tab_bd = st.tabs(["💬 Tutor Chat (RAG Híbrido)", "📚 Base de Dados da UC (PDFs)"])

with tab_bd:
    st.subheader(f"Submeter e indexar PDFs — {uc_nome}")
    st.write(
        "Os PDFs submetidos são extraídos página a página, guardados no **SQLite (`dados/tutor_ia.db`)** "
        f"para pesquisa lexical **Rank BM25**, e vetorizados via Ollama (`{embed_model}`) no **ChromaDB (`dados/chroma_db/`)**."
    )
    col_m1, col_m2 = st.columns(2)
    total_chunks_sql = contar_chunks_sqlite()
    total_vetores = contar_vetores_chroma(embed_model=embed_model)
    col_m1.metric("Chunks indexados (SQLite / BM25)", total_chunks_sql)
    if total_vetores is not None:
        col_m2.metric("Vetores indexados (ChromaDB)", total_vetores)
    else:
        col_m2.warning(f"ChromaDB indisponível com `{embed_model}` (`ollama pull {embed_model}`)")

    ficheiros_upload = st.file_uploader(
        "Carregar um ou mais PDFs da UC",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if ficheiros_upload and st.button("Indexar PDFs (ChromaDB + BM25)"):
        for f in ficheiros_upload:
            try:
                with st.spinner(f"A indexar {f.name} no SQLite e no ChromaDB..."):
                    res = extrair_e_guardar_pdf(
                        f.name,
                        f.getvalue(),
                        embed_model=embed_model,
                    )
                st.success(
                    f"Indexado: **{res['nome_ficheiro']}** ({res['num_paginas']} páginas, {res['num_chunks']} chunks)."
                )
            except Exception as exc:
                st.error(
                    f"Erro ao processar {f.name}: {exc}. "
                    f"Verifica se o Ollama tem o modelo `{embed_model}` (`ollama pull {embed_model}`)."
                )

    st.divider()
    st.subheader("Documentos indexados nesta UC")
    docs_uc = listar_documentos()
    if not docs_uc:
        st.info("Ainda não há PDFs submetidos para esta Unidade Curricular.")
    else:
        for doc in docs_uc:
            col1, col2, col3, col4 = st.columns([4, 2, 2, 1])
            col1.write(f"📄 **{doc['nome_ficheiro']}**")
            col2.write(f"{doc['num_paginas']} págs. | {doc['num_chunks']} chunks")
            col3.write(doc["criado_em"])
            if col4.button("Remover", key=f"del_{doc['id']}"):
                remover_documento(int(doc["id"]), embed_model=embed_model)
                st.rerun()

with tab_chat:
    if "historico" not in st.session_state:
        st.session_state.historico = []

    for msg in st.session_state.historico:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt_utilizador = st.chat_input(
        f"Escreve uma dúvida sobre '{uc_nome}' (modo: {modo_pesquisa})..."
    )

    if prompt_utilizador:
        st.session_state.historico.append({"role": "user", "content": prompt_utilizador})
        with st.chat_message("user"):
            st.markdown(prompt_utilizador)

        chunks_encontrados = []
        min_distancia = None
        max_bm25 = 0.0
        if top_k_rag > 0:
            try:
                chunks_encontrados, min_distancia, max_bm25 = pesquisar_chunks_relevantes(
                    prompt_utilizador,
                    top_k=top_k_rag,
                    modo_pesquisa=modo_pesquisa,
                    max_distance=max_distance,
                    embed_model=embed_model,
                )
            except Exception as exc:
                st.warning(
                    f"Pesquisa ({modo_pesquisa}) indisponível ({exc}). A responder apenas com a ementa."
                )

        # Gate determinístico de abstenção quando não há excertos relevantes
        if modo_estrito and top_k_rag > 0 and not chunks_encontrados:
            with st.chat_message("assistant"):
                st.warning(MENSAGEM_ABSTENCAO)
                st.caption(
                    f"Gate de confiança ativado | Pesquisa: {modo_pesquisa} | "
                    f"Min. dist. vetorial: {min_distancia} (limiar: {max_distance}) | Máx. BM25: {max_bm25}"
                )
                st.session_state.historico.append({"role": "assistant", "content": MENSAGEM_ABSTENCAO})
                registar_interacao(
                    {
                        "uc": uc_nome,
                        "modelo": modelo,
                        "embed_model": embed_model,
                        "modo": modo,
                        "modo_pesquisa": modo_pesquisa,
                        "nivel": nivel,
                        "pergunta": prompt_utilizador,
                        "resposta": MENSAGEM_ABSTENCAO,
                        "latencia_s": 0.0,
                        "eval_count": 0,
                        "stream": False,
                        "num_ctx": num_ctx,
                        "fontes_pdf": [],
                        "rag_vazio": True,
                        "min_distancia": min_distancia,
                        "max_bm25": max_bm25,
                        "max_distance": max_distance,
                        "abstencao_gate": True,
                    }
                )
        else:
            contexto_pdfs = "\n\n".join(
                f"[Fonte: {c['nome_ficheiro']} | pág. {c['pagina']} | origem: {c.get('origem')}]\n{c['conteudo']}"
                for c in chunks_encontrados
            )
            fontes_unicas = sorted({f"{c['nome_ficheiro']} (p.{c['pagina']})" for c in chunks_encontrados})

            system_msg = {
                "role": "system",
                "content": construir_system_prompt(
                    ementa_texto,
                    modo,
                    nivel,
                    uc_nome,
                    contexto_pdfs,
                    modo_estrito=modo_estrito,
                ),
            }
            historico_recente = st.session_state.historico[-MAX_HISTORICO_MENSAGENS:]
            mensagens_api = [system_msg] + historico_recente

            with st.chat_message("assistant"):
                try:
                    inicio = time.perf_counter()
                    if usar_stream:
                        resposta = st.write_stream(
                            chat_ollama_stream(
                                mensagens_api,
                                modelo=modelo,
                                temperatura=temperatura,
                                num_ctx=num_ctx,
                                num_predict=num_predict,
                            )
                        )
                        latencia = round(time.perf_counter() - inicio, 2)
                        eval_count = None
                    else:
                        with st.spinner("A gerar resposta local no Ollama..."):
                            resultado = chat_ollama(
                                mensagens_api,
                                modelo=modelo,
                                temperatura=temperatura,
                                num_ctx=num_ctx,
                                num_predict=num_predict,
                            )
                            resposta = str(resultado["resposta"])
                            latencia = resultado["latencia_s"]
                            eval_count = resultado["eval_count"]
                            st.markdown(resposta)

                    info_fontes = f" | Fontes: {', '.join(fontes_unicas)}" if fontes_unicas else ""
                    st.caption(
                        f"Modelo: {modelo} | Pesquisa: {modo_pesquisa} | Latência: {latencia}s | "
                        f"Min. dist.: {min_distancia} | Máx. BM25: {max_bm25}{info_fontes}"
                    )
                    st.session_state.historico.append({"role": "assistant", "content": resposta})
                    registar_interacao(
                        {
                            "uc": uc_nome,
                            "modelo": modelo,
                            "embed_model": embed_model,
                            "modo": modo,
                            "modo_pesquisa": modo_pesquisa,
                            "nivel": nivel,
                            "pergunta": prompt_utilizador,
                            "resposta": resposta,
                            "latencia_s": latencia,
                            "eval_count": eval_count,
                            "stream": usar_stream,
                            "num_ctx": num_ctx,
                            "fontes_pdf": fontes_unicas,
                            "rag_vazio": len(chunks_encontrados) == 0,
                            "min_distancia": min_distancia,
                            "max_bm25": max_bm25,
                            "max_distance": max_distance,
                            "abstencao_gate": False,
                        }
                    )
                except requests.exceptions.ReadTimeout:
                    st.error(
                        "Tempo limite excedido ao aguardar o Ollama (`Read timed out`). "
                        "Tenta: (1) ativar o streaming, (2) selecionar `qwen2.5:3b`, "
                        "(3) reduzir `num_ctx`/`num_predict` na barra lateral ou (4) verificar `ollama ps` no terminal."
                    )
                except Exception as exc:
                    st.error(f"Erro ao comunicar com o Ollama: {exc}")
