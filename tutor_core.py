import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional
import requests

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"  # Mais leve para CPU/Windows; alternativa GPU: "qwen2.5:7b"
LOG_DIR = Path("avaliacao_ux/logs")
EMENTA_PATH = Path("ementa.md")
UC_NOME_PADRAO = "Introdução à Inteligência Artificial"
DEFAULT_NUM_CTX = 2048
DEFAULT_NUM_PREDICT = 512
DEFAULT_TIMEOUT = 180
MENSAGEM_ABSTENCAO = (
    "Não encontro essa informação na ementa nem nos PDFs indexados desta Unidade Curricular. "
    "Por favor, reforma a pergunta com base nos conteúdos da UC, submete o PDF relevante ou "
    "desativa o modo estrito na barra lateral."
)

EMBED_KEYWORDS = ("embed", "bge-", "e5-", "minilm", "gte-", "snowflake-arctic-embed")


def carregar_ementa(caminho: Path = EMENTA_PATH) -> str:
    if caminho.exists():
        return caminho.read_text(encoding="utf-8")
    return ""


def verificar_ollama(base_url: str = OLLAMA_BASE_URL) -> Dict[str, object]:
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        modelos = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        modelos_chat = [
            m for m in modelos if not any(k in m.lower() for k in EMBED_KEYWORDS)
        ]
        return {
            "online": True,
            "modelos": modelos,
            "modelos_chat": modelos_chat,
            "erro": None,
        }
    except Exception as exc:
        return {
            "online": False,
            "modelos": [],
            "modelos_chat": [],
            "erro": str(exc),
        }


def construir_system_prompt(
    ementa: str,
    modo: str,
    nivel: str,
    uc_nome: str = UC_NOME_PADRAO,
    contexto_pdfs: str = "",
    modo_estrito: bool = True,
) -> str:
    instrucoes_modo = {
        "Explicar Conteúdo": (
            "Explica o conceito de forma clara, estruturada e progressiva. "
            "Inclui definição intuitiva, exemplo prático e uma verificação rápida de compreensão."
        ),
        "Propor Exercício": (
            "Propõe 1 exercício adequado ao nível indicado (sem revelar logo a solução). "
            "Indica critérios de avaliação e pede ao estudante que tente resolver."
        ),
        "Feedback Personalizado": (
            "Avalia a tentativa do estudante: (1) o que está correto, (2) onde há erro ou lacuna, "
            "(3) dica orientada (Socrática) e (4) próximo passo recomendado."
        ),
    }
    bloco_rag = ""
    if contexto_pdfs.strip():
        bloco_rag = (
            "\n\nExcertos dos PDFs carregados no ChromaDB (fonte prioritária; cita o ficheiro e página):\n"
            f"{contexto_pdfs}"
        )

    regra_abstencao = (
        f"- REGRA ESTRITA: Responde APENAS com base na ementa e nos excertos de PDFs fornecidos. "
        f"Se a informação não constar ou não tiveres certeza, responde exatamente: '{MENSAGEM_ABSTENCAO}'\n"
        if modo_estrito
        else "- Baseia-te preferencialmente na ementa e nos excertos de PDFs fornecidos; se algo não constar, assinala-o explicitamente.\n"
    )

    return (
        f"És um tutor virtual académico da Unidade Curricular '{uc_nome}' "
        f"(Mestrado em Inteligência Artificial, Universidade do Minho).\n"
        f"Nível do estudante: {nivel}.\n"
        f"Modo ativo: {modo}. {instrucoes_modo.get(modo, '')}\n"
        "Regras pedagógicas e éticas:\n"
        f"{regra_abstencao}"
        "- Evita fabricar referências bibliográficas, datas ou notas de avaliação.\n"
        "- Incentiva aprendizagem ativa; não substituas o esforço do estudante.\n"
        "- Responde em português europeu claro e objetivo.\n\n"
        f"Ementa de referência:\n{ementa}{bloco_rag}"
    )


def _sanitizar_mensagens(mensagens: List[Dict[str, str]]) -> List[Dict[str, str]]:
    limpas: List[Dict[str, str]] = []
    roles_validos = {"system", "user", "assistant"}
    for m in mensagens:
        role = str(m.get("role", "")).strip()
        content = str(m.get("content", "")).strip()
        if role in roles_validos and content:
            limpas.append({"role": role, "content": content})
    return limpas


def _montar_payload(
    mensagens: List[Dict[str, str]],
    modelo: str,
    temperatura: float,
    stream: bool,
    num_ctx: int,
    num_predict: int,
    incluir_opcoes_extra: bool = True,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "model": modelo.strip(),
        "messages": _sanitizar_mensagens(mensagens),
        "stream": stream,
    }
    options: Dict[str, object] = {"temperature": float(temperatura)}
    if incluir_opcoes_extra:
        options["num_ctx"] = int(num_ctx)
        options["num_predict"] = int(num_predict)
    payload["options"] = options
    return payload


def _extrair_erro_http(resp: requests.Response) -> str:
    try:
        detalhe = resp.text.strip()
    except Exception:
        detalhe = ""
    return f"Ollama HTTP {resp.status_code}: {detalhe or resp.reason}"


def chat_ollama(
    mensagens: List[Dict[str, str]],
    modelo: str = DEFAULT_MODEL,
    temperatura: float = 0.4,
    base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    timeout: int = DEFAULT_TIMEOUT,
) -> Dict[str, object]:
    inicio = time.perf_counter()
    payload = _montar_payload(
        mensagens, modelo, temperatura, stream=False, num_ctx=num_ctx, num_predict=num_predict
    )
    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    if resp.status_code == 400:
        # Tenta novamente sem num_ctx/num_predict caso uma versão do Ollama rejeite alguma opção
        payload_min = _montar_payload(
            mensagens,
            modelo,
            temperatura,
            stream=False,
            num_ctx=num_ctx,
            num_predict=num_predict,
            incluir_opcoes_extra=False,
        )
        resp2 = requests.post(f"{base_url}/api/chat", json=payload_min, timeout=timeout)
        if resp2.ok:
            resp = resp2
        else:
            raise RuntimeError(_extrair_erro_http(resp2))
    resp.raise_for_status()
    dados = resp.json()
    latencia_s = round(time.perf_counter() - inicio, 2)

    conteudo = dados.get("message", {}).get("content", "")
    return {
        "resposta": conteudo,
        "latencia_s": latencia_s,
        "eval_count": dados.get("eval_count"),
        "prompt_eval_count": dados.get("prompt_eval_count"),
    }


def chat_ollama_stream(
    mensagens: List[Dict[str, str]],
    modelo: str = DEFAULT_MODEL,
    temperatura: float = 0.4,
    base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    timeout: int = DEFAULT_TIMEOUT,
) -> Iterator[str]:
    """Devolve tokens em tempo real para reduzir perceção de espera e evitar read timeout."""
    payload = _montar_payload(
        mensagens, modelo, temperatura, stream=True, num_ctx=num_ctx, num_predict=num_predict
    )
    with requests.post(
        f"{base_url}/api/chat", json=payload, stream=True, timeout=timeout
    ) as resp:
        if resp.status_code == 400:
            detalhe = _extrair_erro_http(resp)
            # Tenta fallback sem num_ctx/num_predict
            payload_min = _montar_payload(
                mensagens,
                modelo,
                temperatura,
                stream=True,
                num_ctx=num_ctx,
                num_predict=num_predict,
                incluir_opcoes_extra=False,
            )
            with requests.post(
                f"{base_url}/api/chat", json=payload_min, stream=True, timeout=timeout
            ) as resp2:
                if not resp2.ok:
                    raise RuntimeError(f"{detalhe} | Fallback: {_extrair_erro_http(resp2)}")
                for linha in resp2.iter_lines(decode_unicode=True):
                    if not linha:
                        continue
                    chunk = json.loads(linha)
                    texto = chunk.get("message", {}).get("content", "")
                    if texto:
                        yield texto
                    if chunk.get("done"):
                        break
                return

        resp.raise_for_status()
        for linha in resp.iter_lines(decode_unicode=True):
            if not linha:
                continue
            chunk = json.loads(linha)
            texto = chunk.get("message", {}).get("content", "")
            if texto:
                yield texto
            if chunk.get("done"):
                break


def registar_interacao(registo: Dict[str, object], ficheiro: Optional[Path] = None) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    destino = ficheiro or (LOG_DIR / f"sessao_{datetime.now().strftime('%Y%m%d')}.jsonl")
    registo["timestamp"] = datetime.now().isoformat(timespec="seconds")
    with destino.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registo, ensure_ascii=False) + "\n")
