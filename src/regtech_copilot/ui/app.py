"""Streamlit user interface for the RegTech Copilot."""

import os
from typing import Any

import streamlit as st

from regtech_copilot.ui.api_client import APIClient, APIClientError

CATEGORY_LABELS = {
    "legal_reference": "Referência legal",
    "organizational": "Documento organizacional",
}

st.set_page_config(
    page_title="RegTech Copilot",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_api_client(base_url: str) -> APIClient:
    """Reuse an HTTP client for the configured backend URL."""
    return APIClient(base_url=base_url)


def render_sidebar() -> tuple[APIClient, str]:
    """Render application navigation and backend configuration."""
    st.sidebar.title("⚖️ RegTech Copilot")
    st.sidebar.caption(
        "Assistente regulatório especializado em conformidade com a LGPD,"
        " baseado em RAG e LLMs"
    )

    default_url = os.getenv("API_BASE_URL", "http://localhost:8000")
    api_url = st.sidebar.text_input(
        "Endereço da API",
        value=default_url,
        help="Endereço base do servidor FastAPI.",
    ).strip()

    if not api_url:
        st.sidebar.error("Informe o endereço da API.")
        st.stop()

    client = get_api_client(api_url)

    st.sidebar.divider()
    page = st.sidebar.radio(
        "Navegação",
        options=[
            "Consultar legislação",
            "Analisar conformidade LGPD",
            "Agente de conformidade LGPD",
            "Gerenciar documentos",
        ],
        index=0,
    )

    st.sidebar.divider()

    try:
        health = client.health_check()
        if health.get("status") == "ok":
            st.sidebar.success("API conectada")
        else:
            st.sidebar.warning("API respondeu com estado inesperado.")
    except APIClientError as exc:
        st.sidebar.error("API indisponível")
        st.sidebar.caption(str(exc))

    st.sidebar.caption("RegTech Copilot · Projeto RAG")

    return client, page


def render_upload_page(client: APIClient) -> None:
    """Render document upload and catalog management."""
    st.title("📄 Gerenciar documentos")
    st.write(
        "Envie documentos regulatórios em PDF, consulte os documentos "
        "indexados e gerencie sua base de conhecimento."
    )

    if message := st.session_state.pop("document_action_message", None):
        st.success(message)

    st.subheader("Enviar documento")

    uploaded_file = st.file_uploader(
        "Selecione um documento PDF",
        type=["pdf"],
        accept_multiple_files=False,
        help="O documento será enviado à API para extração, fragmentação "
        "e geração de embeddings.",
    )

    if uploaded_file is not None:
        st.write(f"**Arquivo selecionado:** {uploaded_file.name}")
        st.caption(f"Tamanho: {uploaded_file.size / (1024 * 1024):.2f} MB")

        selected_category = st.selectbox(
            "Categoria do documento",
            options=list(CATEGORY_LABELS),
            format_func=lambda value: CATEGORY_LABELS[value],
            index=None,
            placeholder="Selecione a categoria",
            help=(
                "Referência legal contém normas e regulamentações. "
                "Documento organizacional contém evidências da organização."
            ),
        )

        if (
            st.button(
                "Enviar e processar documento",
                type="primary",
                disabled=uploaded_file.size == 0 or selected_category is None,
            )
            and selected_category is not None
        ):
            try:
                with st.spinner(
                    "Processando documento... Isso pode levar alguns minutos."
                ):
                    result = client.upload_document(
                        filename=uploaded_file.name,
                        file_content=uploaded_file.getvalue(),
                        category=selected_category,
                    )

                st.success("Documento processado e indexado com sucesso!")

                col1, col2, col3 = st.columns(3)
                col1.metric("Páginas", result["page_count"])
                col2.metric("Chunks criados", result["chunks_created"])
                col3.metric(
                    "Dimensões dos embeddings",
                    result["embedding_dimensions"],
                )

                st.write(f"**Documento:** {result['filename']}")
                st.write(f"**Categoria:** {CATEGORY_LABELS[selected_category]}")
                st.write(f"**ID:** `{result['document_id']}`")
                st.write(f"**Modelo de embedding:** `{result['embedding_model']}`")

            except APIClientError as exc:
                st.error("Não foi possível processar o documento.")
                st.warning(str(exc))

            except (KeyError, TypeError) as exc:
                st.error("A API retornou dados incompletos ou inesperados.")
                st.caption(str(exc))

    st.divider()
    st.subheader("Documentos indexados")

    if st.button("🔄 Atualizar lista", key="refresh_documents"):
        st.rerun()

    try:
        with st.spinner("Carregando documentos..."):
            catalog = client.list_documents()

        documents = catalog.get("documents", [])
        total = catalog.get("total", len(documents))

        st.metric("Total de documentos", total)

        if not documents:
            st.info("Nenhum documento indexado.")
            return

        for document in documents:
            document_id = document["document_id"]
            filename = document["filename"]

            with st.expander(f"📄 {filename}"):
                col1, col2 = st.columns(2)
                col1.metric(
                    "Páginas",
                    document.get("page_count") or "—",
                )
                col2.metric(
                    "Chunks",
                    document.get("chunks_created", 0),
                )

                st.caption(f"ID: `{document_id}`")
                st.caption(
                    f"Cadastrado em: {document.get('created_at', 'Não informado')}"
                )

                current_category = document.get("category")
                st.caption(
                    "Categoria atual: "
                    f"{CATEGORY_LABELS.get(current_category, 'Não classificado')}"
                )

                selected_document_category = st.selectbox(
                    "Alterar categoria",
                    options=list(CATEGORY_LABELS),
                    format_func=lambda value: CATEGORY_LABELS[value],
                    index=(
                        list(CATEGORY_LABELS).index(current_category)
                        if current_category in CATEGORY_LABELS
                        else None
                    ),
                    placeholder="Selecione a categoria",
                    key=f"category_{document_id}",
                )

                if (
                    st.button(
                        "Salvar categoria",
                        key=f"save_category_{document_id}",
                        disabled=(
                            selected_document_category is None
                            or selected_document_category == current_category
                        ),
                    )
                    and selected_document_category is not None
                ):
                    try:
                        client.update_document_category(
                            document_id,
                            selected_document_category,
                        )
                        st.session_state["document_action_message"] = (
                            f"Categoria de '{filename}' atualizada para "
                            f"{CATEGORY_LABELS[selected_document_category]}."
                        )
                        st.rerun()
                    except APIClientError as exc:
                        st.error("Não foi possível atualizar a categoria.")
                        st.warning(str(exc))

                if document.get("file_exists", False):
                    st.success("Arquivo PDF disponível")
                else:
                    st.warning("Arquivo PDF não encontrado no armazenamento")

                if st.button(
                    "Ver detalhes completos",
                    key=f"details_{document_id}",
                ):
                    try:
                        details = client.get_document(document_id)
                        st.session_state[f"document_details_{document_id}"] = details
                    except APIClientError as exc:
                        st.error(f"Não foi possível carregar os detalhes: {exc}")

                cached_details: Any = st.session_state.get(
                    f"document_details_{document_id}"
                )

                if isinstance(cached_details, dict):
                    st.json(cached_details)

                confirm = st.checkbox(
                    "Confirmo que desejo excluir este documento e seus índices.",
                    key=f"confirm_delete_{document_id}",
                )

                if st.button(
                    "🗑️ Excluir documento",
                    key=f"delete_{document_id}",
                    disabled=not confirm,
                    type="secondary",
                ):
                    try:
                        with st.spinner("Excluindo documento e índices..."):
                            client.delete_document(document_id)

                        st.session_state["document_action_message"] = (
                            f"Documento '{filename}' excluído com sucesso."
                        )
                        st.session_state.pop(
                            f"confirm_delete_{document_id}",
                            None,
                        )
                        st.session_state.pop(
                            f"document_details_{document_id}",
                            None,
                        )
                        st.rerun()

                    except APIClientError as exc:
                        st.error("Não foi possível excluir o documento.")
                        st.warning(str(exc))

    except APIClientError as exc:
        st.error("Não foi possível carregar o catálogo de documentos.")
        st.warning(str(exc))


def render_source(source: dict[str, Any]) -> None:
    """Render one retrieved source and its metadata."""
    reference = source.get("reference", "Fonte")
    filename = source.get("filename", "Documento sem nome")
    page_number = source.get("page_number")
    score = source.get("rrf_score")
    excerpt = source.get("excerpt", "")

    page_label = f" · Página {page_number}" if page_number is not None else ""
    score_label = (
        f" · Score RRF: {score:.4f}" if isinstance(score, (int, float)) else ""
    )

    with st.expander(f"**{reference}** — {filename}{page_label}"):
        if score_label:
            st.caption(score_label.strip(" ·"))
        st.markdown(excerpt or "_Trecho não disponível._")


def render_query_result(result: dict[str, Any]) -> None:
    """Render the generated answer, sources and model information."""
    st.subheader("Resposta")
    answer = result.get("answer", "")

    if answer:
        st.markdown(answer)
    else:
        st.warning("A API não retornou uma resposta.")

    sources = result.get("sources", [])

    st.subheader(f"Fontes utilizadas ({len(sources)})")

    if sources:
        for source in sources:
            render_source(source)
    else:
        st.info("Nenhuma fonte foi retornada para esta consulta.")

    st.divider()
    st.caption(
        f"Provedor: {result.get('provider', 'Não informado')} · "
        f"Modelo: {result.get('model', 'Não informado')}"
    )

    input_tokens = result.get("input_tokens")
    output_tokens = result.get("output_tokens")

    if input_tokens is not None or output_tokens is not None:
        col1, col2 = st.columns(2)
        col1.metric(
            "Tokens de entrada",
            input_tokens if input_tokens is not None else "—",
        )
        col2.metric(
            "Tokens de saída",
            output_tokens if output_tokens is not None else "—",
        )


def render_query_page(client: APIClient) -> None:
    """Render the regulatory question and answer page."""
    st.title("⚖️ Consultar legislação")
    st.write(
        "Faça perguntas sobre os documentos regulatórios indexados. "
        "O assistente buscará evidências antes de gerar a resposta."
    )

    with st.form("query_form"):
        question = st.text_area(
            "Qual é a sua pergunta?",
            placeholder=(
                "Ex.: Quais são os princípios previstos no artigo 6º da LGPD?"
            ),
            max_chars=4_000,
            height=120,
        )

        top_k = st.slider(
            "Quantidade máxima de trechos para recuperação",
            min_value=1,
            max_value=20,
            value=5,
            help="Define quantos trechos serão considerados na recuperação.",
        )

        submitted = st.form_submit_button(
            "Consultar documentos",
            type="primary",
        )

    if submitted:
        if not question.strip():
            st.warning("Digite uma pergunta antes de consultar.")
            return

        try:
            with st.spinner("Consultando documentos e gerando resposta..."):
                result = client.query(
                    question=question.strip(),
                    top_k=top_k,
                )

            st.session_state["last_query_result"] = result
            st.session_state["last_question"] = question.strip()

        except APIClientError as exc:
            st.error("Não foi possível concluir a consulta.")
            st.warning(str(exc))

    saved_result = st.session_state.get("last_query_result")

    if isinstance(saved_result, dict):
        previous_question = st.session_state.get("last_question")

        if isinstance(previous_question, str) and previous_question:
            st.markdown("#### Pergunta")
            st.info(previous_question)

        render_query_result(saved_result)


def render_assessment(assessment: dict[str, Any]) -> None:
    """Render one structured compliance assessment."""
    requirement = assessment.get("requirement", {})
    status = assessment.get("status", "nao_avaliado")

    status_labels = {
        "atendido": "Atendido",
        "nao_atendido": "Não atendido",
        "evidencia_insuficiente": "Evidência insuficiente",
        "nao_avaliado": "Não avaliado",
    }

    st.subheader(requirement.get("title", "Requisito sem título"))
    st.caption(
        f"{requirement.get('requirement_id', 'ID não informado')} · "
        f"{requirement.get('legal_reference', 'Referência não informada')}"
    )

    st.metric("Resultado da avaliação", status_labels.get(status, status))

    st.markdown("**Justificativa**")
    st.write(assessment.get("justification", "Não informada."))

    evidence = assessment.get("evidence", [])
    document_evidence = [
        item for item in evidence if item.get("source_type") == "document"
    ]
    user_responses = [
        item for item in evidence if item.get("source_type") == "user_response"
    ]

    st.markdown(f"**Evidências documentais ({len(document_evidence)})**")

    if document_evidence:
        for item in document_evidence:
            filename = item.get("filename", "Documento sem nome")
            page = item.get("page_number")
            page_label = f" · Página {page}" if page else ""

            with st.expander(f"📄 {filename}{page_label}"):
                st.markdown(item.get("excerpt", "Trecho não disponível."))
                st.caption(f"ID da evidência: {item.get('evidence_id', '—')}")
                st.caption(f"Chunk: {item.get('chunk_id', '—')}")
    else:
        st.info("Nenhuma evidência documental foi identificada.")

    if user_responses:
        st.markdown("**Informações fornecidas pelo usuário**")
        for item in user_responses:
            st.info(item.get("excerpt", "Informação não disponível."))

    legal_references = assessment.get("legal_references", [])
    st.markdown(f"**Referências legais ({len(legal_references)})**")

    for item in legal_references:
        filename = item.get("filename", "Documento legal")
        page = item.get("page_number")
        page_label = f" · Página {page}" if page else ""

        with st.expander(f"⚖️ {filename}{page_label}"):
            st.markdown(item.get("excerpt", "Trecho não disponível."))
            st.caption(f"Chunk: {item.get('chunk_id', '—')}")

    for field, title in [
        ("gaps", "Lacunas identificadas"),
        ("recommendations", "Recomendações"),
        ("follow_up_questions", "Perguntas complementares"),
    ]:
        items = assessment.get(field, [])
        st.markdown(f"**{title}**")

        if items:
            for item in items:
                st.markdown(f"- {item}")
        else:
            st.caption("Nenhum item registrado.")


def render_reassessment_form(
    client: APIClient,
    assessment: dict[str, Any],
    assessment_key: str,
    document_ids: list[str],
) -> None:
    """Collect follow-up responses and reassess a compliance requirement."""
    questions = assessment.get("follow_up_questions", [])
    assessment_id = str(assessment.get("assessment_id", ""))

    if not questions or not assessment_id:
        return

    with st.expander("Responder perguntas complementares"):
        with st.form(f"reassessment_form_{assessment_id}"):
            answers = [
                st.text_area(
                    question,
                    key=f"follow_up_{assessment_id}_{index}",
                )
                for index, question in enumerate(questions)
            ]

            submitted = st.form_submit_button(
                "Enviar respostas e reavaliar",
                type="primary",
            )

        if not submitted:
            return

        responses = [
            {"question": question, "answer": answer.strip()}
            for question, answer in zip(questions, answers, strict=True)
            if answer.strip()
        ]

        if not responses:
            st.warning("Responda pelo menos uma pergunta complementar.")
            return

        try:
            with st.spinner("Reavaliando o requisito com as respostas fornecidas..."):
                result = client.reassess_compliance(
                    previous_assessment=assessment,
                    responses=responses,
                    document_ids=document_ids,
                )

            reassessments = st.session_state.setdefault(
                "last_compliance_reassessments",
                {},
            )
            reassessments[assessment_key] = result

            st.success("Reavaliação concluída.")
            st.rerun()

        except APIClientError as exc:
            st.error("Não foi possível executar a reavaliação.")
            st.warning(str(exc))


def render_compliance_page(client: APIClient) -> None:
    """Render the LGPD compliance assessment workflow."""
    st.title("🔎 Analisar conformidade LGPD")
    st.write(
        "Selecione um requisito da LGPD e os documentos organizacionais "
        "que serão utilizados como evidência para a avaliação."
    )

    requirements = [
        ("LGPD-ART-06", "Princípios do tratamento de dados"),
        ("LGPD-ART-07", "Bases legais para o tratamento"),
        ("LGPD-ART-09", "Transparência das informações"),
        ("LGPD-ART-18", "Direitos dos titulares"),
        ("LGPD-ART-37", "Registro das operações de tratamento"),
        ("LGPD-ART-39", "Instruções ao operador"),
        ("LGPD-ART-46", "Medidas de segurança"),
        ("LGPD-ART-48", "Comunicação de incidentes de segurança"),
    ]

    try:
        catalog = client.list_documents()
        documents = [
            document
            for document in catalog.get("documents", [])
            if document.get("file_exists", False)
            and document.get("category") == "organizational"
        ]
    except APIClientError as exc:
        st.error("Não foi possível carregar os documentos.")
        st.warning(str(exc))
        return

    if not documents:
        st.warning(
            "Nenhum documento organizacional disponível. "
            "Envie documentos na página Gerenciar documentos."
        )
        return

    requirement_labels = {
        requirement_id: f"{requirement_id} — {title}"
        for requirement_id, title in requirements
    }

    document_options = {
        document["document_id"]: document["filename"] for document in documents
    }

    with st.form("compliance_assessment_form"):
        requirement_id = st.selectbox(
            "Requisito da LGPD",
            options=list(requirement_labels),
            format_func=lambda value: requirement_labels[value],
        )

        selected_document_ids = st.multiselect(
            "Documentos organizacionais",
            options=list(document_options),
            format_func=lambda value: document_options[value],
            help=(
                "Selecione somente documentos que possam servir como "
                "evidência das práticas da organização."
            ),
        )

        submitted = st.form_submit_button(
            "Executar análise de conformidade",
            type="primary",
        )

    last_result: dict[str, Any] | None = st.session_state.get("last_compliance_result")

    if submitted and not selected_document_ids:
        st.warning("Selecione pelo menos um documento organizacional.")

    if submitted and selected_document_ids:
        try:
            with st.spinner(
                "Consultando a legislação e analisando os documentos selecionados..."
            ):
                result = client.assess_compliance(
                    requirement_ids=[requirement_id],
                    document_ids=selected_document_ids,
                )

            st.session_state["last_compliance_result"] = result
            st.session_state["last_compliance_document_ids"] = selected_document_ids
            st.session_state["last_compliance_reassessments"] = {}
            st.session_state["last_compliance_requirement"] = requirement_labels[
                requirement_id
            ]
            last_result = result

        except APIClientError as exc:
            st.error("Não foi possível executar a análise.")
            st.warning(str(exc))

    if isinstance(last_result, dict):
        st.divider()
        st.subheader("Resultado da análise")

        previous_requirement = st.session_state.get("last_compliance_requirement")
        if previous_requirement:
            st.caption(f"Requisito solicitado: {previous_requirement}")

        assessments = last_result.get("assessments", [])

        if assessments:
            reassessments = st.session_state.get(
                "last_compliance_reassessments",
                {},
            )
            document_ids = st.session_state.get(
                "last_compliance_document_ids",
                [],
            )

            for assessment in assessments:
                if not isinstance(assessment, dict):
                    continue

                assessment_key = str(assessment.get("assessment_id", ""))
                reassessed = reassessments.get(assessment_key)
                latest_assessment = (
                    reassessed if isinstance(reassessed, dict) else assessment
                )

                render_assessment(assessment)

                if isinstance(reassessed, dict):
                    st.divider()
                    st.subheader("Resultado da reavaliação")
                    render_assessment(reassessed)

                render_reassessment_form(
                    client=client,
                    assessment=latest_assessment,
                    assessment_key=assessment_key,
                    document_ids=document_ids,
                )
        else:
            st.warning("A API não retornou avaliações estruturadas.")


def render_agent_page(client: APIClient) -> None:
    """Render the tool-using LGPD compliance agent."""
    st.title("🤖 Agente de conformidade LGPD")
    st.write(
        "Faça uma solicitação em linguagem natural. O agente poderá "
        "consultar requisitos, documentos, referências legais e executar "
        "avaliações usando as ferramentas disponíveis."
    )
    st.info(
        "Ao enviar a solicitação, você autoriza a execução das ferramentas "
        "necessárias para atendê-la. As avaliações são registradas em memória."
    )

    with st.form("agent_run_form"):
        query = st.text_area(
            "O que você deseja analisar?",
            placeholder=(
                "Ex.: Analise o requisito de medidas de segurança da LGPD "
                "com os documentos organizacionais disponíveis."
            ),
            max_chars=8000,
            height=130,
        )
        submitted = st.form_submit_button("Executar agente", type="primary")

    if submitted:
        st.session_state.pop("last_agent_result", None)

        if not query.strip():
            st.warning("Descreva o que deseja analisar.")
        else:
            try:
                with st.spinner("O agente está analisando sua solicitação..."):
                    agent_response = client.run_agent(query.strip())
                st.session_state["last_agent_result"] = agent_response
            except APIClientError as exc:
                st.error("Não foi possível executar o agente.")
                st.warning(str(exc))

    result = st.session_state.get("last_agent_result")
    if not isinstance(result, dict):
        return

    st.divider()
    st.subheader("Resposta do agente")
    st.markdown(result.get("answer", "A API não retornou uma resposta."))

    st.subheader("Resumo da execução")
    col1, col2, col3 = st.columns(3)
    col1.metric("Iterações", result.get("iterations", 0))
    col2.metric("Chamadas de ferramentas", result.get("tool_calls_count", 0))
    col3.metric("Etapas registradas", len(result.get("trajectory", [])))

    execution_id = result.get("execution_id")
    if execution_id:
        st.caption(f"Identificador da execução: {execution_id}")

    st.caption(
        f"Provedor: {result.get('provider', 'N/D')} · "
        f"Modelo: {result.get('model', 'N/D')}"
    )

    with st.expander("Detalhes técnicos e trajetória das ferramentas"):
        trajectory = result.get("trajectory", [])
        if not trajectory:
            st.info("Esta execução não solicitou ferramentas.")
        else:
            for index, step in enumerate(trajectory, start=1):
                if not isinstance(step, dict):
                    continue

                status = step.get("status", "unknown")
                status_label = "Sucesso" if status == "success" else "Erro"
                with st.container():
                    st.markdown(
                        f"**Etapa {index} · {step.get('tool_name', 'Ferramenta')} "
                        f"· {status_label}**"
                    )
                    st.caption(
                        f"Iteração: {step.get('iteration', 'N/D')} · "
                        f"Chamada: {step.get('tool_call_id', 'N/D')}"
                    )

                    with st.expander("Ver argumentos e resultado"):
                        st.caption(
                            "Os detalhes podem conter informações extraídas "
                            "dos documentos organizacionais."
                        )
                        st.write("Argumentos enviados:")
                        st.json(step.get("arguments", {}))
                        st.write("Resultado retornado:")
                        st.code(step.get("result", ""), language="json")

                if index < len(trajectory):
                    st.divider()

    with st.expander("Uso de tokens"):
        st.write(f"Tokens de entrada: {result.get('input_tokens', 'N/D')}")
        st.write(f"Tokens de saída: {result.get('output_tokens', 'N/D')}")


def main() -> None:
    """Run the Streamlit application."""
    client, page = render_sidebar()

    if page == "Gerenciar documentos":
        render_upload_page(client)
    elif page == "Analisar conformidade LGPD":
        render_compliance_page(client)
    elif page == "Agente de conformidade LGPD":
        render_agent_page(client)
    else:
        render_query_page(client)


if __name__ == "__main__":
    main()
