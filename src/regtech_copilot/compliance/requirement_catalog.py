"""Initial catalog of LGPD documentary assessment requirements."""

from regtech_copilot.schemas.compliance import Requirement

LGPD_REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        requirement_id="LGPD-ART-06",
        title="Princípios do tratamento de dados",
        description=(
            "Verificar se as práticas e políticas documentadas contemplam "
            "os princípios aplicáveis ao tratamento de dados pessoais, "
            "como finalidade, adequação, necessidade, transparência, "
            "segurança e prevenção."
        ),
        legal_reference="LGPD, Art. 6º",
    ),
    Requirement(
        requirement_id="LGPD-ART-07",
        title="Bases legais para o tratamento",
        description=(
            "Verificar se há documentação que identifique as hipóteses "
            "legais utilizadas para justificar as operações de tratamento "
            "de dados pessoais."
        ),
        legal_reference="LGPD, Art. 7º",
    ),
    Requirement(
        requirement_id="LGPD-ART-09",
        title="Transparência das informações",
        description=(
            "Verificar se as informações sobre o tratamento são "
            "disponibilizadas aos titulares de forma clara, adequada "
            "e ostensiva, incluindo finalidades, duração, identificação "
            "do controlador, compartilhamento e direitos."
        ),
        legal_reference="LGPD, Art. 9º",
    ),
    Requirement(
        requirement_id="LGPD-ART-18",
        title="Direitos dos titulares",
        description=(
            "Verificar se existem procedimentos documentados para "
            "atender às solicitações dos titulares, incluindo confirmação "
            "do tratamento, acesso, correção, eliminação e demais direitos "
            "previstos na legislação."
        ),
        legal_reference="LGPD, Art. 18",
    ),
    Requirement(
        requirement_id="LGPD-ART-37",
        title="Registro das operações de tratamento",
        description=(
            "Verificar a existência de registros documentados das "
            "operações de tratamento de dados pessoais realizadas "
            "pelo controlador e pelo operador."
        ),
        legal_reference="LGPD, Art. 37",
    ),
    Requirement(
        requirement_id="LGPD-ART-39",
        title="Instruções ao operador",
        description=(
            "Verificar se há documentação sobre as instruções fornecidas "
            "pelo controlador ao operador e sobre a verificação de seu "
            "cumprimento."
        ),
        legal_reference="LGPD, Art. 39",
    ),
    Requirement(
        requirement_id="LGPD-ART-46",
        title="Medidas de segurança",
        description=(
            "Verificar se estão documentadas medidas técnicas e "
            "administrativas destinadas a proteger os dados pessoais "
            "contra acessos não autorizados e situações acidentais "
            "ou ilícitas."
        ),
        legal_reference="LGPD, Art. 46",
    ),
    Requirement(
        requirement_id="LGPD-ART-48",
        title="Comunicação de incidentes de segurança",
        description=(
            "Verificar se existem procedimentos documentados para "
            "avaliar e comunicar à autoridade nacional e aos titulares "
            "incidentes de segurança que possam acarretar risco ou "
            "dano relevante."
        ),
        legal_reference="LGPD, Art. 48",
    ),
)


def get_lgpd_requirements() -> tuple[Requirement, ...]:
    """Return the initial LGPD requirement catalog."""

    return tuple(requirement.model_copy(deep=True) for requirement in LGPD_REQUIREMENTS)
