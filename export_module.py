"""
Módulo de Exportación Científica de Congreso (Informe PDF Pedagógico) y Síntesis de Voz Natural
Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
"""

import io
from datetime import datetime
from fpdf import FPDF
from clinical_engine import (
    PHENOTYPES,
    INTERVENTIONS,
    MNI_NODES,
    build_dynamic_neuro_explanation,
)


def _clean_latin1(text: str) -> str:
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "→": "->",
        "↔": "<->",
        "≥": ">=",
        "≤": "<=",
        "β": "beta",
        "α": "alpha",
        "γ": "gamma",
        "Δ": "Delta",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


class CongressReportPDF(FPDF):
    def header(self):
        self.set_fill_color(11, 17, 32)
        self.rect(0, 0, 210, 24, "F")
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(56, 189, 248)
        self.set_xy(14, 6)
        self.cell(0, 5.5, _clean_latin1("INFORME CIENTIFICO: NEUROBIOLOGIA Y TERAPEUTICA DE TDM RECURRENTE Y DISTIMIA"), 0, 1)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(203, 213, 225)
        self.set_x(14)
        self.cell(0, 5, _clean_latin1("Autor: Dr. Franco Nicolas Ponce Labella | Medico Residente de Psiquiatria"), 0, 1)
        self.ln(7)

    def footer(self):
        self.set_y(-16)
        self.set_draw_color(148, 163, 184)
        self.line(14, self.get_y(), 196, self.get_y())
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            _clean_latin1(
                f"Material academico y docente. No reemplaza la evaluacion medica individual. | Pagina {self.page_no()}"
            ),
            0,
            0,
            "C",
        )


def _section_title(pdf: FPDF, title: str):
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, _clean_latin1(title), 0, 1)
    pdf.set_draw_color(56, 189, 248)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(2.5)


def generate_clinical_report_pdf(
    phenotype_key: str,
    intervention_key: str,
    weeks: int,
    sim_state: dict,
    baseline_state: dict,
) -> bytes:
    """
    Genera un Informe Científico en PDF con estética editorial, explicaciones pedagógicas
    completas en lenguaje clínico comprensible, referencias explícitas y descargo médico-legal.
    """
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    dyn_exp = build_dynamic_neuro_explanation(phenotype_key, intervention_key, weeks, sim_state)

    pdf = CongressReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(14, 28, 14)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Encabezado de caso simulado
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 6.5, _clean_latin1(dyn_exp["headline"]))

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    fecha_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    pdf.cell(0, 5, _clean_latin1(f"Fecha de emision: {fecha_str} | Clasificacion diagnostica: {pheno['code']}"), 0, 1)
    pdf.ln(3)

    # Cuadro resumen ejecutivo
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(56, 189, 248)
    y_start = pdf.get_y()
    pdf.set_xy(17, y_start + 3)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, _clean_latin1(f"1. Cuadro Clinico Evaluado: {pheno['label']}"), 0, 1)
    pdf.set_x(17)
    pdf.cell(0, 5, _clean_latin1(f"2. Estrategia Terapeutica: {interv['name']}"), 0, 1)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 5, _clean_latin1(f"3. Tiempo de Evolucion Evaluado: Semana {weeks} de tratamiento"), 0, 1)
    y_end = pdf.get_y() + 3
    pdf.rect(14, y_start, 182, y_end - y_start, "D")
    pdf.set_y(y_end + 4)

    # Sección 1: Interpretación Neurobiológica y Clínica Dinámica
    _section_title(pdf, "1. Interpretacion Neurobiologica del Estado Actual")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.2, _clean_latin1(dyn_exp["what_happens"]))
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9.2)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 5, _clean_latin1(pheno["analogy"]))
    pdf.ln(3)

    # Sección 2: Mecanismo de Acción (Stahl) y Criterio Clínico (Jufe)
    _section_title(pdf, "2. Farmacodinamia Molecular (Stahl) y Manejo Clinico (Jufe)")
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 5, _clean_latin1(f"Dianas receptoras principales: {interv['targets']}"))
    pdf.ln(1.5)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Mecanismo intracelular y neuroplasticidad: {interv['stahl_mechanism']}"))
    pdf.ln(1.5)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Criterios practicos de indicacion y seguridad: {interv['jufe_clinical']}"))
    pdf.ln(1.5)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Efectos adversos frecuentes y vigilancia: {interv['adverse_profile']}"))
    pdf.ln(3)

    # Sección 3: Explicación Pedagógica de los Biomarcadores e Impacto Integral
    _section_title(pdf, "3. Biomarcadores Neurobiologicos e Impacto en la Vida del Paciente")
    biomarkers_explained = [
        (
            "Severidad Clinica (Escala MADRS)",
            f"{baseline_state['madrs']} -> {sim_state['madrs']} / 60 pts",
            "Mide la intensidad global de sintomas depresivos (tristeza, anhedonia, insomnio, concentracion). Valores <= 10 indican remision clinica.",
        ),
        (
            "Factor Neurotrofico BDNF / TrkB",
            f"{baseline_state['bdnf_pct']}% -> {sim_state['bdnf_pct']}%",
            "Proteina clave para la reparacion sinaptica y supervivencia neuronal. Su aumento traduce activacion de neuroplasticidad (100% = eutimia).",
        ),
        (
            "Eje del Estres (Cortisol / HHA)",
            f"{baseline_state['cortisol_index']}x -> {sim_state['cortisol_index']}x",
            "Refleja la hiperactividad del eje Hipotalamo-Hipofisis-Adrenal. Su normalizacion hacia 1.0x detiene la neurotoxicidad sobre el hipocampo.",
        ),
        (
            "Volumen Hipocampal Relativo",
            f"{baseline_state['hippocampal_vol_pct']}% -> {sim_state['hippocampal_vol_pct']}%",
            "Representa el trofismo estructural del hipocampo (Consorcio ENIGMA-MDD). Su recuperacion exige sostener el tratamiento en el tiempo.",
        ),
    ]
    for title_b, val_b, desc_b in biomarkers_explained:
        pdf.set_font("Helvetica", "B", 9.2)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 5, _clean_latin1(f"* {title_b}: {val_b}"), 0, 1)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(0, 4.6, _clean_latin1(f"   {desc_b}"))
        pdf.ln(1)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5.5, _clean_latin1("Recuperacion Funcional por Esferas (0% = deterioro maximo | 100% = funcionamiento pleno):"), 0, 1)
    spheres = [
        f"Esfera Cognitiva (atencion, memoria, toma de decisiones): {baseline_state['cognition']}% -> {sim_state['cognition']}%",
        f"Esfera Afectiva y Motivacional (animo, energia, capacidad de disfrute): {baseline_state['affective']}% -> {sim_state['affective']}%",
        f"Esfera Somatica y Cronobiologica (sueno reparador, fatiga fisica, dolor): {baseline_state['somatic_sleep']}% -> {sim_state['somatic_sleep']}%",
        f"Esfera Vincular y Socio-ocupacional (relaciones interpersonales y trabajo): {baseline_state['social_work']}% -> {sim_state['social_work']}%",
    ]
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    for sp in spheres:
        pdf.cell(0, 5, _clean_latin1(f"  - {sp}"), 0, 1)
    pdf.ln(3)

    # Sección 4: Evolución Circuito por Circuito en Lenguaje Claro
    _section_title(pdf, "4. Evolucion por Estructura Cerebral y Correlato Clinico")
    for nid, info in MNI_NODES.items():
        z0 = baseline_state["z_scores"][nid]
        zt = sim_state["z_scores"][nid]
        interp_txt = sim_state["region_interpretations"][nid]
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 5, _clean_latin1(f"{info['name']} | Basal: {z0:+.2f} -> Semana {weeks}: {zt:+.2f} ({interp_txt})"), 0, 1)
        pdf.set_font("Helvetica", "", 8.6)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(0, 4.5, _clean_latin1(f"Funcion: {info['role_plain']} {info['symptom_link']}"))
        pdf.ln(1)

    pdf.ln(2)
    # Sección 5: Referencias Científicas y Salvataje Médico-Legal
    _section_title(pdf, "5. Referencias Bibliograficas y Aviso Medico-Legal")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 4.5, _clean_latin1(dyn_exp["references"]))
    pdf.ln(3)

    pdf.set_fill_color(254, 242, 242)
    pdf.set_draw_color(239, 68, 68)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(153, 27, 27)
    pdf.multi_cell(
        0,
        4.6,
        _clean_latin1(
            "AVISO MEDICO-LEGAL Y ETICO: Esta plataforma y el presente informe cientifico constituyen una herramienta "
            "exclusivamente academica, docente y de divulgacion medica elaborada por el Dr. Franco Nicolas Ponce Labella "
            "(Medico Residente de Psiquiatria). Los modelos cerebrales representan simulaciones computacionales basadas "
            "en literatura meta-analitica (ENIGMA-MDD, STAR*D, CANMAT, Stahl y Jufe) y no corresponden a neuroimagenes "
            "diagnosticas de un paciente real individual. Ningun contenido de este documento sustituye la evaluacion "
            "clinica presencial ni la prescripcion de un medico especialista."
        ),
        border=1,
        fill=True,
    )

    raw_out = pdf.output(dest="S")
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1")
    return bytes(raw_out)


def build_clinical_narration_script(phenotype_key: str, intervention_key: str, weeks: int, sim_state: dict) -> str:
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    z = sim_state["z_scores"]

    if weeks == 0:
        return (
            f"En el estado basal sin tratamiento del {pheno['label']}, observamos una clara desconexión entre el control "
            f"racional y la alarma emocional. La amígdala y la corteza cingulada subgenual están hiperactivas en rojo, "
            f"sosteniendo la tristeza y la rumiación, mientras que la corteza prefrontal dorsolateral y el núcleo accumbens "
            f"están apagados en azul, explicando la falta de concentración y de energía motivacional."
        )
    elif weeks == 2:
        if interv["onset_speed"] == "ultra_fast":
            return (
                f"En la segunda semana con {interv['short_name']}, a diferencia de los antidepresivos clásicos, ya vemos "
                f"un cambio estructural rápido: el bloqueo NMDA desinhibe glutamato y activa la vía BDNF y mTOR, "
                f"reduciendo la hiperactividad de la corteza subgenual a {z['sgACC']:+.2f} y reactivando la corteza prefrontal."
            )
        return (
            f"Al cumplirse la segunda semana con {interv['short_name']}, el fármaco ya ocupa sus receptores, pero los "
            f"cambios visibles en la imagen son aún iniciales. Esto ocurre porque los autorreceptores somatodendríticos "
            f"5-HT1A todavía se están desensibilizando antes de liberar la cascada de neuroplasticidad mediada por BDNF."
        )
    elif weeks in [6, 12]:
        return (
            f"En la semana {weeks} bajo {interv['short_name']}, la neuroplasticidad alcanza un impacto funcional claro. "
            f"{interv['primary_focus']} En el mapa cerebral, la corteza prefrontal dorsolateral se normaliza a "
            f"{z['dlPFC_L']:+.2f}, la corteza subgenual desciende a {z['sgACC']:+.2f} y la puntuación MADRS baja a "
            f"{sim_state['madrs']} puntos, reflejando una recuperación clínica tangible."
        )
    else:
        return (
            f"Al llegar a las 52 semanas de mantenimiento con {interv['short_name']}, consolidamos la neuroprotección a "
            f"largo plazo. Se normaliza el eje del cortisol a {sim_state['cortisol_index']}, se favorece la recuperación "
            f"del volumen hipocampal al {sim_state['hippocampal_vol_pct']} por ciento y se previene el fenómeno de kindling "
            f"o sensibilización frente a nuevas recaídas."
        )


def generate_speech_audio_bytes(script_text: str) -> bytes | None:
    try:
        from gtts import gTTS
        tts = gTTS(text=script_text, lang="es", tld="com.mx", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None
