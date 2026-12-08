"""
Módulo de Exportación Clínica de Congreso (PDF Académico) y Síntesis de Voz Natural
Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
"""

import io
import os
import tempfile
from datetime import datetime
from fpdf import FPDF
from clinical_engine import PHENOTYPES, INTERVENTIONS, MNI_NODES


def _clean_latin1(text: str) -> str:
    """Sanitiza caracteres Unicode fuera de Latin-1 para garantizar renderizado PDF 100% libre de errores."""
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
        self.rect(0, 0, 210, 22, "F")
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(56, 189, 248)
        self.set_xy(12, 6)
        self.cell(0, 5, _clean_latin1("GEMELO DIGITAL NEUROBIOLOGICO Y PSICOFARMACOLOGICO — TDM RECURRENTE Y DISTIMIA"), 0, 1)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(203, 213, 225)
        self.set_x(12)
        self.cell(0, 5, _clean_latin1("Autor: Dr. Franco Nicolas Ponce Labella | Medico Residente de Psiquiatria"), 0, 1)
        self.ln(6)

    def footer(self):
        self.set_y(-16)
        self.set_draw_color(148, 163, 184)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            _clean_latin1(
                f"Documento academico y docente. No reemplaza el criterio medico individual. | Pagina {self.page_no()}"
            ),
            0,
            0,
            "C",
        )


def generate_clinical_report_pdf(
    phenotype_key: str,
    intervention_key: str,
    weeks: int,
    sim_state: dict,
) -> bytes:
    """
    Genera un informe PDF técnico-científico listo para descarga desde la plataforma web,
    integrando los resultados exactos de la simulación actual, farmacodinamia de Stahl,
    directrices de Jufe, biomarcadores y descargo médico-legal.
    """
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]

    pdf = CongressReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Título de sección
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, _clean_latin1("Informe de Simulacion Neurobiologica y Terapeutica"), 0, 1)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(71, 85, 105)
    fecha_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    pdf.cell(0, 5, _clean_latin1(f"Fecha de emision: {fecha_str} | Horizonte temporal evaluado: Semana {weeks}"), 0, 1)
    pdf.ln(3)

    # Caja de Fenotipo y Estrategia
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(56, 189, 248)
    pdf.rect(12, pdf.get_y(), 186, 26, "DF")
    y_box = pdf.get_y() + 3
    pdf.set_xy(15, y_box)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, _clean_latin1(f"Fenotipo Clinico: {pheno['label']} ({pheno['code']})"), 0, 1)
    pdf.set_x(15)
    pdf.cell(0, 5, _clean_latin1(f"Intervencion Evaluada: {interv['name']}"), 0, 1)
    pdf.set_x(15)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 5, _clean_latin1(f"Categoria: {interv['category']}"), 0, 1)
    pdf.ln(8)

    # 1. Síntesis Fisiopatológica
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, _clean_latin1("1. Caracterizacion Neurobiologica de Redes y Analogia Clinica"), 0, 1)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5, _clean_latin1(pheno["summary"]))
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 5, _clean_latin1(pheno["analogy"]))
    pdf.ln(3)

    # 2. Mecanismo Farmacodinámico (Stahl) y Criterio Clínico (Jufe)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, _clean_latin1("2. Farmacodinamia Molecular (Stahl) y Aplicacion Clinica (Jufe)"), 0, 1)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 5, _clean_latin1(f"Dianas moleculares: {interv['targets']}"))
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5, _clean_latin1(f"Cascada intracelular y neuroplasticidad: {interv['stahl_mechanism']}"))
    pdf.ln(1)
    pdf.multi_cell(0, 5, _clean_latin1(f"Criterio terapeutico y manejo: {interv['jufe_clinical']}"))
    pdf.ln(3)

    # 3. Biomarcadores e Impacto Integral en la Semana Seleccionada
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, _clean_latin1(f"3. Resultados Cuantitativos de la Simulacion (Semana {weeks})"), 0, 1)

    metrics = [
        ("Escala MADRS estimada", f"{sim_state['madrs']} / 60 pts"),
        ("Expresion relativa de BDNF", f"{sim_state['bdnf_pct']} % respecto a eutimia"),
        ("Indice de actividad Eje HHA (Cortisol)", f"{sim_state['cortisol_index']} x basal"),
        ("Volumen Hipocampal relativo (ENIGMA)", f"{sim_state['hippocampal_vol_pct']} %"),
        ("Esfera Cognitiva (dlPFC / Hipocampo)", f"{sim_state['cognition']} %"),
        ("Esfera Afectiva y Motivacional", f"{sim_state['affective']} %"),
        ("Esfera Somatica y Cronobiologica", f"{sim_state['somatic_sleep']} %"),
        ("Esfera Vincular y Socio-ocupacional", f"{sim_state['social_work']} %"),
    ]
    pdf.set_font("Helvetica", "", 9)
    for label, val in metrics:
        pdf.set_text_color(51, 65, 85)
        pdf.cell(95, 5.5, _clean_latin1(f"  - {label}:"), 0, 0)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(90, 5.5, _clean_latin1(val), 0, 1)
        pdf.set_font("Helvetica", "", 9)
    pdf.ln(3)

    # 4. Tabla de Activación Regional MNI152
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(0, 7, _clean_latin1("4. Perfil de Activacion por Nodo Neuroanatomico (Coordenadas MNI152)"), 0, 1)

    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(76, 6, _clean_latin1("Region Neuroanatomica"), 1, 0, "L", True)
    pdf.cell(52, 6, _clean_latin1("Red Funcional"), 1, 0, "L", True)
    pdf.cell(28, 6, _clean_latin1("MNI (x,y,z)"), 1, 0, "C", True)
    pdf.cell(30, 6, _clean_latin1("Z-score Sem " + str(weeks)), 1, 1, "C", True)

    pdf.set_font("Helvetica", "", 8)
    for idx, (nid, info) in enumerate(MNI_NODES.items()):
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 252)
        pdf.set_text_color(30, 41, 59)
        zv = sim_state["z_scores"][nid]
        coords_str = f"{info['coords'][0]},{info['coords'][1]},{info['coords'][2]}"
        pdf.cell(76, 5.5, _clean_latin1(info["short"]), 1, 0, "L", fill)
        pdf.cell(52, 5.5, _clean_latin1(info["network"][:28]), 1, 0, "L", fill)
        pdf.cell(28, 5.5, _clean_latin1(coords_str), 1, 0, "C", fill)
        pdf.cell(30, 5.5, _clean_latin1(f"{zv:+.2f}"), 1, 1, "C", fill)

    pdf.ln(4)
    # 5. Salvataje Médico-Legal
    pdf.set_fill_color(254, 242, 242)
    pdf.set_draw_color(239, 68, 68)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(153, 27, 27)
    pdf.multi_cell(
        0,
        4.5,
        _clean_latin1(
            "AVISO MEDICO-LEGAL Y ETICO: Esta plataforma y el presente reporte constituyen una herramienta "
            "exclusivamente academica, docente y de divulgacion cientifica desarrollada por el Dr. Franco Nicolas "
            "Ponce Labella (Medico Residente de Psiquiatria). Los mapas neurofuncionales representan modelos "
            "computacionales agregados basados en literatura meta-analitica (ENIGMA, CANMAT, Stahl, Jufe) y no "
            "corresponden a neuroimagenes diagnosticas individuales. Ninguna informacion aqui contenida sustituye "
            "la evaluacion clinica presencial, el diagnostico ni la prescripcion de un medico especialista."
        ),
        border=1,
        fill=True,
    )

    raw_out = pdf.output(dest="S")
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1")
    return bytes(raw_out)


def build_clinical_narration_script(phenotype_key: str, intervention_key: str, weeks: int, sim_state: dict) -> str:
    """
    Redacta un guion en lenguaje médico natural, humano y fluido (sin tecnicismos robóticos ni exageraciones)
    para ser reproducido mediante síntesis de voz natural en el ateneo o presentación de congreso.
    """
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]

    if weeks == 0:
        return (
            f"En el estado basal sin tratamiento del {pheno['label']}, observamos una clara asimetría funcional. "
            f"Mientras los circuitos límbicos encargados de procesar el dolor psíquico y la amenaza, como la amígdala "
            f"y la corteza cingulada subgenual, se encuentran hiperactivos, la corteza prefrontal dorsolateral muestra "
            f"una marcada caída metabólica. Clínicamente, esto se traduce en una puntuación MADRS estimada de "
            f"{sim_state['madrs']} puntos, rumiación sostenida y dificultad para sostener el esfuerzo cognitivo y vincular."
        )
    elif weeks == 2:
        return (
            f"Al cumplirse la segunda semana con {interv['name']}, ya existe ocupación de los transportadores o dianas "
            f"moleculares en la hendidura sináptica, pero la neuroplasticidad estructural recién comienza. "
            f"En los antidepresivos monoaminérgicos clásicos, los autorreceptores somatodendríticos aún se están "
            f"desensibilizando, por lo que la mejoría clínica es incipiente, con un MADRS de {sim_state['madrs']}. "
            f"Explicar este desfase temporal al paciente es fundamental para evitar el abandono precoz."
        )
    elif weeks in [6, 12]:
        return (
            f"En la semana {weeks} bajo {interv['name']}, la cascada intracelular mediada por AMP cíclico, CREB y "
            f"factor neurotrófico derivado del cerebro alcanza un impacto funcional visible. La expresión de BDNF "
            f"asciende al {sim_state['bdnf_pct']} por ciento, disminuye la hiperreactividad amigdalar y la corteza "
            f"prefrontal recupera su capacidad reguladora sobre las redes límbicas. La puntuación MADRS desciende "
            f"a {sim_state['madrs']} puntos, reflejando una recuperación tangible en cognición, energía y vínculo."
        )
    else:
        return (
            f"Al alcanzar las 52 semanas de mantenimiento con {interv['name']}, el objetivo terapéutico deja de ser "
            f"únicamente el alivio sintomático para consolidar la neuroprotección a largo plazo. Se normaliza el eje "
            f"hipotálamo-hipófisis-adrenal, se favorece la recuperación del volumen hipocampal al "
            f"{sim_state['hippocampal_vol_pct']} por ciento y se interrumpe el fenómeno de sensibilización o kindling "
            f"que caracteriza a los trastornos depresivos recurrentes y a la distimia."
        )


def generate_speech_audio_bytes(script_text: str) -> bytes | None:
    """
    Genera audio MP3 en español con entonación natural para lectura clínica en vivo.
    Si no hay conexión de red disponible en el entorno de despliegue, devuelve None de forma segura
    para que la interfaz active automáticamente el sintetizador nativo Web Speech API del navegador.
    """
    try:
        from gtts import gTTS
        tts = gTTS(text=script_text, lang="es", tld="com.mx", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None
