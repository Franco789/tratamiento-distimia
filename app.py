"""
GEMELO DIGITAL NEUROBIOLÓGICO Y PSICOFARMACOLÓGICO:
Abordaje Integral del Trastorno Depresivo Mayor Recurrente y Trastorno Depresivo Persistente (Distimia)

Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from clinical_engine import (
    PHENOTYPES,
    INTERVENTIONS,
    TIMEPOINTS,
    MNI_NODES,
    CLINICAL_CASES,
    simulate_brain_state,
    build_dynamic_neuro_explanation,
    get_longitudinal_trajectories,
)
from neuro_visualizer import build_3d_brain_figure, build_orthogonal_slice_figure
from export_module import (
    generate_clinical_report_pdf,
    build_clinical_narration_script,
    generate_speech_audio_bytes,
)

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS EDITORIALES DE CONGRESO MÉDICO
# ==============================================================================
st.set_page_config(
    page_title="NeuroSimulador TDM Recurrente y Distimia | Dr. Franco N. Ponce Labella",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    .congress-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-left: 5px solid #38BDF8;
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .congress-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }
    .congress-subtitle {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.45;
    }
    .author-badge {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.15);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 6px;
        padding: 0.3rem 0.75rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.7rem;
    }
    .clinical-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.95rem;
        line-height: 1.55;
    }
    .visual-guide-box {
        background-color: rgba(56, 189, 248, 0.08);
        border-left: 4px solid #38BDF8;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #E0F2FE;
        font-size: 0.92rem;
        margin-top: 0.75rem;
        line-height: 1.5;
    }
    .analogy-box {
        background-color: rgba(245, 158, 11, 0.09);
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #FDE68A;
        font-size: 0.92rem;
        margin-top: 0.75rem;
        line-height: 1.5;
    }
    .legal-disclaimer {
        background-color: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        color: #FECACA;
        font-size: 0.84rem;
        margin-top: 1.6rem;
        line-height: 1.5;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .pedagogic-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }
    .pedagogic-table th {
        background-color: #1E293B;
        color: #38BDF8;
        text-align: left;
        padding: 0.7rem 0.85rem;
        border: 1px solid #334155;
    }
    .pedagogic-table td {
        background-color: #111827;
        color: #E2E8F0;
        padding: 0.7rem 0.85rem;
        border: 1px solid #1F2937;
        vertical-align: top;
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# ENCABEZADO INSTITUCIONAL DE CONGRESO
# ==============================================================================
st.markdown(
    """
    <div class="congress-header">
        <div class="congress-title">Gemelo Digital Neurobiológico y Psicofarmacológico: TDM Recurrente y Distimia</div>
        <div class="congress-subtitle">
            Plataforma interactiva de neuroimagen funcional (MNI152), farmacodinamia molecular (Stahl),
            criterios terapéuticos clínicos (Jufe / CANMAT) e impacto biopsicosocial integral.
        </div>
        <div class="author-badge">Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PANEL DE CONTROL LATERAL
# ==============================================================================
with st.sidebar:
    st.markdown("### Panel de Control Clínico")

    phenotype_key = st.selectbox(
        "1. Cuadro Clínico Basal",
        options=list(PHENOTYPES.keys()),
        format_func=lambda k: PHENOTYPES[k]["label"],
    )

    intervention_key = st.selectbox(
        "2. Estrategia Terapéutica",
        options=list(INTERVENTIONS.keys()),
        format_func=lambda k: INTERVENTIONS[k]["name"],
    )

    weeks = st.select_slider(
        "3. Tiempo de Tratamiento",
        options=list(TIMEPOINTS.keys()),
        value=6,
        format_func=lambda w: TIMEPOINTS[w]["label"],
    )

    st.markdown("---")
    st.markdown("### Controles del Visor Cerebral")
    view_preset = st.selectbox(
        "Ángulo de Cámara 3D",
        options=[
            "3/4 Antero-Lateral",
            "Vista Sagital Izquierda",
            "Vista Axial Superior",
            "Vista Coronal Frontal",
        ],
    )
    slice_plane = st.selectbox(
        "Plano de Corte Resonancia T1+fMRI",
        options=[
            "Axial (Z = -10 mm — Límbico/sgACC)",
            "Sagital (X = -24 mm — Frontolímbico)",
            "Coronal (Y = +24 mm — Prefrontal/Accumbens)",
        ],
    )
    show_tracts = st.checkbox("Mostrar tractos de conectividad", value=True)
    show_labels = st.checkbox("Mostrar nombres anatómicos clave", value=True)

    st.markdown("---")
    st.caption(
        "Bibliografía base: Stahl's Essential Psychopharmacology (5ª ed.), "
        "Jufe Psicofarmacología Práctica (4ª ed.), Consorcio ENIGMA-MDD, STAR*D y Guías CANMAT 2023."
    )

# Ejecutar simulación dinámica
sim_state = simulate_brain_state(phenotype_key, intervention_key, weeks)
baseline_state = simulate_brain_state(phenotype_key, intervention_key, 0)
dyn_explanation = build_dynamic_neuro_explanation(phenotype_key, intervention_key, weeks, sim_state)
pheno_data = PHENOTYPES[phenotype_key]
interv_data = INTERVENTIONS[intervention_key]

# ==============================================================================
# MÉTRICAS BIOMÉDICAS CON EXPLICACIÓN PEDAGÓGICA INTEGRADA
# ==============================================================================
m1, m2, m3, m4 = st.columns(4)
with m1:
    delta_madrs = round(sim_state["madrs"] - baseline_state["madrs"], 1)
    st.metric(
        label="Severidad Clínica (Escala MADRS)",
        value=f"{sim_state['madrs']} / 60 pts",
        delta=f"{delta_madrs:+.1f} pts vs basal (<=10 remisión)" if weeks > 0 else "Basal sin tratamiento",
        delta_color="inverse",
    )
    st.caption("Evalúa tristeza, anhedonia, sueño y concentración. Meta clínica: <= 10 puntos.")
with m2:
    delta_bdnf = round(sim_state["bdnf_pct"] - baseline_state["bdnf_pct"], 1)
    st.metric(
        label="Neuroplasticidad (BDNF / TrkB)",
        value=f"{sim_state['bdnf_pct']}%",
        delta=f"{delta_bdnf:+.1f}% vs basal (100% eutimia)" if weeks > 0 else "Déficit neurotrófico basal",
    )
    st.caption("Proteína que repara conexiones sinápticas dañadas por el estrés crónico.")
with m3:
    delta_cort = round(sim_state["cortisol_index"] - baseline_state["cortisol_index"], 2)
    st.metric(
        label="Estrés Neuroendocrino (Cortisol)",
        value=f"{sim_state['cortisol_index']}x",
        delta=f"{delta_cort:+.2f}x vs basal (1.00x normal)" if weeks > 0 else "Hipercortisolemia activa",
        delta_color="inverse",
    )
    st.caption("Actividad del eje Hipotálamo-Hipófisis-Adrenal. 1.00x indica normalización.")
with m4:
    delta_hipp = round(sim_state["hippocampal_vol_pct"] - baseline_state["hippocampal_vol_pct"], 1)
    st.metric(
        label="Trofismo Hipocampal (ENIGMA)",
        value=f"{sim_state['hippocampal_vol_pct']}%",
        delta=f"{delta_hipp:+.1f}% recuperación estructural" if weeks > 0 else "Atrofia por episodios previos",
    )
    st.caption("Volumen del hipocampo respecto a controles sanos (100%). Requiere meses de sostén.")

# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Neuroimagen 3D y Lectura Clínica",
    "2. Farmacodinamia (Stahl y Jufe)",
    "3. Neuroprogresión y Calidad de Vida",
    "4. Ateneo de Casos Clínicos",
    "5. Descargar Informe Científico (PDF)",
])

# ------------------------------------------------------------------------------
# PESTAÑA 1: NEUROIMAGEN INTERACTIVA + INTERPRETACIÓN DINÁMICA + VOZ NATURAL
# ------------------------------------------------------------------------------
with tab1:
    col_3d, col_ortho = st.columns([1.3, 1.0])

    with col_3d:
        st.subheader("Modelo Cortico-Límbico Tridimensional (MNI152)")
        fig_3d = build_3d_brain_figure(
            z_scores=sim_state["z_scores"],
            connectivity=sim_state["connectivity"],
            show_tracts=show_tracts,
            show_labels=show_labels,
            view_preset=view_preset,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col_ortho:
        st.subheader("Corte Anatómico T1 + Mapa Funcional fMRI")
        fig_ortho = build_orthogonal_slice_figure(sim_state["z_scores"], plane=slice_plane)
        st.plotly_chart(fig_ortho, use_container_width=True)

        st.markdown("#### Locución Clínica en Vivo (Modo Ateneo / Congreso)")
        narration_text = build_clinical_narration_script(phenotype_key, intervention_key, weeks, sim_state)
        st.info(narration_text)

        audio_bytes = generate_speech_audio_bytes(narration_text)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/mp3")
        else:
            escaped_text = (
                narration_text.replace("\\", "\\\\")
                .replace("'", "\\'")
                .replace('"', '\\"')
                .replace("\n", " ")
            )
            components.html(
                f"""
                <button onclick="const u = new SpeechSynthesisUtterance('{escaped_text}'); u.lang='es-ES'; u.rate=0.98; window.speechSynthesis.cancel(); window.speechSynthesis.speak(u);"
                        style="background:#0284C7;color:white;border:none;padding:9px 18px;border-radius:6px;cursor:pointer;font-weight:600;font-family:sans-serif;">
                    Reproducir Explicación con Voz Natural
                </button>
                <button onclick="window.speechSynthesis.cancel();"
                        style="background:#334155;color:#E2E8F0;border:none;padding:9px 14px;border-radius:6px;cursor:pointer;margin-left:8px;font-family:sans-serif;">
                    Detener
                </button>
                """,
                height=50,
            )

    # Leyenda pedagógica de colores y números
    st.markdown(
        """
        <div class="clinical-card">
            <strong style="color:#38BDF8;">Guía Rápida de Interpretación Visual (¿Qué significan los colores y números?):</strong><br>
            • <span style="color:#EF4444;font-weight:700;">Rojo / Ámbar (Z positivo, +1.0 a +2.5):</span> <strong>Hiperactividad patológica</strong> (ej. Amígdala, Corteza Subgenual sgACC y Precúneo). Traduce alarma emocional, dolor psíquico y rumiación.<br>
            • <span style="color:#38BDF8;font-weight:700;">Azul Cian (Z negativo, -1.0 a -2.5):</span> <strong>Hipoactividad / Déficit metabólico</strong> (ej. Corteza Prefrontal dlPFC y Núcleo Accumbens). Traduce fallos ejecutivos, apatía y anhedonia.<br>
            • <span style="color:#10B981;font-weight:700;">Verde Esmeralda (Z cercano a 0.0):</span> <strong>Normalización eutímica</strong>. Indica que la estructura y sus tractos de conexión recuperaron su equilibrio fisiológico.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Bloque 100% DINÁMICO que cambia según Fenotipo + Fármaco + Semana
    st.markdown(
        f"""
        <div class="clinical-card">
            <strong style="font-size:1.08rem;color:#F8FAFC;">{dyn_explanation['headline']}</strong><br><br>
            {dyn_explanation['what_happens']}
            <div class="visual-guide-box"><strong>Cómo interpretar las imágenes en este paso:</strong> {dyn_explanation['visual_guide']}</div>
            <div class="analogy-box">{dyn_explanation['analogy']}</div>
            <div style="margin-top:0.75rem;font-size:0.84rem;color:#94A3B8;">
                <strong>{dyn_explanation['references']}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# PESTAÑA 2: FARMACODINAMIA (STAHL Y JUFE) Y CAMBIOS CIRCUITO POR CIRCUITO
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Análisis Psicofarmacológico: {interv_data['name']}")

    st.markdown(
        f"""
        <div class="clinical-card">
            <span style="color:#38BDF8;font-weight:700;font-size:1rem;">{interv_data['category']}</span><br>
            <span style="color:#10B981;font-weight:600;">Foco neurobiológico principal: {interv_data['primary_focus']}</span><br><br>
            <strong>1. Dianas Moleculares y Ocupación Receptora:</strong><br>
            {interv_data['targets']}<br><br>
            <strong>2. Cascada Intracelular y Neuroplasticidad (Stahl):</strong><br>
            {interv_data['stahl_mechanism']}<br><br>
            <strong>3. Criterios Clínicos, Titulación y Seguridad (Jufe / CANMAT):</strong><br>
            {interv_data['jufe_clinical']}<br><br>
            <strong>4. Perfil de Efectos Adversos y Manejo Práctico:</strong><br>
            {interv_data['adverse_profile']}<br><br>
            <span style="font-size:0.85rem;color:#94A3B8;"><strong>Referencia bibliográfica:</strong> {interv_data['references']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.success(f"Perla Clínica Diferencial: {interv_data['clinical_pearls']}")

    # Tabla pedagógica completa (sin recortes) de impacto por región cerebral
    st.markdown(f"#### Impacto Específico por Estructura Cerebral en Semana {weeks} ({interv_data['short_name']})")
    st.caption(
        "Esta tabla traduce los cambios neurofuncionales (Z-score respecto a controles sanos, donde 0.00 es eutimia) "
        "a su significado clínico directo en el paciente."
    )

    rows_html = []
    for nid, info in MNI_NODES.items():
        z0 = baseline_state["z_scores"][nid]
        zt = sim_state["z_scores"][nid]
        interp = sim_state["region_interpretations"][nid]
        rows_html.append(
            f"<tr>"
            f"<td><strong>{info['name']}</strong><br><span style='color:#38BDF8;font-size:0.82rem;'>{info['network']}</span></td>"
            f"<td>{info['role_plain']}<br><em style='color:#94A3B8;font-size:0.83rem;'>{info['symptom_link']}</em></td>"
            f"<td style='white-space:nowrap;'>Basal: <strong>{z0:+.2f}</strong><br>Sem {weeks}: <strong>{zt:+.2f}</strong></td>"
            f"<td><span style='color:#10B981;font-weight:600;'>{interp}</span></td>"
            f"</tr>"
        )

    table_nodes_html = f"""
    <table class="pedagogic-table">
        <thead>
            <tr>
                <th style="width:24%;">Estructura Cerebral</th>
                <th style="width:42%;">Función y Traducción Clínica de su Alteración</th>
                <th style="width:14%;">Actividad (Z)</th>
                <th style="width:20%;">Evolución con {interv_data['short_name']}</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows_html)}
        </tbody>
    </table>
    """
    st.markdown(table_nodes_html, unsafe_allow_html=True)

    # Tabla comparativa completa de las 7 estrategias terapéuticas (sin truncamiento)
    st.markdown("#### Comparación Integral de Estrategias Terapéuticas (Stahl / Jufe / CANMAT)")
    comp_rows_html = []
    for ikey, idata in INTERVENTIONS.items():
        vel = (
            "Ultra-rápida (24-72 h)"
            if idata["onset_speed"] == "ultra_fast"
            else ("Acelerada (2-4 sem)" if idata["onset_speed"] == "fast_aug" else "Estándar (3-6 sem)")
        )
        comp_rows_html.append(
            f"<tr>"
            f"<td><strong>{idata['name']}</strong><br><span style='color:#38BDF8;font-size:0.82rem;'>Inicio: {vel}</span></td>"
            f"<td>{idata['primary_focus']}</td>"
            f"<td>{idata['clinical_pearls']}<br><span style='color:#94A3B8;font-size:0.8rem;'>Ref: {idata['references']}</span></td>"
            f"</tr>"
        )

    table_comp_html = f"""
    <table class="pedagogic-table">
        <thead>
            <tr>
                <th style="width:26%;">Estrategia Terapéutica</th>
                <th style="width:34%;">Circuito Objetivo Principal</th>
                <th style="width:40%;">Diferencial Clínico y Referencia</th>
            </tr>
        </thead>
        <tbody>
            {''.join(comp_rows_html)}
        </tbody>
    </table>
    """
    st.markdown(table_comp_html, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# PESTAÑA 3: NEUROPROGRESIÓN A 24 MESES E IMPACTO EN LA VIDA DEL PACIENTE
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Trayectoria Longitudinal a 24 Meses: Prevención de Recurrencias y Fenómeno de Kindling")
    st.markdown(
        "En el Trastorno Depresivo Recurrente y la Distimia, suspender el tratamiento al sentir mejoría inicial "
        "(mes 2) antes de consolidar la sinaptogénesis reactiva el eje del estrés y aumenta la vulnerabilidad a recaídas "
        "(fenómeno de sensibilización o *kindling*, Post RM; Guías CANMAT)."
    )

    df_traj = get_longitudinal_trajectories(phenotype_key)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_madrs = go.Figure()
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Suspension_Precoz"],
                name="Suspensión Precoz (Mes 2) — Recaída",
                line=dict(color="#EF4444", width=3, dash="dash"),
            )
        )
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Monoterapia_Sostenida"],
                name="Monoterapia Sostenida",
                line=dict(color="#38BDF8", width=3),
            )
        )
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Combinada_Profilaxis"],
                name="Combinada (Fármaco + Psicoterapia)",
                line=dict(color="#10B981", width=3.5),
            )
        )
        fig_madrs.add_hline(y=10, line_dash="dot", line_color="#94A3B8", annotation_text="Umbral Remisión (<= 10)")
        fig_madrs.update_layout(
            title=dict(text="Evolución Sintomática (Escala MADRS a 24 Meses)", y=0.96),
            xaxis_title="Meses de seguimiento clínico",
            yaxis_title="Severidad MADRS (0-60)",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(t=85, b=55, l=50, r=20),
            height=430,
        )
        st.plotly_chart(fig_madrs, use_container_width=True)

    with col_g2:
        fig_hipp = go.Figure()
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Suspension"],
                name="Sin profilaxis (Pérdida por cortisol)",
                line=dict(color="#F59E0B", width=3, dash="dash"),
            )
        )
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Monoterapia"],
                name="Monoterapia sostenida",
                line=dict(color="#38BDF8", width=3),
            )
        )
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Combinada"],
                name="Terapia combinada + Mantenimiento",
                line=dict(color="#10B981", width=3.5),
            )
        )
        fig_hipp.update_layout(
            title=dict(text="Trofismo Hipocampal Relativo (% respecto a controles)", y=0.96),
            xaxis_title="Meses de seguimiento clínico",
            yaxis_title="Volumen Hipocampal (%)",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(t=85, b=55, l=50, r=20),
            height=430,
        )
        st.plotly_chart(fig_hipp, use_container_width=True)

    st.markdown("#### Impacto Integral en la Persona (0% = deterioro severo | 100% = funcionalidad eutímica plena)")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Esfera Cognitiva", f"{sim_state['cognition']}%", f"{sim_state['cognition'] - baseline_state['cognition']:+.1f}% vs basal")
        st.caption("Velocidad de procesamiento, memoria episódica hipocampal y control ejecutivo prefrontal.")
    with d2:
        st.metric("Esfera Afectiva-Motivacional", f"{sim_state['affective']}%", f"{sim_state['affective'] - baseline_state['affective']:+.1f}% vs basal")
        st.caption("Atenuación de alarma amigdalar y recuperación del placer anticipatorio (núcleo accumbens).")
    with d3:
        st.metric("Esfera Somática y Sueño", f"{sim_state['somatic_sleep']}%", f"{sim_state['somatic_sleep'] - baseline_state['somatic_sleep']:+.1f}% vs basal")
        st.caption("Normalización de latencia REM, sueño profundo, eje del cortisol y alivio de fatiga física.")
    with d4:
        st.metric("Esfera Vincular y Laboral", f"{sim_state['social_work']}%", f"{sim_state['social_work'] - baseline_state['social_work']:+.1f}% vs basal")
        st.caption("Mentalización interpersonal, tolerancia a la frustración y reinserción académica/laboral.")

# ------------------------------------------------------------------------------
# PESTAÑA 4: ATENEO DE CASOS CLÍNICOS
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Discusión de Casos Clínicos en Equipo Interdisciplinario")
    selected_case = st.selectbox("Seleccione un escenario clínico para discutir:", options=list(CLINICAL_CASES.keys()))
    case_info = CLINICAL_CASES[selected_case]

    st.markdown(
        f"""
        <div class="clinical-card">
            <strong style="color:#38BDF8;font-size:1.05rem;">Viñeta Clínica:</strong><br><br>
            {case_info['vignette']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Ejes de Discusión Clínica y Neurobiológica:**")
    for idx, pt in enumerate(case_info["discussion_points"], 1):
        st.markdown(f"{idx}. {pt}")

    st.info(
        f"Ejercicio sugerido en el simulador: En el panel lateral izquierdo, seleccione el cuadro "
        f"**'{PHENOTYPES[case_info['phenotype']]['label']}'**, elija la estrategia "
        f"**'{INTERVENTIONS[case_info['recommended_intervention']]['name']}'** y desplace el tiempo desde Semana 0 hasta Semana 52."
    )

# ------------------------------------------------------------------------------
# PESTAÑA 5: DESCARGA ÚNICA DE INFORME CIENTÍFICO (PDF)
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Generación y Descarga del Informe Científico en PDF")
    st.markdown(
        "El documento generado integra de forma pedagógica y estructurada el análisis completo de la simulación "
        "actualmente seleccionada en el panel izquierdo (**Cuadro Clínico + Estrategia Terapéutica + Semana de Evolución**), "
        "incluyendo farmacodinamia (Stahl), criterios clínicos (Jufe/CANMAT), interpretación circuito por circuito, "
        "referencias bibliográficas y aviso médico-legal."
    )

    st.markdown(
        f"""
        <div class="clinical-card">
            <strong>Configuración lista para exportar:</strong><br>
            • <strong>Cuadro Clínico:</strong> {pheno_data['label']} ({pheno_data['code']})<br>
            • <strong>Estrategia Terapéutica:</strong> {interv_data['name']}<br>
            • <strong>Horizonte Temporal:</strong> {TIMEPOINTS[weeks]['label']}<br>
            • <strong>Autoría:</strong> Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
        </div>
        """,
        unsafe_allow_html=True,
    )

    pdf_bytes = generate_clinical_report_pdf(phenotype_key, intervention_key, weeks, sim_state, baseline_state)
    st.download_button(
        label="Descargar Informe Científico Completo (PDF)",
        data=pdf_bytes,
        file_name=f"Informe_Cientifico_{phenotype_key}_{intervention_key}_Sem{weeks}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

# ==============================================================================
# SALVATAJE MÉDICO-LEGAL PERMANENTE
# ==============================================================================
st.markdown(
    """
    <div class="legal-disclaimer">
        <strong>Aviso Médico-Legal y Ético:</strong> Esta plataforma interactiva constituye una herramienta exclusivamente
        académica, docente y de divulgación científica diseñada por el <strong>Dr. Franco Nicolás Ponce Labella
        (Médico Residente de Psiquiatría)</strong>. Los modelos cerebrales tridimensionales y mapas funcionales representan
        síntesis computacionales basadas en literatura meta-analítica publicada (Consorcio ENIGMA-MDD, STAR*D, CANMAT,
        Stahl y Jufe) y no corresponden a estudios de neuroimagen diagnóstica de un paciente individual. Su contenido
        no sustituye bajo ninguna circunstancia la valoración médica presencial, el juicio clínico ni la prescripción
        farmacológica individualizada.
    </div>
    """,
    unsafe_allow_html=True,
)
