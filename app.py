"""
GEMELO DIGITAL NEUROBIOLÓGICO Y PSICOFARMACOLÓGICO:
Abordaje Integral del Trastorno Depresivo Mayor Recurrente y Trastorno Depresivo Persistente (Distimia)

Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
Estética: Dashboard Científico de Congreso Médico (Dark Clinical Navy / Cyan / Amber)
"""

import io
import zipfile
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
    get_longitudinal_trajectories,
)
from neuro_visualizer import build_3d_brain_figure, build_orthogonal_slice_figure
from export_module import (
    generate_clinical_report_pdf,
    build_clinical_narration_script,
    generate_speech_audio_bytes,
)

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS CSS DE CONGRESO MÉDICO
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
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .congress-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.01em;
    }
    .congress-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0;
    }
    .author-badge {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 6px;
        padding: 0.25rem 0.65rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.6rem;
    }
    .clinical-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .analogy-box {
        background-color: rgba(245, 158, 11, 0.08);
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #FDE68A;
        font-size: 0.92rem;
        margin-top: 0.6rem;
    }
    .legal-disclaimer {
        background-color: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #FECACA;
        font-size: 0.82rem;
        margin-top: 1.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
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
            Simulación interactiva de redes cortico-límbicas (MNI152), farmacodinamia molecular (Stahl),
            criterios terapéuticos (Jufe / CANMAT) e impacto clínico integral.
        </div>
        <div class="author-badge">Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PANEL DE CONTROL LATERAL (PARÁMETROS DE SIMULACIÓN EN TIEMPO REAL)
# ==============================================================================
with st.sidebar:
    st.markdown("### Panel de Control Clínico")

    phenotype_key = st.selectbox(
        "1. Fenotipo Clínico Basal",
        options=list(PHENOTYPES.keys()),
        format_func=lambda k: PHENOTYPES[k]["label"],
    )

    intervention_key = st.selectbox(
        "2. Estrategia Terapéutica",
        options=list(INTERVENTIONS.keys()),
        format_func=lambda k: INTERVENTIONS[k]["name"],
    )

    weeks = st.select_slider(
        "3. Horizonte Temporal de Tratamiento",
        options=list(TIMEPOINTS.keys()),
        value=6,
        format_func=lambda w: TIMEPOINTS[w]["label"],
    )

    st.markdown("---")
    st.markdown("### Opciones del Visor Neuroanatómico")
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
        "Plano de Corte Ortogonal T1+fMRI",
        options=[
            "Axial (Z = -10 mm — Límbico/sgACC)",
            "Sagital (X = -24 mm — Frontolímbico)",
            "Coronal (Y = +24 mm — Prefrontal/Accumbens)",
        ],
    )
    show_tracts = st.checkbox("Mostrar tractos de conectividad funcional", value=True)
    show_labels = st.checkbox("Mostrar etiquetas anatómicas MNI", value=True)

    st.markdown("---")
    st.caption(
        "Referencias núcleo: Stahl's Essential Psychopharmacology (5ª ed.), "
        "Jufe Psicofarmacología Práctica, Consorcio ENIGMA-MDD, STAR*D y Guías CANMAT."
    )

# Ejecutar simulación neurobiológica actual
sim_state = simulate_brain_state(phenotype_key, intervention_key, weeks)
baseline_state = simulate_brain_state(phenotype_key, intervention_key, 0)
pheno_data = PHENOTYPES[phenotype_key]
interv_data = INTERVENTIONS[intervention_key]

# ==============================================================================
# MÉTRICAS BIOMÉDICAS Y CLÍNICAS EN TIEMPO REAL (BARRA SUPERIOR)
# ==============================================================================
m1, m2, m3, m4 = st.columns(4)
with m1:
    delta_madrs = round(sim_state["madrs"] - baseline_state["madrs"], 1)
    st.metric(
        label="Severidad Clínica (MADRS est.)",
        value=f"{sim_state['madrs']} / 60",
        delta=f"{delta_madrs:+.1f} pts vs basal" if weeks > 0 else "Basal sin tratar",
        delta_color="inverse",
    )
with m2:
    delta_bdnf = round(sim_state["bdnf_pct"] - baseline_state["bdnf_pct"], 1)
    st.metric(
        label="Señalización BDNF / TrkB",
        value=f"{sim_state['bdnf_pct']}%",
        delta=f"{delta_bdnf:+.1f}% plasticidad" if weeks > 0 else "Déficit neurotrófico",
    )
with m3:
    delta_cort = round(sim_state["cortisol_index"] - baseline_state["cortisol_index"], 2)
    st.metric(
        label="Actividad Eje HHA (Cortisol)",
        value=f"{sim_state['cortisol_index']}x",
        delta=f"{delta_cort:+.2f}x vs basal" if weeks > 0 else "Hipercortisolemia",
        delta_color="inverse",
    )
with m4:
    delta_hipp = round(sim_state["hippocampal_vol_pct"] - baseline_state["hippocampal_vol_pct"], 1)
    st.metric(
        label="Volumen Hipocampal (ENIGMA)",
        value=f"{sim_state['hippocampal_vol_pct']}%",
        delta=f"{delta_hipp:+.1f}% trofismo" if weeks > 0 else "Atrofia por estrés",
    )

# ==============================================================================
# PESTAÑAS PRINCIPALES DE LA PLATAFORMA
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Neuroimagen 3D y Cortes MNI",
    "2. Farmacodinamia (Stahl y Jufe)",
    "3. Neuroprogresión y Dimensiones",
    "4. Ateneo de Casos Clínicos",
    "5. Centro de Descargas y GitHub",
])

# ------------------------------------------------------------------------------
# PESTAÑA 1: NEUROIMAGEN INTERACTIVA 3D + CORTES ORTOGONALES + LOCUCIÓN CLÍNICA
# ------------------------------------------------------------------------------
with tab1:
    col_3d, col_ortho = st.columns([1.35, 1.0])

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
        st.subheader("Corte Estructural T1 + Mapa Funcional fMRI")
        fig_ortho = build_orthogonal_slice_figure(sim_state["z_scores"], plane=slice_plane)
        st.plotly_chart(fig_ortho, use_container_width=True)

        # Síntesis de voz natural para presentación en vivo
        st.markdown("#### Locución Clínica Explicativa (Modo Ateneo / Congreso)")
        narration_text = build_clinical_narration_script(phenotype_key, intervention_key, weeks, sim_state)
        st.info(narration_text)

        audio_bytes = generate_speech_audio_bytes(narration_text)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/mp3")
        else:
            # Respaldo nativo Web Speech API del navegador (funciona offline sin dependencias externas)
            escaped_text = narration_text.replace("\\", "\\\\").replace("'", "\\'").replace('"', '\\"').replace("\n", " ")
            components.html(
                f"""
                <button onclick="const u = new SpeechSynthesisUtterance('{escaped_text}'); u.lang='es-ES'; u.rate=0.98; window.speechSynthesis.cancel(); window.speechSynthesis.speak(u);"
                        style="background:#0284C7;color:white;border:none;padding:8px 16px;border-radius:6px;cursor:pointer;font-weight:600;font-family:sans-serif;">
                    Reproducir Explicación con Voz Natural
                </button>
                <button onclick="window.speechSynthesis.cancel();"
                        style="background:#334155;color:#E2E8F0;border:none;padding:8px 12px;border-radius:6px;cursor:pointer;margin-left:8px;font-family:sans-serif;">
                    Detener
                </button>
                """,
                height=48,
            )

    # Interpretación fisiopatológica y analogía clínica del estado actual
    st.markdown(
        f"""
        <div class="clinical-card">
            <strong>Lectura Neurobiológica ({pheno_data['label']} — {pheno_data['code']}):</strong><br>
            {pheno_data['summary']}
            <div class="analogy-box">{pheno_data['analogy']}</div>
            <div style="margin-top:0.6rem;font-size:0.84rem;color:#94A3B8;">
                <strong>Base empírica:</strong> {pheno_data['evidence_notes']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# PESTAÑA 2: FARMACODINAMIA MOLECULAR (STAHL) Y CRITERIOS CLÍNICOS (JUFE)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Análisis Psicofarmacológico: {interv_data['name']}")
    c_left, c_right = st.columns([1.15, 1.0])

    with c_left:
        st.markdown(
            f"""
            <div class="clinical-card">
                <span style="color:#38BDF8;font-weight:700;">{interv_data['category']}</span><br><br>
                <strong>Dianas Moleculares y Ocupación Receptora:</strong><br>
                {interv_data['targets']}<br><br>
                <strong>Cascada Intracelular y Neuroplasticidad (Enfoque Stahl):</strong><br>
                {interv_data['stahl_mechanism']}<br><br>
                <strong>Criterios Clínicos, Titulación y Seguridad (Enfoque Jufe):</strong><br>
                {interv_data['jufe_clinical']}<br><br>
                <strong>Perfil de Efectos Adversos y Manejo:</strong><br>
                {interv_data['adverse_profile']}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.success(f"Perla Clínica de Selección: {interv_data['clinical_pearls']}")

    with c_right:
        # Tabla comparativa de Z-scores nodales Basal vs Semana seleccionada
        rows = []
        for nid, info in MNI_NODES.items():
            z0 = baseline_state["z_scores"][nid]
            zt = sim_state["z_scores"][nid]
            rows.append({
                "Región": info["short"],
                "Red": info["network"].split("(")[0].strip(),
                "Z Basal": z0,
                f"Z Sem {weeks}": zt,
                "Cambio (ΔZ)": round(zt - z0, 2),
            })
        df_nodes = pd.DataFrame(rows)
        st.markdown("#### Cuantificación Nodal de Activación fMRI (Basal vs. Actual)")
        st.dataframe(df_nodes, use_container_width=True, hide_index=True, height=455)

    # Tabla comparativa global de todas las estrategias terapéuticas
    st.markdown("#### Matriz Comparativa de Estrategias Terapéuticas (Stahl / Jufe / CANMAT)")
    comp_rows = []
    for ikey, idata in INTERVENTIONS.items():
        comp_rows.append({
            "Intervención": idata["name"],
            "Dianas Principales": idata["targets"][:95] + "...",
            "Velocidad de Inicio": (
                "Ultra-rápida (24-72 h)"
                if idata["onset_speed"] == "ultra_fast"
                else ("Acelerada (2-4 sem)" if idata["onset_speed"] == "fast_aug" else "Estándar (3-6 sem)")
            ),
            "Perla Clínica Clave": idata["clinical_pearls"],
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# PESTAÑA 3: TRAYECTORIAS LONGITUDINALES (KINDLING) E IMPACTO INTEGRAL
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Trayectoria Longitudinal a 24 Meses: Prevención de Recurrencias y Neuroprogresión")
    df_traj = get_longitudinal_trajectories(phenotype_key)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_madrs = go.Figure()
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Suspension_Precoz"],
                name="Suspensión Precoz (Mes 2) — Recaída / Kindling",
                line=dict(color="#EF4444", width=3, dash="dash"),
            )
        )
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Monoterapia_Sostenida"],
                name="Monoterapia Farmacológica Sostenida",
                line=dict(color="#38BDF8", width=3),
            )
        )
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Combinada_Profilaxis"],
                name="Combinada (Fármaco + TCC/CBASP) + Profilaxis",
                line=dict(color="#10B981", width=3.5),
            )
        )
        fig_madrs.add_hline(y=10, line_dash="dot", line_color="#94A3B8", annotation_text="Umbral de Remisión (MADRS <= 10)")
        fig_madrs.update_layout(
            title="Evolución Sintomática (Escala MADRS a 24 Meses)",
            xaxis_title="Meses de seguimiento",
            yaxis_title="Puntuación MADRS",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", y=-0.22),
            height=410,
        )
        st.plotly_chart(fig_madrs, use_container_width=True)

    with col_g2:
        fig_hipp = go.Figure()
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Suspension"],
                name="Sin profilaxis (Neurotoxicidad por cortisol)",
                line=dict(color="#F59E0B", width=3, dash="dash"),
            )
        )
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Monoterapia"],
                name="Monoterapia sostenida (Neurogénesis BDNF)",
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
            title="Trofismo Hipocampal Relativo (% respecto a controles)",
            xaxis_title="Meses de seguimiento",
            yaxis_title="Volumen Hipocampal (%)",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", y=-0.22),
            height=410,
        )
        st.plotly_chart(fig_hipp, use_container_width=True)

    st.markdown("#### Impacto Integral en la Persona: De la Conectividad Cerebral a la Vida Cotidiana")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Esfera Cognitiva", f"{sim_state['cognition']}%", f"{sim_state['cognition'] - baseline_state['cognition']:+.1f}%")
        st.caption("Velocidad de procesamiento, memoria episódica hipocampal y control ejecutivo (dlPFC).")
    with d2:
        st.metric("Esfera Afectiva-Motivacional", f"{sim_state['affective']}%", f"{sim_state['affective'] - baseline_state['affective']:+.1f}%")
        st.caption("Atenuación de sesgo negativo amigdalar y recuperación del tono hedónico (NAcc).")
    with d3:
        st.metric("Esfera Somática y Sueño", f"{sim_state['somatic_sleep']}%", f"{sim_state['somatic_sleep'] - baseline_state['somatic_sleep']:+.1f}%")
        st.caption("Normalización de latencia REM, sueño profundo, eje HHA y reducción de dolor somático.")
    with d4:
        st.metric("Esfera Vincular y Laboral", f"{sim_state['social_work']}%", f"{sim_state['social_work'] - baseline_state['social_work']:+.1f}%")
        st.caption("Mentalización interpersonal, tolerancia al estrés y reinserción académica/ocupacional.")

# ------------------------------------------------------------------------------
# PESTAÑA 4: ATENEO DE CASOS CLÍNICOS INTERDISCIPLINARIOS
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Discusión de Casos Clínicos en Equipo Interdisciplinario")
    selected_case = st.selectbox("Seleccione un escenario clínico de ateneo:", options=list(CLINICAL_CASES.keys()))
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
        f"Sugerencia de simulación: En el panel lateral izquierdo, seleccione el fenotipo "
        f"**'{PHENOTYPES[case_info['phenotype']]['label']}'** y contraste la evolución con "
        f"**'{INTERVENTIONS[case_info['recommended_intervention']]['name']}'** desde la Semana 0 hasta la Semana 52."
    )

# ------------------------------------------------------------------------------
# PESTAÑA 5: CENTRO DE DESCARGAS DIRECTAS Y PAQUETE PARA GITHUB
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Centro de Descargas Académicas y Código Fuente para GitHub")
    st.markdown(
        "Desde esta sección puede descargar directamente el **informe técnico-científico en PDF** correspondiente "
        "a la simulación actual, los **datos cuantitativos en formato CSV** y el **paquete completo de código fuente** "
        "listo para subir a su repositorio de GitHub y desplegar en Streamlit Community Cloud."
    )

    dl1, dl2, dl3 = st.columns(3)

    with dl1:
        st.markdown("#### 1. Informe Científico en PDF")
        st.caption(
            "Incluye autoría, fundamentación de Stahl y Jufe, Z-scores nodales de la simulación actual, "
            "biomarcadores y descargo médico-legal."
        )
        pdf_bytes = generate_clinical_report_pdf(phenotype_key, intervention_key, weeks, sim_state)
        st.download_button(
            label="Descargar Informe PDF de Simulación",
            data=pdf_bytes,
            file_name=f"Informe_NeuroSimulador_{phenotype_key}_Sem{weeks}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with dl2:
        st.markdown("#### 2. Dataset Cuantitativo (CSV)")
        st.caption(
            "Exporta los Z-scores por coordenada MNI152 y las curvas longitudinales a 24 meses para análisis "
            "estadístico o presentación."
        )
        export_df = pd.DataFrame([
            {
                "Nodo_ID": nid,
                "Region": info["name"],
                "Red_Funcional": info["network"],
                "MNI_X": info["coords"][0],
                "MNI_Y": info["coords"][1],
                "MNI_Z": info["coords"][2],
                "Z_Basal": baseline_state["z_scores"][nid],
                f"Z_Semana_{weeks}": sim_state["z_scores"][nid],
            }
            for nid, info in MNI_NODES.items()
        ])
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Descargar Matriz Neurofuncional (CSV)",
            data=csv_bytes,
            file_name=f"Matriz_MNI152_{phenotype_key}_Sem{weeks}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with dl3:
        st.markdown("#### 3. Código Fuente Completo (GitHub)")
        st.caption(
            "Descarga el proyecto estructurado (`app.py`, `clinical_engine.py`, `neuro_visualizer.py`, "
            "`export_module.py`, `requirements.txt` y `README.md`) listo para `git push`."
        )
        zip_buf = io.BytesIO()
        from pathlib import Path
        base_dir = Path(__file__).resolve().parent
        files_to_pack = [
            "app.py",
            "clinical_engine.py",
            "neuro_visualizer.py",
            "export_module.py",
            "requirements.txt",
            "README.md",
            ".streamlit/config.toml",
        ]
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in files_to_pack:
                fpath = base_dir / fname
                if fpath.exists():
                    zf.write(fpath, arcname=fname)
        zip_buf.seek(0)
        st.download_button(
            label="Descargar Repositorio GitHub (.ZIP)",
            data=zip_buf.getvalue(),
            file_name="neurosimulador_tdm_distimia_github.zip",
            mime="application/zip",
            use_container_width=True,
        )

# ==============================================================================
# SALVATAJE MÉDICO-LEGAL PERMANENTE AL PIE DE LA APLICACIÓN
# ==============================================================================
st.markdown(
    """
    <div class="legal-disclaimer">
        <strong>Aviso Médico-Legal y Ético:</strong> Esta plataforma interactiva constituye una herramienta exclusivamente
        académica, docente y de divulgación científica diseñada por el <strong>Dr. Franco Nicolás Ponce Labella
        (Médico Residente de Psiquiatría)</strong>. Los modelos tridimensionales y mapas funcionales representan
        síntesis computacionales basadas en evidencia meta-analítica publicada (Consorcio ENIGMA-MDD, STAR*D, CANMAT,
        Stahl y Jufe) y no corresponden a estudios de neuroimagen diagnóstica de un paciente individual. Su contenido
        no sustituye bajo ninguna circunstancia la valoración médica presencial, el juicio clínico ni la prescripción
        farmacológica individualizada.
    </div>
    """,
    unsafe_allow_html=True,
)
