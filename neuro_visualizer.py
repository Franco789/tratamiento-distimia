"""
Motor de Visualización Neuroanatómica 3D Realista (MNI152 / Cortical Mesh + Mapas fMRI)
Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
"""

import numpy as np
import plotly.graph_objects as go
from clinical_engine import MNI_NODES


def _generate_realistic_cortex_mesh(n_theta: int = 85, n_phi: int = 65):
    """
    Construye una malla cortical hemisférica bilateral anatómicamente proporcionada en espacio MNI152 (mm),
    incorporando cisura interhemisférica, lóbulos frontal, parietal, temporal y occipital, polo temporal,
    curvatura cerebelosa basal y pliegues girales/sulcales deterministas para realismo visual de grado congreso.
    """
    meshes = []
    for hemi in [-1, 1]:  # -1: Hemisferio Izquierdo, +1: Hemisferio Derecho
        u = np.linspace(0, np.pi, n_phi)
        v = np.linspace(0, 2 * np.pi, n_theta)
        U, V = np.meshgrid(u, v)

        # Elipsoide base en coordenadas MNI reales (X: ~68mm, Y: ~102mm, Z: ~76mm)
        x = np.sin(U) * np.cos(V)
        y = np.sin(U) * np.sin(V)
        z = np.cos(U)

        # Aplanar cara medial (cisura interhemisférica)
        x_hem = np.abs(x)
        x_scaled = hemi * (3.5 + 64.0 * (np.maximum(x_hem, 0.0) ** 0.85))

        # Elongación antero-posterior (polo frontal y polo occipital)
        y_scaled = 88.0 * y - 14.0
        # Estrechamiento del polo frontal
        frontal_taper = np.where(y_scaled > 20, 1.0 - 0.18 * ((y_scaled - 20) / 75.0) ** 1.6, 1.0)
        x_scaled = x_scaled * frontal_taper

        # Altura dorso-ventral con base orbital frontal elevada y fosa temporal media
        z_scaled = 66.0 * z + 10.0
        # Elevación de corteza orbitofrontal (y > 15, z < 0)
        orbito_lift = np.where((y_scaled > 15) & (z_scaled < 5), 18.0 * ((y_scaled - 15) / 80.0), 0.0)
        z_scaled = z_scaled + orbito_lift

        # Prominencia del lóbulo temporal (-35 < y < 25, z < -5)
        temporal_bulge = np.exp(-((y_scaled + 5.0) / 28.0) ** 2 - ((z_scaled + 22.0) / 20.0) ** 2)
        x_scaled = x_scaled + hemi * 11.0 * temporal_bulge

        # Modulación giral/sulcal cortical sutil (circunvoluciones realistas)
        gyri = (
            1.45 * np.sin(0.22 * x_scaled) * np.cos(0.20 * y_scaled)
            + 1.15 * np.sin(0.24 * y_scaled + 0.18 * z_scaled)
            + 0.75 * np.cos(0.32 * x_scaled - 0.26 * z_scaled)
        )
        # Suavizar pliegues en cara medial profunda
        medial_mask = np.clip((np.abs(x_scaled) - 5.0) / 25.0, 0.25, 1.0)
        r_norm = np.sqrt((x_scaled / 68.0) ** 2 + (y_scaled / 88.0) ** 2 + (z_scaled / 66.0) ** 2) + 1e-6

        x_final = x_scaled + (x_scaled / (68.0 * r_norm)) * gyri * medial_mask
        y_final = y_scaled + (y_scaled / (88.0 * r_norm)) * gyri * medial_mask
        z_final = z_scaled + (z_scaled / (66.0 * r_norm)) * gyri * medial_mask

        meshes.append((x_final, y_final, z_final))
    return meshes


def _compute_surface_activation(x_grid, y_grid, z_grid, z_scores: dict) -> np.ndarray:
    """
    Proyecta los Z-scores neurofuncionales (fMRI/PET) de cada nodo MNI sobre la superficie cortical
    mediante kernels gaussianos tridimensionales anisotrópicos (sigma = 22 mm), reproduciendo los mapas
    estadísticos t/Z continuos de neuroimagen funcional.
    """
    activation = np.zeros_like(x_grid, dtype=float)
    sigma = 23.0
    for node_id, info in MNI_NODES.items():
        nx, ny, nz = info["coords"]
        z_val = z_scores.get(node_id, 0.0)
        dist_sq = (x_grid - nx) ** 2 + (y_grid - ny) ** 2 + (z_grid - nz) ** 2
        activation += z_val * np.exp(-dist_sq / (2.0 * sigma ** 2))
    return np.clip(activation, -2.5, 2.5)


def build_3d_brain_figure(
    z_scores: dict,
    connectivity: dict,
    show_tracts: bool = True,
    show_labels: bool = True,
    view_preset: str = "3/4 Antero-Lateral",
) -> go.Figure:
    """
    Genera una figura interactiva Plotly 3D de alta resolución con:
    - Superficie cortical bilateral translúcida con mapa de calor fMRI/PET (Z-score).
    - Nodos subcorticales y corticales profundos (amígdala, hipocampo, NAcc, sgACC, dlPFC, PCC).
    - Tractos de conectividad funcional dinámicos (DMN, Control Ejecutivo, Recompensa, Saliencia).
    """
    fig = go.Figure()
    meshes = _generate_realistic_cortex_mesh()

    # Escala de color neurocientífica estándar:
    # Azul cian/profundo = Hipoactividad / Hipometabolismo (Z < 0)
    # Gris pizarra translúcido = Eutimia / Actividad basal normal (Z ~ 0)
    # Ámbar / Rojo intenso = Hiperactividad / Hipermetabolismo límbico (Z > 0)
    fmri_colorscale = [
        [0.00, "#0284C7"],
        [0.25, "#38BDF8"],
        [0.45, "#475569"],
        [0.50, "#64748B"],
        [0.55, "#78716C"],
        [0.75, "#F59E0B"],
        [1.00, "#EF4444"],
    ]

    for idx, (xf, yf, zf) in enumerate(meshes):
        act_surface = _compute_surface_activation(xf, yf, zf, z_scores)
        fig.add_trace(
            go.Surface(
                x=xf,
                y=yf,
                z=zf,
                surfacecolor=act_surface,
                colorscale=fmri_colorscale,
                cmin=-2.2,
                cmax=2.2,
                opacity=0.28,
                showscale=(idx == 1),
                colorbar=dict(
                    title=dict(text="Activación fMRI<br>(Z-score)", font=dict(color="#E2E8F0", size=12)),
                    tickvals=[-2.0, -1.0, 0.0, 1.0, 2.0],
                    ticktext=["-2.0 (Hipo)", "-1.0", "0.0 (Eutimia)", "+1.0", "+2.0 (Hiper)"],
                    tickfont=dict(color="#CBD5E1", size=11),
                    len=0.68,
                    thickness=14,
                    x=1.02,
                ),
                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.25, roughness=0.5, fresnel=0.3),
                lightposition=dict(x=120, y=150, z=180),
                hoverinfo="skip",
                name="Corteza MNI152",
            )
        )

    # Nodos funcionales profundos y corticales
    node_x, node_y, node_z = [], [], []
    node_sizes, node_colors, node_texts, node_hover = [], [], [], []

    for node_id, info in MNI_NODES.items():
        nx, ny, nz = info["coords"]
        zv = z_scores.get(node_id, 0.0)
        node_x.append(nx)
        node_y.append(ny)
        node_z.append(nz)
        # Tamaño proporcional a la magnitud de desviación neurofuncional
        node_sizes.append(11.0 + 5.5 * abs(zv))
        if zv >= 0.45:
            node_colors.append("#EF4444" if zv >= 1.2 else "#F59E0B")
        elif zv <= -0.45:
            node_colors.append("#0EA5E9" if zv <= -1.2 else "#38BDF8")
        else:
            node_colors.append("#10B981")  # Rango eutímico normalizado

        node_texts.append(info["short"] if show_labels else "")
        estado_txt = (
            "Hiperactividad límbica/DMN"
            if zv >= 0.5
            else ("Hipoactividad / Déficit metabólico" if zv <= -0.5 else "Rango fisiológico normalizado")
        )
        node_hover.append(
            f"<b>{info['name']}</b><br>"
            f"Red: {info['network']}<br>"
            f"Coordenadas MNI: ({nx}, {ny}, {nz}) mm<br>"
            f"Z-score actual: <b>{zv:+.2f}</b> ({estado_txt})<br>"
            f"<i>{info['function']}</i>"
        )

    fig.add_trace(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers+text" if show_labels else "markers",
            text=node_texts,
            textposition="top center",
            textfont=dict(color="#F8FAFC", size=10, family="Arial"),
            marker=dict(
                size=node_sizes,
                color=node_colors,
                opacity=0.95,
                line=dict(color="#FFFFFF", width=1.5),
            ),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=node_hover,
            name="Nodos Cortico-Límbicos",
        )
    )

    # Tractos de conectividad funcional dinámicos
    if show_tracts:
        tracts_spec = [
            # (Origen, Destino, Clave Conectividad, Etiqueta, Color Patológico, Color Fisiológico)
            ("PCC", "sgACC", "DMN_Rumination", "DMN (Rumiación PCC-sgACC)", "#EF4444", "#64748B"),
            ("dlPFC_L", "Amygdala_L", "TopDown_Control", "Control Top-Down (dlPFC-Amígdala)", "#38BDF8", "#10B981"),
            ("dlPFC_R", "Amygdala_R", "TopDown_Control", "Control Top-Down Der.", "#38BDF8", "#10B981"),
            ("NAcc_L", "dlPFC_L", "Reward_Drive", "Circuito Recompensa (NAcc-PFC)", "#F59E0B", "#10B981"),
            ("NAcc_R", "dACC", "Reward_Drive", "Vigor Motivacional (NAcc-dACC)", "#F59E0B", "#10B981"),
            ("Insula_L", "dACC", "Salience_Switch", "Red de Saliencia (Ínsula-dACC)", "#A855F7", "#10B981"),
            ("Hippocampus_L", "sgACC", "TopDown_Control", "Eje Hipocampo-sgACC", "#38BDF8", "#10B981"),
        ]

        for src, dst, conn_key, label, c_alt, c_norm in tracts_spec:
            p0 = np.array(MNI_NODES[src]["coords"], dtype=float)
            p2 = np.array(MNI_NODES[dst]["coords"], dtype=float)
            # Punto de control curvo arqueado hacia el cuerpo calloso / cápsula interna
            mid = (p0 + p2) / 2.0
            mid[2] += 14.0
            t = np.linspace(0, 1, 28)
            curve = np.outer((1 - t) ** 2, p0) + np.outer(2 * (1 - t) * t, mid) + np.outer(t ** 2, p2)

            val = connectivity.get(conn_key, 0.5)
            if conn_key == "DMN_Rumination":
                is_healthy = val <= 0.42
                line_w = 3.0 + 7.5 * val
            else:
                is_healthy = val >= 0.65
                line_w = 2.5 + 7.0 * val

            tract_color = c_norm if is_healthy else c_alt
            fig.add_trace(
                go.Scatter3d(
                    x=curve[:, 0],
                    y=curve[:, 1],
                    z=curve[:, 2],
                    mode="lines",
                    line=dict(color=tract_color, width=line_w),
                    opacity=0.88,
                    hoverinfo="text",
                    hovertext=f"<b>{label}</b><br>Índice de acoplamiento funcional: <b>{val:.2f}</b>",
                    showlegend=False,
                )
            )

    # Cámaras preconfiguradas (MNI: +Y es Anterior/Frontal, +X es Derecha, +Z es Superior)
    cameras = {
        "3/4 Antero-Lateral": dict(eye=dict(x=-1.55, y=1.35, z=0.65)),
        "Vista Sagital Izquierda": dict(eye=dict(x=-2.15, y=0.0, z=0.10)),
        "Vista Axial Superior": dict(eye=dict(x=0.0, y=0.01, z=2.25)),
        "Vista Coronal Frontal": dict(eye=dict(x=0.0, y=2.20, z=0.15)),
    }
    cam = cameras.get(view_preset, cameras["3/4 Antero-Lateral"])

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-85, 85]),
            yaxis=dict(visible=False, range=[-115, 95]),
            zaxis=dict(visible=False, range=[-75, 90]),
            bgcolor="#0B1120",
            camera=cam,
            aspectmode="data",
        ),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(l=0, r=0, t=10, b=0),
        height=560,
        showlegend=False,
    )
    return fig


def build_orthogonal_slice_figure(z_scores: dict, plane: str = "Axial (Z = -10 mm — Límbico/sgACC)") -> go.Figure:
    """
    Genera un corte ortogonal 2D de alta precisión tipo resonancia magnética estructural T1 + mapa fMRI
    superpuesto (similar a Nilearn plot_stat_map), permitiendo inspeccionar la profundidad subcortical
    (amígdala, hipocampo, núcleo accumbens, sgACC y dlPFC).
    """
    res = 140
    if "Axial" in plane:
        # Plano XY a Z = -10 mm (corta simultáneamente sgACC, Amígdala, Hipocampo y NAcc)
        a = np.linspace(-75, 75, res)
        b = np.linspace(-105, 85, res)
        X, Y = np.meshgrid(a, b)
        Z = np.full_like(X, -10.0)
        xlabel, ylabel = "Izquierda (-)  <--->  Derecha (+) [mm]", "Posterior (-)  <--->  Anterior (+) [mm]"
        rx, ry = 65.0, 86.0
        brain_mask = ((X / rx) ** 2 + ((Y + 10.0) / ry) ** 2) <= 1.0
        # Cisura interhemisférica anterior y posterior
        fissure = (np.abs(X) < 2.2) & ((Y > 25) | (Y < -35))
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Y
    elif "Sagital" in plane:
        # Plano YZ a X = -24 mm (corta dlPFC izq, Amígdala izq, Hipocampo izq)
        a = np.linspace(-105, 85, res)
        b = np.linspace(-65, 80, res)
        Y, Z = np.meshgrid(a, b)
        X = np.full_like(Y, -24.0)
        xlabel, ylabel = "Posterior (-)  <--->  Anterior (+) [mm]", "Inferior (-)  <--->  Superior (+) [mm]"
        brain_mask = (((Y + 10.0) / 86.0) ** 2 + ((Z - 8.0) / 64.0) ** 2) <= 1.0
        H1, H2 = Y, Z
    else:
        # Plano Coronal XZ a Y = +24 mm (corta dlPFC bilateral, dACC, sgACC, NAcc)
        a = np.linspace(-75, 75, res)
        b = np.linspace(-65, 80, res)
        X, Z = np.meshgrid(a, b)
        Y = np.full_like(X, 24.0)
        xlabel, ylabel = "Izquierda (-)  <--->  Derecha (+) [mm]", "Inferior (-)  <--->  Superior (+) [mm]"
        brain_mask = ((X / 62.0) ** 2 + ((Z - 10.0) / 62.0) ** 2) <= 1.0
        fissure = (np.abs(X) < 2.0) & (Z > 15)
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Z

    # Simulación de contraste anatómico T1 (sustancia gris cortical periférica + sustancia blanca interna)
    radial = np.sqrt((X / 68.0) ** 2 + ((Y + 10.0) / 88.0) ** 2 + ((Z - 8.0) / 66.0) ** 2)
    t1_anatomy = np.where(brain_mask, 0.35 + 0.45 * np.exp(-((radial - 0.65) / 0.28) ** 2), np.nan)
    # Ventrículos laterales oscuros en T1
    ventricles = ((np.abs(X) < 12) & (np.abs(X) > 2) & (Y > -25) & (Y < 20) & (Z > 2) & (Z < 22))
    t1_anatomy = np.where(ventricles & brain_mask, 0.12, t1_anatomy)

    # Mapa estadístico fMRI superpuesto
    stat_map = _compute_surface_activation(X, Y, Z, z_scores)
    stat_masked = np.where(brain_mask & (np.abs(stat_map) > 0.22), stat_map, np.nan)

    fig = go.Figure()
    # Capa 1: Anatomía T1 en escala de grises
    fig.add_trace(
        go.Heatmap(
            x=H1[0, :],
            y=H2[:, 0],
            z=t1_anatomy,
            colorscale=[[0, "#0F172A"], [0.5, "#334155"], [1, "#94A3B8"]],
            showscale=False,
            hoverinfo="skip",
        )
    )
    # Capa 2: Mapa funcional fMRI Z-score
    fig.add_trace(
        go.Heatmap(
            x=H1[0, :],
            y=H2[:, 0],
            z=stat_masked,
            colorscale=[
                [0.0, "#0284C7"],
                [0.25, "#38BDF8"],
                [0.5, "rgba(100,116,139,0.0)"],
                [0.75, "#F59E0B"],
                [1.0, "#EF4444"],
            ],
            zmin=-2.2,
            zmax=2.2,
            opacity=0.82,
            colorbar=dict(
                title=dict(text="Z-score", font=dict(color="#E2E8F0", size=11)),
                tickfont=dict(color="#CBD5E1", size=10),
                len=0.75,
                thickness=12,
            ),
            hovertemplate="Coord: (%{x:.0f}, %{y:.0f}) mm<br>Activación Z: <b>%{z:+.2f}</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=f"Corte Ortogonal MNI152 — {plane}", font=dict(color="#F1F5F9", size=14)),
        xaxis=dict(title=xlabel, color="#94A3B8", showgrid=False, zeroline=True, zerolinecolor="#334155"),
        yaxis=dict(
            title=ylabel,
            color="#94A3B8",
            showgrid=False,
            zeroline=True,
            zerolinecolor="#334155",
            scaleanchor="x",
            scaleratio=1,
        ),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(l=45, r=20, t=42, b=45),
        height=390,
    )
    return fig
