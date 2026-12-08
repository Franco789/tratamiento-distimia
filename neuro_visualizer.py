"""
Motor de Visualización Neuroanatómica 3D Realista (MNI152) y Cortes Ortogonales T1 + fMRI
Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
"""

import numpy as np
import plotly.graph_objects as go
from clinical_engine import MNI_NODES


def _generate_realistic_cortex_mesh(n_theta: int = 90, n_phi: int = 70):
    meshes = []
    for hemi in [-1, 1]:
        u = np.linspace(0, np.pi, n_phi)
        v = np.linspace(0, 2 * np.pi, n_theta)
        U, V = np.meshgrid(u, v)

        x = np.sin(U) * np.cos(V)
        y = np.sin(U) * np.sin(V)
        z = np.cos(U)

        x_hem = np.abs(x)
        x_scaled = hemi * (3.5 + 64.0 * (np.maximum(x_hem, 0.0) ** 0.85))

        y_scaled = 88.0 * y - 14.0
        frontal_taper = np.where(y_scaled > 20, 1.0 - 0.18 * ((y_scaled - 20) / 75.0) ** 1.6, 1.0)
        x_scaled = x_scaled * frontal_taper

        z_scaled = 66.0 * z + 10.0
        orbito_lift = np.where((y_scaled > 15) & (z_scaled < 5), 18.0 * ((y_scaled - 15) / 80.0), 0.0)
        z_scaled = z_scaled + orbito_lift

        temporal_bulge = np.exp(-((y_scaled + 5.0) / 28.0) ** 2 - ((z_scaled + 22.0) / 20.0) ** 2)
        x_scaled = x_scaled + hemi * 11.0 * temporal_bulge

        gyri = (
            1.45 * np.sin(0.22 * x_scaled) * np.cos(0.20 * y_scaled)
            + 1.15 * np.sin(0.24 * y_scaled + 0.18 * z_scaled)
            + 0.75 * np.cos(0.32 * x_scaled - 0.26 * z_scaled)
        )
        medial_mask = np.clip((np.abs(x_scaled) - 5.0) / 25.0, 0.25, 1.0)
        r_norm = np.sqrt((x_scaled / 68.0) ** 2 + (y_scaled / 88.0) ** 2 + (z_scaled / 66.0) ** 2) + 1e-6

        x_final = x_scaled + (x_scaled / (68.0 * r_norm)) * gyri * medial_mask
        y_final = y_scaled + (y_scaled / (88.0 * r_norm)) * gyri * medial_mask
        z_final = z_scaled + (z_scaled / (66.0 * r_norm)) * gyri * medial_mask

        meshes.append((x_final, y_final, z_final))
    return meshes


def _compute_surface_activation(x_grid, y_grid, z_grid, z_scores: dict) -> np.ndarray:
    activation = np.zeros_like(x_grid, dtype=float)
    sigma = 22.0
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
    fig = go.Figure()
    meshes = _generate_realistic_cortex_mesh()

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
                opacity=0.26,
                showscale=(idx == 1),
                colorbar=dict(
                    title=dict(text="Actividad fMRI<br>(Z-score)", font=dict(color="#E2E8F0", size=11)),
                    tickvals=[-2.0, -1.0, 0.0, 1.0, 2.0],
                    ticktext=["-2.0 Hipo", "-1.0", "0.0 Normal", "+1.0", "+2.0 Hiper"],
                    tickfont=dict(color="#CBD5E1", size=10),
                    len=0.72,
                    thickness=12,
                    x=0.98,
                ),
                lighting=dict(ambient=0.60, diffuse=0.75, specular=0.25, roughness=0.5, fresnel=0.3),
                lightposition=dict(x=120, y=150, z=180),
                hoverinfo="skip",
                name="Corteza MNI152",
            )
        )

    # Mostrar etiquetas solo en nodos clave principales para evitar superposición visual
    primary_label_nodes = {"dlPFC_L", "dlPFC_R", "sgACC", "Amygdala_L", "Hippocampus_L", "NAcc_R", "PCC", "Insula_L"}

    node_x, node_y, node_z = [], [], []
    node_sizes, node_colors, node_texts, node_hover = [], [], [], []

    for node_id, info in MNI_NODES.items():
        nx, ny, nz = info["coords"]
        zv = z_scores.get(node_id, 0.0)
        node_x.append(nx)
        node_y.append(ny)
        node_z.append(nz)
        node_sizes.append(12.0 + 5.0 * abs(zv))
        if zv >= 0.45:
            node_colors.append("#EF4444" if zv >= 1.2 else "#F59E0B")
        elif zv <= -0.45:
            node_colors.append("#0EA5E9" if zv <= -1.2 else "#38BDF8")
        else:
            node_colors.append("#10B981")

        if show_labels and node_id in primary_label_nodes:
            node_texts.append(info["short"])
        else:
            node_texts.append("")

        estado_txt = (
            "Hiperactividad límbica / rumiación"
            if zv >= 0.45
            else ("Hipoactividad / déficit metabólico" if zv <= -0.45 else "Rango eutímico normalizado")
        )
        node_hover.append(
            f"<b>{info['name']}</b><br>"
            f"Red: {info['network']}<br>"
            f"Z-score actual: <b>{zv:+.2f}</b> ({estado_txt})<br>"
            f"<i>{info['role_plain']}</i>"
        )

    fig.add_trace(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers+text" if show_labels else "markers",
            text=node_texts,
            textposition="top center",
            textfont=dict(color="#F8FAFC", size=11, family="Arial"),
            marker=dict(
                size=node_sizes,
                color=node_colors,
                opacity=0.96,
                line=dict(color="#FFFFFF", width=1.6),
            ),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=node_hover,
            name="Nodos Cortico-Límbicos",
        )
    )

    if show_tracts:
        tracts_spec = [
            ("PCC", "sgACC", "DMN_Rumination", "Bucle de Rumiación (PCC <-> sgACC)", "#EF4444", "#64748B"),
            ("dlPFC_L", "Amygdala_L", "TopDown_Control", "Control Ejecutivo Top-Down (dlPFC -> Amígdala)", "#38BDF8", "#10B981"),
            ("dlPFC_R", "Amygdala_R", "TopDown_Control", "Control Ejecutivo Derecho", "#38BDF8", "#10B981"),
            ("NAcc_L", "dlPFC_L", "Reward_Drive", "Circuito Motivacional (NAcc <-> dlPFC)", "#F59E0B", "#10B981"),
            ("NAcc_R", "dACC", "Reward_Drive", "Vigor Hedónico (NAcc <-> dACC)", "#F59E0B", "#10B981"),
            ("Insula_L", "dACC", "Salience_Switch", "Red de Saliencia (Ínsula <-> dACC)", "#A855F7", "#10B981"),
        ]

        for src, dst, conn_key, label, c_alt, c_norm in tracts_spec:
            p0 = np.array(MNI_NODES[src]["coords"], dtype=float)
            p2 = np.array(MNI_NODES[dst]["coords"], dtype=float)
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
                    opacity=0.90,
                    hoverinfo="text",
                    hovertext=f"<b>{label}</b><br>Fuerza de acoplamiento: <b>{val*100:.0f}%</b>",
                    showlegend=False,
                )
            )

    # Cámaras acercadas para que el cerebro ocupe todo el contenedor visual
    cameras = {
        "3/4 Antero-Lateral": dict(eye=dict(x=-1.05, y=0.95, z=0.45)),
        "Vista Sagital Izquierda": dict(eye=dict(x=-1.45, y=0.0, z=0.08)),
        "Vista Axial Superior": dict(eye=dict(x=0.0, y=0.01, z=1.50)),
        "Vista Coronal Frontal": dict(eye=dict(x=0.0, y=1.45, z=0.10)),
    }
    cam = cameras.get(view_preset, cameras["3/4 Antero-Lateral"])

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-75, 75]),
            yaxis=dict(visible=False, range=[-105, 85]),
            zaxis=dict(visible=False, range=[-65, 80]),
            bgcolor="#0B1120",
            camera=cam,
            aspectmode="data",
        ),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(l=0, r=0, t=5, b=5),
        height=540,
        showlegend=False,
    )
    return fig


def build_orthogonal_slice_figure(z_scores: dict, plane: str = "Axial (Z = -10 mm — Límbico/sgACC)") -> go.Figure:
    res = 150
    annotations = []

    if "Axial" in plane:
        a = np.linspace(-78, 78, res)
        b = np.linspace(-108, 88, res)
        X, Y = np.meshgrid(a, b)
        Z = np.full_like(X, -10.0)
        xlabel, ylabel = "Hemisferio Izq. (-)  <--->  Hemisferio Der. (+) [mm]", "Posterior (-)  <--->  Anterior (+) [mm]"
        x_range, y_range = [-82, 82], [-112, 92]
        brain_mask = ((X / 66.0) ** 2 + ((Y + 10.0) / 88.0) ** 2) <= 1.0
        fissure = (np.abs(X) < 2.2) & ((Y > 25) | (Y < -35))
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Y
        annotations = [
            dict(x=0, y=28, text="sgACC (BA25)", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=-24, y=-4, text="Amígdala", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=30, y=-24, text="Hipocampo", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=-16, y=12, text="NAcc", showarrow=False, font=dict(color="#F8FAFC", size=10)),
        ]
    elif "Sagital" in plane:
        a = np.linspace(-108, 88, res)
        b = np.linspace(-68, 82, res)
        Y, Z = np.meshgrid(a, b)
        X = np.full_like(Y, -24.0)
        xlabel, ylabel = "Posterior (-)  <--->  Anterior (+) [mm]", "Inferior (-)  <--->  Superior (+) [mm]"
        x_range, y_range = [-112, 92], [-72, 86]
        brain_mask = (((Y + 10.0) / 88.0) ** 2 + ((Z - 8.0) / 65.0) ** 2) <= 1.0
        H1, H2 = Y, Z
        annotations = [
            dict(x=34, y=32, text="dlPFC Izq.", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=-4, y=-20, text="Amígdala", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=-28, y=-14, text="Hipocampo", showarrow=False, font=dict(color="#F8FAFC", size=10)),
        ]
    else:
        a = np.linspace(-78, 78, res)
        b = np.linspace(-68, 82, res)
        X, Z = np.meshgrid(a, b)
        Y = np.full_like(X, 24.0)
        xlabel, ylabel = "Hemisferio Izq. (-)  <--->  Hemisferio Der. (+) [mm]", "Inferior (-)  <--->  Superior (+) [mm]"
        x_range, y_range = [-82, 82], [-72, 86]
        brain_mask = ((X / 64.0) ** 2 + ((Z - 10.0) / 64.0) ** 2) <= 1.0
        fissure = (np.abs(X) < 2.0) & (Z > 15)
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Z
        annotations = [
            dict(x=-42, y=32, text="dlPFC Izq.", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=42, y=32, text="dlPFC Der.", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=0, y=-12, text="sgACC", showarrow=False, font=dict(color="#F8FAFC", size=10)),
            dict(x=0, y=36, text="dACC", showarrow=False, font=dict(color="#F8FAFC", size=10)),
        ]

    radial = np.sqrt((X / 68.0) ** 2 + ((Y + 10.0) / 88.0) ** 2 + ((Z - 8.0) / 66.0) ** 2)
    t1_anatomy = np.where(brain_mask, 0.35 + 0.45 * np.exp(-((radial - 0.65) / 0.28) ** 2), np.nan)
    ventricles = ((np.abs(X) < 12) & (np.abs(X) > 2) & (Y > -25) & (Y < 20) & (Z > 2) & (Z < 22))
    t1_anatomy = np.where(ventricles & brain_mask, 0.12, t1_anatomy)

    stat_map = _compute_surface_activation(X, Y, Z, z_scores)
    stat_masked = np.where(brain_mask & (np.abs(stat_map) > 0.20), stat_map, np.nan)

    fig = go.Figure()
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
            opacity=0.84,
            colorbar=dict(
                title=dict(text="Z-score", font=dict(color="#E2E8F0", size=11)),
                tickfont=dict(color="#CBD5E1", size=10),
                len=0.78,
                thickness=12,
            ),
            hovertemplate="Coordenada: (%{x:.0f}, %{y:.0f}) mm<br>Activación Z: <b>%{z:+.2f}</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=f"Corte Anatómico T1 + fMRI — {plane}", font=dict(color="#F1F5F9", size=13)),
        xaxis=dict(title=xlabel, range=x_range, color="#94A3B8", showgrid=False, zeroline=True, zerolinecolor="#334155"),
        yaxis=dict(
            title=ylabel,
            range=y_range,
            color="#94A3B8",
            showgrid=False,
            zeroline=True,
            zerolinecolor="#334155",
            scaleanchor="x",
            scaleratio=1,
        ),
        annotations=annotations,
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(l=55, r=20, t=42, b=48),
        height=390,
    )
    return fig
