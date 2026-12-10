"""
GEMELO DIGITAL NEUROBIOLÓGICO Y PSICOFARMACOLÓGICO:
Abordaje Integral del Trastorno Depresivo Mayor Recurrente y Trastorno Depresivo Persistente (Distimia)

Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
Arquitectura autocontenida, verificada y calibrada para despliegue en Streamlit Community Cloud.
"""

import io
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
from fpdf import FPDF

# ==============================================================================
# 1. ATLAS NEUROFUNCIONAL MNI152 Y TRADUCCIÓN CLÍNICA DE CIRCUITOS
# ==============================================================================
MNI_NODES = {
    "dlPFC_L": {
        "name": "Corteza Prefrontal Dorsolateral Izquierda (BA 9/46)",
        "short": "dlPFC Izq.",
        "coords": (-42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "role_plain": "Planificación ejecutiva, memoria de trabajo, toma de decisiones y control cognitivo voluntario sobre la respuesta emocional.",
        "symptom_link": "Su hipoactividad se asocia con enlentecimiento mental, dificultad para concentrarse, indecisión y menor control racional frente a pensamientos negativos.",
    },
    "dlPFC_R": {
        "name": "Corteza Prefrontal Dorsolateral Derecha (BA 9/46)",
        "short": "dlPFC Der.",
        "coords": (42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "role_plain": "Sostenimiento atencional y monitoreo ejecutivo frente a estímulos afectivos adversos.",
        "symptom_link": "Su hipofunción favorece la fatigabilidad cognitiva y la interferencia emocional en tareas cotidianas.",
    },
    "sgACC": {
        "name": "Corteza Cingulada Anterior Subgenual (BA 25)",
        "short": "sgACC (BA25)",
        "coords": (0, 26, -10),
        "network": "Nodo Límbico Visceral / Red por Defecto (DMN)",
        "role_plain": "Integración del dolor psíquico, tristeza sostenida y regulación autonómica-endocrina del estrés.",
        "symptom_link": "Su hipermetabolismo sostenido es uno de los correlatos más replicados en episodios depresivos graves y resistencia terapéutica (Mayberg et al.).",
    },
    "dACC": {
        "name": "Corteza Cingulada Anterior Dorsal (BA 24/32)",
        "short": "dACC",
        "coords": (0, 18, 36),
        "network": "Red de Saliencia (SN)",
        "role_plain": "Asignación de esfuerzo cognitivo, detección de conflicto y transición dinámica entre introspección y acción.",
        "symptom_link": "Su alteración dificulta iniciar tareas y genera sensación de sobrecarga ante exigencias habituales.",
    },
    "Amygdala_L": {
        "name": "Amígdala Basolateral y Central Izquierda",
        "short": "Amígdala Izq.",
        "coords": (-24, -4, -18),
        "network": "Circuito Límbico de Alarma / Saliencia",
        "role_plain": "Detección rápida de amenaza emocional, sesgo atencional hacia estímulos negativos y activación del eje Hipotálamo-Hipófisis-Adrenal.",
        "symptom_link": "Su hiperreactividad impulsa angustia basal, hipervigilancia, ansiedad anticipatoria e interpretación amenazante del entorno.",
    },
    "Amygdala_R": {
        "name": "Amígdala Basolateral y Central Derecha",
        "short": "Amígdala Der.",
        "coords": (24, -4, -18),
        "network": "Circuito Límbico de Alarma / Saliencia",
        "role_plain": "Procesamiento automático de estímulos aversivos y activación autonómica simpática.",
        "symptom_link": "Contribuye a la tensión interna, irritabilidad y reactividad emocional desproporcionada.",
    },
    "Hippocampus_L": {
        "name": "Hipocampo y Giro Dentado Izquierdo",
        "short": "Hipocampo Izq.",
        "coords": (-30, -24, -14),
        "network": "Red por Defecto (DMN) / Memoria y Neuroplasticidad",
        "role_plain": "Consolidación de memoria episódica, contextualización afectiva y retroalimentación inhibitoria sobre la liberación de cortisol.",
        "symptom_link": "La exposición prolongada a glucocorticoides reduce su volumen (ENIGMA-MDD), afectando la memoria reciente y perpetuando el estrés.",
    },
    "Hippocampus_R": {
        "name": "Hipocampo y Giro Dentado Derecho",
        "short": "Hipocampo Der.",
        "coords": (30, -24, -14),
        "network": "Red por Defecto (DMN) / Memoria y Neuroplasticidad",
        "role_plain": "Neurogénesis adulta regulada por BDNF y aprendizaje contextual.",
        "symptom_link": "La recuperación de su trofismo requiere sostener el tratamiento durante meses tras la remisión inicial.",
    },
    "NAcc_L": {
        "name": "Núcleo Accumbens / Estriado Ventral Izquierdo",
        "short": "NAcc Izq.",
        "coords": (-13, 12, -8),
        "network": "Circuito Mesolímbico de Recompensa y Motivación",
        "role_plain": "Motor dopaminérgico de la motivación anticipatoria, el deseo de actuar y la valoración del esfuerzo frente a una recompensa.",
        "symptom_link": "Su hipoactividad explica la anhedonia anticipatoria, la apatía y la abulia, rasgo central en la distimia.",
    },
    "NAcc_R": {
        "name": "Núcleo Accumbens / Estriado Ventral Derecho",
        "short": "NAcc Der.",
        "coords": (13, 12, -8),
        "network": "Circuito Mesolímbico de Recompensa y Motivación",
        "role_plain": "Sostenimiento del tono hedónico basal y vigor psicomotor orientado a objetivos.",
        "symptom_link": "Su déficit produce sensación de falta de energía vital y dificultad para experimentar disfrute.",
    },
    "PCC": {
        "name": "Corteza Cingulada Posterior y Precúneo",
        "short": "PCC / Precúneo",
        "coords": (0, -54, 28),
        "network": "Red Neuronal por Defecto (DMN)",
        "role_plain": "Procesamiento autorreferencial, memoria autobiográfica y actividad mental en reposo.",
        "symptom_link": "Cuando queda hiperacoplada con la corteza subgenual (sgACC), sostiene bucles repetitivos de rumiación y autorreproche.",
    },
    "Insula_L": {
        "name": "Ínsula Anterior Izquierda",
        "short": "Ínsula Ant.",
        "coords": (-36, 16, 2),
        "network": "Red de Saliencia (SN)",
        "role_plain": "Integración de señales corporales internas (interocepción) con el estado afectivo y conmutación entre redes.",
        "symptom_link": "Su disfunción se vincula con fatiga física pesada, malestar somático y dolor difuso.",
    },
}

# ==============================================================================
# 2. FENOTIPOS CLÍNICOS BASALES (SIN TRATAMIENTO - SEMANA 0)
# ==============================================================================
PHENOTYPES = {
    "TDM_Recurrente": {
        "label": "Trastorno Depresivo Mayor Recurrente (Episodio Agudo)",
        "code": "CIE-11: 6A71 | DSM-5-TR: 296.3x",
        "summary": (
            "Cuadro episódico agudo o recurrente caracterizado por hiperactividad marcada de la amígdala y de la corteza "
            "cingulada subgenual (BA 25), hipofunción ejecutiva en la corteza prefrontal dorsolateral (dlPFC), "
            "hiperconectividad de la Red Neuronal por Defecto (rumiación sostenida) y reducción volumétrica hipocampal "
            "acumulativa asociada a hipercortisolemia y descenso del factor neurotrófico BDNF."
        ),
        "analogy": (
            "Analogía clínica: Un sistema de alarma contra incendios (amígdala y corteza subgenual) activado de forma "
            "continua mientras el tablero central de control (corteza prefrontal) opera a baja potencia y el circuito "
            "interno de mensajes (Red por Defecto) repite en bucle contenidos de culpa y amenaza."
        ),
        "references": (
            "Schmaal L et al. (ENIGMA-MDD), Molecular Psychiatry 2016; 21:806-812; Kaiser RH et al., JAMA Psychiatry 2015; "
            "72(6):603-611; Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 6)."
        ),
        "baseline_z": {
            "dlPFC_L": -1.85,
            "dlPFC_R": -1.55,
            "sgACC": +2.20,
            "dACC": -1.10,
            "Amygdala_L": +2.10,
            "Amygdala_R": +1.90,
            "Hippocampus_L": -1.65,
            "Hippocampus_R": -1.45,
            "NAcc_L": -1.40,
            "NAcc_R": -1.35,
            "PCC": +1.85,
            "Insula_L": +1.50,
        },
        "baseline_connectivity": {
            "DMN_Rumination": 0.88,
            "TopDown_Control": 0.22,
            "Reward_Drive": 0.30,
            "Salience_Switch": 0.35,
        },
        "baseline_clinical": {
            "madrs": 34.0,
            "bdnf_pct": 62.0,
            "cortisol_index": 1.68,
            "hippocampal_vol_pct": 91.5,
            "cognition": 38.0,
            "affective": 25.0,
            "somatic_sleep": 30.0,
            "social_work": 32.0,
            "sleep_architecture": 34.0,
            "inflammation_index": 1.55,
        },
    },
    "Distimia_TDP": {
        "label": "Trastorno Depresivo Persistente (Distimia Pura)",
        "code": "CIE-11: 6A72 | DSM-5-TR: 300.4",
        "summary": (
            "Trastorno afectivo crónico (duración >= 2 años en adultos) en el que predomina una hipofunción persistente "
            "de los circuitos fronto-estriatales y mesolímbicos de recompensa (núcleo accumbens y corteza prefrontal), "
            "manifestada como anhedonia anticipatoria, fatiga crónica, baja autoestima y desesperanza aprendida. "
            "Presenta menor reactividad amigdalar aguda que el TDM, pero mayor rigidez para reclutar la Red de Control Ejecutivo."
        ),
        "analogy": (
            "Analogía clínica: A diferencia del episodio agudo, la distimia funciona como un motor que lleva años "
            "operando con bajo aporte dopaminérgico y fricción constante: permite cumplir exigencias mínimas, pero "
            "impide acelerar, experimentar entusiasmo o proyectar metas a mediano plazo."
        ),
        "references": (
            "Jufe GS, Psicofarmacología Práctica (4ª ed., Cap. Trastornos Depresivos); Lam RW et al. (CANMAT 2023), "
            "Can J Psychiatry 2024; Cuijpers P et al., World Psychiatry 2020; 19:92-107."
        ),
        "baseline_z": {
            "dlPFC_L": -1.35,
            "dlPFC_R": -1.25,
            "sgACC": +1.15,
            "dACC": -1.30,
            "Amygdala_L": +1.10,
            "Amygdala_R": +1.00,
            "Hippocampus_L": -1.10,
            "Hippocampus_R": -1.05,
            "NAcc_L": -1.95,
            "NAcc_R": -1.85,
            "PCC": +1.35,
            "Insula_L": +1.15,
        },
        "baseline_connectivity": {
            "DMN_Rumination": 0.72,
            "TopDown_Control": 0.36,
            "Reward_Drive": 0.20,
            "Salience_Switch": 0.28,
        },
        "baseline_clinical": {
            "madrs": 22.0,
            "bdnf_pct": 74.0,
            "cortisol_index": 1.28,
            "hippocampal_vol_pct": 95.0,
            "cognition": 52.0,
            "affective": 42.0,
            "somatic_sleep": 48.0,
            "social_work": 44.0,
            "sleep_architecture": 50.0,
            "inflammation_index": 1.26,
        },
    },
    "Doble_Depresion": {
        "label": "Doble Depresión (Episodio Mayor sobre Distimia Basal)",
        "code": "CIE-11: 6A71 + 6A72 | DSM-5-TR: TDP con TDM intercurrente",
        "summary": (
            "Superposición de un episodio depresivo mayor agudo sobre un trastorno distímico previo de años de evolución. "
            "Combina la hiperactividad límbica aguda (amígdala y corteza subgenual) con el agotamiento dopaminérgico "
            "estriatal (núcleo accumbens), mayor carga inflamatoria de bajo grado (IL-6, TNF-alfa, PCR) y elevado riesgo "
            "de recaída si se suspende el tratamiento al remitir solo el episodio agudo sin resolver la base distímica."
        ),
        "analogy": (
            "Analogía clínica: Una tormenta eléctrica intensa (episodio depresivo mayor) descargando sobre un terreno "
            "que ya llevaba años erosionado (distimia basal). Controlar únicamente el episodio agudo no basta si no se "
            "restaura el funcionamiento basal de los circuitos motivacionales."
        ),
        "references": (
            "Keller MB et al., Am J Psychiatry; Jufe GS, Psicofarmacología Práctica (4ª ed.); "
            "Rush AJ et al. (STAR*D), Am J Psychiatry 2006; 163:1905-1917."
        ),
        "baseline_z": {
            "dlPFC_L": -2.05,
            "dlPFC_R": -1.80,
            "sgACC": +2.35,
            "dACC": -1.45,
            "Amygdala_L": +2.20,
            "Amygdala_R": +2.05,
            "Hippocampus_L": -1.85,
            "Hippocampus_R": -1.70,
            "NAcc_L": -2.10,
            "NAcc_R": -2.00,
            "PCC": +2.05,
            "Insula_L": +1.75,
        },
        "baseline_connectivity": {
            "DMN_Rumination": 0.92,
            "TopDown_Control": 0.18,
            "Reward_Drive": 0.16,
            "Salience_Switch": 0.24,
        },
        "baseline_clinical": {
            "madrs": 38.0,
            "bdnf_pct": 56.0,
            "cortisol_index": 1.82,
            "hippocampal_vol_pct": 89.5,
            "cognition": 30.0,
            "affective": 20.0,
            "somatic_sleep": 24.0,
            "social_work": 25.0,
            "sleep_architecture": 28.0,
            "inflammation_index": 1.72,
        },
    },
}

# ==============================================================================
# 3. ESTRATEGIAS TERAPÉUTICAS POR LÍNEA DE EVIDENCIA (CANMAT / STAHL / JUFE)
# ==============================================================================
INTERVENTIONS = {
    "ISRS_Escitalopram_Sertralina": {
        "name": "[1ª Línea] ISRS Selectivos (Escitalopram 10-20 mg / Sertralina 50-200 mg)",
        "short_name": "ISRS (Escitalopram / Sertralina)",
        "line_badge": "Primera Línea — Monoterapia Inicial (Nivel de Evidencia 1 — CANMAT / Jufe)",
        "when_to_choose": "Elección inicial cuando predomina angustia, tristeza vital, llanto fácil, rumiación ansiosa o comorbilidad cardiovascular.",
        "synapse_type": "SERT",
        "primary_focus": "Reducción intensa de hiperreactividad límbica (amígdala y corteza subgenual), con efecto moderado sobre circuito dopaminérgico (NAcc).",
        "targets": (
            "Inhibición selectiva del transportador de serotonina SERT (>80% de ocupación en dosis terapéuticas). "
            "Sertralina añade inhibición débil del transportador de dopamina (DAT) y modulación de receptores sigma-1."
        ),
        "stahl_mechanism": (
            "Semanas 1-2: el bloqueo de SERT eleva la serotonina en el rafe somatodendrítico y activa autorreceptores "
            "inhibidores 5-HT1A; la tasa de disparo aún no aumenta y la estimulación transitoria de receptores 5-HT2C "
            "amigdalinos puede provocar inquietud inicial. Semanas 3-6: desensibilización e internalización de autorreceptores "
            "5-HT1A, incremento sostenido de 5-HT en corteza y sistema límbico, y activación de AMPc -> PKA -> CREB -> BDNF."
        ),
        "jufe_clinical": (
            "Jufe posiciona a escitalopram (alta selectividad y mínimo impacto sobre CYP450) y sertralina (perfil "
            "cardiovascular seguro y leve acción dopaminérgica) como opciones iniciales de referencia. Se recomienda "
            "titulación gradual los primeros 5-7 días para mejorar la tolerabilidad digestiva y ansiosa."
        ),
        "adverse_profile": (
            "Náuseas iniciales (5-HT3), disfunción sexual (5-HT2A/2C) y posible embotamiento afectivo residual en ~15-20% "
            "de los casos por inhibición indirecta de la liberación dopaminérgica mesocortical en dosis altas."
        ),
        "safety_cyp": (
            "Escitalopram: bajo potencial de interacción CYP (metabolismo por CYP2C19/3A4; vigilar dosis >20 mg por intervalo QTc). "
            "Sertralina: inhibición leve de CYP2D6 en dosis altas."
        ),
        "clinical_pearls": (
            "Normaliza rápidamente la amígdala y la sgACC (calmando angustia y rumiación), pero deja mayor hipoactividad residual en el núcleo accumbens si el paciente tenía anhedonia severa."
        ),
        "references": "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 7, pp. 285-312); Jufe GS, Psicofarmacología Práctica (4ª ed.); CANMAT 2023.",
        "circuit_modulation": {
            "dlPFC_L": +0.60,
            "dlPFC_R": +0.58,
            "sgACC": -0.86,
            "dACC": +0.52,
            "Amygdala_L": -0.90,
            "Amygdala_R": -0.88,
            "Hippocampus_L": +0.68,
            "Hippocampus_R": +0.66,
            "NAcc_L": +0.28,
            "NAcc_R": +0.28,
            "PCC": -0.72,
            "Insula_L": -0.68,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.72,
            "TopDown_Control": +0.60,
            "Reward_Drive": +0.30,
            "Salience_Switch": +0.55,
        },
        "onset_speed": "standard",
        "longitudinal_efficacy": 0.78,
    },
    "IRSN_Venlafaxina_Duloxetina": {
        "name": "[1ª Línea] IRSN Duales (Venlafaxina XR 75-225 mg / Duloxetina 60-120 mg)",
        "short_name": "IRSN (Venlafaxina / Duloxetina)",
        "line_badge": "Primera Línea — Acción Dual 5-HT / NA (Nivel de Evidencia 1 — CANMAT / Jufe)",
        "when_to_choose": "Elección preferente ante inhibición psicomotora marcada, fatiga intensa, síntomas melancólicos o dolor somático comórbido.",
        "synapse_type": "SERT_NET",
        "primary_focus": "Regulación límbica serotoninérgica + potenciación ejecutiva prefrontal (dlPFC) y control descendente del dolor.",
        "targets": (
            "Bloqueo combinado de SERT y del transportador de noradrenalina (NET). Venlafaxina recluta SERT a 75 mg/día "
            "y suma bloqueo significativo de NET desde 150-225 mg/día; duloxetina ejerce bloqueo dual equilibrado desde 60 mg/día."
        ),
        "stahl_mechanism": (
            "En la corteza prefrontal dorsolateral (dlPFC) escasean los transportadores de dopamina (DAT), por lo que "
            "el transportador NET recaptura tanto noradrenalina como dopamina. Al inhibir NET, los IRSN elevan ambas "
            "catecolaminas en dlPFC y refuerzan vías inhibitorias descendentes del dolor en la médula espinal."
        ),
        "jufe_clinical": (
            "Indicados en cuadros recurrentes con inhibición psicomotora, fatiga pronunciada o dolor somático comórbido. "
            "Exigen control de presión arterial en dosis altas de venlafaxina (>=225 mg/día) y descenso gradual estricto "
            "por su vida media corta para evitar síndrome de discontinuación."
        ),
        "adverse_profile": (
            "Sudoración, sequedad bucal, constipación, posible elevación de tensión arterial diastólica (venlafaxina dosis altas) "
            "y síntomas de discontinuación ante olvidos de dosis."
        ),
        "safety_cyp": (
            "Duloxetina: inhibidor moderado de CYP2D6 y sustrato de CYP1A2 (evitar con inhibidores potentes de CYP1A2). "
            "Venlafaxina: metabolizada por CYP2D6 a desvenlafaxina."
        ),
        "clinical_pearls": (
            "Aporta mayor reactivación ejecutiva prefrontal (dlPFC) y alivio de la ínsula/dolor somático que un ISRS puro."
        ),
        "references": "Stahl SM (5ª ed., Cap. 7, pp. 313-328); Jufe GS (4ª ed.); Cipriani A et al., Lancet 2018; 391:1357-1366.",
        "circuit_modulation": {
            "dlPFC_L": +0.82,
            "dlPFC_R": +0.78,
            "sgACC": -0.80,
            "dACC": +0.74,
            "Amygdala_L": -0.78,
            "Amygdala_R": -0.76,
            "Hippocampus_L": +0.72,
            "Hippocampus_R": +0.70,
            "NAcc_L": +0.56,
            "NAcc_R": +0.54,
            "PCC": -0.68,
            "Insula_L": -0.82,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.68,
            "TopDown_Control": +0.78,
            "Reward_Drive": +0.56,
            "Salience_Switch": +0.68,
        },
        "onset_speed": "standard",
        "longitudinal_efficacy": 0.83,
    },
    "Vortioxetina": {
        "name": "[1ª Línea] Vortioxetina (Modulador Multimodal Procognitivo 10-20 mg)",
        "short_name": "Vortioxetina (Multimodal)",
        "line_badge": "Primera Línea — Perfil Multimodal y Procognitivo (Nivel de Evidencia 1 — CANMAT)",
        "when_to_choose": "Elección de referencia cuando hay 'niebla mental', déficit de atención/memoria, disfunción sexual previa o alta demanda cognitiva laboral.",
        "synapse_type": "MULTIMODAL",
        "primary_focus": "Restauración directa de la corteza prefrontal (dlPFC) y el hipocampo (memoria, atención y velocidad mental).",
        "targets": (
            "Inhibición de SERT + agonismo pleno 5-HT1A + agonismo parcial 5-HT1B + antagonismo de receptores 5-HT3, 5-HT7 y 5-HT1D."
        ),
        "stahl_mechanism": (
            "El antagonismo sobre receptores 5-HT3 y 5-HT7 situados en interneuronas GABAérgicas desinhibe la liberación "
            "cortical e hipocampal de glutamato, acetilcolina, noradrenalina, dopamina e histamina. Esto mejora la "
            "función ejecutiva y la velocidad de procesamiento de forma directa, más allá del alivio afectivo."
        ),
        "jufe_clinical": (
            "Destacada en las guías CANMAT y actualizaciones de Jufe como elección preferente cuando existen síntomas "
            "cognitivos residuales ('niebla mental', déficit atencional), disfunción sexual previa por ISRS o necesidad "
            "de preservar el desempeño académico/laboral."
        ),
        "adverse_profile": (
            "Náuseas transitorias en la primera semana (se reducen administrándola tras las comidas); tasas de disfunción "
            "sexual y aumento de peso similares a placebo."
        ),
        "safety_cyp": (
            "Metabolizada principalmente por CYP2D6; reducir dosis a la mitad si se coadministra con inhibidores potentes de CYP2D6 (bupropión, fluoxetina)."
        ),
        "clinical_pearls": (
            "Logra la mayor reactivación metabólica directa en dlPFC e hipocampo dentro de las monoterapias orales."
        ),
        "references": "Stahl SM (5ª ed., Cap. 7, pp. 338-346); McIntyre RS et al., Int J Neuropsychopharmacol 2014; CANMAT 2023.",
        "circuit_modulation": {
            "dlPFC_L": +0.92,
            "dlPFC_R": +0.90,
            "sgACC": -0.74,
            "dACC": +0.84,
            "Amygdala_L": -0.72,
            "Amygdala_R": -0.70,
            "Hippocampus_L": +0.88,
            "Hippocampus_R": +0.86,
            "NAcc_L": +0.60,
            "NAcc_R": +0.58,
            "PCC": -0.72,
            "Insula_L": -0.64,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.72,
            "TopDown_Control": +0.90,
            "Reward_Drive": +0.60,
            "Salience_Switch": +0.76,
        },
        "onset_speed": "standard",
        "longitudinal_efficacy": 0.85,
    },
    "Bupropion_NDRI": {
        "name": "[1ª Línea] Bupropión XL (Inhibidor de Recaptación NA/DA 150-300 mg)",
        "short_name": "Bupropión XL (NDRI)",
        "line_badge": "Primera Línea / Potenciación — Perfil Dopaminérgico Anti-Anhedónico (Nivel 1)",
        "when_to_choose": "Elección estratégica en distimia o depresión con anhedonia marcada, apatía, hipersomnia, fatiga o para evitar disfunción sexual.",
        "synapse_type": "DAT_NET",
        "primary_focus": "Reactivación selectiva del Núcleo Accumbens y del circuito mesolímbico (anhedonia, apatía, fatiga e hipersomnia).",
        "targets": (
            "Inhibición de los transportadores de dopamina (DAT) y noradrenalina (NET) mediante su metabolito activo "
            "hidroxibupropión, sin acción directa sobre transportadores o receptores serotoninérgicos."
        ),
        "stahl_mechanism": (
            "Incrementa la transmisión dopaminérgica en el estriado ventral (núcleo accumbens) y catecolaminérgica en "
            "la corteza prefrontal dorsolateral, revirtiendo la anhedonia anticipatoria y la anergia sin estimular "
            "receptores 5-HT2A/2C (evitando embotamiento afectivo y disfunción sexual)."
        ),
        "jufe_clinical": (
            "Jufe subraya su utilidad en distimia con predominio de apatía y anergia, así como en combinación con ISRS "
            "para rescatar síntomas motivacionales residuales. Contraindicado en antecedentes de convulsiones, bulimia/anorexia "
            "nerviosa activa o abstinencia brusca de alcohol/benzodiacepinas."
        ),
        "adverse_profile": (
            "Insomnio inicial si se toma después del mediodía, sequedad bucal, inquietud leve; reducción dosis-dependiente "
            "del umbral convulsivo en dosis >450 mg/día."
        ),
        "safety_cyp": (
            "Inhibidor potente de CYP2D6 (eleva niveles de metoprolol, venlafaxina, vortioxetina y tricíclicos); metabolizado por CYP2B6."
        ),
        "clinical_pearls": (
            "Produce la mayor normalización específica en el núcleo accumbens (motivación y placer), aunque ofrece menor freno directo sobre la amígdala si predomina ansiedad aguda."
        ),
        "references": "Stahl SM (5ª ed., Cap. 7, pp. 328-334); Jufe GS (4ª ed.); Patel K et al., CNS Drugs 2016.",
        "circuit_modulation": {
            "dlPFC_L": +0.80,
            "dlPFC_R": +0.76,
            "sgACC": -0.46,
            "dACC": +0.74,
            "Amygdala_L": -0.42,
            "Amygdala_R": -0.40,
            "Hippocampus_L": +0.58,
            "Hippocampus_R": +0.56,
            "NAcc_L": +0.94,
            "NAcc_R": +0.92,
            "PCC": -0.52,
            "Insula_L": -0.48,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.52,
            "TopDown_Control": +0.76,
            "Reward_Drive": +0.94,
            "Salience_Switch": +0.70,
        },
        "onset_speed": "standard",
        "longitudinal_efficacy": 0.81,
    },
    "Potenciacion_Atipicos": {
        "name": "[2ª Línea] Potenciación con Aripiprazol (2-10 mg) o Quetiapina XR (150-300 mg)",
        "short_name": "Potenciación (Aripiprazol / Quetiapina)",
        "line_badge": "Segunda Línea — Estrategia de Potenciación de Primera Elección (Nivel 1 — CANMAT)",
        "when_to_choose": "Cuando tras 6-8 semanas con dosis plenas de ISRS o IRSN existe respuesta parcial pero persisten síntomas depresivos.",
        "synapse_type": "AUG_D2_5HT",
        "primary_focus": "Estabilización dopaminérgica estriatal, bloqueo 5-HT2A/5-HT7 y aceleración de respuesta ante remisión incompleta.",
        "targets": (
            "Aripiprazol (2-10 mg): agonismo parcial D2/D3 y 5-HT1A + antagonismo 5-HT2A/5-HT7. "
            "Quetiapina XR (150-300 mg): antagonismo D2/5-HT2A + inhibición de NET (norquetiapina) + agonismo parcial 5-HT1A."
        ),
        "stahl_mechanism": (
            "En dosis bajas sobre un antidepresivo de base, aripiprazol actúa como estabilizador dopaminérgico en vías "
            "mesocorticales/estriatales y desinhibe monoaminas corticales vía bloqueo 5-HT2A/5-HT7, acelerando la respuesta "
            "clínica entre las semanas 2 y 4."
        ),
        "jufe_clinical": (
            "Tanto CANMAT como Jufe posicionan la potenciación con aripiprazol en dosis bajas como la estrategia de "
            "rescate más respaldada cuando tras 6-8 semanas de dosis óptimas de ISRS/IRSN la remisión es incompleta."
        ),
        "adverse_profile": (
            "Aripiprazol: acatisia leve (se minimiza iniciando con 2-2.5 mg/día). Quetiapina XR: sedación, somnolencia y "
            "riesgo metabólico (controlar glucemia, lípidos y peso)."
        ),
        "safety_cyp": (
            "Aripiprazol: sustrato de CYP2D6 y CYP3A4 (ajustar dosis si se asocia a fluoxetina o paroxetina)."
        ),
        "clinical_pearls": (
            "Acelera el acoplamiento prefrontal-límbico desde las semanas 2-4 sin perder el progreso logrado con el antidepresivo inicial."
        ),
        "references": "CANMAT 2023 Guidelines (Lam RW et al.); Nelson JC & Papakostas GI, Am J Psychiatry 2009; Stahl SM (5ª ed.).",
        "circuit_modulation": {
            "dlPFC_L": +0.86,
            "dlPFC_R": +0.84,
            "sgACC": -0.84,
            "dACC": +0.78,
            "Amygdala_L": -0.84,
            "Amygdala_R": -0.82,
            "Hippocampus_L": +0.80,
            "Hippocampus_R": +0.78,
            "NAcc_L": +0.86,
            "NAcc_R": +0.84,
            "PCC": -0.80,
            "Insula_L": -0.76,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.80,
            "TopDown_Control": +0.84,
            "Reward_Drive": +0.86,
            "Salience_Switch": +0.78,
        },
        "onset_speed": "fast_aug",
        "longitudinal_efficacy": 0.88,
    },
    "Potenciacion_Litio": {
        "name": "[2ª Línea] Potenciación con Carbonato de Litio (Litemia 0.6-0.8 mEq/L)",
        "short_name": "Potenciación con Litio",
        "line_badge": "Segunda Línea — Neuroprotección Estructural y Profilaxis Antisuicida (Nivel 1)",
        "when_to_choose": "Indicado en TDM recurrente con múltiples episodios, ideación suicida persistente, atrofia hipocampal o sospecha de espectro bipolar.",
        "synapse_type": "LITHIUM_GSK3",
        "primary_focus": "Inhibición de GSK-3beta, máxima neuroprotección hipocampal (ENIGMA) y reducción específica del riesgo suicida.",
        "targets": (
            "Modulación intracelular directa: inhibición de glucógeno sintasa quinasa 3-beta (GSK-3beta) e inositol monofosfatasa."
        ),
        "stahl_mechanism": (
            "Al inhibir GSK-3beta, el litio activa factores neurotróficos y antiapoptóticos (Bcl-2, beta-catenina y BDNF), "
            "promoviendo neurogénesis en el giro dentado del hipocampo y aumentando el volumen de sustancia gris en corteza "
            "cingulada anterior, además de reducir la impulsividad y la ideación suicida."
        ),
        "jufe_clinical": (
            "Jufe y CANMAT lo recomiendan como estrategia de potenciación de primer orden en TDM recurrente grave, "
            "antecedentes de ideación/conducta suicida o sospecha de espectro bipolar oculto."
        ),
        "adverse_profile": (
            "Temblor postural fino, sed/poliuria, molestias digestivas iniciales; requiere monitoreo periódico de litemia, "
            "función renal (creatinina/filtrado glomerular) y función tiroidea (TSH)."
        ),
        "safety_cyp": (
            "No se metaboliza por CYP450 (excreción renal pura); precaución con AINEs, IECA/ARA-II y diuréticos tiazídicos que elevan la litemia."
        ),
        "clinical_pearls": (
            "Es la intervención con mayor respaldo en neuroprotección volumétrica hipocampal y reducción de mortalidad por suicidio."
        ),
        "references": "Cipriani A et al., BMJ 2013; 346:f3646; ENIGMA-MDD; Jufe GS (4ª ed.); Stahl SM (5ª ed.).",
        "circuit_modulation": {
            "dlPFC_L": +0.84,
            "dlPFC_R": +0.82,
            "sgACC": -0.88,
            "dACC": +0.80,
            "Amygdala_L": -0.86,
            "Amygdala_R": -0.84,
            "Hippocampus_L": +0.96,
            "Hippocampus_R": +0.94,
            "NAcc_L": +0.78,
            "NAcc_R": +0.76,
            "PCC": -0.82,
            "Insula_L": -0.78,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.84,
            "TopDown_Control": +0.85,
            "Reward_Drive": +0.78,
            "Salience_Switch": +0.80,
        },
        "onset_speed": "fast_aug",
        "longitudinal_efficacy": 0.91,
    },
    "Combinado_Farmaco_Psicoterapia": {
        "name": "[2ª Línea / Estándar Oro] Terapia Combinada: Antidepresivo + Psicoterapia (TCC / CBASP)",
        "short_name": "Combinada (Fármaco + TCC / CBASP)",
        "line_badge": "Estándar de Oro en Distimia y TDM Recurrente Moderado-Grave (Nivel 1)",
        "when_to_choose": "Indicación de elección en distimia crónica, doble depresión, TDM recurrente grave o presencia de factores estresores/vinculares.",
        "synapse_type": "COMBO_TOP_BOTTOM",
        "primary_focus": "Sinergia bidireccional: regulación límbica ascendente (fármaco) + fortalecimiento prefrontal descendente (TCC/CBASP).",
        "targets": (
            "Modulación monoaminérgica/BDNF subcortical + aprendizaje asociativo y reestructuración ejecutiva cortical "
            "(Terapia Cognitivo-Conductual o Sistema CBASP específico para depresión crónica/distimia)."
        ),
        "stahl_mechanism": (
            "Estudios de neuroimagen funcional (Goldapple et al.; DeRubeis et al.) demuestran mecanismos complementarios: "
            "el fármaco atenúa la hiperactividad amigdalar y subgenual ('bottom-up'), mientras que la psicoterapia "
            "fortalece la conectividad inhibitoria dlPFC -> amígdala ('top-down') y modifica patrones de evitación interpersonal."
        ),
        "jufe_clinical": (
            "Consenso unánime (CANMAT, APA, Jufe y meta-análisis de Cuijpers): en distimia y TDM recurrente grave, la "
            "terapia combinada logra tasas de remisión superiores (~65-75%) y reduce a la mitad el riesgo de recaída tras el alta."
        ),
        "adverse_profile": (
            "Sin toxicidad farmacológica añadida; requiere compromiso activo del paciente y continuidad en las sesiones."
        ),
        "safety_cyp": (
            "Sin interacciones farmacocinéticas adicionales; facilita la adherencia terapéutica y la detección precoz de pródromos."
        ),
        "clinical_pearls": (
            "Produce la normalización más armónica y duradera de todas las redes cerebrales y ofrece la mayor protección contra recaídas a 24 meses."
        ),
        "references": "Goldapple K et al., Arch Gen Psychiatry 2004; 61:34-41; DeRubeis RJ et al., Nat Rev Neurosci 2008; Cuijpers P et al., World Psychiatry 2020.",
        "circuit_modulation": {
            "dlPFC_L": +0.95,
            "dlPFC_R": +0.93,
            "sgACC": -0.92,
            "dACC": +0.90,
            "Amygdala_L": -0.92,
            "Amygdala_R": -0.90,
            "Hippocampus_L": +0.90,
            "Hippocampus_R": +0.88,
            "NAcc_L": +0.86,
            "NAcc_R": +0.84,
            "PCC": -0.90,
            "Insula_L": -0.86,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.92,
            "TopDown_Control": +0.96,
            "Reward_Drive": +0.86,
            "Salience_Switch": +0.90,
        },
        "onset_speed": "standard",
        "longitudinal_efficacy": 0.96,
    },
    "Esketamina_Glutamatergica": {
        "name": "[3ª Línea / TRD] Esketamina Intranasal (56-84 mg) — Modulación Glutamatérgica Rápida",
        "short_name": "Esketamina (Glutamatérgica Rápida)",
        "line_badge": "Tercera Línea — Depresión Resistente al Tratamiento (TRD) y Riesgo Agudo (Nivel 1)",
        "when_to_choose": "Reservada para Depresión Resistente (fallo a >=2 antidepresivos adecuados) o depresión grave con ideación suicida aguda.",
        "synapse_type": "NMDA_AMPA",
        "primary_focus": "Sinaptogénesis ultrarrápida en dlPFC e hipocampo (24-72 h) y apagado agudo de corteza subgenual (sgACC).",
        "targets": (
            "Antagonismo no competitivo de receptores glutamatérgicos NMDA en interneuronas GABAérgicas corticales."
        ),
        "stahl_mechanism": (
            "El bloqueo NMDA sobre interneuronas GABAérgicas tónicamente activas libera una ráfaga rápida de glutamato "
            "que estimula receptores postsinápticos AMPA -> entrada de Ca2+ -> liberación inmediata de BDNF -> activación "
            "de TrkB y vía mTORC1 -> formación de nuevas espinas dendríticas en 24-72 horas."
        ),
        "jufe_clinical": (
            "Indicada en TDM resistente (fallo a >=2 antidepresivos en dosis y tiempo adecuados) o urgencia depresiva con "
            "ideación suicida grave, siempre combinada con un antidepresivo oral y bajo supervisión médica."
        ),
        "adverse_profile": (
            "Disociación transitoria (30-90 min post-dosis), elevación transitoria de tensión arterial, mareos y sedación; "
            "exige monitoreo de signos vitales durante 2 horas en centro clínico."
        ),
        "safety_cyp": (
            "Contraindicada en aneurismas vasculares, hemorragia intracerebral previa o hipertensión arterial no controlada."
        ),
        "clinical_pearls": (
            "Evidencia que la depresión grave es una sinaptopatía reversible: logra en días una remodelación sináptica que las monoaminas tardan semanas."
        ),
        "references": "Duman RS et al., Nature Medicine / Science; Daly EJ et al., JAMA Psychiatry 2018; Stahl SM (5ª ed., Cap. 7, pp. 350-358).",
        "circuit_modulation": {
            "dlPFC_L": +0.92,
            "dlPFC_R": +0.90,
            "sgACC": -0.94,
            "dACC": +0.84,
            "Amygdala_L": -0.90,
            "Amygdala_R": -0.88,
            "Hippocampus_L": +0.90,
            "Hippocampus_R": +0.88,
            "NAcc_L": +0.84,
            "NAcc_R": +0.82,
            "PCC": -0.88,
            "Insula_L": -0.84,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.90,
            "TopDown_Control": +0.92,
            "Reward_Drive": +0.84,
            "Salience_Switch": +0.86,
        },
        "onset_speed": "ultra_fast",
        "longitudinal_efficacy": 0.93,
    },
    "Neuromodulacion_rTMS": {
        "name": "[3ª Línea / TRD] Estimulación Magnética Transcraneal Repetitiva (rTMS sobre dlPFC Izq.)",
        "short_name": "Neuromodulación (rTMS dlPFC)",
        "line_badge": "Tercera Línea / Segunda Línea — Neuromodulación Focal No Invasiva (Nivel 1 — CANMAT)",
        "when_to_choose": "Indicada ante fallo a 1-2 ensayos farmacológicos o intolerancia a efectos adversos sistémicos de los antidepresivos.",
        "synapse_type": "RTMS_CIRCUIT",
        "primary_focus": "Activación electromagnética focal directa de dlPFC izquierda (MNI -42, 34, 30) y normalización anticorrelacionada de sgACC.",
        "targets": (
            "Pulsos magnéticos focales de alta frecuencia (10-20 Hz o protocolo theta-burst iTBS) sobre corteza prefrontal dorsolateral izquierda."
        ),
        "stahl_mechanism": (
            "Induce potenciación a largo plazo (LTP) en neuronas piramidales de la dlPFC izquierda, restableciendo su "
            "inhibición funcional descendente sobre la corteza cingulada subgenual (BA 25) y la amígdala (Fox et al., Biol Psychiatry)."
        ),
        "jufe_clinical": (
            "Aprobada por FDA y recomendada por CANMAT (Nivel 1) en pacientes que no respondieron a 1-2 ensayos farmacológicos "
            "o que no toleran efectos adversos sistémicos de la medicación."
        ),
        "adverse_profile": (
            "Cefalea tensional leve o molestia local en cuero cabelludo durante las primeras sesiones; riesgo de convulsión extremadamente bajo (<0.1%)."
        ),
        "safety_cyp": (
            "Sin interacciones farmacológicas ni efectos sistémicos; contraindicada en pacientes con implantes metálicos ferromagnéticos intracraneales o cocleares."
        ),
        "clinical_pearls": (
            "Demuestra la especificidad anatómica de los circuitos: estimular un nodo cortical preciso (dlPFC) apaga por conectividad funcional un nodo límbico profundo (sgACC)."
        ),
        "references": "Fox MD et al., Biol Psychiatry 2012; Blumberger DM et al. (THREE-D Trial), Lancet 2018; CANMAT 2023.",
        "circuit_modulation": {
            "dlPFC_L": +0.94,
            "dlPFC_R": +0.76,
            "sgACC": -0.90,
            "dACC": +0.82,
            "Amygdala_L": -0.82,
            "Amygdala_R": -0.76,
            "Hippocampus_L": +0.76,
            "Hippocampus_R": +0.72,
            "NAcc_L": +0.74,
            "NAcc_R": +0.72,
            "PCC": -0.82,
            "Insula_L": -0.72,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.84,
            "TopDown_Control": +0.94,
            "Reward_Drive": +0.74,
            "Salience_Switch": +0.80,
        },
        "onset_speed": "fast_aug",
        "longitudinal_efficacy": 0.89,
    },
}

TIMEPOINTS = {
    0: {"label": "Semana 0 (Basal sin tratamiento)", "weeks": 0},
    2: {"label": "Semana 2 (Ocupación receptora / Fase inicial)", "weeks": 2},
    6: {"label": "Semana 6 (Desensibilización 5-HT1A / Cascada BDNF)", "weeks": 6},
    12: {"label": "Semana 12 (Remisión clínica y sinaptogénesis)", "weeks": 12},
    52: {"label": "Semana 52 (Mantenimiento y neuroprotección)", "weeks": 52},
}

RESIDUAL_SCENARIOS = {
    "Persiste anhedonia, apatía y fatiga tras 6-8 semanas con ISRS": {
        "neuro_cause": "Hipoactividad persistente en el circuito dopaminérgico mesolímbico (Núcleo Accumbens) y embotamiento serotoninérgico sobre vías mesocorticales (Stahl, Cap. 7).",
        "recommended_action": "Potenciar con Bupropión XL (150-300 mg/día) o realizar cambio (switch) a Bupropión XL o IRSN (Venlafaxina/Duloxetina), sumando Activación Conductual.",
        "evidence": "Estudio STAR*D (Nivel 2) y Guías CANMAT 2023 (Nivel 1 de evidencia para potenciación con bupropión).",
    },
    "Persiste 'niebla mental', déficit atencional y fallos de memoria": {
        "neuro_cause": "Hipometabolismo residual en Corteza Prefrontal Dorsolateral (dlPFC) e Hipocampo pese a la mejoría parcial del ánimo triste.",
        "recommended_action": "Cambio (switch) a Vortioxetina (10-20 mg/día) por su acción antagonista 5-HT3/5-HT7 procognitiva directa, o potenciación con rTMS sobre dlPFC izquierda.",
        "evidence": "McIntyre RS et al. (FOCUS/CONNECT trials) y Guías CANMAT 2023 (único antidepresivo con recomendación de Nivel 1 específica para disfunción cognitiva).",
    },
    "Persiste rumiación severa, desesperanza o ideación suicida": {
        "neuro_cause": "Hiperactividad sostenida en Corteza Cingulada Subgenual (sgACC / BA25) y acoplamiento rígido de la Red Neuronal por Defecto (PCC <-> sgACC).",
        "recommended_action": "Potenciación con Carbonato de Litio (litemia 0.6-0.8 mEq/L) o Aripiprazol (2-5 mg/día) + Psicoterapia estructurada (TCC / CBASP). Si hay resistencia >=2 ensayos o urgencia aguda: Esketamina intranasal.",
        "evidence": "Cipriani A et al., BMJ (efecto antisuicida del litio); Daly EJ et al., JAMA Psychiatry (esketamina); Jufe (4ª ed.).",
    },
    "Fallo terapéutico tras >= 2 ensayos antidepresivos adecuados (Depresión Resistente - TRD)": {
        "neuro_cause": "Pérdida de plasticidad sináptica cortico-límbica y disfunción glutamatérgica/de redes que no responde a modulación monoaminérgica convencional.",
        "recommended_action": "1) Reevaluar diagnóstico (descartar bipolaridad oculta, hipotiroidismo, apnea del sueño, consumo de sustancias). 2) Indicar Esketamina intranasal asociada a antidepresivo oral o Estimulación Magnética Transcraneal (rTMS).",
        "evidence": "CANMAT 2023 / FDA / Jufe Psicofarmacología Práctica (4ª ed.).",
    },
}

CLINICAL_CASES = {
    "Caso 1 — Distimia Pura de Inicio Temprano": {
        "phenotype": "Distimia_TDP",
        "recommended_intervention": "Combinado_Farmaco_Psicoterapia",
        "vignette": (
            "Mujer de 29 años, arquitecta. Consulta por 'sentirse apagada, sin energía ni ilusión desde la adolescencia'. "
            "Niega episodios agudos de llanto inconsolable o ideación suicida estructurada, pero refiere fatiga diaria, "
            "anhedonia anticipatoria, hipersomnia leve, autocrítica crónica y aislamiento vincular progresivo (> 8 años). "
            "Puntuación MADRS basal: 22/60 (depresión moderada persistente). Sin antecedentes de manía ni hipomanía."
        ),
        "discussion_points": [
            "Diferenciar distimia de rasgos depresivos de personalidad: la respuesta neurobiológica y funcional al tratamiento demuestra su naturaleza de trastorno afectivo crónico (Jufe, Cap. Trastornos Depresivos).",
            "En circuitos fronto-estriatales hipofuncionantes (Núcleo Accumbens Z = -1.95), un fármaco con perfil dopaminérgico/noradrenérgico (Bupropión) o multimodal (Vortioxetina) combinado con psicoterapia CBASP rompe el ciclo de desesperanza aprendida.",
            "Duración mínima recomendada de mantenimiento: al menos 2 años tras alcanzar remisión funcional completa (Guías CANMAT 2023).",
        ],
    },
    "Caso 2 — TDM Recurrente (4to Episodio) con Rumiación Severa": {
        "phenotype": "TDM_Recurrente",
        "recommended_intervention": "Potenciacion_Litio",
        "vignette": (
            "Varón de 44 años, docente. Cuarto episodio depresivo mayor en 11 años tras suspender escitalopram por cuenta "
            "propia hace 4 meses al sentirse 'ya curado'. Presenta despertar precoz, pérdida de 5 kg, rumiación culposa "
            "constante, enlentecimiento psicomotor y déficit de memoria reciente. Puntuación MADRS basal: 34/60 (grave)."
        ),
        "discussion_points": [
            "Evidencia de neuroprogresión y fenómeno de kindling: cada episodio sin profilaxis acorta el intervalo libre y reduce volumen hipocampal (Consorcio ENIGMA-MDD).",
            "Con 3 o más episodios previos, las guías CANMAT y Jufe indican tratamiento farmacológico de mantenimiento prolongado o indefinido.",
            "La potenciación con carbonato de litio restaura el control prefrontal, favorece el trofismo hipocampal y ejerce neuroprotección antisuicida.",
        ],
    },
    "Caso 3 — Doble Depresión con Síntomas Cognitivos Residuales": {
        "phenotype": "Doble_Depresion",
        "recommended_intervention": "Vortioxetina",
        "vignette": (
            "Mujer de 36 años, médica pediatra. Base distímica de 5 años sobre la cual instala un episodio depresivo mayor "
            "grave tras sobrecarga laboral. Tras 8 semanas con paroxetina 20 mg remite la angustia aguda, pero persiste "
            "con embotamiento afectivo, dificultad para tomar decisiones clínicas ('niebla mental') y anhedonia. MADRS: 19/60."
        ),
        "discussion_points": [
            "La remisión sintomática parcial (MADRS > 10) es el principal predictor de recaída temprana según el estudio STAR*D.",
            "El cambio (switch) a vortioxetina desinhibe glutamato y acetilcolina en corteza prefrontal e hipocampo vía antagonismo 5-HT3 y 5-HT7 (Stahl), resolviendo la disfunción ejecutiva sin sedación ni disfunción sexual.",
        ],
    },
}

# ==============================================================================
# 4. MOTOR DE SIMULACIÓN NEUROBIOLÓGICA Y TRAYECTORIAS ESPECÍFICAS POR FÁRMACO
# ==============================================================================
def compute_temporal_factor(weeks: int, onset_speed: str) -> float:
    if weeks <= 0:
        return 0.0
    if onset_speed == "ultra_fast":
        mapping = {2: 0.72, 6: 0.88, 12: 0.96, 52: 1.00}
    elif onset_speed == "fast_aug":
        mapping = {2: 0.48, 6: 0.82, 12: 0.95, 52: 1.00}
    else:
        mapping = {2: 0.16, 6: 0.72, 12: 0.94, 52: 1.00}
    return mapping.get(weeks, min(1.0, weeks / 12.0))


def _classify_z_state(z_val: float) -> str:
    if z_val > 0.50:
        return "Hiperactividad relativa"
    elif z_val < -0.50:
        return "Hipoactividad relativa"
    return "Equilibrio eutímico"


def _classify_z_change(z_base: float, z_curr: float) -> str:
    if abs(z_curr) <= 0.50:
        return "Normalizado (Rango eutímico)"
    improvement = abs(z_base) - abs(z_curr)
    pct_impr = (improvement / max(abs(z_base), 0.1)) * 100.0
    if pct_impr >= 55:
        return f"Mejoría marcada ({pct_impr:.0f}%)"
    elif pct_impr >= 20:
        return f"Mejoría progresiva ({pct_impr:.0f}%)"
    elif pct_impr > 0:
        return f"Cambio inicial ({pct_impr:.0f}%)"
    return "Adaptación receptora inicial"


def simulate_brain_state(phenotype_key: str, intervention_key: str, weeks: int) -> dict:
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    tf = compute_temporal_factor(weeks, interv["onset_speed"])

    current_z = {}
    region_interpretations = {}
    for node_id, base_val in pheno["baseline_z"].items():
        mod_fraction = interv["circuit_modulation"][node_id]
        new_val = base_val * (1.0 - mod_fraction * tf)
        if weeks == 2 and interv["onset_speed"] == "standard" and "Amygdala" in node_id and "ISRS" in intervention_key:
            new_val = base_val * 1.05
        z_rounded = round(float(new_val), 2)
        current_z[node_id] = z_rounded
        region_interpretations[node_id] = _classify_z_change(base_val, z_rounded)

    base_conn = pheno["baseline_connectivity"]
    mod_conn = interv["conn_modulation"]
    current_conn = {}
    for net_key, base_c in base_conn.items():
        delta = mod_conn[net_key] * tf
        if delta < 0:
            target = 0.28
            val = base_c - (base_c - target) * abs(delta)
        else:
            target = 0.86
            val = base_c + (target - base_c) * delta
        current_conn[net_key] = round(float(np.clip(val, 0.05, 0.98)), 2)

    b_clin = pheno["baseline_clinical"]
    overall_efficacy = float(np.mean(list(interv["circuit_modulation"].values())))
    recovery = overall_efficacy * tf

    madrs = round(max(4.0, b_clin["madrs"] * (1.0 - 0.84 * recovery)), 1)
    bdnf_pct = round(min(104.0, b_clin["bdnf_pct"] + (100.0 - b_clin["bdnf_pct"]) * recovery * 1.05), 1)
    cortisol_idx = round(max(0.95, b_clin["cortisol_index"] - (b_clin["cortisol_index"] - 1.0) * recovery), 2)
    struct_tf = 0.0 if weeks < 6 else (0.38 if weeks == 6 else (0.75 if weeks == 12 else 1.0))
    hipp_vol = round(
        min(99.5, b_clin["hippocampal_vol_pct"] + (99.0 - b_clin["hippocampal_vol_pct"]) * overall_efficacy * struct_tf),
        1,
    )

    cog_mod = interv["circuit_modulation"]["dlPFC_L"] * tf
    aff_mod = abs(interv["circuit_modulation"]["Amygdala_L"]) * tf
    som_mod = abs(interv["circuit_modulation"]["Insula_L"]) * tf
    soc_mod = ((interv["circuit_modulation"]["NAcc_L"] + interv["circuit_modulation"]["dlPFC_L"]) / 2.0) * tf

    cognition = round(min(96.0, b_clin["cognition"] + (94.0 - b_clin["cognition"]) * cog_mod), 1)
    affective = round(min(96.0, b_clin["affective"] + (94.0 - b_clin["affective"]) * aff_mod), 1)
    somatic_sleep = round(min(96.0, b_clin["somatic_sleep"] + (94.0 - b_clin["somatic_sleep"]) * som_mod), 1)
    social_work = round(min(96.0, b_clin["social_work"] + (94.0 - b_clin["social_work"]) * soc_mod), 1)
    sleep_arch = round(min(96.0, b_clin["sleep_architecture"] + (94.0 - b_clin["sleep_architecture"]) * som_mod), 1)
    inflam_idx = round(max(0.98, b_clin["inflammation_index"] - (b_clin["inflammation_index"] - 1.0) * recovery), 2)

    return {
        "z_scores": current_z,
        "region_interpretations": region_interpretations,
        "connectivity": current_conn,
        "madrs": madrs,
        "bdnf_pct": bdnf_pct,
        "cortisol_index": cortisol_idx,
        "hippocampal_vol_pct": hipp_vol,
        "cognition": cognition,
        "affective": affective,
        "somatic_sleep": somatic_sleep,
        "social_work": social_work,
        "sleep_architecture": sleep_arch,
        "inflammation_index": inflam_idx,
        "temporal_factor": round(tf, 2),
    }


def build_dynamic_neuro_explanation(phenotype_key: str, intervention_key: str, weeks: int, sim_state: dict) -> dict:
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    z = sim_state["z_scores"]

    deltas = []
    for nid, info in MNI_NODES.items():
        z0 = pheno["baseline_z"][nid]
        zt = z[nid]
        impr = abs(z0) - abs(zt)
        deltas.append((impr, nid, info["short"], z0, zt))
    deltas.sort(reverse=True, key=lambda item: item[0])
    top_regions = deltas[:3]

    if weeks == 0:
        headline = f"Estado Basal Sin Tratamiento — {pheno['label']} ({pheno['code']})"
        what_happens = (
            f"{pheno['summary']} En los visores superiores se observa hiperactividad relativa en áreas límbicas y de "
            f"rumiación (sgACC Z = {z['sgACC']:+.2f}, Amígdala Izq. Z = {z['Amygdala_L']:+.2f}) combinada con "
            f"hipoactividad relativa en circuitos ejecutivos y motivacionales (dlPFC Izq. Z = {z['dlPFC_L']:+.2f}, "
            f"Núcleo Accumbens Izq. Z = {z['NAcc_L']:+.2f})."
        )
        visual_guide = (
            "Cómo leer los visores en Semana 0: Los focos rojo/ámbar señalan hiperactividad límbica y de rumiación; "
            "los focos azul cian indican hipoactividad ejecutiva y motivacional. Ambos cortes del comparador T1+fMRI son idénticos."
        )
    else:
        headline = f"Respuesta Neurobiológica en Semana {weeks} — {interv['name']}"
        reg_phrases = [f"{r[2]} (de Z = {r[3]:+.2f} a {r[4]:+.2f})" for r in top_regions]
        what_happens = (
            f"Con {interv['short_name']}, el mecanismo terapéutico se orienta a: {interv['primary_focus']} "
            f"En la Semana {weeks}, las tres estructuras con mayor desplazamiento hacia el rango eutímico (-0.50 a +0.50) "
            f"son: {', '.join(reg_phrases)}. {interv['clinical_pearls']}"
        )
        if weeks == 2 and interv["onset_speed"] == "standard":
            visual_guide = (
                "Cómo leer los visores en Semana 2: Observe que los mapas de resonancia 'Basal' y 'Semana 2' aún conservan "
                "los tonos cálidos y azules. Esto ilustra el retardo farmacodinámico de las monoaminas: hay ocupación receptora, "
                "pero los autorreceptores 5-HT1A aún se están desensibilizando antes de activar la síntesis de BDNF."
            )
        elif weeks == 2 and interv["onset_speed"] == "ultra_fast":
            visual_guide = (
                "Cómo leer los visores en Semana 2: Al comparar 'Basal' vs 'Semana 2', se aprecia cómo se apagan los focos "
                "rojos en sgACC y se normalizan en verde esmeralda las áreas prefrontales por la sinaptogénesis rápida AMPA/mTORC1."
            )
        else:
            visual_guide = (
                f"Cómo leer los visores en Semana {weeks}: Observe cómo las regiones tratadas pierden el color rojo o azul "
                f"extremo y se tiñen de verde esmeralda (equilibrio eutímico Z entre -0.50 y +0.50), mientras que las regiones "
                f"menos sensibles a este fármaco específico conservan cierto matiz residual."
            )

    return {
        "headline": headline,
        "what_happens": what_happens,
        "visual_guide": visual_guide,
        "analogy": pheno["analogy"],
        "references": f"Fuentes científicas: {pheno['references']} | {interv['references']}",
    }


def get_longitudinal_trajectories(phenotype_key: str, intervention_key: str) -> pd.DataFrame:
    """
    Calcula curvas longitudinales a 24 meses PERSONALIZADAS según el cuadro clínico
    Y la estrategia terapéutica elegida (cinética de inicio, eficacia longitudinal y trofismo hipocampal).
    """
    months = np.arange(0, 25, 1)
    base_madrs = PHENOTYPES[phenotype_key]["baseline_clinical"]["madrs"]
    base_hipp = PHENOTYPES[phenotype_key]["baseline_clinical"]["hippocampal_vol_pct"]

    interv = INTERVENTIONS[intervention_key]
    eff = interv["longitudinal_efficacy"]
    speed = interv["onset_speed"]
    hipp_gain_factor = interv["circuit_modulation"]["Hippocampus_L"]

    # Velocidad exponencial de caída sintomática según cinética real del fármaco
    rate_k = 0.65 if speed == "ultra_fast" else (0.46 if speed == "fast_aug" else 0.34)
    asymptote_selected = max(4.2, base_madrs * (1.0 - 0.87 * eff))

    madrs_early_stop = []
    hipp_early_stop = []
    for m in months:
        if m == 0:
            madrs_early_stop.append(base_madrs)
            hipp_early_stop.append(base_hipp)
        elif m <= 2:
            madrs_early_stop.append(base_madrs * (1.0 - 0.35 * (m / 2.0)))
            hipp_early_stop.append(base_hipp)
        elif m <= 5:
            madrs_early_stop.append(base_madrs * (0.65 + 0.38 * ((m - 2.0) / 3.0)))
            hipp_early_stop.append(base_hipp - 0.14 * (m - 2.0))
        else:
            wave = 3.2 * np.sin((m - 5.0) * 0.7)
            madrs_early_stop.append(min(44.0, base_madrs * 0.96 + wave))
            hipp_early_stop.append(max(84.5, base_hipp - 0.42 - 0.08 * (m - 5.0)))

    # Curva 2: Estrategia seleccionada mantenida de forma continua
    madrs_selected = [
        round(asymptote_selected + (base_madrs - asymptote_selected) * np.exp(-rate_k * m), 1)
        for m in months
    ]
    hipp_target_sel = base_hipp + (99.2 - base_hipp) * hipp_gain_factor
    hipp_selected = [
        round(min(99.4, hipp_target_sel - (hipp_target_sel - base_hipp) * np.exp(-0.20 * m)), 2)
        for m in months
    ]

    # Curva 3: Estándar de referencia (Terapia Combinada + Profilaxis óptima)
    madrs_gold = [
        round(4.5 + (base_madrs - 4.5) * np.exp(-0.44 * m), 1)
        for m in months
    ]
    hipp_gold = [
        round(min(99.4, 99.1 - (99.1 - base_hipp) * np.exp(-0.24 * m)), 2)
        for m in months
    ]

    return pd.DataFrame({
        "Mes": months,
        "MADRS_Suspension_Precoz": np.round(madrs_early_stop, 1),
        "MADRS_Estrategia_Seleccionada": madrs_selected,
        "MADRS_Estandar_Combinado": madrs_gold,
        "Vol_Hipocampo_Suspension": np.round(hipp_early_stop, 2),
        "Vol_Hipocampo_Seleccionada": hipp_selected,
        "Vol_Hipocampo_Combinada": hipp_gold,
    })


# ==============================================================================
# 6. MOTOR VISUAL DE GRADO PUBLICACIÓN: CEREBRO 3D, RESONANCIA T1+fMRI Y DUMBBELL
# ==============================================================================
def _generate_highres_cortex_mesh(n_theta: int = 110, n_phi: int = 85):
    """
    Genera una malla cortical hemisférica bilateral suave (sin wireframe), con cisura interhemisférica,
    lóbulos frontal, parietal, temporal y occipital, polo temporal, curvatura orbitofrontal y surcos corticales
    anatómicamente realistas.
    """
    meshes = []
    for hemi in [-1, 1]:
        u = np.linspace(0, np.pi, n_phi)
        v = np.linspace(0, 2 * np.pi, n_theta)
        U, V = np.meshgrid(u, v)

        x = np.sin(U) * np.cos(V)
        y = np.sin(U) * np.sin(V)
        z = np.cos(U)

        x_hem = np.abs(x)
        x_scaled = hemi * (3.2 + 64.0 * np.power(np.clip(x_hem, 0.0, 1.0), 0.84))
        y_scaled = 88.0 * y - 14.0
        frontal_taper = np.where(
            y_scaled > 20.0,
            1.0 - 0.18 * np.power(np.maximum(y_scaled - 20.0, 0.0) / 75.0, 1.6),
            1.0,
        )
        x_scaled = x_scaled * frontal_taper

        z_scaled = 66.0 * z + 10.0
        orbito_lift = np.where((y_scaled > 15.0) & (z_scaled < 5.0), 18.0 * ((y_scaled - 15.0) / 80.0), 0.0)
        z_scaled = z_scaled + orbito_lift

        temporal_bulge = np.exp(-((y_scaled + 5.0) / 28.0) ** 2 - ((z_scaled + 22.0) / 20.0) ** 2)
        x_scaled = x_scaled + hemi * 11.5 * temporal_bulge

        # Pliegues corticales (circunvoluciones y surcos) suaves y bien definidos
        gyri = (
            1.65 * np.sin(0.24 * x_scaled) * np.cos(0.22 * y_scaled)
            + 1.35 * np.sin(0.26 * y_scaled + 0.20 * z_scaled)
            + 0.85 * np.cos(0.34 * x_scaled - 0.28 * z_scaled)
        )
        medial_mask = np.clip((np.abs(x_scaled) - 4.5) / 22.0, 0.20, 1.0)
        r_norm = np.sqrt((x_scaled / 68.0) ** 2 + (y_scaled / 88.0) ** 2 + (z_scaled / 66.0) ** 2) + 1e-6

        x_final = x_scaled + (x_scaled / (68.0 * r_norm)) * gyri * medial_mask
        y_final = y_scaled + (y_scaled / (88.0 * r_norm)) * gyri * medial_mask
        z_final = z_scaled + (z_scaled / (66.0 * r_norm)) * gyri * medial_mask

        meshes.append((x_final, y_final, z_final))
    return meshes


def _compute_non_overlapping_activation(x_grid, y_grid, z_grid, z_scores: dict, sigma: float = 16.0) -> np.ndarray:
    """
    Calcula el campo neurofuncional sin acumulación artificial por solapamiento de nodos vecinos:
    cada vóxel toma la contribución dominante (mayor magnitud absoluta ponderada por distancia gaussiana),
    garantizando que cuando las regiones entran en rango eutímico [-0.50, +0.50], el mapa refleje
    genuinamente el color verde esmeralda de equilibrio fisiológico.
    """
    pos_field = np.zeros_like(x_grid, dtype=float)
    neg_field = np.zeros_like(x_grid, dtype=float)
    euthymia_weight = np.zeros_like(x_grid, dtype=float)

    for node_id, info in MNI_NODES.items():
        nx, ny, nz = info["coords"]
        z_val = z_scores.get(node_id, 0.0)
        dist_sq = (x_grid - nx) ** 2 + (y_grid - ny) ** 2 + (z_grid - nz) ** 2
        w = np.exp(-dist_sq / (2.0 * sigma ** 2))
        contrib = z_val * w
        if z_val > 0.50:
            pos_field = np.maximum(pos_field, contrib)
        elif z_val < -0.50:
            neg_field = np.minimum(neg_field, contrib)
        else:
            # Nodo ya normalizado en rango eutímico: emite señal de equilibrio fisiológico
            euthymia_weight = np.maximum(euthymia_weight, w * (1.0 - abs(z_val)))

    combined = pos_field + neg_field
    # Donde no hay desviación patológica activa pero sí nodos normalizados, marcar sutilmente eutimia (0.0)
    return np.clip(combined, -2.3, 2.3), euthymia_weight


def build_3d_brain_figure(
    z_scores: dict,
    connectivity: dict,
    show_tracts: bool = True,
    show_labels: bool = True,
    view_preset: str = "3/4 Antero-Lateral",
) -> go.Figure:
    fig = go.Figure()
    meshes = _generate_highres_cortex_mesh()

    # Escala cromática coherente al 100% con la leyenda:
    # -2.2 = Azul Cobalto/Cian (Hipoactividad)
    #  0.0 = Verde Esmeralda / Pizarra neutra (Equilibrio eutímico)
    # +2.2 = Ámbar / Carmesí (Hiperactividad)
    fmri_colorscale = [
        [0.00, "#0284C7"],
        [0.22, "#38BDF8"],
        [0.42, "#10B981"],
        [0.50, "#334155"],
        [0.58, "#10B981"],
        [0.78, "#F59E0B"],
        [1.00, "#EF4444"],
    ]

    for idx, (xf, yf, zf) in enumerate(meshes):
        act_surface, _ = _compute_non_overlapping_activation(xf, yf, zf, z_scores, sigma=18.5)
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
                contours=dict(
                    x=dict(show=False),
                    y=dict(show=False),
                    z=dict(show=False),
                ),
                colorbar=dict(
                    title=dict(text="Estado Funcional<br>(Z-score)", font=dict(color="#E2E8F0", size=11)),
                    tickvals=[-2.0, -1.0, 0.0, 1.0, 2.0],
                    ticktext=["-2.0 Hipo", "-1.0", "0.0 Eutimia", "+1.0", "+2.0 Hiper"],
                    tickfont=dict(color="#CBD5E1", size=10),
                    len=0.72,
                    thickness=12,
                    x=0.98,
                ),
                lighting=dict(ambient=0.68, diffuse=0.80, specular=0.35, roughness=0.38, fresnel=0.35),
                lightposition=dict(x=110, y=140, z=180),
                hoverinfo="skip",
            )
        )

    # Etiquetas estratégicas separadas espacialmente para cero superposición
    primary_label_nodes = {"dlPFC_L", "dlPFC_R", "sgACC", "Amygdala_L", "Hippocampus_R", "NAcc_R", "PCC", "Insula_L"}
    node_x, node_y, node_z = [], [], []
    node_sizes, node_colors, node_texts, node_hover = [], [], [], []

    for node_id, info in MNI_NODES.items():
        nx, ny, nz = info["coords"]
        zv = z_scores.get(node_id, 0.0)
        node_x.append(nx)
        node_y.append(ny)
        node_z.append(nz)
        node_sizes.append(12.0 + 4.8 * abs(zv))
        if zv > 0.50:
            node_colors.append("#EF4444" if zv >= 1.20 else "#F59E0B")
        elif zv < -0.50:
            node_colors.append("#0284C7" if zv <= -1.20 else "#38BDF8")
        else:
            node_colors.append("#10B981")

        node_texts.append(f"{info['short']} ({zv:+.2f})" if (show_labels and node_id in primary_label_nodes) else "")
        estado_txt = _classify_z_state(zv)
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
            textfont=dict(color="#F8FAFC", size=10.5, family="Arial"),
            marker=dict(
                size=node_sizes,
                color=node_colors,
                opacity=0.98,
                line=dict(color="#FFFFFF", width=1.6),
            ),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=node_hover,
        )
    )

    if show_tracts:
        tracts_spec = [
            ("PCC", "sgACC", "DMN_Rumination", "Acoplamiento DMN (PCC <-> sgACC)", "#EF4444", "#10B981"),
            ("dlPFC_L", "Amygdala_L", "TopDown_Control", "Regulación Top-Down (dlPFC -> Amígdala)", "#38BDF8", "#10B981"),
            ("dlPFC_R", "Amygdala_R", "TopDown_Control", "Regulación Top-Down Der.", "#38BDF8", "#10B981"),
            ("NAcc_L", "dlPFC_L", "Reward_Drive", "Circuito Motivacional (NAcc <-> dlPFC)", "#F59E0B", "#10B981"),
            ("NAcc_R", "dACC", "Reward_Drive", "Vigor Hedónico (NAcc <-> dACC)", "#F59E0B", "#10B981"),
            ("Insula_L", "dACC", "Salience_Switch", "Red de Saliencia (Ínsula <-> dACC)", "#A855F7", "#10B981"),
        ]

        for src, dst, conn_key, label, c_alt, c_norm in tracts_spec:
            p0 = np.array(MNI_NODES[src]["coords"], dtype=float)
            p2 = np.array(MNI_NODES[dst]["coords"], dtype=float)
            mid = (p0 + p2) / 2.0
            mid[2] += 15.0
            t = np.linspace(0, 1, 30)
            curve = np.outer((1 - t) ** 2, p0) + np.outer(2 * (1 - t) * t, mid) + np.outer(t ** 2, p2)

            val = connectivity.get(conn_key, 0.5)
            is_healthy = (val <= 0.44) if conn_key == "DMN_Rumination" else (val >= 0.64)
            line_w = (3.0 + 7.5 * val) if conn_key == "DMN_Rumination" else (2.5 + 7.0 * val)

            fig.add_trace(
                go.Scatter3d(
                    x=curve[:, 0],
                    y=curve[:, 1],
                    z=curve[:, 2],
                    mode="lines",
                    line=dict(color=(c_norm if is_healthy else c_alt), width=line_w),
                    opacity=0.92,
                    hoverinfo="text",
                    hovertext=f"<b>{label}</b><br>Fuerza de acoplamiento: <b>{val*100:.0f}%</b>",
                    showlegend=False,
                )
            )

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
            bgcolor="#090D16",
            camera=cam,
            aspectmode="data",
        ),
        paper_bgcolor="#090D16",
        plot_bgcolor="#090D16",
        margin=dict(l=0, r=0, t=5, b=5),
        height=495,
        showlegend=False,
    )
    return fig


def build_split_mri_comparison(
    baseline_z: dict,
    current_z: dict,
    weeks: int,
    plane: str = "Axial (Z = -10 mm — Límbico/sgACC)",
) -> go.Figure:
    """
    Comparador de Resonancia Estructural T1 + fMRI ('Basal Semana 0' vs 'Semana Seleccionada'):
    - Muestra cinta cortical plegada, sustancia blanca, ventrículos laterales y cápsula interna.
    - Cuando una región se normaliza al rango eutímico [-0.50, +0.50], se ilumina en VERDE ESMERALDA,
      eliminando por completo la falsa mancha roja que ocurría al sumar gaussianas vecinas.
    """
    res = 150
    if "Axial" in plane:
        a = np.linspace(-76, 76, res)
        b = np.linspace(-106, 86, res)
        X, Y = np.meshgrid(a, b)
        Z = np.full_like(X, -10.0)
        brain_mask = ((X / 66.0) ** 2 + ((Y + 10.0) / 88.0) ** 2) <= 1.0
        fissure = (np.abs(X) < 2.2) & ((Y > 28) | (Y < -36))
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Y
        x_range, y_range = [-80, 80], [-110, 90]
        labels = [
            (0, 28, "sgACC"),
            (-26, -4, "Amíg."),
            (32, -24, "Hipoc."),
            (-15, 13, "NAcc"),
        ]
    elif "Sagital" in plane:
        a = np.linspace(-106, 86, res)
        b = np.linspace(-66, 80, res)
        Y, Z = np.meshgrid(a, b)
        X = np.full_like(Y, -24.0)
        brain_mask = (((Y + 10.0) / 88.0) ** 2 + ((Z - 8.0) / 65.0) ** 2) <= 1.0
        H1, H2 = Y, Z
        x_range, y_range = [-110, 90], [-70, 84]
        labels = [
            (34, 32, "dlPFC"),
            (-4, -18, "Amíg."),
            (-28, -14, "Hipoc."),
        ]
    else:
        a = np.linspace(-76, 76, res)
        b = np.linspace(-66, 80, res)
        X, Z = np.meshgrid(a, b)
        Y = np.full_like(X, 24.0)
        brain_mask = ((X / 64.0) ** 2 + ((Z - 10.0) / 64.0) ** 2) <= 1.0
        fissure = (np.abs(X) < 2.0) & (Z > 15)
        brain_mask = brain_mask & (~fissure)
        H1, H2 = X, Z
        x_range, y_range = [-80, 80], [-70, 84]
        labels = [
            (-42, 32, "dlPFC L"),
            (42, 32, "dlPFC R"),
            (0, -10, "sgACC"),
            (0, 36, "dACC"),
        ]

    radial = np.sqrt((X / 68.0) ** 2 + ((Y + 10.0) / 88.0) ** 2 + ((Z - 8.0) / 66.0) ** 2)
    gyral_tex = 0.08 * np.sin(0.32 * X) * np.cos(0.32 * Y)
    cortex_ribbon = np.where((radial > 0.80) & (radial <= 1.0), 0.48 + gyral_tex, 0.76 + 0.5 * gyral_tex)
    t1_anatomy = np.where(brain_mask, cortex_ribbon, np.nan)
    ventricles = ((np.abs(X) < 11) & (np.abs(X) > 2) & (Y > -24) & (Y < 18) & (Z > 2) & (Z < 22))
    t1_anatomy = np.where(ventricles & brain_mask, 0.08, t1_anatomy)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Basal Sin Tratamiento (Sem 0)", f"Con Tratamiento (Semana {weeks})"),
        horizontal_spacing=0.06,
    )

    f_scale = [
        [0.00, "#0284C7"],
        [0.25, "#38BDF8"],
        [0.50, "rgba(100,116,139,0.0)"],
        [0.75, "#F59E0B"],
        [1.00, "#EF4444"],
    ]

    for col_idx, z_dict in enumerate([baseline_z, current_z], start=1):
        stat_map, euth_w = _compute_non_overlapping_activation(X, Y, Z, z_dict, sigma=12.5)
        stat_masked = np.where(brain_mask & (np.abs(stat_map) > 0.42), stat_map, np.nan)
        # Capa verde esmeralda donde los nodos ya alcanzaron eutimia [-0.50, +0.50]
        euth_masked = np.where(brain_mask & (np.abs(stat_map) <= 0.42) & (euth_w > 0.38), 1.0, np.nan)

        fig.add_trace(
            go.Heatmap(
                x=H1[0, :],
                y=H2[:, 0],
                z=t1_anatomy,
                colorscale=[[0, "#090D16"], [0.5, "#334155"], [1, "#94A3B8"]],
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx,
        )
        # Capa verde esmeralda de normalización eutímica
        fig.add_trace(
            go.Heatmap(
                x=H1[0, :],
                y=H2[:, 0],
                z=euth_masked,
                colorscale=[[0, "rgba(16,185,129,0.55)"], [1, "rgba(16,185,129,0.68)"]],
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx,
        )
        # Capa de focos hiperactivos (rojo/ámbar) e hipoactivos (azul cian)
        fig.add_trace(
            go.Heatmap(
                x=H1[0, :],
                y=H2[:, 0],
                z=stat_masked,
                colorscale=f_scale,
                zmin=-2.2,
                zmax=2.2,
                opacity=0.88,
                showscale=(col_idx == 2),
                colorbar=dict(
                    title=dict(text="Z-score", font=dict(color="#E2E8F0", size=10)),
                    tickfont=dict(color="#CBD5E1", size=9),
                    len=0.78,
                    thickness=10,
                    x=1.01,
                ),
                hovertemplate="Coord: (%{x:.0f}, %{y:.0f}) mm<br>Z-score: <b>%{z:+.2f}</b><extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        for lx, ly, ltxt in labels:
            fig.add_annotation(
                x=lx,
                y=ly,
                text=ltxt,
                showarrow=False,
                font=dict(color="#FFFFFF", size=9.5, family="Arial"),
                bgcolor="rgba(9,13,22,0.62)",
                row=1,
                col=col_idx,
            )

    fig.update_xaxes(range=x_range, showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(range=y_range, showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        paper_bgcolor="#090D16",
        plot_bgcolor="#090D16",
        font=dict(color="#F1F5F9", size=12),
        margin=dict(l=10, r=35, t=42, b=15),
        height=350,
    )
    return fig


def build_regional_dumbbell_chart(baseline_z: dict, current_z: dict, weeks: int, interv_short: str) -> go.Figure:
    ordered_ids = [
        "dlPFC_L", "dlPFC_R", "dACC", "NAcc_L", "NAcc_R",
        "Hippocampus_L", "Hippocampus_R", "Insula_L", "PCC", "Amygdala_R", "Amygdala_L", "sgACC"
    ]
    labels = [MNI_NODES[nid]["short"] for nid in ordered_ids]
    z0_vals = [baseline_z[nid] for nid in ordered_ids]
    zt_vals = [current_z[nid] for nid in ordered_ids]

    fig = go.Figure()

    fig.add_vrect(
        x0=-0.50,
        x1=0.50,
        fillcolor="rgba(16, 185, 129, 0.15)",
        line_width=1,
        line_dash="dot",
        line_color="#10B981",
        annotation_text="Zona Eutímica (-0.50 a +0.50 Z)",
        annotation_position="top",
        annotation_font=dict(color="#10B981", size=10),
    )

    for lbl, v0, vt in zip(labels, z0_vals, zt_vals):
        fig.add_trace(
            go.Scatter(
                x=[v0, vt],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color="#64748B", width=2.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=z0_vals,
            y=labels,
            mode="markers",
            name="Basal (Semana 0)",
            marker=dict(color="#F59E0B", size=10, line=dict(color="#FFFFFF", width=1)),
            hovertemplate="<b>%{y}</b><br>Basal (Sem 0): <b>%{x:+.2f} Z</b><extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=zt_vals,
            y=labels,
            mode="markers",
            name=f"Semana {weeks} ({interv_short})",
            marker=dict(color="#10B981", size=11, symbol="diamond", line=dict(color="#FFFFFF", width=1)),
            hovertemplate=f"<b>%{{y}}</b><br>Semana {weeks}: <b>%{{x:+.2f}} Z</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=f"Desplazamiento Objetivo por Región Cerebral (Z-score: Basal vs. Semana {weeks})", font=dict(size=13)),
        xaxis=dict(
            title="Desviación estándar respecto a controles sanos (Z-score)",
            range=[-2.5, 2.6],
            zeroline=True,
            zerolinecolor="#475569",
            gridcolor="#1E293B",
        ),
        yaxis=dict(gridcolor="#1E293B"),
        paper_bgcolor="#090D16",
        plot_bgcolor="#111827",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=95, r=20, t=55, b=45),
        height=390,
    )
    return fig


def build_synaptic_cascade_figure(intervention_key: str, weeks: int) -> go.Figure:
    interv = INTERVENTIONS[intervention_key]
    stype = interv["synapse_type"]

    if weeks == 0:
        stages = [
            "1. Hendidura Sináptica\n(Recaptación excesiva / déficit monoaminérgico)",
            "2. Receptores Postsinápticos\n(Baja estimulación de cascada Gs / AMPc)",
            "3. Núcleo Neuronal\n(Represión transcripcional de CREB)",
            "4. Síntesis de BDNF\n(Déficit neurotrófico y retracción de espinas)",
        ]
        scores = [25, 22, 20, 18]
        colors = ["#EF4444", "#EF4444", "#F59E0B", "#EF4444"]
        subtitle = "Estado Basal Sin Tratamiento: predominio de recaptación y caída de señalización neurotrófica."
    elif weeks == 2 and interv["onset_speed"] == "standard":
        stages = [
            f"1. Diana Molecular ({stype})\n(Ocupación aguda >80% en hendidura)",
            "2. Autorreceptores 5-HT1A\n(Aún activos: frenan descarga neuronal)",
            "3. Señalización AMPc -> CREB\n(Activación intracelular inicial en curso)",
            "4. Sinaptogénesis BDNF\n(Aún incipiente: explica el retardo clínico)",
        ]
        scores = [88, 35, 30, 24]
        colors = ["#38BDF8", "#F59E0B", "#F59E0B", "#64748B"]
        subtitle = "Semana 2 (Fase de Adaptación Receptora): ocupación inmediata, pero neuroplasticidad retardada."
    elif weeks == 2 and interv["onset_speed"] == "ultra_fast":
        stages = [
            "1. Antagonismo NMDA GABAérgico\n(Desinhibición de interneuronas corticales)",
            "2. Ráfaga Glutamatérgica AMPA\n(Despolarización y entrada de Ca2+ L-VDCC)",
            "3. Liberación Rápida de BDNF\n(Activación directa de vía TrkB / mTORC1)",
            "4. Sinaptogénesis Dendrítica\n(Nuevas espinas sinápticas en 24-72 horas)",
        ]
        scores = [95, 90, 84, 76]
        colors = ["#38BDF8", "#38BDF8", "#10B981", "#10B981"]
        subtitle = "Semana 2 (Vía Glutamatérgica Rápida): sinaptogénesis acelerada independiente de monoaminas."
    else:
        stages = [
            f"1. Diana Molecular ({stype})\n(Modulación sostenida de neurotransmisión)",
            "2. Adaptación Receptora\n(Autorreceptores desensibilizados / acoplamiento)",
            "3. Cascada Intracelular\n(AMPc -> PKA -> CREB / GSK-3beta / mTOR)",
            "4. Neuroplasticidad Consolidada\n(BDNF -> TrkB y remodelación sináptica)",
        ]
        val_main = 94 if weeks >= 12 else 78
        scores = [96, val_main, val_main - 4, val_main - 6]
        colors = ["#38BDF8", "#10B981", "#10B981", "#10B981"]
        subtitle = f"Semana {weeks}: traducción de la acción molecular en remodelación estructural de redes."

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=stages[::-1],
            orientation="h",
            marker=dict(color=colors[::-1], line=dict(color="#E2E8F0", width=1)),
            text=[f"{s}%" for s in scores[::-1]],
            textposition="inside",
            textfont=dict(color="#FFFFFF", size=12, family="Arial"),
            hovertemplate="<b>%{y}</b><br>Activación de etapa: <b>%{x}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"Puente Sináptico: De la Molécula al Circuito — {subtitle}", font=dict(size=12.5)),
        xaxis=dict(title="Grado de activación de la cascada (%)", range=[0, 108], gridcolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B"),
        paper_bgcolor="#090D16",
        plot_bgcolor="#111827",
        font=dict(color="#E2E8F0"),
        margin=dict(l=265, r=20, t=48, b=40),
        height=275,
    )
    return fig


# ==============================================================================
# 7. GENERACIÓN DE INFORME CIENTÍFICO Y PÓSTER DE CONGRESO (PDF A3 APAISADO)
# ==============================================================================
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
        self.set_fill_color(9, 13, 22)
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
                f"Documento academico y docente. No reemplaza la evaluacion medica individual. | Pagina {self.page_no()}"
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
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    dyn_exp = build_dynamic_neuro_explanation(phenotype_key, intervention_key, weeks, sim_state)

    pdf = CongressReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(14, 28, 14)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 6.5, _clean_latin1(dyn_exp["headline"]))

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    fecha_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    pdf.cell(0, 5, _clean_latin1(f"Fecha de emision: {fecha_str} | Clasificacion: {pheno['code']}"), 0, 1)
    pdf.ln(3)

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
    pdf.cell(0, 5, _clean_latin1(f"3. Nivel de Evidencia: {interv['line_badge']} | Semana {weeks}"), 0, 1)
    y_end = pdf.get_y() + 3
    pdf.rect(14, y_start, 182, y_end - y_start, "D")
    pdf.set_y(y_end + 4)

    _section_title(pdf, "1. Interpretacion Neurobiologica del Estado Actual")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.2, _clean_latin1(dyn_exp["what_happens"]))
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9.2)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(0, 5, _clean_latin1(pheno["analogy"]))
    pdf.ln(3)

    _section_title(pdf, "2. Farmacodinamia Molecular (Stahl), Manejo Clinico (Jufe) y Seguridad")
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 5, _clean_latin1(f"Dianas moleculares: {interv['targets']}"))
    pdf.ln(1.5)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Cascada intracelular y neuroplasticidad: {interv['stahl_mechanism']}"))
    pdf.ln(1.5)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Criterios clinicos de indicacion: {interv['jufe_clinical']}"))
    pdf.ln(1.5)
    pdf.multi_cell(0, 5.2, _clean_latin1(f"Efectos adversos y seguridad CYP450: {interv['adverse_profile']} {interv['safety_cyp']}"))
    pdf.ln(3)

    _section_title(pdf, "3. Biomarcadores Neurobiologicos e Impacto Integral en el Paciente")
    biomarkers_explained = [
        (
            "Severidad Clinica (Escala MADRS, 0 a 60 pts)",
            f"{baseline_state['madrs']} -> {sim_state['madrs']} pts",
            "Evalua tristeza, anhedonia, sueno y concentracion. <=10: remision; 11-19: leve; 20-34: moderada; >=35: grave.",
        ),
        (
            "Factor Neurotrofico BDNF / TrkB (100% = eutimia)",
            f"{baseline_state['bdnf_pct']}% -> {sim_state['bdnf_pct']}%",
            "Proteina esencial para la formacion de espinas dendriticas y reparacion sinaptica.",
        ),
        (
            "Actividad del Eje del Estres (Cortisol HHA, 1.00x = normal)",
            f"{baseline_state['cortisol_index']}x -> {sim_state['cortisol_index']}x",
            "Mide la hipercortisolemia cronica que dana el trofismo hipocampal.",
        ),
        (
            "Volumen Hipocampal Relativo (Consorcio ENIGMA-MDD)",
            f"{baseline_state['hippocampal_vol_pct']}% -> {sim_state['hippocampal_vol_pct']}%",
            "Porcentaje respecto al volumen esperado en controles sanos. Su recuperacion requiere tratamiento sostenido.",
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
    spheres = [
        f"Esfera Cognitiva (atencion, memoria, funciones ejecutivas): {baseline_state['cognition']}% -> {sim_state['cognition']}%",
        f"Esfera Afectiva y Motivacional (animo, energia, disfrute anticipatorio): {baseline_state['affective']}% -> {sim_state['affective']}%",
        f"Esfera Somatica y Cronobiologica (sueno profundo, fatiga, inflamacion): {baseline_state['somatic_sleep']}% -> {sim_state['somatic_sleep']}%",
        f"Esfera Vincular y Socio-ocupacional (relaciones y desempeno laboral): {baseline_state['social_work']}% -> {sim_state['social_work']}%",
    ]
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    for sp in spheres:
        pdf.cell(0, 5, _clean_latin1(f"  - {sp}"), 0, 1)
    pdf.ln(3)

    _section_title(pdf, "4. Evolucion por Estructura Cerebral (Z-score respecto a controles sanos)")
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


def generate_congress_poster_pdf() -> bytes:
    """
    Genera un PÓSTER CIENTÍFICO DE CONGRESO en formato A3 Apaisado (420 x 297 mm) de diseño editorial
    de alto impacto, sintetizando la arquitectura de circuitos del TDM Recurrente vs. Distimia y la
    matriz comparativa de decisión terapéutica (1ª, 2ª y 3ª Línea) con autoría original.
    """
    pdf = FPDF(orientation="L", unit="mm", format="A3")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    # Fondo institucional superior (Banner de Congreso)
    pdf.set_fill_color(9, 13, 22)
    pdf.rect(0, 0, 420, 34, "F")
    pdf.set_fill_color(56, 189, 248)
    pdf.rect(0, 34, 420, 2.2, "F")

    pdf.set_xy(14, 6)
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(248, 250, 252)
    pdf.cell(
        0,
        8,
        _clean_latin1("NEUROBIOLOGIA DE REDES Y PSICOFARMACOLOGIA DE PRECISION EN TDM RECURRENTE Y DISTIMIA"),
        0,
        1,
    )
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(
        0,
        6,
        _clean_latin1(
            "Del receptor sinaptico a la conectomica funcional (MNI152): guia comparativa basada en Stahl, Jufe, ENIGMA-MDD, STAR*D y CANMAT"
        ),
        0,
        1,
    )
    pdf.set_x(14)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(226, 232, 240)
    pdf.cell(0, 6, _clean_latin1("Autor: Dr. Franco Nicolas Ponce Labella — Medico Residente de Psiquiatria"), 0, 1)

    # Columna Izquierda (x=12, w=122): Fisiopatología Comparada TDM Recurrente vs Distimia
    col1_x, col1_w = 12, 122
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(col1_x, 40, col1_w, 236, "DF")

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(col1_x, 40, col1_w, 10, "F")
    pdf.set_xy(col1_x + 4, 42)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(0, 6, _clean_latin1("1. ARQUITECTURA NEUROBIOLOGICA COMPARADA"), 0, 1)

    blocks_col1 = [
        (
            "A. TDM Recurrente (Episodio Agudo — CIE-11: 6A71)",
            [
                "Hiperactividad limbica aguda: Amigdala (Z = +2.10) y Corteza Cingulada Subgenual BA25 (Z = +2.20) sostienen dolor psiquico y alarma.",
                "Desconexion ejecutiva Top-Down: Hipometabolismo marcado en dlPFC (Z = -1.85) con perdida de freno cortical.",
                "Hiperacoplamiento DMN (PCC <-> sgACC): Rumiacion autorreferencial rigida.",
                "Neuroprogresion (ENIGMA-MDD): Reduccion del volumen hipocampal (~8-10% en recurrentes) por hipercortisolemia y caida de BDNF.",
            ],
        ),
        (
            "B. Trastorno Depresivo Persistente / Distimia (6A72)",
            [
                "Hipofuncion fronto-estriatal cronica (>=2 anos): Deficit dopaminergico en Nucleo Accumbens (Z = -1.95) -> anhedonia anticipatoria y abulia.",
                "Reactividad amigdalar moderada (Z = +1.10), pero rigidez sostenida entre Red de Saliencia y Control Ejecutivo.",
                "Doble Depresion: Superposicion de episodio mayor sobre base distimica; exige tratar ambos componentes hasta remision plena.",
            ],
        ),
        (
            "C. Convencion de Lectura Neurofuncional (Z-score)",
            [
                "Ambar / Carmesi (Z > +0.50): Hiperactividad relativa respecto a controles sanos (0.00).",
                "Azul Cian (Z < -0.50): Hipoactividad / deficit metabolico relativo.",
                "Verde Esmeralda (-0.50 <= Z <= +0.50): Equilibrio fisiologico (eutimia).",
            ],
        ),
        (
            "D. Regla de Mantenimiento (CANMAT / Jufe)",
            [
                "1er episodio: 6-12 meses post-remision | 2do episodio: >=2 anos | >=3 episodios, doble depresion o distimia: prolongado / indefinido.",
            ],
        ),
    ]

    curr_y = 53
    for b_title, b_items in blocks_col1:
        pdf.set_xy(col1_x + 4, curr_y)
        pdf.set_font("Helvetica", "B", 9.2)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col1_w - 8, 5, _clean_latin1(b_title), 0, 1)
        curr_y = pdf.get_y() + 1
        pdf.set_font("Helvetica", "", 8.2)
        pdf.set_text_color(51, 65, 85)
        for it in b_items:
            pdf.set_xy(col1_x + 5, curr_y)
            pdf.multi_cell(col1_w - 10, 4.1, _clean_latin1(f"- {it}"))
            curr_y = pdf.get_y() + 1.2
        curr_y += 2.5

    # Columna Central + Derecha (x=138, w=270): Matriz Comparativa de los 9 Tratamientos
    col2_x, col2_w = 138, 270
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(col2_x, 40, col2_w, 236, "DF")

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(col2_x, 40, col2_w, 10, "F")
    pdf.set_xy(col2_x + 4, 42)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(0, 6, _clean_latin1("2. MATRIZ DE DECISION PSICOFARMACOLOGICA Y NEUROMODULACION (1ª, 2ª Y 3ª LINEA)"), 0, 1)

    # Encabezados de tabla del póster
    t_y = 52
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 8.2)
    w_cols = [58, 56, 68, 88]
    headers = ["Farmaco / Estrategia", "Dianas Moleculares", "Circuito Cerebral Modificado", "Cuando Elegirlo (Criterio Clinico)"]
    cx = col2_x + 3
    for h_txt, w_c in zip(headers, w_cols):
        pdf.set_xy(cx, t_y)
        pdf.cell(w_c, 6.5, _clean_latin1(h_txt), 1, 0, "L", True)
        cx += w_c

    row_y = t_y + 6.5
    row_h = 23.2
    for idx, (ikey, idata) in enumerate(INTERVENTIONS.items()):
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 252) if fill else pdf.set_fill_color(255, 255, 255)
        cx = col2_x + 3
        pdf.rect(cx, row_y, sum(w_cols), row_h, "DF")

        # Col 1: Nombre
        pdf.set_xy(cx + 1.5, row_y + 1.5)
        pdf.set_font("Helvetica", "B", 7.8)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(w_cols[0] - 3, 3.8, _clean_latin1(idata["name"]))

        # Col 2: Dianas
        pdf.set_xy(cx + w_cols[0] + 1.5, row_y + 1.5)
        pdf.set_font("Helvetica", "", 7.4)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(w_cols[1] - 3, 3.6, _clean_latin1(idata["targets"][:145]))

        # Col 3: Circuito
        pdf.set_xy(cx + w_cols[0] + w_cols[1] + 1.5, row_y + 1.5)
        pdf.set_font("Helvetica", "", 7.4)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(w_cols[2] - 3, 3.6, _clean_latin1(idata["primary_focus"]))

        # Col 4: Cuándo elegirlo
        pdf.set_xy(cx + w_cols[0] + w_cols[1] + w_cols[2] + 1.5, row_y + 1.5)
        pdf.set_font("Helvetica", "B", 7.4)
        pdf.set_text_color(2, 132, 199)
        pdf.multi_cell(w_cols[3] - 3, 3.6, _clean_latin1(idata["when_to_choose"]))

        row_y += row_h

    # Pie de página del póster con referencias y descargo legal
    pdf.set_xy(12, 279)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        5,
        _clean_latin1(
            "Referencias: Stahl SM (5a ed., 2021); Jufe GS (4a ed.); Schmaal et al. (ENIGMA-MDD, Mol Psychiatry 2016); Rush et al. (STAR*D, Am J Psychiatry 2006); Lam et al. (CANMAT 2023). | Material docente: no reemplaza el criterio medico individual."
        ),
        0,
        0,
        "L",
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
            f"En el estado basal sin tratamiento del {pheno['label']}, observamos una asimetría funcional clara: "
            f"la amígdala y la corteza cingulada subgenual presentan hiperactividad relativa sosteniendo el dolor psíquico "
            f"y la rumiación, mientras que la corteza prefrontal dorsolateral y el núcleo accumbens muestran "
            f"hipoactividad relativa, explicando la dificultad ejecutiva y la falta de energía motivacional."
        )
    elif weeks == 2:
        if interv["onset_speed"] == "ultra_fast":
            return (
                f"En la segunda semana con {interv['short_name']}, el bloqueo NMDA desinhibe glutamato y activa "
                f"receptores AMPA y vía mTOR, logrando una reducción temprana de la actividad subgenual a {z['sgACC']:+.2f} "
                f"y reactivando la corteza prefrontal."
            )
        return (
            f"En la segunda semana con {interv['short_name']}, ya existe ocupación de la diana molecular en la hendidura "
            f"sináptica, pero los cambios en la resonancia son todavía incipientes porque los autorreceptores "
            f"somatodendríticos 5-HT1A aún están desensibilizándose antes de activar la síntesis de BDNF."
        )
    elif weeks in [6, 12]:
        return (
            f"En la semana {weeks} con {interv['short_name']}, la neuroplasticidad alcanza un correlato funcional objetivo. "
            f"{interv['primary_focus']} La corteza prefrontal se desplaza a {z['dlPFC_L']:+.2f}, la corteza subgenual "
            f"desciende a {z['sgACC']:+.2f} y la escala MADRS baja a {sim_state['madrs']} puntos."
        )
    else:
        return (
            f"Al alcanzar las 52 semanas de mantenimiento con {interv['short_name']}, se consolida la neuroprotección "
            f"a largo plazo: el eje del cortisol se estabiliza en {sim_state['cortisol_index']}, el volumen hipocampal "
            f"se recupera hacia el {sim_state['hippocampal_vol_pct']} por ciento y se interrumpe la progresión recurrente."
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


# ==============================================================================
# 8. INTERFAZ PRINCIPAL STREAMLIT (NIVEL CLASE MAGISTRAL DE CONGRESO)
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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #090D16; color: #F1F5F9; }
    .congress-header {
        background: linear-gradient(135deg, #0F172A 0%, #172033 100%);
        border: 1px solid #263248;
        border-left: 5px solid #38BDF8;
        border-radius: 12px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.25rem;
    }
    .congress-title { font-size: 1.55rem; font-weight: 700; color: #F8FAFC; margin: 0 0 0.35rem 0; line-height: 1.25; }
    .congress-subtitle { font-size: 0.94rem; color: #CBD5E1; margin: 0; line-height: 1.45; }
    .author-badge {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 6px;
        padding: 0.3rem 0.75rem;
        font-size: 0.84rem;
        font-weight: 600;
        margin-top: 0.7rem;
    }
    .clinical-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.95rem;
        line-height: 1.58;
    }
    .visual-guide-box {
        background-color: rgba(56, 189, 248, 0.08);
        border-left: 4px solid #38BDF8;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #E0F2FE;
        font-size: 0.92rem;
        margin-top: 0.75rem;
        line-height: 1.52;
    }
    .analogy-box {
        background-color: rgba(245, 158, 11, 0.08);
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #FDE68A;
        font-size: 0.92rem;
        margin-top: 0.75rem;
        line-height: 1.52;
    }
    .safety-box {
        background-color: rgba(239, 68, 68, 0.08);
        border-left: 4px solid #EF4444;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #FECACA;
        font-size: 0.9rem;
        margin-top: 0.75rem;
        line-height: 1.5;
    }
    .legal-disclaimer {
        background-color: rgba(239, 68, 68, 0.07);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        color: #FECACA;
        font-size: 0.83rem;
        margin-top: 1.6rem;
        line-height: 1.5;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .pedagogic-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 0.5rem;
        margin-bottom: 1.1rem;
        font-size: 0.89rem;
    }
    .pedagogic-table th {
        background-color: #1E293B;
        color: #38BDF8;
        text-align: left;
        padding: 0.72rem 0.85rem;
        border: 1px solid #334155;
    }
    .pedagogic-table td {
        background-color: #111827;
        color: #E2E8F0;
        padding: 0.72rem 0.85rem;
        border: 1px solid #1E293B;
        vertical-align: top;
        line-height: 1.48;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="congress-header">
        <div class="congress-title">Gemelo Digital Neurobiológico y Psicofarmacológico: TDM Recurrente y Distimia</div>
        <div class="congress-subtitle">
            Simulador interactivo de neuroimagen funcional (MNI152), cascada sináptica (Stahl), algoritmos escalonados
            de 1ª, 2ª y 3ª línea (CANMAT / Jufe), seguridad clínica e impacto integral en el paciente.
        </div>
        <div class="author-badge">Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Panel de Control Clínico")

    phenotype_key = st.selectbox(
        "1. Cuadro Clínico Basal",
        options=list(PHENOTYPES.keys()),
        format_func=lambda k: PHENOTYPES[k]["label"],
    )

    intervention_key = st.selectbox(
        "2. Estrategia Terapéutica (1ª a 3ª Línea)",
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
        "Plano de Resonancia Comparativa",
        options=[
            "Axial (Z = -10 mm — Límbico/sgACC)",
            "Sagital (X = -24 mm — Frontolímbico)",
            "Coronal (Y = +24 mm — Prefrontal/Accumbens)",
        ],
    )
    show_tracts = st.checkbox("Mostrar tractos de conectividad", value=True)
    show_labels = st.checkbox("Mostrar etiquetas anatómicas clave", value=True)

    st.markdown("---")
    st.caption(
        "Fuentes núcleo: Stahl's Essential Psychopharmacology (5ª ed.), Jufe Psicofarmacología Práctica (4ª ed.), "
        "Consorcio ENIGMA-MDD, STAR*D y Guías CANMAT 2023/2024."
    )

sim_state = simulate_brain_state(phenotype_key, intervention_key, weeks)
baseline_state = simulate_brain_state(phenotype_key, intervention_key, 0)
dyn_explanation = build_dynamic_neuro_explanation(phenotype_key, intervention_key, weeks, sim_state)
pheno_data = PHENOTYPES[phenotype_key]
interv_data = INTERVENTIONS[intervention_key]

# Barra superior de biomarcadores con interpretación explícita
m1, m2, m3, m4 = st.columns(4)
with m1:
    delta_madrs = round(sim_state["madrs"] - baseline_state["madrs"], 1)
    st.metric(
        label="Severidad Clínica (Escala MADRS)",
        value=f"{sim_state['madrs']} / 60 pts",
        delta=f"{delta_madrs:+.1f} pts vs basal (<=10 remisión)" if weeks > 0 else "Basal sin tratamiento",
        delta_color="inverse",
    )
    st.caption("Escala de 0-60 pts: <=10 remisión | 11-19 leve | 20-34 moderada | >=35 grave.")
with m2:
    delta_bdnf = round(sim_state["bdnf_pct"] - baseline_state["bdnf_pct"], 1)
    st.metric(
        label="Neuroplasticidad (BDNF / TrkB)",
        value=f"{sim_state['bdnf_pct']}%",
        delta=f"{delta_bdnf:+.1f}% vs basal (100% eutimia)" if weeks > 0 else "Déficit neurotrófico basal",
    )
    st.caption("Factor neurotrófico que impulsa la sinaptogénesis y reparación dendrítica.")
with m3:
    delta_cort = round(sim_state["cortisol_index"] - baseline_state["cortisol_index"], 2)
    st.metric(
        label="Eje del Estrés (Cortisol HHA)",
        value=f"{sim_state['cortisol_index']}x",
        delta=f"{delta_cort:+.2f}x vs basal (1.00x normal)" if weeks > 0 else "Hipercortisolemia activa",
        delta_color="inverse",
    )
    st.caption("Actividad del eje Hipotálamo-Hipófisis-Adrenal. 1.00x indica equilibrio.")
with m4:
    delta_hipp = round(sim_state["hippocampal_vol_pct"] - baseline_state["hippocampal_vol_pct"], 1)
    st.metric(
        label="Trofismo Hipocampal (ENIGMA)",
        value=f"{sim_state['hippocampal_vol_pct']}%",
        delta=f"{delta_hipp:+.1f}% recuperación estructural" if weeks > 0 else "Reducción por episodios previos",
    )
    st.caption("Volumen hipocampal relativo respecto a controles sanos (100%).")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Neuroimagen 3D y Comparador T1",
    "2. Algoritmo 1ª-3ª Línea y Sinapsis",
    "3. Trayectoria 24m, Sueño y Seguridad",
    "4. Ateneo Clínico y Psicoeducación",
    "5. Póster Científico e Informe PDF",
])

# ------------------------------------------------------------------------------
# PESTAÑA 1: CEREBRO 3D + COMPARADOR SPLIT-SCREEN + DUMBBELL PLOT + VOZ NATURAL
# ------------------------------------------------------------------------------
with tab1:
    col_3d, col_right = st.columns([1.15, 1.15])

    with col_3d:
        st.subheader("Modelo Cortico-Límbico 3D (Espacio MNI152)")
        fig_3d = build_3d_brain_figure(
            z_scores=sim_state["z_scores"],
            connectivity=sim_state["connectivity"],
            show_tracts=show_tracts,
            show_labels=show_labels,
            view_preset=view_preset,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col_right:
        st.subheader("Comparador Resonancia T1 + fMRI: Antes vs. Después")
        fig_split = build_split_mri_comparison(
            baseline_z=baseline_state["z_scores"],
            current_z=sim_state["z_scores"],
            weeks=weeks,
            plane=slice_plane,
        )
        st.plotly_chart(fig_split, use_container_width=True)

        st.markdown("#### Locución Clínica Explicativa (Modo Ateneo / Congreso)")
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

    fig_dumb = build_regional_dumbbell_chart(
        baseline_z=baseline_state["z_scores"],
        current_z=sim_state["z_scores"],
        weeks=weeks,
        interv_short=interv_data["short_name"],
    )
    st.plotly_chart(fig_dumb, use_container_width=True)

    st.markdown(
        """
        <div class="clinical-card">
            <strong style="color:#38BDF8;">Convención Neurocientífica de Colores y Z-scores (¿Qué representa cada valor?):</strong><br>
            El <strong>Z-score</strong> expresa cuántas desviaciones estándar se aleja la actividad metabólica de una región respecto al promedio de personas sanas (<strong>0.00</strong>):<br>
            • <span style="color:#EF4444;font-weight:700;">Ámbar / Carmesí (Z > +0.50):</span> <strong>Hiperactividad / Hipermetabolismo relativo</strong>. En estructuras límbicas y de la Red por Defecto (sgACC, Amígdala, PCC) refleja sobrecarga de dolor psíquico, alarma emocional y rumiación.<br>
            • <span style="color:#38BDF8;font-weight:700;">Azul Cian (Z < -0.50):</span> <strong>Hipoactividad / Hipometabolismo relativo</strong>. En corteza prefrontal (dlPFC) y núcleo accumbens (NAcc) traduce déficit ejecutivo, apatía y anhedonia anticipatoria.<br>
            • <span style="color:#10B981;font-weight:700;">Verde Esmeralda (-0.50 <= Z <= +0.50):</span> <strong>Rango de equilibrio fisiológico (eutimia)</strong>. Cuando un tratamiento normaliza una región hacia este intervalo, su marcador y el área circundante en la resonancia se tiñen de verde esmeralda.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="clinical-card">
            <strong style="font-size:1.08rem;color:#F8FAFC;">{dyn_explanation['headline']}</strong><br><br>
            {dyn_explanation['what_happens']}
            <div class="visual-guide-box"><strong>Interpretación visual en este paso:</strong> {dyn_explanation['visual_guide']}</div>
            <div class="analogy-box">{dyn_explanation['analogy']}</div>
            <div style="margin-top:0.75rem;font-size:0.84rem;color:#94A3B8;">
                <strong>{dyn_explanation['references']}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# PESTAÑA 2: ALGORITMO 1ª-3ª LÍNEA, PUENTE SINÁPTICO Y SÍNTOMAS RESIDUALES
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Análisis Psicofarmacológico y Neurobiológico: {interv_data['name']}")

    fig_syn = build_synaptic_cascade_figure(intervention_key, weeks)
    st.plotly_chart(fig_syn, use_container_width=True)

    st.markdown(
        f"""
        <div class="clinical-card">
            <span style="color:#38BDF8;font-weight:700;font-size:1rem;">{interv_data['line_badge']}</span><br>
            <span style="color:#10B981;font-weight:600;">Foco neurobiológico principal: {interv_data['primary_focus']}</span><br><br>
            <strong>1. Cuándo elegir esta estrategia:</strong> {interv_data['when_to_choose']}<br><br>
            <strong>2. Dianas Moleculares y Ocupación Receptora:</strong><br>
            {interv_data['targets']}<br><br>
            <strong>3. Cascada Intracelular y Neuroplasticidad (Stahl):</strong><br>
            {interv_data['stahl_mechanism']}<br><br>
            <strong>4. Criterios Clínicos, Titulación y Seguridad (Jufe / CANMAT):</strong><br>
            {interv_data['jufe_clinical']}<br><br>
            <strong>5. Efectos Adversos y Perfil de Interacciones CYP450:</strong><br>
            {interv_data['adverse_profile']} <em>{interv_data['safety_cyp']}</em><br><br>
            <span style="font-size:0.85rem;color:#94A3B8;"><strong>Referencia bibliográfica:</strong> {interv_data['references']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.success(f"Perla Clínica Diferencial: {interv_data['clinical_pearls']}")

    st.markdown("#### Asistente Clínico: ¿Qué conducta tomar ante síntomas residuales? (STAR*D / CANMAT / Jufe)")
    selected_residual = st.selectbox(
        "Seleccione un escenario de respuesta incompleta tras 6-8 semanas de tratamiento:",
        options=list(RESIDUAL_SCENARIOS.keys()),
    )
    res_info = RESIDUAL_SCENARIOS[selected_residual]
    st.markdown(
        f"""
        <div class="clinical-card">
            <strong>Sustrato neurobiológico subyacente:</strong> {res_info['neuro_cause']}<br><br>
            <strong>Conducta terapéutica recomendada:</strong> <span style="color:#10B981;font-weight:600;">{res_info['recommended_action']}</span><br><br>
            <span style="font-size:0.84rem;color:#94A3B8;"><strong>Respaldo empírico:</strong> {res_info['evidence']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f"#### Impacto Detallado por Estructura Cerebral en Semana {weeks} ({interv_data['short_name']})")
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

    st.markdown(
        f"""
        <table class="pedagogic-table">
            <thead>
                <tr>
                    <th style="width:24%;">Estructura Cerebral</th>
                    <th style="width:42%;">Función Fisiológica y Traducción Clínica</th>
                    <th style="width:14%;">Actividad (Z)</th>
                    <th style="width:20%;">Evolución con {interv_data['short_name']}</th>
                </tr>
            </thead>
            <tbody>{''.join(rows_html)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Matriz Comparativa por Líneas de Evidencia (1ª, 2ª y 3ª Línea)")
    comp_rows_html = []
    for ikey, idata in INTERVENTIONS.items():
        comp_rows_html.append(
            f"<tr>"
            f"<td><strong>{idata['name']}</strong><br><span style='color:#38BDF8;font-size:0.81rem;'>{idata['line_badge']}</span></td>"
            f"<td>{idata['primary_focus']}</td>"
            f"<td><strong>Cuándo elegirlo:</strong> {idata['when_to_choose']}<br><span style='color:#94A3B8;font-size:0.8rem;'>Ref: {idata['references']}</span></td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <table class="pedagogic-table">
            <thead>
                <tr>
                    <th style="width:28%;">Estrategia y Nivel de Línea</th>
                    <th style="width:32%;">Circuito Objetivo Principal</th>
                    <th style="width:40%;">Indicación Clínica y Referencia</th>
                </tr>
            </thead>
            <tbody>{''.join(comp_rows_html)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# PESTAÑA 3: NEUROPROGRESIÓN 24M (DINÁMICA POR FÁRMACO), SUEÑO Y SEGURIDAD
# ------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Trayectoria Longitudinal a 24 Meses — {interv_data['short_name']}")
    st.markdown(
        f"Comparación de la evolución a 24 meses en **{pheno_data['label']}** contrastando: "
        f"1) la suspensión precoz al mes 2 (fenómeno de *kindling* y recaída), "
        f"2) la trayectoria proyectada con **{interv_data['short_name']}** mantenida de forma continua, y "
        f"3) el estándar de referencia combinado (fármaco + psicoterapia estructurada)."
    )

    df_traj = get_longitudinal_trajectories(phenotype_key, intervention_key)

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
                y=df_traj["MADRS_Estrategia_Seleccionada"],
                name=f"Estrategia Elegida ({interv_data['short_name']})",
                line=dict(color="#38BDF8", width=3.5),
            )
        )
        fig_madrs.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["MADRS_Estandar_Combinado"],
                name="Referencia: Combinada (Fármaco + TCC/CBASP)",
                line=dict(color="#10B981", width=2.5, dash="dot"),
            )
        )
        fig_madrs.add_hline(y=10, line_dash="dot", line_color="#94A3B8", annotation_text="Umbral Remisión (<= 10)")
        fig_madrs.update_layout(
            title=dict(text="Evolución Sintomática (Escala MADRS a 24 Meses)", y=0.96),
            xaxis_title="Meses de seguimiento clínico",
            yaxis_title="Severidad MADRS (0-60)",
            paper_bgcolor="#090D16",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(t=85, b=55, l=50, r=20),
            height=420,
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
                y=df_traj["Vol_Hipocampo_Seleccionada"],
                name=f"Trofismo con {interv_data['short_name']}",
                line=dict(color="#38BDF8", width=3.5),
            )
        )
        fig_hipp.add_trace(
            go.Scatter(
                x=df_traj["Mes"],
                y=df_traj["Vol_Hipocampo_Combinada"],
                name="Referencia: Combinada + Mantenimiento",
                line=dict(color="#10B981", width=2.5, dash="dot"),
            )
        )
        fig_hipp.update_layout(
            title=dict(text="Trofismo Hipocampal Relativo (% respecto a controles)", y=0.96),
            xaxis_title="Meses de seguimiento clínico",
            yaxis_title="Volumen Hipocampal (%)",
            paper_bgcolor="#090D16",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(t=85, b=55, l=50, r=20),
            height=420,
        )
        st.plotly_chart(fig_hipp, use_container_width=True)

    st.markdown("#### Impacto Integral en la Persona (0% = deterioro severo | 100% = funcionalidad eutímica plena)")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Esfera Cognitiva", f"{sim_state['cognition']}%", f"{sim_state['cognition'] - baseline_state['cognition']:+.1f}% vs basal")
        st.caption("Velocidad de procesamiento, memoria episódica hipocampal y control ejecutivo.")
    with d2:
        st.metric("Esfera Afectiva-Motivacional", f"{sim_state['affective']}%", f"{sim_state['affective'] - baseline_state['affective']:+.1f}% vs basal")
        st.caption("Atenuación de alarma amigdalar y recuperación del deseo anticipatorio (NAcc).")
    with d3:
        st.metric("Arquitectura del Sueño", f"{sim_state['sleep_architecture']}%", f"{sim_state['sleep_architecture'] - baseline_state['sleep_architecture']:+.1f}% vs basal")
        st.caption("Normalización de latencia REM, sueño profundo reparador y ritmos circadianos.")
    with d4:
        st.metric("Esfera Vincular y Laboral", f"{sim_state['social_work']}%", f"{sim_state['social_work'] - baseline_state['social_work']:+.1f}% vs basal")
        st.caption("Mentalización interpersonal, tolerancia al estrés y reinserción socio-ocupacional.")

    c_inm, c_bip = st.columns(2)
    with c_inm:
        st.markdown(
            f"""
            <div class="clinical-card">
                <strong style="color:#38BDF8;">Eje Inmunometabólico y Cronobiológico (Cuerpo-Cerebro):</strong><br><br>
                • <strong>Índice Inflamatorio de Bajo Grado (IL-6 / TNF-alfa / PCR):</strong> Pasa de <strong>{baseline_state['inflammation_index']}x</strong> en estado basal a <strong>{sim_state['inflammation_index']}x</strong> en Semana {weeks} (1.00x = equilibrio). La inflamación crónica desvía el triptófano hacia quinureninas neurotóxicas y reduce la síntesis de dopamina estriatal (Miller & Raison, <em>Nat Rev Immunol</em>).<br>
                • <strong>Coadyuvantes No Farmacológicos con Nivel 1 de Evidencia:</strong> El ejercicio aeróbico regular (150 min/sem) eleva BDNF periférico y central; la cronoterapia (exposición a luz matinal y horarios regulares de vigilia) sincroniza el núcleo supraquiasmático.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_bip:
        st.markdown(
            """
            <div class="clinical-card">
                <strong style="color:#F59E0B;">Seguridad Clínica Crítica: Descarte de Bipolaridad Oculta (Stahl / Jufe):</strong><br><br>
                Antes de iniciar antidepresivos en TDM recurrente o distimia de inicio temprano (<25 años), pesquisar activamente:<br>
                • Episodios previos de disminución de necesidad de sueño con alta energía (hipomanía).<br>
                • Antecedentes familiares de Trastorno Bipolar en primer grado.<br>
                • Depresiones atípicas recurrentes con hipersomnia, hiperfagia o viraje previo con antidepresivos.<br>
                <div class="safety-box"><strong>Alerta terapéutica:</strong> En depresión bipolar, los antidepresivos en monoterapia pueden inducir viraje maníaco o ciclado rápido; se priorizan estabilizadores/antipsicóticos aprobados (quetiapina, lurasidona, litio, lamotrigina).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------------------------
# PESTAÑA 4: ATENEO INTERDISCIPLINARIO Y GUÍA DE PSICOEDUCACIÓN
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
        f"Ejercicio sugerido en el simulador: En el panel lateral izquierdo, seleccione "
        f"**'{PHENOTYPES[case_info['phenotype']]['label']}'**, elija "
        f"**'{INTERVENTIONS[case_info['recommended_intervention']]['name']}'** y observe la evolución desde Semana 0 hasta Semana 52."
    )

    st.markdown("---")
    st.subheader("Guía Práctica de Psicoeducación para el Paciente y su Familia (Adherencia Terapéutica)")
    st.markdown(
        """
        <div class="clinical-card">
            <strong>4 Mensajes Clave en Consultorio para Evitar el Abandono Precoz (Jufe / CANMAT):</strong><br><br>
            1. <strong>Explicar el desfase temporal (Semanas 1 a 4):</strong> Los efectos adversos leves (náuseas, inquietud, sequedad bucal) aparecen los primeros días porque el fármaco ya ocupa los receptores, pero la reparación sináptica (BDNF) tarda entre 3 y 6 semanas en traducirse en alivio sostenido.<br>
            2. <strong>Diferenciar respuesta de remisión:</strong> Sentirse "un poco mejor" al mes no significa haber terminado el tratamiento. El objetivo es la <em>remisión funcional completa</em> (recuperar sueño, concentración, energía y disfrute).<br>
            3. <strong>Regla de duración del mantenimiento según recurrencia (CANMAT / Jufe):</strong><br>
               • <em>Primer episodio depresivo:</em> mantener el tratamiento al menos <strong>6 a 12 meses</strong> tras alcanzar remisión.<br>
               • <em>Segundo episodio o factores de riesgo:</em> mantener al menos <strong>2 años</strong>.<br>
               • <em>Tres o más episodios, doble depresión o distimia crónica de inicio temprano:</em> mantenimiento <strong>prolongado o indefinido</strong>.<br>
            4. <strong>Nunca suspender de forma brusca:</strong> La interrupción abrupta (especialmente con paroxetina o venlafaxina) provoca síndrome de discontinuación (mareos, parestesias, irritabilidad) y multiplica el riesgo de recaída temprana.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------
# PESTAÑA 5: PÓSTER CIENTÍFICO DE CONGRESO E INFORME CLÍNICO PDF
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Material Científico Descargable para Congreso y Docencia")

    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.markdown(
            """
            <div class="clinical-card">
                <strong style="color:#38BDF8;font-size:1.05rem;">1. Póster Científico de Congreso (Formato A3 Apaisado — PDF)</strong><br><br>
                Póster académico original diseñado para proyección o impresión en congreso, que sintetiza:<br>
                • Arquitectura neurobiológica comparada entre <strong>TDM Recurrente</strong>, <strong>Distimia</strong> y <strong>Doble Depresión</strong>.<br>
                • Matriz comparativa completa de las <strong>9 estrategias terapéuticas (1ª, 2ª y 3ª Línea)</strong>: dianas moleculares, circuito cerebral modificado y criterios exactos de cuándo elegir cada una.<br>
                • Autoría: <strong>Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        poster_bytes = generate_congress_poster_pdf()
        st.download_button(
            label="Descargar Póster Científico de Congreso (PDF A3)",
            data=poster_bytes,
            file_name="Poster_Cientifico_TDM_Distimia_Dr_Franco_Ponce_Labella.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with col_p2:
        st.markdown(
            f"""
            <div class="clinical-card">
                <strong style="color:#10B981;font-size:1.05rem;">2. Informe Clínico-Neurobiológico de la Simulación Actual (PDF)</strong><br><br>
                Documento técnico personalizado correspondiente a los parámetros activos en el panel lateral:<br>
                • <strong>Cuadro Clínico:</strong> {pheno_data['label']} ({pheno_data['code']})<br>
                • <strong>Estrategia Evaluada:</strong> {interv_data['name']}<br>
                • <strong>Horizonte Temporal:</strong> {TIMEPOINTS[weeks]['label']}
            </div>
            """,
            unsafe_allow_html=True,
        )
        pdf_bytes = generate_clinical_report_pdf(phenotype_key, intervention_key, weeks, sim_state, baseline_state)
        st.download_button(
            label="Descargar Informe Científico de Simulación (PDF)",
            data=pdf_bytes,
            file_name=f"Informe_Cientifico_{phenotype_key}_{intervention_key}_Sem{weeks}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    # Vista previa interactiva integrada del Póster Científico directamente en pantalla
    st.markdown("---")
    st.markdown("#### Vista Previa del Póster Científico: Cuándo Elegir Cada Fármaco o Intervención")
    poster_rows = []
    for ikey, idata in INTERVENTIONS.items():
        poster_rows.append(
            f"<tr>"
            f"<td><strong>{idata['name']}</strong><br><span style='color:#38BDF8;font-size:0.8rem;'>{idata['line_badge']}</span></td>"
            f"<td>{idata['targets']}</td>"
            f"<td>{idata['primary_focus']}</td>"
            f"<td><span style='color:#10B981;font-weight:600;'>{idata['when_to_choose']}</span></td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <table class="pedagogic-table">
            <thead>
                <tr>
                    <th style="width:24%;">Estrategia Terapéutica</th>
                    <th style="width:24%;">Dianas Moleculares</th>
                    <th style="width:26%;">Circuito Cerebral Modificado</th>
                    <th style="width:26%;">Cuándo Elegirlo (Criterio Clínico)</th>
                </tr>
            </thead>
            <tbody>{''.join(poster_rows)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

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
