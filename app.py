"""
GEMELO DIGITAL NEUROBIOLÓGICO Y PSICOFARMACOLÓGICO:
Abordaje Integral del Trastorno Depresivo Mayor Recurrente y Trastorno Depresivo Persistente (Distimia)

Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
Arquitectura autocontenida de alto rendimiento para despliegue directo en Streamlit Cloud.
"""

import io
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from fpdf import FPDF

# ==============================================================================
# 1. COORDENADAS MNI152 Y SIGNIFICADO CLÍNICO DE NODOS CORTICO-LÍMBICOS
# ==============================================================================
MNI_NODES = {
    "dlPFC_L": {
        "name": "Corteza Prefrontal Dorsolateral Izquierda (Áreas 9/46 de Brodmann)",
        "short": "dlPFC Izq.",
        "coords": (-42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "role_plain": "Centro de control cognitivo, toma de decisiones, memoria de trabajo y freno voluntario sobre emociones negativas.",
        "symptom_link": "Su hipoactividad produce enlentecimiento mental, indecisión, falta de concentración y pérdida de control sobre la tristeza.",
    },
    "dlPFC_R": {
        "name": "Corteza Prefrontal Dorsolateral Derecha (Áreas 9/46 de Brodmann)",
        "short": "dlPFC Der.",
        "coords": (42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "role_plain": "Sostenimiento atencional y monitoreo cognitivo frente a estímulos emocionales adversos.",
        "symptom_link": "Su déficit dificulta sostener el esfuerzo intelectual y favorece la distraibilidad.",
    },
    "sgACC": {
        "name": "Corteza Cingulada Anterior Subgenual (Área 25 de Brodmann)",
        "short": "sgACC (BA25)",
        "coords": (0, 24, -10),
        "network": "Nodo Límbico / Red Neuronal por Defecto (DMN)",
        "role_plain": "Regulador visceral del estado de ánimo, dolor psíquico profundo y conexión directa con el eje endocrino del estrés.",
        "symptom_link": "Su hiperactividad sostenida es uno de los marcadores más consistentes de tristeza vital, culpa y resistencia al tratamiento (Mayberg et al.).",
    },
    "dACC": {
        "name": "Corteza Cingulada Anterior Dorsal (Áreas 24/32 de Brodmann)",
        "short": "dACC",
        "coords": (0, 18, 36),
        "network": "Red de Saliencia (SN)",
        "role_plain": "Asignación de esfuerzo cognitivo, detección de errores y conmutación entre el pensamiento interno y la acción externa.",
        "symptom_link": "Su disfunción genera fatiga mental ante tareas simples y rigidez cognitiva.",
    },
    "Amygdala_L": {
        "name": "Amígdala Basolateral y Central Izquierda",
        "short": "Amígdala Izq.",
        "coords": (-22, -4, -18),
        "network": "Circuito Límbico de Alarma / Saliencia",
        "role_plain": "Detector primario de amenaza emocional, sesgo atencional hacia estímulos negativos y activador del eje de cortisol.",
        "symptom_link": "Su hiperreactividad causa angustia basal, hipervigilancia, ansiedad anticipatoria y sesgo negativo en la interpretación de eventos.",
    },
    "Amygdala_R": {
        "name": "Amígdala Basolateral y Central Derecha",
        "short": "Amígdala Der.",
        "coords": (22, -4, -18),
        "network": "Circuito Límbico de Alarma / Saliencia",
        "role_plain": "Procesamiento rápido y automático de señales aversivas y respuesta autonómica al estrés.",
        "symptom_link": "Contribuye a la irritabilidad, inquietud interna y reactividad emocional desproporcionada.",
    },
    "Hippocampus_L": {
        "name": "Hipocampo y Giro Dentado Izquierdo",
        "short": "Hipocampo Izq.",
        "coords": (-28, -22, -14),
        "network": "Red por Defecto (DMN) / Memoria y Neuroplasticidad",
        "role_plain": "Consolidación de memoria episódica, contextualización emocional y freno fisiológico del eje Hipotálamo-Hipófisis-Adrenal.",
        "symptom_link": "El exceso crónico de cortisol reduce su volumen (ENIGMA-MDD), generando fallos de memoria reciente y perpetuando el estrés.",
    },
    "Hippocampus_R": {
        "name": "Hipocampo y Giro Dentado Derecho",
        "short": "Hipocampo Der.",
        "coords": (28, -22, -14),
        "network": "Red por Defecto (DMN) / Memoria y Neuroplasticidad",
        "role_plain": "Sede principal de neurogénesis adulta dependiente de BDNF y aprendizaje contextual.",
        "symptom_link": "Su recuperación estructural requiere semanas o meses de tratamiento sostenido.",
    },
    "NAcc_L": {
        "name": "Núcleo Accumbens / Estriado Ventral Izquierdo",
        "short": "NAcc Izq.",
        "coords": (-12, 10, -8),
        "network": "Circuito Mesolímbico de Recompensa y Motivación",
        "role_plain": "Motor dopaminérgico de la motivación anticipatoria, el deseo de actuar y la valoración del placer.",
        "symptom_link": "Su hipoactividad es el sustrato directo de la anhedonia, la apatía, la falta de iniciativa y la abulia (especialmente marcada en la distimia).",
    },
    "NAcc_R": {
        "name": "Núcleo Accumbens / Estriado Ventral Derecho",
        "short": "NAcc Der.",
        "coords": (12, 10, -8),
        "network": "Circuito Mesolímbico de Recompensa y Motivación",
        "role_plain": "Tono hedónico basal y energía psicomotora dirigida a metas.",
        "symptom_link": "Su déficit produce sensación de 'batería agotada' e incapacidad de disfrutar logros cotidianos.",
    },
    "PCC": {
        "name": "Corteza Cingulada Posterior y Precúneo",
        "short": "PCC / Precúneo",
        "coords": (0, -54, 28),
        "network": "Red Neuronal por Defecto (DMN)",
        "role_plain": "Procesamiento autorreferencial, memoria autobiográfica y divagación mental en reposo.",
        "symptom_link": "Cuando queda hiperacoplada con la corteza subgenual (sgACC), encierra al paciente en bucles de rumiación culposa.",
    },
    "Insula_L": {
        "name": "Ínsula Anterior Izquierda",
        "short": "Ínsula Ant.",
        "coords": (-36, 16, 2),
        "network": "Red de Saliencia (SN)",
        "role_plain": "Integración de sensaciones corporales internas (interocepción) con el estado emocional.",
        "symptom_link": "Su alteración explica la fatiga física pesada, la opresión torácica y los síntomas somáticos de la depresión.",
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
            "Cuadro episódico agudo o recurrente caracterizado por una tormenta neurobiológica cortico-límbica: "
            "hiperactivación intensa de la amígdala y de la corteza cingulada subgenual (área 25), caída marcada "
            "de la actividad ejecutiva en la corteza prefrontal dorsolateral (dlPFC), hiperconectividad de la Red "
            "Neuronal por Defecto (rumiación constante) y reducción volumétrica hipocampal acumulativa por "
            "hipercortisolemia y descenso del factor neurotrófico BDNF."
        ),
        "analogy": (
            "Analogía clínica para el equipo: Es como un edificio donde la alarma contra incendios (amígdala y corteza subgenual) "
            "suena al máximo volumen las 24 horas, el tablero eléctrico central que debería apagarla (corteza prefrontal) sufrió "
            "un corte de energía, y el sistema de altavoces internos (Red por Defecto) repite en bucle mensajes de culpa y fracaso."
        ),
        "references": (
            "Schmaal L et al. (ENIGMA-MDD), Molecular Psychiatry 2016; Kaiser RH et al., JAMA Psychiatry 2015; "
            "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 6)."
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
        },
    },
    "Distimia_TDP": {
        "label": "Trastorno Depresivo Persistente (Distimia Pura)",
        "code": "CIE-11: 6A72 | DSM-5-TR: 300.4",
        "summary": (
            "Trastorno afectivo crónico (duración mínima de 2 años en adultos) en el que predomina una hipofunción "
            "sostenida de los circuitos fronto-estriatales y mesolímbicos de recompensa (núcleo accumbens y corteza "
            "prefrontal), generando anhedonia anticipatoria, fatiga crónica, baja autoestima y desesperanza aprendida. "
            "A diferencia del TDM agudo, la hiperreactividad amigdalar es moderada, pero existe una marcada rigidez "
            "para activar la Red de Control Ejecutivo frente a demandas cotidianas."
        ),
        "analogy": (
            "Analogía clínica para el equipo: Mientras el TDM agudo es un incendio repentino, la distimia funciona como "
            "un vehículo que lleva años circulando con el freno de mano puesto y combustible de bajo octanaje dopaminérgico: "
            "no siempre se detiene por completo, pero cada kilómetro cuesta el doble y desaparece la capacidad de disfrutar el viaje."
        ),
        "references": (
            "Jufe GS, Psicofarmacología Práctica (4ª ed., Cap. Trastornos Depresivos); Lam RW et al. (CANMAT), "
            "Can J Psychiatry 2024; Cuijpers P et al., World Psychiatry 2020."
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
        },
    },
    "Doble_Depresion": {
        "label": "Doble Depresión (Episodio Mayor sobre Distimia Basal)",
        "code": "CIE-11: 6A71 + 6A72 | DSM-5-TR: TDP con TDM intercurrente",
        "summary": (
            "Superposición de un episodio depresivo mayor agudo sobre un terreno distímico de base de varios años de evolución. "
            "Combina la hiperactividad límbica aguda (amígdala y corteza subgenual) con un profundo agotamiento "
            "dopaminérgico del estriado ventral (núcleo accumbens), mayor carga inflamatoria sistémica y alto riesgo "
            "de recaída si el tratamiento se interrumpe al resolver únicamente el episodio agudo sin tratar la distimia subyacente."
        ),
        "analogy": (
            "Analogía clínica para el equipo: Es una tormenta eléctrica intensa (episodio depresivo mayor) descargando "
            "sobre un terreno que ya llevaba años inundado y erosionado (distimia basal). Calmar solo los truenos no basta "
            "si no se repara el sistema de drenaje de fondo."
        ),
        "references": (
            "Keller MB et al., JAMA / Am J Psychiatry; Jufe GS, Psicofarmacología Práctica (4ª ed.); "
            "Rush AJ et al. (STAR*D), Am J Psychiatry 2006."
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
        },
    },
}

# ==============================================================================
# 3. INTERVENCIONES FARMACOLÓGICAS Y PSICOTERAPÉUTICAS (STAHL + JUFE + CANMAT)
# ==============================================================================
INTERVENTIONS = {
    "ISRS_Escitalopram_Sertralina": {
        "name": "ISRS Selectivos (Escitalopram / Sertralina)",
        "short_name": "ISRS (Escitalopram / Sertralina)",
        "category": "Primera Línea — Inhibidores Selectivos de la Recaptación de Serotonina",
        "primary_focus": "Apagado de la hiperreactividad límbica (amígdala y corteza subgenual) y reducción de rumiación/ansiedad.",
        "targets": (
            "Bloqueo potente y selectivo del transportador de serotonina SERT (>80% de ocupación en dosis terapéuticas). "
            "Sertralina añade además una inhibición leve del transportador de dopamina (DAT) y afinidad por receptores sigma-1."
        ),
        "stahl_mechanism": (
            "En las semanas 1 a 2, el bloqueo de SERT eleva la serotonina en el área somatodendrítica del rafe, activando "
            "autorreceptores inhibidores 5-HT1A; por ello el disparo neuronal aún no aumenta y la estimulación inicial de "
            "receptores 5-HT2C amigdalinos puede provocar inquietud transitoria. Entre las semanas 3 y 6, los autorreceptores "
            "5-HT1A se desensibilizan e internalizan, liberando serotonina sostenida hacia amígdala, corteza subgenual e "
            "hipocampo, lo que activa la cascada intracelular AMPc -> PKA -> CREB -> síntesis de BDNF."
        ),
        "jufe_clinical": (
            "Jufe destaca a escitalopram (máxima selectividad serotoninérgica y mínimo impacto sobre enzimas hepáticas CYP) "
            "y sertralina (excelente seguridad cardiovascular y leve aporte dopaminérgico) como fármacos de primera elección. "
            "Recomienda iniciar con media dosis durante 5-7 días para minimizar náuseas o activación ansiosa temprana."
        ),
        "adverse_profile": (
            "Náuseas o molestias gastrointestinales transitorias (receptores 5-HT3), disfunción sexual (5-HT2A/2C) y, en "
            "aproximadamente 15-20% de los pacientes con dosis altas, embotamiento afectivo residual por frenado indirecto "
            "de la liberación dopaminérgica mesocortical."
        ),
        "clinical_pearls": (
            "Excelente para calmar la angustia, el llanto y la hiperreactividad amigdalar, pero tiene menor potencia directa "
            "sobre el núcleo accumbens (anhedonia motivacional pura), donde suele requerir más tiempo o potenciación."
        ),
        "references": "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 7, pp. 285-312); Jufe GS, Psicofarmacología Práctica (4ª ed., Cap. Antidepresivos).",
        "circuit_modulation": {
            "dlPFC_L": +0.62,
            "dlPFC_R": +0.58,
            "sgACC": -0.78,
            "dACC": +0.52,
            "Amygdala_L": -0.84,
            "Amygdala_R": -0.82,
            "Hippocampus_L": +0.68,
            "Hippocampus_R": +0.66,
            "NAcc_L": +0.34,
            "NAcc_R": +0.34,
            "PCC": -0.68,
            "Insula_L": -0.65,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.68,
            "TopDown_Control": +0.62,
            "Reward_Drive": +0.35,
            "Salience_Switch": +0.55,
        },
        "onset_speed": "standard",
    },
    "IRSN_Venlafaxina_Duloxetina": {
        "name": "IRSN Duales (Venlafaxina XR / Duloxetina)",
        "short_name": "IRSN Duales (Venlafaxina / Duloxetina)",
        "category": "Primera Línea — Inhibidores Duales de Serotonina y Noradrenalina",
        "primary_focus": "Doble acción: regulación límbica serotoninérgica + activación ejecutiva prefrontal y control del dolor somático.",
        "targets": (
            "Inhibición combinada de SERT y del transportador de noradrenalina (NET). Venlafaxina recluta SERT a 75 mg/día "
            "y suma bloqueo clínicamente relevante de NET a partir de 150-225 mg/día; duloxetina ejerce bloqueo dual "
            "equilibrado desde los 60 mg/día."
        ),
        "stahl_mechanism": (
            "En la corteza prefrontal dorsolateral (dlPFC) prácticamente no existen transportadores de dopamina (DAT), por lo que "
            "el transportador NET recaptura tanto noradrenalina como dopamina. Al bloquear NET, los IRSN incrementan "
            "simultáneamente noradrenalina y dopamina en la corteza prefrontal, mejorando la energía, la atención y la "
            "inhibición descendente del dolor físico en la médula espinal."
        ),
        "jufe_clinical": (
            "Jufe señala su superioridad clínica en depresiones con marcada inhibición psicomotora, fatiga intensa o dolor "
            "somático comórbido. Exige controlar la tensión arterial con venlafaxina en dosis >= 225 mg/día y realizar "
            "siempre descenso gradual por su vida media corta para evitar síntomas de discontinuación."
        ),
        "adverse_profile": (
            "Sudoración nocturna, sequedad bucal, constipación, posible incremento leve de la presión arterial diastólica "
            "(venlafaxina en dosis altas) y mareos/parestesias si se omite una toma."
        ),
        "clinical_pearls": (
            "Aporta mayor empuje ejecutivo prefrontal (dlPFC) y alivio somático (ínsula/vías espinales) que un ISRS puro."
        ),
        "references": "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 7, pp. 313-328); Jufe GS, Psicofarmacología Práctica (4ª ed.); Cipriani A et al., Lancet 2018.",
        "circuit_modulation": {
            "dlPFC_L": +0.78,
            "dlPFC_R": +0.74,
            "sgACC": -0.76,
            "dACC": +0.70,
            "Amygdala_L": -0.76,
            "Amygdala_R": -0.74,
            "Hippocampus_L": +0.70,
            "Hippocampus_R": +0.68,
            "NAcc_L": +0.55,
            "NAcc_R": +0.53,
            "PCC": -0.66,
            "Insula_L": -0.76,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.66,
            "TopDown_Control": +0.74,
            "Reward_Drive": +0.54,
            "Salience_Switch": +0.66,
        },
        "onset_speed": "standard",
    },
    "Vortioxetina": {
        "name": "Vortioxetina (Antidepresivo Multimodal Procognitivo)",
        "short_name": "Vortioxetina (Multimodal)",
        "category": "Primera Línea — Modulación Multimodal Serotoninérgica con Efecto Procognitivo Directo",
        "primary_focus": "Restauración directa de la corteza prefrontal (dlPFC) y el hipocampo (memoria, velocidad mental y función ejecutiva).",
        "targets": (
            "Inhibición de SERT combinada con agonismo pleno 5-HT1A, agonismo parcial 5-HT1B y antagonismo de receptores "
            "5-HT3, 5-HT7 y 5-HT1D (10 a 20 mg/día)."
        ),
        "stahl_mechanism": (
            "Según describe Stahl, los receptores 5-HT3 y 5-HT7 se localizan sobre interneuronas GABAérgicas que frenan "
            "la corteza prefrontal y el hipocampo. Al antagonizar dichos receptores, vortioxetina desinhibe la liberación "
            "cortical e hipocampal de glutamato, acetilcolina, noradrenalina, dopamina e histamina, produciendo una mejora "
            "cognitiva directa independiente del alivio afectivo."
        ),
        "jufe_clinical": (
            "Recomendada en las guías CANMAT y en las actualizaciones de Jufe como opción de primera línea cuando el "
            "paciente presenta 'niebla mental', fallos de memoria de trabajo o requiere preservar su rendimiento laboral/académico "
            "sin disfunción sexual ni aumento de peso."
        ),
        "adverse_profile": (
            "Náuseas leves a moderadas durante los primeros 5-7 días (se reducen administrándola después de comer); "
            "incidencia de disfunción sexual y ganancia ponderal comparable al placebo."
        ),
        "clinical_pearls": (
            "Es el fármaco que produce el mayor incremento metabólico directo en dlPFC e hipocampo dentro de las monoterapias orales."
        ),
        "references": "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 7, pp. 338-346); McIntyre RS et al., Int J Neuropsychopharmacol; CANMAT 2023.",
        "circuit_modulation": {
            "dlPFC_L": +0.88,
            "dlPFC_R": +0.86,
            "sgACC": -0.72,
            "dACC": +0.80,
            "Amygdala_L": -0.72,
            "Amygdala_R": -0.70,
            "Hippocampus_L": +0.84,
            "Hippocampus_R": +0.82,
            "NAcc_L": +0.58,
            "NAcc_R": +0.56,
            "PCC": -0.70,
            "Insula_L": -0.62,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.70,
            "TopDown_Control": +0.86,
            "Reward_Drive": +0.58,
            "Salience_Switch": +0.74,
        },
        "onset_speed": "standard",
    },
    "Bupropion_NDRI": {
        "name": "Bupropión XL (Inhibidor de Recaptación de Noradrenalina y Dopamina — NDRI)",
        "short_name": "Bupropión XL (Dopaminérgico/NA)",
        "category": "Primera Línea / Potenciación — Perfil Activador y Anti-Anhedónico",
        "primary_focus": "Reactivación selectiva del Núcleo Accumbens y del circuito mesolímbico (anhedonia, apatía, fatiga y abulia).",
        "targets": (
            "Inhibición de los transportadores de dopamina (DAT) y noradrenalina (NET) a través de su metabolito activo "
            "hidroxibupropión, sin actividad directa sobre el sistema serotoninérgico."
        ),
        "stahl_mechanism": (
            "Eleva la disponibilidad sináptica de dopamina en el estriado ventral (núcleo accumbens) y de dopamina y "
            "noradrenalina en la corteza prefrontal dorsolateral. De este modo revierte la anhedonia anticipatoria y la "
            "anergia motora sin estimular receptores 5-HT2A/2C, evitando el embotamiento emocional y la disfunción sexual."
        ),
        "jufe_clinical": (
            "Jufe destaca su utilidad de primera elección en distimia o depresión con predominio de apatía, hipersomnia "
            "y anergia, así como en combinación con ISRS para rescatar síntomas residuales motivacionales. Contraindicado "
            "en pacientes con antecedentes de epilepsia, trastornos de la conducta alimentaria activos o abstinencia alcohólica."
        ),
        "adverse_profile": (
            "Insomnio de conciliación si se administra después del mediodía, sequedad bucal, inquietud leve; reducción "
            "dosis-dependiente del umbral convulsivo en dosis superiores a 450 mg/día."
        ),
        "clinical_pearls": (
            "Muestra el impacto más específico sobre el núcleo accumbens (circuito de recompensa), pero menor efecto calmante directo sobre la amígdala si hay ansiedad severa."
        ),
        "references": "Stahl SM, Essential Psychopharmacology (5ª ed., Cap. 7, pp. 328-334); Jufe GS, Psicofarmacología Práctica (4ª ed.).",
        "circuit_modulation": {
            "dlPFC_L": +0.78,
            "dlPFC_R": +0.74,
            "sgACC": -0.52,
            "dACC": +0.72,
            "Amygdala_L": -0.48,
            "Amygdala_R": -0.46,
            "Hippocampus_L": +0.58,
            "Hippocampus_R": +0.56,
            "NAcc_L": +0.90,
            "NAcc_R": +0.88,
            "PCC": -0.55,
            "Insula_L": -0.50,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.54,
            "TopDown_Control": +0.74,
            "Reward_Drive": +0.90,
            "Salience_Switch": +0.68,
        },
        "onset_speed": "standard",
    },
    "Potenciacion_Litio_Aripiprazol": {
        "name": "Potenciación (Antidepresivo + Litio o Aripiprazol en dosis bajas)",
        "short_name": "Potenciación (Litio / Aripiprazol)",
        "category": "Segunda Línea / Depresión Resistente y Profilaxis de Recurrencias",
        "primary_focus": "Sinergia neuroestructural en hipocampo y corteza cingulada, estabilización dopaminérgica y protección antisuicida.",
        "targets": (
            "Litio (litemia 0.6-0.8 mEq/L): inhibición intracelular de la enzima GSK-3beta e inositol monofosfatasa. "
            "Aripiprazol (2-10 mg/día): agonismo parcial D2/D3 y 5-HT1A con antagonismo 5-HT2A y 5-HT7."
        ),
        "stahl_mechanism": (
            "El litio bloquea la enzima pro-apoptótica GSK-3beta, activando factores neuroprotectores (Bcl-2, beta-catenina "
            "y BDNF) que detienen la pérdida de volumen gris en hipocampo y corteza cingulada anterior, además de reducir "
            "el riesgo suicida de forma específica. Aripiprazol en dosis bajas modula el tono dopaminérgico estriatal "
            "cuando la respuesta a monoterapia monoaminérgica fue insuficiente."
        ),
        "jufe_clinical": (
            "Guías CANMAT (Nivel 1 de evidencia) y Jufe ubican a aripiprazol en dosis bajas y al litio como las estrategias "
            "de potenciación mejor validadas ante respuesta parcial tras 6-8 semanas de un antidepresivo en dosis plenas."
        ),
        "adverse_profile": (
            "Aripiprazol: acatisia leve dosis-dependiente (se previene iniciando con 2-2.5 mg/día). Litio: temblor fino, "
            "sed/poliuria; requiere monitoreo periódico de litemia, función renal (creatinina) y perfil tiroideo (TSH)."
        ),
        "clinical_pearls": (
            "Acelera la respuesta clínica entre las semanas 2 y 4 y ofrece máxima neuroprotección hipocampal en pacientes con múltiples recaídas."
        ),
        "references": "CANMAT 2023 Guidelines (Lam RW et al.); Cipriani A et al. (Litio y prevención de suicidio), BMJ; Stahl SM (5ª ed.).",
        "circuit_modulation": {
            "dlPFC_L": +0.84,
            "dlPFC_R": +0.82,
            "sgACC": -0.86,
            "dACC": +0.78,
            "Amygdala_L": -0.85,
            "Amygdala_R": -0.84,
            "Hippocampus_L": +0.92,
            "Hippocampus_R": +0.90,
            "NAcc_L": +0.80,
            "NAcc_R": +0.78,
            "PCC": -0.80,
            "Insula_L": -0.76,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.82,
            "TopDown_Control": +0.84,
            "Reward_Drive": +0.80,
            "Salience_Switch": +0.78,
        },
        "onset_speed": "fast_aug",
    },
    "Esketamina_Glutamatergica": {
        "name": "Esketamina Intranasal / Ketamina (Modulación Glutamatérgica Rápida)",
        "short_name": "Esketamina (Glutamatérgica Rápida)",
        "category": "Depresión Resistente al Tratamiento (TRD) / Riesgo Agudo",
        "primary_focus": "Sinaptogénesis ultrarrápida en corteza prefrontal e hipocampo (24-72 h) y apagado agudo de corteza subgenual.",
        "targets": (
            "Antagonismo no competitivo de receptores glutamatérgicos NMDA localizados en interneuronas GABAérgicas corticales."
        ),
        "stahl_mechanism": (
            "Al frenar las interneuronas GABAérgicas inhibidoras, desencadena una ráfaga rápida de glutamato que activa "
            "receptores postsinápticos AMPA, abre canales de calcio voltaje-dependientes, libera BDNF en cuestión de horas "
            "y activa la vía intracelular mTORC1, generando nuevas espinas dendríticas en dlPFC e hipocampo en 24-72 horas."
        ),
        "jufe_clinical": (
            "Reservada para TDM resistente (fallo a >= 2 antidepresivos en dosis y duración adecuadas) o depresión grave con "
            "ideación suicida aguda. Debe administrarse siempre asociada a un antidepresivo oral y bajo observación médica."
        ),
        "adverse_profile": (
            "Síntomas disociativos transitorios (30-90 minutos post-aplicación), elevación transitoria de la tensión arterial, "
            "mareos y sedación leve; exige control de signos vitales durante 2 horas en el centro asistencial."
        ),
        "clinical_pearls": (
            "Demuestra que la depresión severa es una sinaptopatía reversible: logra en días una remodelación de redes que las monoaminas tardan semanas."
        ),
        "references": "Duman RS et al., Nature Medicine / Science; Daly EJ et al., JAMA Psychiatry; Stahl SM (5ª ed., Cap. 7, pp. 350-358).",
        "circuit_modulation": {
            "dlPFC_L": +0.90,
            "dlPFC_R": +0.88,
            "sgACC": -0.92,
            "dACC": +0.82,
            "Amygdala_L": -0.88,
            "Amygdala_R": -0.86,
            "Hippocampus_L": +0.88,
            "Hippocampus_R": +0.86,
            "NAcc_L": +0.82,
            "NAcc_R": +0.80,
            "PCC": -0.86,
            "Insula_L": -0.82,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.88,
            "TopDown_Control": +0.90,
            "Reward_Drive": +0.82,
            "Salience_Switch": +0.84,
        },
        "onset_speed": "ultra_fast",
    },
    "Combinado_Farmaco_Psicoterapia": {
        "name": "Terapia Combinada: Antidepresivo + Psicoterapia (TCC / CBASP)",
        "short_name": "Combinada (Fármaco + TCC / CBASP)",
        "category": "Estándar de Oro en TDM Recurrente Moderado-Grave y Distimia",
        "primary_focus": "Doble regulación simultánea: freno límbico ascendente (fármaco) + control ejecutivo descendente (psicoterapia).",
        "targets": (
            "Sinergia neurobiológica entre la modulación monoaminérgica/neurotrófica subcortical (antidepresivo) y el "
            "fortalecimiento cortical prefrontal mediante Terapia Cognitivo-Conductual (TCC) o CBASP (específico para distimia)."
        ),
        "stahl_mechanism": (
            "Estudios clásicos de neuroimagen funcional (Goldapple et al., Arch Gen Psychiatry; DeRubeis et al., Nat Rev Neurosci) "
            "demuestran que los antidepresivos actúan de abajo hacia arriba ('bottom-up') calmando amígdala y corteza subgenual, "
            "mientras que la psicoterapia actúa de arriba hacia abajo ('top-down') activando la corteza prefrontal dorsolateral "
            "y el cíngulo dorsal para extinguir esquemas de desesperanza aprendida."
        ),
        "jufe_clinical": (
            "Tanto CANMAT como Jufe y los meta-análisis de Cuijpers coinciden en que en distimia y TDM recurrente grave, "
            "el tratamiento combinado logra tasas de remisión sostenida significativamente mayores (~65-75%) y reduce a la mitad "
            "la tasa de recaídas tras finalizar el tratamiento."
        ),
        "adverse_profile": (
            "No agrega toxicidad farmacológica; requiere adherencia a sesiones semanales y trabajo activo intersesión."
        ),
        "clinical_pearls": (
            "Produce la restauración más equilibrada y duradera en todas las redes cerebrales y en las cuatro esferas de la vida del paciente."
        ),
        "references": "Goldapple K et al., Arch Gen Psychiatry 2004; DeRubeis RJ et al., Nat Rev Neurosci 2008; Cuijpers P et al., World Psychiatry 2020; CANMAT 2023.",
        "circuit_modulation": {
            "dlPFC_L": +0.94,
            "dlPFC_R": +0.92,
            "sgACC": -0.90,
            "dACC": +0.88,
            "Amygdala_L": -0.90,
            "Amygdala_R": -0.88,
            "Hippocampus_L": +0.88,
            "Hippocampus_R": +0.86,
            "NAcc_L": +0.84,
            "NAcc_R": +0.82,
            "PCC": -0.88,
            "Insula_L": -0.84,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.90,
            "TopDown_Control": +0.95,
            "Reward_Drive": +0.85,
            "Salience_Switch": +0.88,
        },
        "onset_speed": "standard",
    },
}

TIMEPOINTS = {
    0: {"label": "Semana 0 (Basal sin tratamiento)", "weeks": 0},
    2: {"label": "Semana 2 (Ocupación receptora / Fase aguda)", "weeks": 2},
    6: {"label": "Semana 6 (Desensibilización 5-HT1A / Inicio BDNF)", "weeks": 6},
    12: {"label": "Semana 12 (Remisión clínica y sinaptogénesis)", "weeks": 12},
    52: {"label": "Semana 52 (Mantenimiento y neuroprotección)", "weeks": 52},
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
            "En circuitos fronto-estriatales hipofuncionantes (Núcleo Accumbens muy disminuido), un fármaco con perfil dopaminérgico/noradrenérgico (Bupropión) o multimodal (Vortioxetina) combinado con psicoterapia CBASP rompe el ciclo de desesperanza aprendida.",
            "Duración mínima recomendada de mantenimiento: al menos 2 años tras alcanzar remisión funcional completa (Guías CANMAT 2023).",
        ],
    },
    "Caso 2 — TDM Recurrente (4to Episodio) con Rumiación Severa": {
        "phenotype": "TDM_Recurrente",
        "recommended_intervention": "Potenciacion_Litio_Aripiprazol",
        "vignette": (
            "Varón de 44 años, docente. Cuarto episodio depresivo mayor en 11 años tras suspender escitalopram por cuenta "
            "propia hace 4 meses al sentirse 'ya curado'. Presenta despertar precoz, pérdida de 5 kg, rumiación culposa "
            "constante, enlentecimiento psicomotor y déficit de memoria reciente. Puntuación MADRS basal: 34/60 (grave)."
        ),
        "discussion_points": [
            "Evidencia de neuroprogresión y fenómeno de kindling: cada episodio sin profilaxis acorta el intervalo libre y reduce volumen hipocampal (Consorcio ENIGMA-MDD).",
            "Con 3 o más episodios previos, las guías CANMAT y Jufe indican tratamiento farmacológico de mantenimiento prolongado o indefinido.",
            "Si la respuesta a monoterapia es parcial, la potenciación con aripiprazol (2-5 mg/día) o litio restaura el control prefrontal y ejerce neuroprotección antisuicida.",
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
# 4. MOTOR DE SIMULACIÓN NEUROBIOLÓGICA Y TRAYECTORIAS
# ==============================================================================
def compute_temporal_factor(weeks: int, onset_speed: str) -> float:
    if weeks <= 0:
        return 0.0
    if onset_speed == "ultra_fast":
        mapping = {2: 0.68, 6: 0.85, 12: 0.95, 52: 1.00}
    elif onset_speed == "fast_aug":
        mapping = {2: 0.45, 6: 0.80, 12: 0.94, 52: 1.00}
    else:
        mapping = {2: 0.16, 6: 0.68, 12: 0.92, 52: 1.00}
    return mapping.get(weeks, min(1.0, weeks / 12.0))


def _classify_z_change(z_base: float, z_curr: float) -> str:
    if abs(z_curr) <= 0.45:
        return "Normalizado (Rango eutímico fisiológico)"
    improvement = abs(z_base) - abs(z_curr)
    pct_impr = (improvement / max(abs(z_base), 0.1)) * 100.0
    if pct_impr >= 55:
        return f"Mejoría marcada ({pct_impr:.0f}% hacia la eutimia)"
    elif pct_impr >= 20:
        return f"Mejoría progresiva ({pct_impr:.0f}% hacia la eutimia)"
    elif pct_impr > 0:
        return f"Cambio inicial incipiente ({pct_impr:.0f}%)"
    else:
        return "Activación transitoria inicial (adaptación receptora)"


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
    struct_tf = 0.0 if weeks < 6 else (0.35 if weeks == 6 else (0.72 if weeks == 12 else 1.0))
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
            f"{pheno['summary']} En las imágenes superiores (3D y corte ortogonal), los focos en "
            f"rojo/ámbar señalan hiperactividad límbica y de rumiación (sgACC Z = {z['sgACC']:+.2f}, Amígdala Izq. "
            f"Z = {z['Amygdala_L']:+.2f}), mientras que las zonas en azul cian muestran hipofunción ejecutiva y "
            f"motivacional (dlPFC Izq. Z = {z['dlPFC_L']:+.2f}, Núcleo Accumbens Z = {z['NAcc_L']:+.2f})."
        )
        visual_guide = (
            "Cómo leer la imagen ahora: Observe la línea roja gruesa entre el Precúneo (PCC) y la corteza subgenual (sgACC), "
            "que representa el bucle de rumiación activa, y la línea celeste tenue entre dlPFC y Amígdala, que indica "
            "pérdida del freno cortical."
        )
    else:
        headline = f"Respuesta Neurobiológica en Semana {weeks} con {interv['name']}"
        reg_phrases = [f"{r[2]} (de Z = {r[3]:+.2f} a {r[4]:+.2f})" for r in top_regions]
        what_happens = (
            f"Bajo {interv['short_name']}, el foco terapéutico principal actúa sobre: {interv['primary_focus']} "
            f"En este horizonte temporal (Semana {weeks}), las tres estructuras con mayor normalización en el mapa "
            f"cerebral son: {', '.join(reg_phrases)}. {interv['clinical_pearls']}"
        )
        if weeks == 2 and interv["onset_speed"] == "standard":
            visual_guide = (
                "Cómo leer la imagen en Semana 2: Note que los colores rojos y azules casi no han desaparecido aún. "
                "Esto ilustra el retardo neurobiológico de los antidepresivos monoaminérgicos: ya hay ocupación receptora, "
                "pero los autorreceptores 5-HT1A aún están desensibilizándose antes de activar la cascada BDNF."
            )
        elif weeks == 2 and interv["onset_speed"] == "ultra_fast":
            visual_guide = (
                "Cómo leer la imagen en Semana 2: A diferencia de los antidepresivos convencionales, observe cómo el "
                "color rojo intenso en sgACC y el azul en dlPFC ya se atenúan drásticamente por la sinaptogénesis rápida "
                "mediada por receptores AMPA y vía mTORC1."
            )
        else:
            visual_guide = (
                f"Cómo leer la imagen en Semana {weeks}: Observe cómo los nodos cambian hacia color verde (rango eutímico "
                f"Z cercano a 0.0), el halo rojo límbico se apaga y los tractos entre la corteza prefrontal (dlPFC), "
                f"el núcleo accumbens (NAcc) y la amígdala se tornan verdes y gruesos, indicando recuperación del control ejecutivo y motivacional."
            )

    return {
        "headline": headline,
        "what_happens": what_happens,
        "visual_guide": visual_guide,
        "analogy": pheno["analogy"],
        "references": f"Fuentes científicas: {pheno['references']} | {interv['references']}",
    }


def get_longitudinal_trajectories(phenotype_key: str) -> pd.DataFrame:
    months = np.arange(0, 25, 1)
    base_madrs = PHENOTYPES[phenotype_key]["baseline_clinical"]["madrs"]
    base_hipp = PHENOTYPES[phenotype_key]["baseline_clinical"]["hippocampal_vol_pct"]

    madrs_early_stop = []
    hipp_early_stop = []

    for m in months:
        if m == 0:
            madrs_early_stop.append(base_madrs)
            hipp_early_stop.append(base_hipp)
        elif m <= 2:
            madrs_early_stop.append(base_madrs * (1 - 0.35 * (m / 2)))
            hipp_early_stop.append(base_hipp)
        elif m <= 5:
            madrs_early_stop.append(base_madrs * (0.65 + 0.38 * ((m - 2) / 3)))
            hipp_early_stop.append(base_hipp - 0.12 * (m - 2))
        else:
            wave = 3.5 * np.sin((m - 5) * 0.7)
            madrs_early_stop.append(min(44.0, base_madrs * 0.96 + wave))
            hipp_early_stop.append(max(85.0, base_hipp - 0.12 * 3 - 0.08 * (m - 5)))

    madrs_mono = [
        max(6.5, base_madrs * np.exp(-0.34 * m) + 5.5 * (1 - np.exp(-0.34 * m)) + (1.2 if m in [11, 18] else 0.0))
        for m in months
    ]
    hipp_mono = [min(98.5, base_hipp + (98.0 - base_hipp) * (1 - np.exp(-0.18 * m))) for m in months]

    madrs_combo = [max(4.5, base_madrs * np.exp(-0.42 * m) + 4.2 * (1 - np.exp(-0.42 * m))) for m in months]
    hipp_combo = [min(99.3, base_hipp + (99.1 - base_hipp) * (1 - np.exp(-0.24 * m))) for m in months]

    return pd.DataFrame({
        "Mes": months,
        "MADRS_Suspension_Precoz": np.round(madrs_early_stop, 1),
        "MADRS_Monoterapia_Sostenida": np.round(madrs_mono, 1),
        "MADRS_Combinada_Profilaxis": np.round(madrs_combo, 1),
        "Vol_Hipocampo_Suspension": np.round(hipp_early_stop, 2),
        "Vol_Hipocampo_Monoterapia": np.round(hipp_mono, 2),
        "Vol_Hipocampo_Combinada": np.round(hipp_combo, 2),
    })


# ==============================================================================
# 5. VISUALIZACIÓN NEUROANATÓMICA 3D Y CORTES ORTOGONALES T1 + fMRI
# ==============================================================================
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

        node_texts.append(info["short"] if (show_labels and node_id in primary_label_nodes) else "")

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


# ==============================================================================
# 6. EXPORTACIÓN DE INFORME CIENTÍFICO (PDF) Y LOCUCIÓN CLÍNICA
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
    pdf.cell(0, 5, _clean_latin1(f"Fecha de emision: {fecha_str} | Clasificacion diagnostica: {pheno['code']}"), 0, 1)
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
    pdf.cell(0, 5, _clean_latin1(f"3. Tiempo de Evolucion Evaluado: Semana {weeks} de tratamiento"), 0, 1)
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


# ==============================================================================
# 7. INTERFAZ PRINCIPAL STREAMLIT (CONGRESO MÉDICO)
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
    .stApp { background-color: #0B1120; color: #F1F5F9; }
    .congress-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-left: 5px solid #38BDF8;
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .congress-title { font-size: 1.6rem; font-weight: 700; color: #F8FAFC; margin: 0 0 0.35rem 0; line-height: 1.25; }
    .congress-subtitle { font-size: 0.96rem; color: #CBD5E1; margin: 0; line-height: 1.45; }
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

sim_state = simulate_brain_state(phenotype_key, intervention_key, weeks)
baseline_state = simulate_brain_state(phenotype_key, intervention_key, 0)
dyn_explanation = build_dynamic_neuro_explanation(phenotype_key, intervention_key, weeks, sim_state)
pheno_data = PHENOTYPES[phenotype_key]
interv_data = INTERVENTIONS[intervention_key]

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

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Neuroimagen 3D y Lectura Clínica",
    "2. Farmacodinamia (Stahl y Jufe)",
    "3. Neuroprogresión y Calidad de Vida",
    "4. Ateneo de Casos Clínicos",
    "5. Descargar Informe Científico (PDF)",
])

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
