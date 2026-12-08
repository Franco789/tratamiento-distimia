"""
Motor Científico, Neurobiológico y Psicofarmacológico:
Trastorno Depresivo Mayor Recurrente (TDM-R) y Trastorno Depresivo Persistente (Distimia)

Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
Referencias núcleo:
- Stahl SM. Stahl's Essential Psychopharmacology: Neuroscientific Basis and Practical Applications (5ª ed., 2021).
- Jufe GS. Psicofarmacología Práctica (4ª ed., Editorial Polemos).
- Schmaal L et al. Subcortical brain alterations in major depressive disorder: findings from the ENIGMA Major Depressive Disorder working group. Molecular Psychiatry (2016; 21:806-812).
- Drysdale AT et al. Resting-state connectivity biomarkers define neurophysiological subtypes of depression. Nature Medicine (2017; 23:28-38).
- Kaiser RH et al. Large-Scale Network Dysfunction in Major Depressive Disorder: A Meta-analysis of Resting-State Functional Connectivity. JAMA Psychiatry (2015; 72(6):603-611).
- Lam RW et al. Canadian Network for Mood and Anxiety Treatments (CANMAT) 2023 Update on Clinical Guidelines for Management of Major Depressive Disorder in Adults. Can J Psychiatry (2024).
- Rush AJ et al. Acute and longer-term outcomes in depressed outpatients requiring one or several treatment steps: a STAR*D report. Am J Psychiatry (2006; 163:1905-1917).
"""

import numpy as np
import pandas as pd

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

# ==============================================================================
# 4. CURVAS TEMPORALES Y MOTOR DE SIMULACIÓN DINÁMICA
# ==============================================================================
TIMEPOINTS = {
    0: {"label": "Semana 0 (Basal sin tratamiento)", "weeks": 0},
    2: {"label": "Semana 2 (Ocupación receptora / Fase aguda)", "weeks": 2},
    6: {"label": "Semana 6 (Desensibilización 5-HT1A / Inicio BDNF)", "weeks": 6},
    12: {"label": "Semana 12 (Remisión clínica y sinaptogénesis)", "weeks": 12},
    52: {"label": "Semana 52 (Mantenimiento y neuroprotección)", "weeks": 52},
}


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
    """Traduce el cambio numérico de Z-score a una interpretación clínica comprensible."""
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
    """
    Genera una explicación clínica y neuroanatómica 100% adaptada al fenotipo + fármaco + semana seleccionados,
    detallando qué zonas cambian, por qué mecanismo y cómo se observa en las neuroimágenes.
    """
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    z = sim_state["z_scores"]

    # Identificar las 3 regiones con mayor cambio absoluto respecto al basal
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
            f"{pheno['summary']} En las imágenes superiores (3D y corte axial/sagital/coronal), los focos en "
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
        reg_phrases = [
            f"{r[2]} (de Z = {r[3]:+.2f} a {r[4]:+.2f})" for r in top_regions
        ]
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
    hipp_mono = [
        min(98.5, base_hipp + (98.0 - base_hipp) * (1 - np.exp(-0.18 * m)))
        for m in months
    ]

    madrs_combo = [
        max(4.5, base_madrs * np.exp(-0.42 * m) + 4.2 * (1 - np.exp(-0.42 * m)))
        for m in months
    ]
    hipp_combo = [
        min(99.3, base_hipp + (99.1 - base_hipp) * (1 - np.exp(-0.24 * m)))
        for m in months
    ]

    return pd.DataFrame({
        "Mes": months,
        "MADRS_Suspension_Precoz": np.round(madrs_early_stop, 1),
        "MADRS_Monoterapia_Sostenida": np.round(madrs_mono, 1),
        "MADRS_Combinada_Profilaxis": np.round(madrs_combo, 1),
        "Vol_Hipocampo_Suspension": np.round(hipp_early_stop, 2),
        "Vol_Hipocampo_Monoterapia": np.round(hipp_mono, 2),
        "Vol_Hipocampo_Combinada": np.round(hipp_combo, 2),
    })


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
