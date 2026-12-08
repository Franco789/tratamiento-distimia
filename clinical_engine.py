"""
Motor Científico y Neurobiológico: TDM Recurrente vs. Trastorno Depresivo Persistente (Distimia)
Autor: Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría
Fundamentación: Neurobiología de redes (ENIGMA-MDD, Drysdale, Kaiser), Farmacodinamia (Stahl),
Directrices clínicas (Jufe, CANMAT 2023/2024, STAR*D).
"""

import numpy as np
import pandas as pd

# ==============================================================================
# 1. COORDENADAS MNI152 DE NODOS CORTICO-LÍMBICOS CLAVE (mm: x, y, z)
# ==============================================================================
MNI_NODES = {
    "dlPFC_L": {
        "name": "Corteza Prefrontal Dorsolateral Izq. (BA9/46)",
        "short": "dlPFC Izq.",
        "coords": (-42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "function": "Control cognitivo top-down, memoria de trabajo, planificación y regulación emocional voluntaria.",
    },
    "dlPFC_R": {
        "name": "Corteza Prefrontal Dorsolateral Der. (BA9/46)",
        "short": "dlPFC Der.",
        "coords": (42, 34, 30),
        "network": "Red de Control Ejecutivo (ECN)",
        "function": "Sostenimiento atencional, monitoreo ejecutivo y supresión de interferencia afectiva.",
    },
    "sgACC": {
        "name": "Corteza Cingulada Anterior Subgenual (BA25)",
        "short": "sgACC (BA25)",
        "coords": (0, 24, -10),
        "network": "Nodo Límbico / Red por Defecto (DMN)",
        "function": "Procesamiento visceral del dolor psíquico, tristeza sostenida y modulación autonómica-endocrina.",
    },
    "dACC": {
        "name": "Corteza Cingulada Anterior Dorsal (BA24/32)",
        "short": "dACC",
        "coords": (0, 18, 36),
        "network": "Red de Saliencia (SN)",
        "function": "Detección de conflicto, asignación de esfuerzo cognitivo y transición entre redes.",
    },
    "Amygdala_L": {
        "name": "Amígdala Basolateral / Central Izq.",
        "short": "Amígdala Izq.",
        "coords": (-22, -4, -18),
        "network": "Circuito Límbico / Saliencia",
        "function": "Detección de amenaza, sesgo atencional negativo y activación del eje HHA.",
    },
    "Amygdala_R": {
        "name": "Amígdala Basolateral / Central Der.",
        "short": "Amígdala Der.",
        "coords": (22, -4, -18),
        "network": "Circuito Límbico / Saliencia",
        "function": "Reactividad emocional automática frente a estímulos aversivos.",
    },
    "Hippocampus_L": {
        "name": "Hipocampo / Giro Dentado Izq.",
        "short": "Hipocampo Izq.",
        "coords": (-28, -22, -14),
        "network": "Red por Defecto (DMN) / Memoria",
        "function": "Consolidación de memoria episódica, contextualización afectiva y retroalimentación negativa del cortisol.",
    },
    "Hippocampus_R": {
        "name": "Hipocampo / Giro Dentado Der.",
        "short": "Hipocampo Der.",
        "coords": (28, -22, -14),
        "network": "Red por Defecto (DMN) / Memoria",
        "function": "Neurogénesis adulta regulada por BDNF y memoria contextual.",
    },
    "NAcc_L": {
        "name": "Núcleo Accumbens / Estriado Ventral Izq.",
        "short": "NAcc Izq.",
        "coords": (-12, 10, -8),
        "network": "Circuito Mesolímbico de Recompensa",
        "function": "Motivación anticipatoria, valoración del esfuerzo y aprendizaje por refuerzo.",
    },
    "NAcc_R": {
        "name": "Núcleo Accumbens / Estriado Ventral Der.",
        "short": "NAcc Der.",
        "coords": (12, 10, -8),
        "network": "Circuito Mesolímbico de Recompensa",
        "function": "Tono hedónico dopaminérgico y vigor psicomotor.",
    },
    "PCC": {
        "name": "Corteza Cingulada Posterior / Precúneo",
        "short": "PCC / Precúneo",
        "coords": (0, -54, 28),
        "network": "Red Neuronal por Defecto (DMN)",
        "function": "Pensamiento autorreferencial, memoria autobiográfica y rumiación depresiva cuando está hiperacoplada.",
    },
    "Insula_L": {
        "name": "Ínsula Anterior Izq.",
        "short": "Ínsula Ant.",
        "coords": (-36, 16, 2),
        "network": "Red de Saliencia (SN)",
        "function": "Interocepción afectiva, fatiga somática y conmutador dinámico entre DMN y ECN.",
    },
}

# ==============================================================================
# 2. FENOTIPOS CLÍNICOS BASALES (SIN TRATAMIENTO - SEMANA 0)
# Valores Z de activación/metabolismo regional respecto a controles sanos (Z = 0.0)
# ==============================================================================
PHENOTYPES = {
    "TDM_Recurrente": {
        "label": "Trastorno Depresivo Mayor Recurrente (Episodio Agudo)",
        "code": "CIE-11: 6A71 / DSM-5-TR: 296.3x",
        "summary": (
            "Desregulación cortico-límbica aguda caracterizada por hiperactividad marcada de la amígdala y "
            "sgACC (BA25), hipofunción ejecutiva prefrontal (dlPFC), hiperconectividad de la Red por Defecto "
            "(rumiación) y reducción volumétrica hipocampal acumulativa por hipercortisolemia y caída de BDNF."
        ),
        "analogy": (
            "Analogía clínica: Un sistema de alarma contra incendios (amígdala y sgACC) disparado a máxima potencia "
            "mientras el panel central de control (dlPFC) tiene un corte de suministro y el circuito de audio interno "
            "(DMN) repite en bucle mensajes de amenaza y culpa."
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
            "DMN_Rumination": 0.88,      # PCC <-> sgACC (hiperacoplada)
            "TopDown_Control": 0.22,     # dlPFC <-> Amygdala (desacoplada)
            "Reward_Drive": 0.30,        # NAcc <-> dlPFC/dACC
            "Salience_Switch": 0.35,     # Insula <-> dACC
        },
        "baseline_clinical": {
            "madrs": 34.0,
            "bdnf_pct": 62.0,
            "cortisol_index": 1.68,
            "hippocampal_vol_pct": 91.5,  # Meta-análisis ENIGMA-MDD en recurrentes (~8-10% menor)
            "cognition": 38.0,
            "affective": 25.0,
            "somatic_sleep": 30.0,
            "social_work": 32.0,
        },
        "evidence_notes": (
            "ENIGMA-MDD (Schmaal et al., Mol Psychiatry): reducción significativa del volumen hipocampal "
            "(d = -0.14 a -0.20, más pronunciada en episodios recurrentes e inicio temprano) y adelgazamiento "
            "cortical en OFC, ACC e ínsula. Drysdale et al. (Nat Med) & Kaiser et al. (JAMA Psychiatry): "
            "hiperconectividad DMN e hipoconectividad fronto-parietal (ECN)."
        ),
    },
    "Distimia_TDP": {
        "label": "Trastorno Depresivo Persistente (Distimia Pura)",
        "code": "CIE-11: 6A72 / DSM-5-TR: 300.4",
        "summary": (
            "Disfunción neurobiológica crónica (>= 2 años) de bajo grado con predominio de hipofunción "
            "fronto-estriatal y mesolímbica (anhedonia anticipatoria, anergia y déficit motivacional dopaminérgico), "
            "menor tormenta amigdalar aguda que el TDM, pero rigidez persistente en la desconexión entre la Red "
            "de Saliencia y la Red de Control Ejecutivo."
        ),
        "analogy": (
            "Analogía clínica: A diferencia del incendio agudo del TDM, la distimia funciona como un motor operando "
            "durante años con bajo octanaje dopaminérgico y fricción constante: no siempre detiene el vehículo por completo, "
            "pero impide acelerar, disfrutar el trayecto o proyectar metas a futuro."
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
        "evidence_notes": (
            "Guías CANMAT & Jufe: la distimia presenta alta tasa de cronicidad, desesperanza aprendida y deterioro "
            "vincular acumulativo. La combinación de farmacoterapia con psicoterapia focalizada en patrones "
            "interpersonales y evitación (CBASP / Activación Conductual) supera a la monoterapia (Cuijpers et al.)."
        ),
    },
    "Doble_Depresion": {
        "label": "Doble Depresión (Episodio Depresivo Mayor sobre Distimia Basal)",
        "code": "CIE-11: 6A71 + 6A72 / DSM-5-TR: TDP con TDM intercurrente",
        "summary": (
            "Superposición de un episodio depresivo mayor agudo sobre un terreno distímico previo de años de evolución. "
            "Combina la hiperactividad límbica (amígdala/sgACC) con el agotamiento dopaminérgico estriatal (NAcc), "
            "mayor carga inflamatoria periférica (IL-6, TNF-alfa, PCR) y alto riesgo de recaída si no se alcanza "
            "remisión completa tanto del episodio agudo como del estado distímico basal."
        ),
        "analogy": (
            "Analogía clínica: Una tormenta eléctrica severa (episodio mayor) que descarga sobre un terreno ya "
            "erosionado e inundado durante años (distimia). Apagar solo los rayos no basta si no se reconstruye el "
            "drenaje basal."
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
        "evidence_notes": (
            "Keller et al. & Jufe: la doble depresión presenta menor tasa de recuperación espontánea, mayor frecuencia "
            "de síntomas residuales y requiere tratamiento combinado intensivo y profilaxis prolongada."
        ),
    },
}

# ==============================================================================
# 3. INTERVENCIONES FARMACOLÓGICAS Y PSICOTERAPÉUTICAS (STAHL + JUFE + CANMAT)
# ==============================================================================
INTERVENTIONS = {
    "ISRS_Escitalopram_Sertralina": {
        "name": "ISRS Selectivos (Escitalopram / Sertralina)",
        "category": "Primera Línea — Inhibidores Selectivos de Recaptación de Serotonina",
        "targets": "Bloqueo potente y selectivo de SERT (>80% ocupación en dosis terapéuticas). Sertralina añade inhibición débil de DAT y afinidad sigma-1.",
        "stahl_mechanism": (
            "Fase aguda (Sem 1-2): el bloqueo de SERT eleva 5-HT en el rafe somatodendrítico, activando autorreceptores "
            "5-HT1A inhibidores; el disparo neuronal aún no aumenta y la estimulación transitoria de receptores 5-HT2C "
            "en amígdala puede causar inquietud inicial. Fase adaptativa (Sem 3-6): desensibilización e internalización "
            "de autorreceptores 5-HT1A somatodendríticos, liberación sostenida de 5-HT en corteza prefrontal, amígdala "
            "e hipocampo, y activación de cascada Gs -> AMPc -> PKA -> CREB -> transcripción de BDNF y receptor TrkB."
        ),
        "jufe_clinical": (
            "Jufe destaca a escitalopram (mayor selectividad serotoninérgica, bajo potencial de interacción CYP) y "
            "sertralina (perfil favorable en comorbilidad cardiovascular y leve aporte dopaminérgico por DAT) como "
            "pilares de primera línea. Precaución en titulación gradual durante los primeros 7-10 días para evitar "
            "activación ansiosa inicial y abandono precoz."
        ),
        "circuit_modulation": {
            "dlPFC_L": +0.62,
            "dlPFC_R": +0.58,
            "sgACC": -0.78,
            "dACC": +0.52,
            "Amygdala_L": -0.82,
            "Amygdala_R": -0.80,
            "Hippocampus_L": +0.68,
            "Hippocampus_R": +0.66,
            "NAcc_L": +0.35,  # Menor impacto directo en anhedonia dopaminérgica pura
            "NAcc_R": +0.35,
            "PCC": -0.68,
            "Insula_L": -0.65,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.68,
            "TopDown_Control": +0.62,
            "Reward_Drive": +0.36,
            "Salience_Switch": +0.55,
        },
        "onset_speed": "standard",  # Semanas 3-6
        "adverse_profile": "Náuseas transitorias (5-HT3 intestinal), disfunción sexual (5-HT2A/2C espinal), embotamiento afectivo residual en ~15-20% si la dosis es alta.",
        "clinical_pearls": "Si persiste anhedonia o apatía tras 8 semanas pese a mejoría de tristeza/ansiedad, considerar cambio o potenciación dopaminérgica/noradrenérgica (Stahl: 'embotamiento serotoninérgico sobre vías dopaminérgicas mesocorticales').",
    },
    "IRSN_Venlafaxina_Duloxetina": {
        "name": "IRSN Duales (Venlafaxina XR / Duloxetina)",
        "category": "Primera Línea — Inhibidores Duales de Serotonina y Noradrenalina",
        "targets": "Inhibición de SERT y NET. Venlafaxina muestra reclutamiento secuencial dosis-dependiente (5-HT a 75 mg; 5-HT + NA >= 150-225 mg). Duloxetina ejerce bloqueo dual equilibrado desde 60 mg.",
        "stahl_mechanism": (
            "Además de la cascada serotoninérgica límbica, el bloqueo de NET en corteza prefrontal (donde escasea DAT, "
            "por lo que NET recaptura tanto noradrenalina como dopamina) incrementa simultáneamente NA y DA en dlPFC. "
            "En vías descendentes espinales (sustancia gris periacueductal -> asta dorsal), modula el dolor somático "
            "asociado a la depresión."
        ),
        "jufe_clinical": (
            "Jufe señala su utilidad superior cuando coexisten fatiga marcada, inhibición psicomotora o síntomas "
            "dolorosos somáticos. Requiere control de tensión arterial en dosis altas de venlafaxina (>225 mg/día) "
            "y descenso gradual estricto por vida media corta para evitar síndrome de discontinuación."
        ),
        "circuit_modulation": {
            "dlPFC_L": +0.76,
            "dlPFC_R": +0.72,
            "sgACC": -0.76,
            "dACC": +0.68,
            "Amygdala_L": -0.76,
            "Amygdala_R": -0.74,
            "Hippocampus_L": +0.70,
            "Hippocampus_R": +0.68,
            "NAcc_L": +0.54,
            "NAcc_R": +0.52,
            "PCC": -0.66,
            "Insula_L": -0.72,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.66,
            "TopDown_Control": +0.72,
            "Reward_Drive": +0.52,
            "Salience_Switch": +0.65,
        },
        "onset_speed": "standard",
        "adverse_profile": "Sudoración, boca seca, constipación, posible elevación de TA diastólica (venlafaxina dosis altas), síntomas de discontinuación si se omite toma.",
        "clinical_pearls": "Especialmente indicado en episodios depresivos recurrentes con componente melancólico, fatiga intensa o dolor crónico comórbido.",
    },
    "Vortioxetina": {
        "name": "Vortioxetina (Modulador Multimodal Serotoninérgico)",
        "category": "Primera Línea — Antidepresivo Multimodal con Eficacia Procognitiva Directa",
        "targets": "Inhibición de SERT + agonismo pleno 5-HT1A + agonismo parcial 5-HT1B + antagonismo 5-HT3, 5-HT7 y 5-HT1D.",
        "stahl_mechanism": (
            "Según Stahl, el bloqueo de interneuronas GABAérgicas que expresan receptores 5-HT3 y 5-HT7 desinhibe la "
            "liberación cortical e hipocampal de glutamato, acetilcolina, noradrenalina, dopamina e histamina. Esto "
            "produce una restauración directa de la función ejecutiva y la velocidad de procesamiento independiente "
            "del mero alivio del ánimo triste."
        ),
        "jufe_clinical": (
            "Destacada en las actualizaciones de Jufe y guías CANMAT como opción de elección cuando existen síntomas "
            "cognitivos residuales ('niebla mental', déficit atencional y de memoria de trabajo), baja incidencia de "
            "disfunción sexual y mínimo aumento de peso."
        ),
        "circuit_modulation": {
            "dlPFC_L": +0.86,
            "dlPFC_R": +0.84,
            "sgACC": -0.72,
            "dACC": +0.78,
            "Amygdala_L": -0.72,
            "Amygdala_R": -0.70,
            "Hippocampus_L": +0.82,
            "Hippocampus_R": +0.80,
            "NAcc_L": +0.58,
            "NAcc_R": +0.56,
            "PCC": -0.70,
            "Insula_L": -0.62,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.70,
            "TopDown_Control": +0.84,
            "Reward_Drive": +0.58,
            "Salience_Switch": +0.72,
        },
        "onset_speed": "standard",
        "adverse_profile": "Náuseas dosis-dependientes en la primera semana (administración con alimentos mejora tolerabilidad); mínima disfunción sexual.",
        "clinical_pearls": "Fármaco de alto valor en pacientes jóvenes o activos laboral/académicamente con distimia o TDM recurrente donde la disfunción cognitiva impide la reinserción funcional.",
    },
    "Bupropion_NDRI": {
        "name": "Bupropión XL (Inhibidor de Recaptación de NA y DA — NDRI)",
        "category": "Primera Línea / Potenciación — Perfil Activador y Anti-Anhedónico",
        "targets": "Inhibición de DAT y NET (vía metabolito hidroxibupropión), sin acción serotoninérgica directa.",
        "stahl_mechanism": (
            "Incrementa el tono dopaminérgico en el circuito mesolímbico (área tegmental ventral -> núcleo accumbens) "
            "y mesocortical (dlPFC), atacando directamente el déficit motivacional, la anhedonia anticipatoria y la "
            "fatiga. Al carecer de agonismo 5-HT2A/2C, no genera disfunción sexual ni embotamiento afectivo."
        ),
        "jufe_clinical": (
            "Jufe subraya su rol estratégico en distimia con predominio de apatía/anergia y como estrategia de "
            "combinación con ISRS para revertir síntomas residuales motivacionales o efectos adversos sexuales. "
            "Contraindicado en antecedentes de convulsiones, bulimia/anorexia nerviosa activa o abstinencia alcohólica."
        ),
        "circuit_modulation": {
            "dlPFC_L": +0.78,
            "dlPFC_R": +0.74,
            "sgACC": -0.52,
            "dACC": +0.72,
            "Amygdala_L": -0.48,
            "Amygdala_R": -0.46,
            "Hippocampus_L": +0.58,
            "Hippocampus_R": +0.56,
            "NAcc_L": +0.88,
            "NAcc_R": +0.86,
            "PCC": -0.55,
            "Insula_L": -0.50,
        },
        "conn_modulation": {
            "DMN_Rumination": -0.54,
            "TopDown_Control": +0.74,
            "Reward_Drive": +0.88,
            "Salience_Switch": +0.68,
        },
        "onset_speed": "standard",
        "adverse_profile": "Insomnio inicial si se administra tarde, sequedad bucal, inquietud leve; reducción dosis-dependiente del umbral convulsivo (>450 mg/día).",
        "clinical_pearls": "En distimia pura con anhedonia y anergia sin ansiedad severa, suele mostrar mejor respuesta subjetiva de vitalidad que un ISRS puro.",
    },
    "Potenciacion_Litio_Aripiprazol": {
        "name": "Potenciación (ISRS/IRSN + Litio o Aripiprazol dosis bajas)",
        "category": "Segunda Línea / Depresión Resistente (TRD) y Profilaxis de Recurrencias",
        "targets": "Litio: inhibición de GSK-3beta e inositol monofosfatasa. Aripiprazol (2-10 mg): agonismo parcial D2/D3 y 5-HT1A + antagonismo 5-HT2A.",
        "stahl_mechanism": (
            "El litio bloquea la enzima pro-apoptótica GSK-3beta, potenciando la señalización Wnt/beta-catenina y "
            "el incremento de volumen de sustancia gris en hipocampo y corteza cingulada anterior, además de ejercer "
            "un efecto anti-suicida específico independiente del efecto antidepresivo. Aripiprazol en dosis bajas estabiliza "
            "la transmisión dopaminérgica estriatal y bloquea receptores 5-HT2A/5-HT7."
        ),
        "jufe_clinical": (
            "Tanto CANMAT (Nivel 1 de evidencia) como Jufe posicionan al aripiprazol (2-10 mg/día) y al litio (litemia "
            "0.6-0.8 mEq/L) como las estrategias de potenciación con mayor respaldo en respuesta incompleta y prevención "
            "de recaídas en TDM recurrente grave."
        ),
        "circuit_modulation": {
            "dlPFC_L": +0.84,
            "dlPFC_R": +0.82,
            "sgACC": -0.86,
            "dACC": +0.78,
            "Amygdala_L": -0.85,
            "Amygdala_R": -0.84,
            "Hippocampus_L": +0.90,
            "Hippocampus_R": +0.88,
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
        "adverse_profile": "Aripiprazol: acatisia leve dosis-dependiente. Litio: poliuria/polidipsia, temblor fino; requiere monitoreo de litemia, función renal y TSH.",
        "clinical_pearls": "En TDM recurrente con ideación suicida persistente o múltiples recaídas previas, la potenciación con litio ofrece protección neuroestructural y reducción demostrada de mortalidad.",
    },
    "Esketamina_Glutamatergica": {
        "name": "Esketamina Intranasal / Ketamina (Modulación Glutamatérgica Rápida)",
        "category": "Depresión Resistente al Tratamiento (TRD) / Riesgo Agudo",
        "targets": "Antagonismo no competitivo del receptor NMDA en interneuronas GABAérgicas corticales.",
        "stahl_mechanism": (
            "Al bloquear receptores NMDA en interneuronas GABAérgicas tónicamente activas, genera una ráfaga rápida "
            "de glutamato cortical que activa receptores postsinápticos AMPA -> despolarización -> entrada de Ca2+ "
            "vía canales L-VDCC -> liberación rápida de BDNF -> activación de TrkB y vía mTORC1 -> sinaptogénesis "
            "de espinas dendríticas en dlPFC e hipocampo en 24-72 horas."
        ),
        "jufe_clinical": (
            "Indicada en TDM resistente (fallo a >= 2 antidepresivos en dosis y tiempo adecuados) o urgencia depresiva "
            "con ideación suicida grave, siempre combinada con un antidepresivo oral de base y bajo supervisión médica "
            "en entorno clínico."
        ),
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
        "adverse_profile": "Disociación transitoria (30-90 min post-dosis), elevación transitoria de TA, mareos, sedación; requiere monitoreo de signos vitales durante 2 horas.",
        "clinical_pearls": "Su mecanismo demuestra que la depresión grave es fundamentalmente una sinaptopatía reversible: restaura espinas dendríticas en días donde las monoaminas tardan semanas.",
    },
    "Combinado_Farmaco_Psicoterapia": {
        "name": "Terapia Combinada: Farmacoterapia + Psicoterapia (TCC / CBASP)",
        "category": "Estándar de Oro en TDM Recurrente Moderado-Grave y Distimia",
        "targets": "Acción sinérgica Bottom-Up (monoaminas/BDNF límbico) + Top-Down (reestructuración ejecutiva prefrontal y aprendizaje interpersonal).",
        "stahl_mechanism": (
            "Los estudios de neuroimagen funcional (Goldapple et al.; DeRubeis et al.) demuestran vías complementarias: "
            "el fármaco atenúa primariamente la hiperreactividad límbica/subcortical (amígdala, tronco, ínsula), "
            "mientras que la TCC y el CBASP (Sistema de Psicoterapia de Análisis Cognitivo-Conductual, específico "
            "para depresión crónica/distimia) fortalecen el acoplamiento inhibitorio dlPFC -> amígdala y modifican "
            "esquemas de desesperanza aprendida."
        ),
        "jufe_clinical": (
            "Consenso unánime (CANMAT, APA, Jufe, meta-análisis de Cuijpers): en distimia y TDM recurrente grave, "
            "la combinación de antidepresivo + psicoterapia basada en evidencia logra tasas de remisión sostenida "
            "superiores (~65-75%) y reduce a la mitad el riesgo de recaída tras el alta en comparación con cada modalidad aislada."
        ),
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
        "adverse_profile": "Sin efectos adversos farmacológicos adicionales; requiere compromiso activo del paciente y alianza terapéutica sostenida.",
        "clinical_pearls": "En distimia de inicio temprano, el fármaco corrige el sustrato neuroquímico de anergia para que el paciente pueda ejecutar las tareas conductuales e interpersonales del CBASP.",
    },
}

# ==============================================================================
# 4. CURVAS TEMPORALES DE RESPUESTA NEUROBIOLÓGICA (SEMANA 0 A SEMANA 52)
# ==============================================================================
TIMEPOINTS = {
    0: {"label": "Semana 0 (Basal sin tratamiento)", "weeks": 0},
    2: {"label": "Semana 2 (Ocupación receptora / Fase aguda)", "weeks": 2},
    6: {"label": "Semana 6 (Desensibilización 5-HT1A / Inicio BDNF)", "weeks": 6},
    12: {"label": "Semana 12 (Remisión clínica y sinaptogénesis)", "weeks": 12},
    52: {"label": "Semana 52 (Mantenimiento y neuroprotección)", "weeks": 52},
}

def compute_temporal_factor(weeks: int, onset_speed: str) -> float:
    """
    Calcula el factor de progreso neurobiológico [0.0 a 1.0] respetando la farmacodinamia real:
    - standard (ISRS/IRSN/Vortioxetina/Bupropión): retardo de 2 semanas por autorreceptores,
      meseta terapéutica entre semanas 6 y 12, consolidación estructural a semana 52.
    - fast_aug (Potenciación con Aripiprazol/Litio sobre base): respuesta acelerada en sem 2-4.
    - ultra_fast (Esketamina/Ketamina): sinaptogénesis AMPA/mTOR en días, consolidación posterior.
    """
    if weeks <= 0:
        return 0.0
    if onset_speed == "ultra_fast":
        mapping = {2: 0.68, 6: 0.85, 12: 0.95, 52: 1.00}
    elif onset_speed == "fast_aug":
        mapping = {2: 0.45, 6: 0.80, 12: 0.94, 52: 1.00}
    else:  # standard
        mapping = {2: 0.16, 6: 0.68, 12: 0.92, 52: 1.00}
    return mapping.get(weeks, min(1.0, weeks / 12.0))


def simulate_brain_state(phenotype_key: str, intervention_key: str, weeks: int) -> dict:
    """
    Calcula el estado completo de activación nodal (Z-scores), conectividad de redes,
    biomarcadores (BDNF, cortisol, volumen hipocampal) e indicadores funcionales integrales.
    """
    pheno = PHENOTYPES[phenotype_key]
    interv = INTERVENTIONS[intervention_key]
    tf = compute_temporal_factor(weeks, interv["onset_speed"])

    current_z = {}
    for node_id, base_val in pheno["baseline_z"].items():
        mod_fraction = interv["circuit_modulation"][node_id]
        # El tratamiento desplaza el Z-score anormal hacia la eutimia (Z = 0.0)
        new_val = base_val * (1.0 - mod_fraction * tf)
        # Fenómeno real de semana 2 en ISRS: ligera reactividad amigdalar transitoria antes de desensibilizar 5-HT1A
        if weeks == 2 and interv["onset_speed"] == "standard" and "Amygdala" in node_id and "ISRS" in intervention_key:
            new_val = base_val * 1.05
        current_z[node_id] = round(float(new_val), 2)

    # Conectividad funcional [0 a 1]
    base_conn = pheno["baseline_connectivity"]
    mod_conn = interv["conn_modulation"]
    current_conn = {}
    for net_key, base_c in base_conn.items():
        delta = mod_conn[net_key] * tf
        if delta < 0:
            # Reducción de hiperconectividad patológica (ej. rumiación DMN) hacia rango fisiológico (~0.28)
            target = 0.28
            val = base_c - (base_c - target) * abs(delta)
        else:
            # Restauración de conectividad ejecutiva/recompensa hacia rango fisiológico (~0.85)
            target = 0.86
            val = base_c + (target - base_c) * delta
        current_conn[net_key] = round(float(np.clip(val, 0.05, 0.98)), 2)

    # Indicadores clínicos y biomarcadores
    b_clin = pheno["baseline_clinical"]
    overall_efficacy = float(np.mean(list(interv["circuit_modulation"].values())))
    recovery = overall_efficacy * tf

    madrs = round(max(4.0, b_clin["madrs"] * (1.0 - 0.84 * recovery)), 1)
    bdnf_pct = round(min(104.0, b_clin["bdnf_pct"] + (100.0 - b_clin["bdnf_pct"]) * recovery * 1.05), 1)
    cortisol_idx = round(max(0.95, b_clin["cortisol_index"] - (b_clin["cortisol_index"] - 1.0) * recovery), 2)
    # La recuperación volumétrica hipocampal requiere tiempo prolongado (sem 12 a 52)
    struct_tf = 0.0 if weeks < 6 else (0.35 if weeks == 6 else (0.72 if weeks == 12 else 1.0))
    hipp_vol = round(
        min(99.5, b_clin["hippocampal_vol_pct"] + (99.0 - b_clin["hippocampal_vol_pct"]) * overall_efficacy * struct_tf),
        1,
    )

    # Dimensiones funcionales integrales [0 a 100%]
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


def get_longitudinal_trajectories(phenotype_key: str) -> pd.DataFrame:
    """
    Genera curvas de evolución a 24 meses comparando:
    1) Sin tratamiento / abandono precoz (fenómeno de kindling y pérdida hipocampal).
    2) Monoterapia sostenida hasta remisión completa.
    3) Terapia combinada (Fármaco + Psicoterapia) con profilaxis (CANMAT / Jufe).
    """
    months = np.arange(0, 25, 1)
    base_madrs = PHENOTYPES[phenotype_key]["baseline_clinical"]["madrs"]

    # Trayectoria 1: Suspensión precoz al mes 2 (recaída por kindling - STAR*D)
    madrs_early_stop = []
    hipp_early_stop = []
    base_hipp = PHENOTYPES[phenotype_key]["baseline_clinical"]["hippocampal_vol_pct"]

    for m in months:
        if m == 0:
            madrs_early_stop.append(base_madrs)
            hipp_early_stop.append(base_hipp)
        elif m <= 2:
            madrs_early_stop.append(base_madrs * (1 - 0.35 * (m / 2)))
            hipp_early_stop.append(base_hipp)
        elif m <= 5:
            # Rebote y recaída tras suspensión antes de consolidar neuroplasticidad
            madrs_early_stop.append(base_madrs * (0.65 + 0.38 * ((m - 2) / 3)))
            hipp_early_stop.append(base_hipp - 0.12 * (m - 2))
        else:
            # Curso fluctuante crónico / nuevo episodio recurrente
            wave = 3.5 * np.sin((m - 5) * 0.7)
            madrs_early_stop.append(min(44.0, base_madrs * 0.96 + wave))
            hipp_early_stop.append(max(85.0, base_hipp - 0.12 * 3 - 0.08 * (m - 5)))

    # Trayectoria 2: Monoterapia farmacológica sostenida
    madrs_mono = [
        max(6.5, base_madrs * np.exp(-0.34 * m) + 5.5 * (1 - np.exp(-0.34 * m)) + (1.2 if m in [11, 18] else 0.0))
        for m in months
    ]
    hipp_mono = [
        min(98.5, base_hipp + (98.0 - base_hipp) * (1 - np.exp(-0.18 * m)))
        for m in months
    ]

    # Trayectoria 3: Terapia combinada (Fármaco + TCC/CBASP) + Mantenimiento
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


# ==============================================================================
# 5. CASOS CLÍNICOS DE ATENEO INTERDISCIPLINARIO
# ==============================================================================
CLINICAL_CASES = {
    "Caso 1 — Distimia Pura de Inicio Temprano": {
        "phenotype": "Distimia_TDP",
        "recommended_intervention": "Combinado_Farmaco_Psicoterapia",
        "vignette": (
            "Mujer de 29 años, arquitecta. Consulta por 'sentirse apagada, sin energía ni ilusión desde la adolescencia'. "
            "Niega episodios agudos de llanto inconsolable o ideación suicida estructurada, pero refiere fatiga diaria, "
            "anhedonia anticipatoria, hipersomnia leve, autocrítica crónica y aislamiento vincular progresivo (> 8 años). "
            "MADRS basal: 22/60. Sin antecedentes de manía/hipomanía."
        ),
        "discussion_points": [
            "Diferenciar distimia de rasgos depresivos de personalidad: la respuesta neurobiológica y funcional al tratamiento demuestra su naturaleza de trastorno afectivo crónico.",
            "En circuitos fronto-estriatales hipofuncionantes (NAcc Z = -1.95), un fármaco con perfil dopaminérgico/noradrenérgico (Bupropión) o multimodal (Vortioxetina) combinado con CBASP rompe el ciclo de desesperanza aprendida.",
            "Duración mínima recomendada de mantenimiento: al menos 2 años tras alcanzar remisión funcional (Jufe / CANMAT).",
        ],
    },
    "Caso 2 — TDM Recurrente (4to Episodio) con Rumiación Severa": {
        "phenotype": "TDM_Recurrente",
        "recommended_intervention": "Potenciacion_Litio_Aripiprazol",
        "vignette": (
            "Varón de 44 años, docente. Cuarto episodio depresivo mayor en 11 años tras suspender escitalopram por cuenta "
            "propia hace 4 meses al sentirse 'ya curado'. Presenta despertar precoz, pérdida de 5 kg, rumiación culposa "
            "constante, enlentecimiento psicomotor y déficit de memoria reciente. MADRS basal: 35/60."
        ),
        "discussion_points": [
            "Evidencia de neuroprogresión y fenómeno de kindling: cada episodio sin profilaxis acorta el intervalo libre y reduce volumen hipocampal (ENIGMA-MDD).",
            "Con >= 3 episodios previos, las guías CANMAT y Jufe indican tratamiento de mantenimiento prolongado o indefinido.",
            "Si la respuesta a monoterapia es parcial, la potenciación con aripiprazol (2-5 mg) o litio restaura el control prefrontal y ejerce neuroprotección.",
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
            "La remisión sintomática parcial (MADRS > 10) es el principal predictor de recaída en el estudio STAR*D.",
            "El cambio (switch) a vortioxetina desinhibe glutamato y acetilcolina en dlPFC e hipocampo vía antagonismo 5-HT3/5-HT7, resolviendo la disfunción ejecutiva sin sedación.",
        ],
    },
}
