# Gemelo Digital Neurobiológico y Psicofarmacológico: TDM Recurrente y Distimia

**Autor:** Dr. Franco Nicolás Ponce Labella — Médico Residente de Psiquiatría

Aplicación web interactiva de nivel de congreso médico desarrollada en Python y Streamlit para el análisis, enseñanza y discusión interdisciplinaria del **Trastorno Depresivo Mayor Recurrente (TDM-R)**, el **Trastorno Depresivo Persistente (Distimia)** y la **Doble Depresión**.

## Características Principales

1. **Visor Neuroanatómico 3D Interactivo (Espacio MNI152) y Cortes Ortogonales T1 + fMRI:**
   - Renderizado bilateral tridimensional con mapas estadísticos continuos (*Z-scores*) proyectados sobre nodos cortico-límbicos reales (`dlPFC`, `sgACC / BA25`, `dACC`, `Amígdala`, `Hipocampo`, `Núcleo Accumbens`, `PCC / Precúneo`, `Ínsula Anterior`).
   - Tractos dinámicos de conectividad funcional que reflejan la hiperconectividad de la Red Neuronal por Defecto (rumiación) y la recuperación del control ejecutivo *top-down*.
2. **Simulador Farmacodinámico y Temporal (Semana 0 a Semana 52):**
   - Modela el retardo terapéutico por desensibilización de autorreceptores $5\text{-HT}_{1\text{A}}$, la cascada intracelular $\text{AMPc} \rightarrow \text{CREB} \rightarrow \text{BDNF} \rightarrow \text{TrkB}$ (Stahl) y los criterios clínicos de selección, titulación y mantenimiento (Jufe / CANMAT).
   - Incluye ISRS, IRSN, Vortioxetina, Bupropión, Potenciación con Litio/Aripiprazol, Esketamina y Terapia Combinada (Fármaco + TCC/CBASP).
3. **Curvas de Neuroprogresión a 24 Meses e Impacto Integral:**
   - Contrasta el fenómeno de *kindling* y pérdida volumétrica hipocampal (ENIGMA-MDD) tras la suspensión precoz frente a la neuroprotección sostenida, evaluando 4 esferas funcionales (cognitiva, afectiva-motivacional, somática/cronobiológica y vincular/socio-ocupacional).
4. **Locución Clínica Natural y Centro de Descargas Integrado:**
   - Incluye narración clínica explicativa para presentaciones en vivo y una pestaña dedicada para descargar directamente desde la web el **Informe Técnico en PDF**, la **Matriz Neurofuncional en CSV** y el **paquete completo de código fuente para GitHub**.

## Estructura del Repositorio

```text
neurosimulador_tdm_distimia/
├── .streamlit/
│   └── config.toml          # Tema oscuro de grado clínico/congreso
├── app.py                   # Interfaz principal Streamlit y arquitectura de pestañas
├── clinical_engine.py       # Motor neurobiológico, farmacodinámico y trayectorias
├── neuro_visualizer.py      # Renderizado 3D MNI152 y cortes ortogonales T1+fMRI
├── export_module.py         # Generador de informes PDF, locución clínica y exportación
├── requirements.txt         # Dependencias verificadas
└── README.md                # Documentación técnica
```

## Instalación y Despliegue Local o en Streamlit Cloud

```bash
git clone https://github.com/tu-usuario/neurosimulador-tdm-distimia.git
cd neurosimulador-tdm-distimia
pip install -r requirements.txt
streamlit run app.py
```

## Aviso Médico-Legal

Esta herramienta tiene fines exclusivamente académicos, docentes y de investigación clínica. No constituye un dispositivo médico diagnóstico ni reemplaza el criterio clínico o la prescripción de un médico especialista.
