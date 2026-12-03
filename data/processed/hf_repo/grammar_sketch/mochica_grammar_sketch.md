# Mochica / Muchik Grammatical & Phonological Sketch (`omc` / `moch1259`)

Síntesis estructurada para normalización ortográfica, glosado Leipzig IGT y prefijo KV-Cache, basada en **Eloranta-Barrera (2020)**, **Huamanchumo de la Cuba (2024)**, **Cerrón-Palomino (1995)**, **Torero (1997, 2002)** y **Hovdhaugen (2004)**.

---

## 1. Filiación y contexto histórico
- **Identificadores:** ISO 639-3 `omc`, Glottocode `moch1259`, coordenadas Glottolog `(-8.01667, -79.0)`.
- **Clasificación:** Lengua aislada extinta de la costa norte del Perú (Lambayeque, Trujillo, Reque, Eten), distinta del *quingnam* y del *sechurano*, aunque en contacto histórico con el quechua antes y después de la conquista (Cerrón-Palomino 1995; Indiana 2016).
- **Fuentes primarias:** Oré (1607, *Rituale*), Carrera (1644, *Arte de la lengua yunga*; reed. Altieri 1939), Martínez Compañón (s. XVIII), Middendorf (1892, *Das Muchik*), Brüning (1905–1924, Eten).

## 2. Fonología y correspondencias ortográficas multi-fuente
- **Sistema vocálico (6 vocales):** `/a, e, i, o, u/` + la **sexta vocal** (unificada como `/ɨ/` en `orthography_rules.json`; interpretada como `/ø/` por Cerrón-Palomino 1995, `/ɨ/` vs `/ə/` por Torero 1997 y Salas/Hovdhaugen/Eloranta).
  - Oré (1607): representada irregularmente como `<u>` / `<o>`.
  - Carrera (1644): ligadura latina `<æ>` / `<œ>` (ej. `<pæp>` 'hilo' vs `<pup>` 'palo/madera'; `<læc>` 'agua').
  - Middendorf (1892): «diptongos impuros» **`<ů>`** y **`<ä>`** (además de `<ö>`/`<ü>`), ej. `<äp>` 'ají', `<lök>` 'agua'.
  - Brüning (s. XX): **`<ů>`** (descrita como *ui* gutural).
- **Segmentos consonánticos diagnósticos:**
  - **Fricativa bilabial `/ɸ/` (`<f>`):** segmento prototípico del mochica, ajeno al quechua/aimara (Cerrón-Palomino 1995:97). En el mochica tardío de Middendorf (1892:47; Huamanchumo 2024:163) se lenifica hacia `<w>` (`ef` → `äw` 'padre'; `ñofan` → `ñowan` 'persona').
  - **Vibrante múltiple `/r/` (`<rr>`):** indicador fonológico característico (Cerrón-Palomino 1995:118).
  - **Fricativa postalveolar `/ʃ/`:** `<x>` en Carrera ↔ `<sch>` en Middendorf/Brüning (`xllang` ↔ `schlang` 'sol').
  - **Nasal velar `/ŋ/`:** `<ñg>` / `<ng>` en Carrera y Middendorf (`eng` ↔ `eñg` 'madre').
  - **Aproximante palatal `/j/`:** `<i>` no nuclear en posición `V_#` (`<ai->`, `<pei>`) y `V_C` (`<uiz>`, `<eiñ>`, `<eiz>`) (Hovdhaugen 2004; Eloranta 2020:100–101).

## 3. Morfosintaxis clave (Eloranta-Barrera 2020)
- **Posesión inalienable y «segundo nominativo» (estado constructo):** sustantivos obligatoriamente poseídos requieren el sufijo derelacional `<-quic>` (`DEREL`) cuando aparecen sin poseedor (Eloranta 2020, Cap. 6).
- **Sufijos oblicuos / de caso:** `<-ær(o)>`, `<-ng>`, `<-e>`, `<-i>`, `<-u>`, `<-æ>`, `<-en>` (Eloranta 2020:149–156), además de posposiciones locativas derivadas de partes del cuerpo (ej. `nic` `LOC`).
- **Pronombres y clíticos personales:** clíticos `eiñ` (1SG), `az` (2SG), `æng` (3SG); posesivo `mœich` (1PL); relativo `<can>` / `<canang>`.
- **Tiempo/Modo verbal:** partícula de futuro `<ca>`, verbo de movimiento `<t->` ('ir'), modo optativo.
- **Clasificadores numerales:** sistema especializado para contar en pares, decenas, centenas, millares, veces y clasificadores mensurales (Eloranta 2020, Cap. 8).
