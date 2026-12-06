# LoRA-Faltung fuer Strata-Split (Patch)

LoRA-Adapter werden auf GGUF-Ebene ins Modell **gefaltet** — der Serve braucht
danach keine LoRA-Kenntnis, er laedt eine normale GGUF-Datei. Das ersetzt das
torch-basierte Fusen und funktioniert auf Quantisaten (IQ3_S, IQ3_XXS, …):
gemischte IQ-Dateien werden beim Laden intern konvertiert, Q8_0/F32-Basen
bleiben bit-exakt.

## Was der Patch fuegt hinzu (7 Dateien, +1315/−31)

- `engine/src/split/src/gguf.{cpp,hpp}`: `Gguf::apply_lora` (Faltung, dichte
  Tensoren), `Gguf::write_gguf` (GGUF-Schreiber, erhaelt Tokenizer-Arrays,
  wirft Shard-Buchhaltung weg), `Gguf::set_str` (Metadata setzen).
  Gehaertet (Haertung v1, 53 Pruefungen): Überschreibschutz auf Output und
  alle Quell-Shards (auch via Hardlink/Symlink), Alpha-Validierung
  (fehlt/0/negativ/NaN/Inf/Underflow/bool/Array), Adapter-Integritaet
  (leer, Waisen, unbekannte Namen, F16, nicht-finite Daten), Shard-Integritaet
  (Index/Anzahl/Tensor-Zaehlung/Duplikate/Konflikte/Fehlstellen),
  Q8-Range-Check, GGUF-Versions-Check, atomare Schreibung mit
  Aufraeumen bei Schreibfehler, Parallel-Schreiber ohne Clobber.
  write_gguf erhaelt die urspruengliche Tensor-Reihenfolge der Datei
  (kein Alphabetisieren): Packs verweisen mit absoluten Byte-Offsets auf
  das native GGUF (`native_experts.txt`); ein umsortiertes Falt-Ergebnis
  lehnt die Engine mit `ArenaExpertSource: ... does not match the model`
  ab. Regressionstest in `lora_hardening.py` (54 Pruefungen).
- `engine/src/split/tools/lora_check.cpp`: f32-Dumps zum Vergleich Original
  vs. gefaltet (auch mit leerem Adapter = Werttreue-Beweis).
- `engine/src/split/tools/lora_gguf_patch.cpp`: das Werkzeug.
  `lora_gguf_patch BASIS_SHARD ADAPTER OUT [MODEL_NAME]` —
  `MODEL_NAME` schreibt `general.name`, damit eine gefaltete Traum-Version
  unter eigenem Namen adressierbar ist (Engine >= 0.1.66 prueft Modellnamen).
- `engine/tests/split/lora_synth.py`, `lora_roundtrip.py`,
  `lora_hardening.py`: synthetische Bit-exakt-Tests plus 53
  Haertungspruefungen (brauchen nur `uv`).

## Anwenden

    ./apply_patch.sh check ~/strata     # prueft nur
    ./apply_patch.sh apply ~/strata     # wendet an (uncommitted)
    ./build_tools.sh  ~/strata          # baut engine/build-tools/{lora_check,lora_gguf_patch}
    ./run_tests.sh    ~/strata          # beide Tests müssen RESULT: ALL OK sagen

Basis: `lora/BASE.txt`. Upstream aendert `gguf.cpp/.hpp` seit v0.2.21 nicht
mehr — der Patch laeuft daher auch auf deutlich neueren Staenden. Pruefen
kostet eine Sekunde: `apply_patch.sh check`.

Optional kompiliert der Patch auch in die volle Split-Engine
(`-DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_CARDS=4 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared`,
Ziel `strata-split-4`; danach zeigt `nm -C <binary> | grep apply_lora` ihn).
Zum Falten selbst reicht das eigenstaendige Werkzeug — die Engine muss den
Patch **nicht** enthalten, sie laedt nur die fertige Datei.

## Live-Nachweis auf 16gb (06.12.2026)

Erster echter Serve-Test der Faltung an einem Produktivmodell, ohne Internet:

- Basis: `trunk40-UD-IQ3_XXS.gguf` (16 728 177 792 Byte, qwen4exp_q4_lite,
  1021 Tensoren), Smoke-Adapter 164 224 Byte (rank 4, alpha 4, ein Tensor
  `blk.11.attn_q.weight`, 2048x8192, Q8_0).
- Faltung: 1 Tensor gefaltet, 1021 geschrieben, Laufzeit 1 m 41 s, reine CPU.
- Engine-Laden: Pack mit `native_experts.txt` akzeptiert, status `loaded`,
  262 144 Kontext, 15 376 MiB VRAM (RTX A4000 16 GB).
- Antwort: kohaerent, nahezu wortgleich mit der Baseline-Antwort derselben
  Engine (Smoke-Adapter ist untrainiert, beweist den Mechanismus, nicht die
  Qualitaet).
- Dabei gefunden und behoben: Alphabetisieren der Tensoren in `write_gguf`
  (siehe oben) — ohne den Fix bricht jeder Serve mit Pack.

## Grenzen (absichtsvoll)

- Nur dichte Tensoren. MoE-Experten (`*_exps.weight`), `token_embd` und
  `output` werden von `apply_lora` verweigert (Print "frozen").
- Basistensoren: Q8_0/F32 direkt; gemischte IQ-Dateien (IQ2_S/IQ3_XXS/IQ3_S/
  Q2_0) werden beim Laden konvertiert. Reine Q4_K_M-Basen werden abgelehnt.
- Ein Fold schreibt eine Vollgroessen-Kopie der Basis — Platz vorher pruefen.
- Bei Shard-Modellen (native_experts.txt zeigt auf Original-Shards): die
  Original-Shards neben der gefalteten Datei lassen (Symlinks genuegen).

## Doku und Begleitmaterial

- `docs/STRATA-LoRA-upstream-proposal.md`: Upstream-Vorschlag (englisch,
  Validierungsdaten vom 06.12.2026: Real-Fold eines 78-GiB-Zwei-Shard-Modells
  auf 4x RTX A4000, nativer Reload und Inferenz mit gefaltetem Modell,
  53/53 Haertungspruefungen, Songe-Integrationstests gegen das echte
  C++-Werkzeug).
- `docs/strata-lora-hardening-v1-tests.txt`: Beschreibung der
  Haertungspruefungen.
- `tools/create-lora-smoke-adapter-v2.py`: erzeugt einen synthetischen
  Rank-4-Smoke-Adapter gegen den Tensor-Index eines echten Modells.
- `songe/songe-strata-lora-correction-v1.patch`: Korrektur-Patch fuer die
  Songe-Seite (Architektur-Metadaten aus der echten Basis, striktes
  Target-Mapping, LoRA-A-Spaltenpermutation der Linear-Attention-Output-
  Projektion, F32/F16/BF16-Faktor-Konvertierung, Shard-Findung, Platz-
  abrechnung, geschuetztes Veroeffentlichen). Laeuft gegen diesen LoRA-Patch;
  in unserer Songe-Lane integriert und bewiesen (36/36 Tests, davon drei
  Integrations-Tests gegen das echte gehaertete `lora_gguf_patch`).
- `docs/songe-strata-lora-correction-v1-tests.txt`: Testbericht dazu
  (36/36 Integrations-Tests gegen das echte C++-Werkzeug).

## Herkunft

Entstanden als Ast `agent/hermes-lora` auf Upstream-main 209be8e61 (Engine 0.1.75.2). End-to-end bewiesen: Real-Fold
(168 Tensoren) + gepaartes Gate gegen einen laufenden Serve.
