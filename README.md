# streetcomedy-longcat-worker

Eigenstaendiger RunPod-Worker fuer STREET COMEDY: **LongCat-Video-Avatar 1.6** mit der **offiziellen** Implementierung
(meituan-longcat/LongCat-Video, Commit 58eb336), ohne ComfyUI und ohne WanVideoWrapper.
Zwei Sprecher nativ (`audio_type=para`), Sprecher-Masken per `bbox`, INT8, Distill 8 Schritte.
Gehoert nicht zu InfiniteTalk und nutzt dessen Endpoint nicht.

- GPU: Ampere/Ada mit 48 GB (A40, A6000, L40S). Nicht Blackwell (torch 2.6 / flash-attn 2.7.4).
- Das offizielle Skript wird unveraendert per `torchrun` (1 Prozess) gestartet; nur eine Kopie im Arbeitsordner erhaelt optional
  die Aenderung `Whisper in bf16` (VRAM). Attention und Pipeline bleiben offiziell.
- Gewichte (ca. 47 GB) werden beim Start des Auftrags mit festen Revisionen geladen.
- Kostenschutz: max. 10,1 s Ton (3 Segmente), Laufzeit-Abbruch (`max_gen_s`, Standard 1200 s, max. 1500 s), kein Retry.
- Eingabe siehe Kopf von `handler.py`. `dry_run: true` prueft nur die Eingaben, startet aber trotzdem einen Worker (kostet Zeit).

## Aenderung v1.1 (14.12.2026)
Test 9 brach beim Laden des INT8-Modells mit RAM-Ueberlauf ab (SIGKILL). `patch_loader.py` ueberspringt beim Laden nur die Zufallsinitialisierung der Linear-Layer (RAM-Spitze von ca. 70 GB auf deutlich weniger). Ausserdem: RAM-Messung ueber das Container-Limit (cgroup), korrigierter Schrittzaehler.
