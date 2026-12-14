"""Build-Schritt: einzige Aenderung am offiziellen Code (Ladehilfe, keine Attention/Pipeline).
Problem (Test 9): load_quantized_dit baut das DiT zuerst mit ~13,6 Mrd. fp32-Linear-Gewichten im RAM (ca. 54 GB, durch die
Zufallsinitialisierung vollstaendig belegt) und ersetzt sie erst danach durch INT8. Diese Linear-Layer werden danach verworfen
bzw. vollstaendig aus dem state_dict ueberschrieben. Wir ueberspringen deshalb nur die Zufallsinitialisierung von nn.Linear
waehrend der Instanziierung: der Speicher wird nur reserviert, nicht beschrieben. Ergebnis der Gewichte bleibt identisch."""
import sys
p = "/opt/LongCat-Video/longcat_video/modules/quantization.py" if len(sys.argv) < 2 else sys.argv[1]
s = open(p, encoding="utf-8").read()
old = "    model = LongCatVideoAvatarTransformer3DModel(**config)\n"
new = ("    # STREETCOMEDY-PATCH: Zufallsinitialisierung der Linear-Layer ueberspringen (RAM-Spitze, Gewichte werden ersetzt/geladen)\n"
       "    _orig_reset = nn.Linear.reset_parameters\n"
       "    nn.Linear.reset_parameters = lambda self: None\n"
       "    try:\n"
       "        model = LongCatVideoAvatarTransformer3DModel(**config)\n"
       "    finally:\n"
       "        nn.Linear.reset_parameters = _orig_reset\n")
assert s.count(old) == 1, "Ladestelle nicht gefunden (Version geaendert?)"
open(p, "w", encoding="utf-8").write(s.replace(old, new))
print("patched", p)
