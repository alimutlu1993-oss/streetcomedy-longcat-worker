"""Laedt nur die Gewichte, die der offizielle LongCat-Video-Avatar-1.6-Lauf braucht (INT8).
Feste Revisionen (Stabilitaet bei Updates). Kein Retry-Automatismus: Fehler werden gemeldet.
Layout (so erwartet es das offizielle Skript: checkpoint_dir/../LongCat-Video):
  /models/LongCat-Video-Avatar-1.6/{base_model_int8,loraA,loraB,whisper-large-v3,vocal_separator,scheduler}
  /models/LongCat-Video/{tokenizer,text_encoder,vae}
"""
import os, sys, time, json

AVATAR_REPO = "meituan-longcat/LongCat-Video-Avatar-1.6"
AVATAR_REV = "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"
BASE_REPO = "meituan-longcat/LongCat-Video"
BASE_REV = "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"

AVATAR_PATTERNS = [
    "config.json", "model_index.json", "scheduler/*",
    "base_model_int8/*",
    "vocal_separator/*",
    # Whisper: nur die fp16-Datei plus kleine Konfigurationsdateien (keine fp32-Shards, kein flax/pytorch_model)
    "whisper-large-v3/model.safetensors",
    "whisper-large-v3/config.json", "whisper-large-v3/generation_config.json",
    "whisper-large-v3/preprocessor_config.json", "whisper-large-v3/tokenizer*.json",
    "whisper-large-v3/vocab.json", "whisper-large-v3/merges.txt",
    "whisper-large-v3/added_tokens.json", "whisper-large-v3/normalizer.json",
    "whisper-large-v3/special_tokens_map.json",
]
LORA_A = ["loraA/*"]   # DMD
LORA_B = ["loraB/*"]   # OPSD
BASE_PATTERNS = ["tokenizer/*", "text_encoder/*", "vae/*", "scheduler/*"]


def ensure(models_dir, need_lora_a=True, log=print):
    """Gibt Dauer in s zurueck. Vorhandene vollstaendige Dateien werden von huggingface_hub uebersprungen."""
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    t0 = time.time()
    os.makedirs(models_dir, exist_ok=True)
    av = os.path.join(models_dir, "LongCat-Video-Avatar-1.6")
    bs = os.path.join(models_dir, "LongCat-Video")
    pats = AVATAR_PATTERNS + LORA_B + (LORA_A if need_lora_a else [])
    log(f"Lade {AVATAR_REPO}@{AVATAR_REV[:8]} ...")
    snapshot_download(AVATAR_REPO, revision=AVATAR_REV, local_dir=av, allow_patterns=pats, max_workers=16)
    log(f"Lade {BASE_REPO}@{BASE_REV[:8]} ...")
    snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=bs, allow_patterns=BASE_PATTERNS, max_workers=16)
    need = [
        os.path.join(av, "base_model_int8", "config.json"),
        os.path.join(av, "loraB", "lora.safetensors"),
        os.path.join(av, "whisper-large-v3", "model.safetensors"),
        os.path.join(av, "vocal_separator", "Kim_Vocal_2.onnx"),
        os.path.join(bs, "text_encoder", "model.safetensors.index.json"),
        os.path.join(bs, "vae", "diffusion_pytorch_model.safetensors"),
        os.path.join(bs, "tokenizer", "spiece.model"),
    ]
    if need_lora_a:
        need.append(os.path.join(av, "loraA", "lora.safetensors"))
    missing = [p for p in need if not os.path.isfile(p)]
    shards = [f for f in os.listdir(os.path.join(av, "base_model_int8")) if f.endswith(".safetensors")]
    if missing or len(shards) != 4:
        raise RuntimeError(f"Modelldateien unvollstaendig: fehlt {missing}, INT8-Shards {len(shards)}/4")
    return round(time.time() - t0, 1)


if __name__ == "__main__":
    print(ensure(sys.argv[1] if len(sys.argv) > 1 else "/models"))
