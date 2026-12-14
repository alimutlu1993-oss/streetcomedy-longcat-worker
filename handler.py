"""STREET COMEDY - LongCat-Video-Avatar 1.6 (offizielle Implementierung, ohne ComfyUI).

Ein Auftrag = ein Lauf des UNVERAENDERTEN offiziellen Skripts run_demo_avatar_multi_audio_to_video.py
(torchrun, 1 GPU, INT8, Distill 8 Schritte, audio_type para, Sprecher-Masken).
Eigene Zusaetze: Download der Gewichte, Eingabe-JSON, Protokoll (RAM/VRAM/Zeiten/Schritte), Laufzeit-Abbruch.
Kein automatischer Retry. Fehler -> {"error":..., "diagnose":...}

Eingabe (job input):
  image_url|image_base64|image_path, wav_url|wav_base64 (Sprecher 1 = links), wav_url_2|wav_base64_2 (Sprecher 2 = rechts)
  prompt (Pflicht), bbox (optional): {"person1":[y0,x0,y1,x1], "person2":[...], "others":[y0,x0,y1,x1,...]} in Pixeln des Startbilds
  audio_type: "para" (Standard) oder "add"
  resolution: "480p" (Standard) | "720p"
  lora_mode: "official" (mix_steps=4, alpha=1.0, loraA+loraB = Beispiel der offiziellen README)
             | "opsd_only" (loraB statisch, mix_steps=0)
  seed (Standard 42 im offiziellen Skript), max_gen_s (Standard 1200, max 1500), whisper_dtype: "bf16" (Standard, spart VRAM) | "fp32"
  dry_run: nur Eingaben pruefen und Befehl zeigen (startet keine Modelle)
Feste Obergrenze der Tonlaenge: 10,1 s (3 Segmente) - laengere Spuren werden abgelehnt (Kostenschutz).
"""
import os, sys, re, json, time, math, base64, shutil, subprocess, threading, urllib.request, uuid

MODELS = os.environ.get("LONGCAT_MODELS", "/models")
REPO = os.environ.get("LONGCAT_REPO", "/opt/LongCat-Video")
WORK = os.environ.get("LONGCAT_WORK", "/tmp/jobs")
SKIP_DOWNLOAD = os.environ.get("LONGCAT_SKIP_DOWNLOAD") == "1"   # nur fuer lokale Tests
SCRIPT = "run_demo_avatar_multi_audio_to_video.py"
FPS = 25
SEG0, SEG_N, OVERLAP = 93, 80, 13           # Bilder: erstes Segment, je weiteres Segment neu
MAX_SEGMENTS = 3
MAX_AUDIO_S = (SEG0 + (MAX_SEGMENTS - 1) * SEG_N) / FPS + 0.05   # ca. 10,1 s
MAX_GEN_S_DEFAULT, MAX_GEN_S_CAP = 1200, 1500

DIAG = {}


class Monitor(threading.Thread):
    """RAM (Container) und VRAM waehrend des ganzen Auftrags, alle 5 s."""
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False; self.rows = []; self.t0 = time.time()
        self.peak_ram = 0; self.peak_vram = 0; self.ram_quelle = None; self.ram_total = None; self.vram_total = None

    def sample(self):
        ram = vram = None
        for cur, lim in (("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
                         ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes")):
            try:                                   # Container-RAM (massgeblich fuer OOM-Kill), nicht Host-RAM
                ram = round(int(open(cur).read()) / 1073741824, 1)
                l = open(lim).read().strip()
                self.ram_total = round(int(l) / 1073741824, 1) if l.isdigit() and int(l) < 1 << 50 else "kein Limit"
                self.ram_quelle = "cgroup"
                break
            except Exception:
                ram = None
        if ram is None:
            try:
                m = dict(l.split(":")[0:2] for l in open("/proc/meminfo").read().splitlines())
                tot = int(m["MemTotal"].split()[0]); av = int(m["MemAvailable"].split()[0])
                ram = round((tot - av) / 1048576, 1); self.ram_total = round(tot / 1048576, 1); self.ram_quelle = "host"
            except Exception:
                pass
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.split(",")
            vram = round(int(o[0]) / 1024, 1); self.vram_total = round(int(o[1]) / 1024, 1)
        except Exception:
            pass
        if ram: self.peak_ram = max(self.peak_ram, ram)
        if vram: self.peak_vram = max(self.peak_vram, vram)
        self.rows.append([round(time.time() - self.t0), ram, vram])

    def run(self):
        while not self.stop:
            self.sample(); time.sleep(5)

    def summary(self):
        return {"ram_quelle": self.ram_quelle, "ram_peak_gb": self.peak_ram, "ram_limit_oder_total_gb": self.ram_total,
                "vram_peak_gb": self.peak_vram, "vram_total_gb": self.vram_total,
                "verlauf_s_ramGB_vramGB": self.rows[::2][:240]}


def _fetch(job, prefix, suffix, dest_dir, name):
    """Quelle holen: <prefix>_path | _url | _base64 (mit Suffix fuer Sprecher 2)."""
    for kind in ("path", "url", "base64"):
        key = f"{prefix}_{kind}{suffix}"
        if key not in job:
            continue
        dest = os.path.join(dest_dir, name)
        v = job[key]
        if kind == "path":
            shutil.copyfile(v, dest)
        elif kind == "url":
            req = urllib.request.Request(v, headers={"User-Agent": "streetcomedy-longcat/1"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
        else:
            open(dest, "wb").write(base64.b64decode(v))
        return dest
    return None


def _audio_seconds(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=30)
    return float(r.stdout.strip())


def _segments_for(seconds):
    frames = seconds * FPS
    if frames <= SEG0:
        return 1
    return min(MAX_SEGMENTS, 1 + math.ceil((frames - SEG0) / SEG_N))


def _build_command(job, ckpt, input_json, out_dir, script_path, n_seg):
    lora_mode = job.get("lora_mode", "official")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", script_path,
           "--context_parallel_size=1", f"--checkpoint_dir={ckpt}", f"--input_json={input_json}",
           f"--output_dir={out_dir}", f"--resolution={job.get('resolution', '480p')}",
           f"--num_segments={n_seg}", "--use_distill", "--use_int8", "--model_type=avatar-v1.6",
           "--num_inference_steps=8", "--ref_img_index=10", "--mask_frame_range=0"]
    if lora_mode == "official":      # Beispiel der offiziellen README: erste 4 Schritte DMD, danach OPSD
        cmd += ["--lora_path=loraB/lora.safetensors", "--mix_steps=4", "--mix_alpha=1.0"]
    elif lora_mode == "opsd_only":
        cmd += ["--lora_path=loraB/lora.safetensors", "--mix_steps=0"]
    else:
        raise ValueError(f"lora_mode unbekannt: {lora_mode}")
    return cmd


def _patched_script(workdir, whisper_dtype):
    """Kopie des offiziellen Skripts im Arbeitsordner. Aenderung nur (optional) am Laden von Whisper (VRAM),
    nichts an Attention oder Pipeline. Das Original im Repo bleibt unberuehrt."""
    src = os.path.join(REPO, SCRIPT)
    dst = os.path.join(workdir, SCRIPT)
    s = open(src, encoding="utf-8").read()
    applied = []
    if whisper_dtype == "bf16":
        old = "audio_encoder = get_audio_encoder(audio_model_checkpoint_path, model_type).to(local_rank)"
        new = "audio_encoder = get_audio_encoder(audio_model_checkpoint_path, model_type).to(torch.bfloat16).to(local_rank)"
        if old not in s:
            raise RuntimeError("Whisper-Ladestelle im offiziellen Skript nicht gefunden (Version geaendert?)")
        s = s.replace(old, new); applied.append("whisper_bf16")
    open(dst, "w", encoding="utf-8").write(s)
    return dst, applied


TQDM = re.compile(r"(\d+)/(\d+)\s*\[")


def _run_script(cmd, env, cwd, max_gen, t_start):
    """Startet das Skript, protokolliert Zeitmarken und Schrittzaehler, bricht nach max_gen ab."""
    log_lines, events, steps = [], [], {}
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            errors="replace")
    def reader():
        buf = ""
        for ch in iter(lambda: proc.stdout.read(1), ""):
            if ch in "\r\n":
                line = buf.strip(); buf = ""
                if not line:
                    continue
                m = TQDM.search(line)
                if m:
                    n, tot = int(m.group(1)), int(m.group(2))
                    if tot == 8:                   # nur die Denoising-Schritte (8 je Segment), nicht Shard-Laden o. a.
                        if n == 1: steps["segmente_gestartet"] = steps.get("segmente_gestartet", 0) + 1
                        if n == 8: steps["segmente_fertig"] = steps.get("segmente_fertig", 0) + 1
                        steps["letzter_schritt"] = f"{n}/8"
                    continue
                log_lines.append(line)
                if len(log_lines) > 4000: del log_lines[:1000]
                if any(k in line for k in ("[INFO]", "Generating segment", "Loading", "merged", "Error", "Traceback")):
                    if len(events) < 300:
                        events.append([round(time.time() - t_start, 1), line[:300]])
            else:
                buf += ch
    th = threading.Thread(target=reader, daemon=True); th.start()
    killed = False
    while proc.poll() is None:
        if time.time() - t_start > max_gen:
            killed = True
            proc.terminate()
            try: proc.wait(20)
            except Exception: proc.kill()
            break
        time.sleep(1)
    th.join(5)
    return proc.returncode, killed, log_lines, events, steps


def run(job, T0, mon):
    os.makedirs(WORK, exist_ok=True)
    wd = os.path.join(WORK, uuid.uuid4().hex[:10]); os.makedirs(wd)
    DIAG["workdir"] = wd

    for need in ("prompt",):
        if not job.get(need):
            return {"error": f"Eingabe '{need}' fehlt", "diagnose": DIAG}
    img = _fetch(job, "image", "", wd, "startbild.jpg")
    a1 = _fetch(job, "wav", "", wd, "spur1.wav")
    a2 = _fetch(job, "wav", "_2", wd, "spur2.wav")
    if not (img and a1 and a2):
        return {"error": "Es braucht image_*, wav_* (Sprecher 1, links) und wav_*_2 (Sprecher 2, rechts)", "diagnose": DIAG}

    d1, d2 = _audio_seconds(a1), _audio_seconds(a2)
    d = max(d1, d2)
    DIAG["audio_s"] = [round(d1, 2), round(d2, 2)]
    if d > MAX_AUDIO_S:
        return {"error": f"Tonspur {d:.2f}s zu lang (max {MAX_AUDIO_S:.2f}s, {MAX_SEGMENTS} Segmente)", "diagnose": DIAG}
    n_seg = _segments_for(d)
    DIAG["segmente"] = n_seg

    from PIL import Image
    w, h = Image.open(img).size
    DIAG["startbild"] = [w, h]
    inp = {"prompt": job["prompt"], "cond_image": img, "cond_audio": {"person1": a1, "person2": a2},
           "audio_type": job.get("audio_type", "para")}
    if job.get("bbox"):
        inp["bbox"] = job["bbox"]       # [y_min, x_min, y_max, x_max] in Pixeln des Startbilds
    input_json = os.path.join(wd, "input.json")
    json.dump(inp, open(input_json, "w"), ensure_ascii=False, indent=1)

    ckpt = os.path.join(MODELS, "LongCat-Video-Avatar-1.6")
    out_dir = os.path.join(wd, "out")
    whisper_dtype = job.get("whisper_dtype", "bf16")
    script, patches = _patched_script(wd, whisper_dtype) if os.path.isfile(os.path.join(REPO, SCRIPT)) else (SCRIPT, [])
    cmd = _build_command(job, ckpt, input_json, out_dir, script, n_seg)
    DIAG["befehl"] = cmd[3:]
    DIAG["eigene_aenderungen_am_skript"] = patches
    if job.get("dry_run"):
        return {"dry_run": True, "diagnose": DIAG, "eingabe_json": inp}

    max_gen = min(int(job.get("max_gen_s", MAX_GEN_S_DEFAULT)), MAX_GEN_S_CAP)
    DIAG["max_gen_s"] = max_gen

    if not SKIP_DOWNLOAD:
        import download_models
        t = time.time()
        try:
            download_models.ensure(MODELS, need_lora_a=job.get("lora_mode", "official") == "official")
        except Exception as e:
            DIAG["download_s"] = round(time.time() - t, 1)
            return {"error": f"Modelle konnten nicht geladen werden: {e}", "diagnose": DIAG}
        DIAG["download_s"] = round(time.time() - t, 1)
    else:
        DIAG["download_s"] = 0

    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if job.get("seed") is not None:
        DIAG["hinweis_seed"] = "Das offizielle Skript fixiert den Seed (42); job.seed wird nicht verwendet."
    t_run = time.time()
    rc, killed, log_lines, events, steps = _run_script(cmd, env, wd, max_gen, t_run)
    DIAG["lauf_s"] = round(time.time() - t_run, 1)     # inkl. Laden der Modelle im Skript + Erzeugung
    DIAG["schritte_je_segment"] = steps
    DIAG["ereignisse"] = events
    DIAG["log_ende"] = "\n".join(log_lines[-60:])[-6000:]

    if killed:
        return {"error": f"Abbruch: Lauf ueber {max_gen} s (Kostenschutz)", "diagnose": DIAG}
    if rc != 0:
        return {"error": f"Skript endete mit Code {rc}", "diagnose": DIAG}
    cands = []
    if os.path.isdir(out_dir):
        cands = sorted(f for f in os.listdir(out_dir) if f.endswith(".mp4"))
    want = f"video_continue_{n_seg}.mp4" if n_seg > 1 else "ai2v_demo_1.mp4"
    if want not in cands:
        return {"error": f"Video nicht gefunden (erwartet {want}, vorhanden {cands})", "diagnose": DIAG}
    path = os.path.join(out_dir, want)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,nb_frames,r_frame_rate", "-of", "json", path],
                           capture_output=True, text=True, timeout=30).stdout
    DIAG["video"] = json.loads(probe).get("streams", [{}])[0]
    DIAG["video_bytes"] = os.path.getsize(path)
    return {"video": base64.b64encode(open(path, "rb").read()).decode(), "diagnose": DIAG}


def handler(event):
    job = event.get("input", {}) if isinstance(event, dict) else {}
    DIAG.clear()
    T0 = time.time()
    mon = Monitor(); mon.start()
    try:
        out = run(job, T0, mon)
    except Exception as e:                         # kein Retry, nur melden
        out = {"error": f"{type(e).__name__}: {e}", "diagnose": DIAG}
    finally:
        mon.stop = True
        DIAG["ressourcen"] = mon.summary()
        DIAG["gesamt_s"] = round(time.time() - T0, 1)
    shutil.rmtree(DIAG.get("workdir", "/nonexistent"), ignore_errors=True)
    return out


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
