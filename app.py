"""
SASL Audio-to-Sign Language Avatar — Flask Web App
====================================================
Run:  python app.py
Open: http://localhost:5000

Folder structure:
  app.py
  templates/
    index.html             <- main UI
  Avatars/
    Breathing Idle.fbx     <- Mixamo FBX character
  Docs/                    <- proposals, reports, research docs
  uploads/                 <- created automatically
  sasl_kb.json             <- exported from Colab (optional, KB built on startup)
"""

import os, json, tempfile, threading, time, base64
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

import whisper
import numpy as np
import faiss
import spacy
from sentence_transformers import SentenceTransformer

# ── Optional mic support ──────────────────────────────────────
try:
    import sounddevice as sd
    import scipy.io.wavfile as wav_io
    HAS_MIC = True
except OSError:
    HAS_MIC = False
    print("PortAudio not found — mic input disabled. Text/file input still works.")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit
app.config["TEMPLATES_AUTO_RELOAD"] = True

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

FBX_PATH = Path("Avatars/Breathing Idle.fbx")

# ── Global state (loaded once at startup) ─────────────────────
print("Loading models — please wait...")

ASR   = whisper.load_model("small")   # swap to "tiny" for 3-4x speedup
NLP   = spacy.load("en_core_web_sm")
EMBED = SentenceTransformer("all-MiniLM-L6-v2")

print("Models ready.")

# ─────────────────────────────────────────────────────────────
# SASL Grammar Reordering
# ─────────────────────────────────────────────────────────────
SASL_STOP = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","to","of","in","on","at",
    "for","with","by","from","that","this","it","its"
}

def reorder_to_sasl(text):
    doc    = NLP(text.lower().strip())
    tokens = [t for t in doc if not t.is_punct and not t.is_space]
    nouns  = [t.text.upper() for t in tokens if t.pos_ in ("NOUN","PROPN")]
    verbs  = [t.text.upper() for t in tokens
              if t.pos_ == "VERB" and t.text not in ("is","are","was","were","be","been")]
    adjs   = [t.text.upper() for t in tokens if t.pos_ == "ADJ"]
    subj   = next((t.text.upper() for t in tokens
                   if t.dep_ in ("nsubj","nsubjpass") and t.pos_ == "PRON"), None)
    if adjs and nouns:
        result = adjs + nouns + ([subj] if subj else []) + verbs
    elif nouns and verbs:
        result = nouns + ([subj] if subj else []) + verbs
    elif adjs:
        result = adjs + ([subj] if subj else [])
    else:
        result = [t.text.upper() for t in tokens
                  if t.text not in SASL_STOP and len(t.text) > 1]
    seen, out = set(), []
    for w in result:
        if w not in seen:
            seen.add(w); out.append(w)
    return out if out else [t.text.upper() for t in tokens[:5]]


# ─────────────────────────────────────────────────────────────
# Sign Knowledge Base
# ─────────────────────────────────────────────────────────────
def make_landmarks(cfg, wx=0.50, wy=0.90):
    wrist = np.array([wx, wy, 0.00])
    bases = {
        "thumb":  np.array([-0.10,-0.12, 0.02]),
        "index":  np.array([-0.07,-0.18, 0.03]),
        "middle": np.array([ 0.00,-0.20, 0.02]),
        "ring":   np.array([ 0.07,-0.18, 0.01]),
        "pinky":  np.array([ 0.13,-0.14, 0.00]),
    }
    dirs = {
        "thumb":  np.array([-0.12,-0.15, 0.03]),
        "index":  np.array([-0.05,-0.20, 0.04]),
        "middle": np.array([ 0.00,-0.22, 0.04]),
        "ring":   np.array([ 0.05,-0.20, 0.03]),
        "pinky":  np.array([ 0.09,-0.16, 0.02]),
    }
    lms = [{"x":round(float(wrist[0]),3),"y":round(float(wrist[1]),3),"z":round(float(wrist[2]),3)}]
    for finger in ["thumb","index","middle","ring","pinky"]:
        ext = cfg.get(finger, 0.0)
        base = wrist + bases[finger]
        d    = dirs[finger]
        for seg in [0.3, 0.6, 0.85, 1.0]:
            pt = base + d*seg*ext + np.array([0, seg*0.05*(1-ext), 0])
            lms.append({"x":round(float(pt[0]),3),"y":round(float(pt[1]),3),"z":round(float(pt[2]),3)})
    return lms

def blend(a, b, t):
    return {k: round(a.get(k,0)*(1-t)+b.get(k,0)*t, 2) for k in set(list(a)+list(b))}

REST = {"thumb":0.15,"index":0.15,"middle":0.15,"ring":0.15,"pinky":0.15}

# arm: height ("high"=face, "mid"=chest, "low"=waist), hands (1=dominant only, 2=both),
#       palm ("out"=palm forward, "in"=palm toward signer, "down"=palm down, "side"=palms face each other)
SIGN_DATA = {
    "HELLO":     {"ext":{"thumb":0.8,"index":1.0,"middle":1.0,"ring":1.0,"pinky":1.0},      "arm":"high",  "hands":1, "palm":"out"},
    "WATER":     {"ext":{"thumb":0.3,"index":0.8,"middle":0.6,"ring":0.3,"pinky":0.3},      "arm":"mid",   "hands":1, "palm":"side"},
    "THANK_YOU": {"ext":{"thumb":0.5,"index":0.9,"middle":0.9,"ring":0.9,"pinky":0.9},      "arm":"high",  "hands":1, "palm":"out"},
    "YES":       {"ext":{"thumb":0.0,"index":0.7,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"high",  "hands":1, "palm":"out"},
    "NO":        {"ext":{"thumb":0.0,"index":0.8,"middle":0.8,"ring":0.0,"pinky":0.0},      "arm":"high",  "hands":1, "palm":"out"},
    "ME":        {"ext":{"thumb":0.0,"index":0.8,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"in"},
    "WANT":      {"ext":{"thumb":0.3,"index":0.6,"middle":0.6,"ring":0.5,"pinky":0.4},      "arm":"mid",   "hands":2, "palm":"in"},
    "SICK":      {"ext":{"thumb":0.0,"index":0.5,"middle":0.8,"ring":0.0,"pinky":0.0},      "arm":"high",  "hands":2, "palm":"in"},
    "HELP":      {"ext":{"thumb":1.0,"index":0.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":2, "palm":"side"},
    "GO":        {"ext":{"thumb":0.0,"index":1.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"out"},
    "COME":      {"ext":{"thumb":0.0,"index":1.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"in"},
    "FOOD":      {"ext":{"thumb":0.3,"index":0.5,"middle":0.5,"ring":0.5,"pinky":0.3},      "arm":"high",  "hands":1, "palm":"in"},
    "GOOD":      {"ext":{"thumb":1.0,"index":1.0,"middle":1.0,"ring":1.0,"pinky":1.0},      "arm":"mid",   "hands":1, "palm":"out"},
    "BAD":       {"ext":{"thumb":0.0,"index":0.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"down"},
    "SHOP":      {"ext":{"thumb":0.3,"index":0.7,"middle":0.7,"ring":0.5,"pinky":0.3},      "arm":"low",   "hands":2, "palm":"in"},
    "WHERE":     {"ext":{"thumb":0.0,"index":1.0,"middle":0.0,"ring":0.0,"pinky":1.0},      "arm":"high",  "hands":2, "palm":"out"},
    "WHAT":      {"ext":{"thumb":0.5,"index":0.5,"middle":0.5,"ring":0.5,"pinky":0.5},      "arm":"mid",   "hands":2, "palm":"out"},
    "NAME":      {"ext":{"thumb":0.0,"index":0.7,"middle":0.7,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"down"},
    "PLEASE":    {"ext":{"thumb":0.4,"index":0.8,"middle":0.8,"ring":0.8,"pinky":0.6},      "arm":"mid",   "hands":1, "palm":"in"},
    "SORRY":     {"ext":{"thumb":0.0,"index":0.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"in"},
    "LEARN":     {"ext":{"thumb":0.2,"index":0.7,"middle":0.7,"ring":0.6,"pinky":0.4},      "arm":"high",  "hands":2, "palm":"in"},
    "WORK":      {"ext":{"thumb":0.3,"index":0.5,"middle":0.5,"ring":0.4,"pinky":0.3},      "arm":"low",   "hands":2, "palm":"down"},
    "HOME":      {"ext":{"thumb":0.6,"index":0.8,"middle":0.8,"ring":0.8,"pinky":0.6},      "arm":"high",  "hands":1, "palm":"side"},
    "SCHOOL":    {"ext":{"thumb":0.2,"index":0.6,"middle":0.6,"ring":0.5,"pinky":0.3},      "arm":"mid",   "hands":2, "palm":"down"},
    "FAMILY":    {"ext":{"thumb":0.8,"index":0.8,"middle":0.8,"ring":0.8,"pinky":0.8},      "arm":"mid",   "hands":2, "palm":"out"},
    "FRIEND":    {"ext":{"thumb":0.3,"index":0.8,"middle":0.8,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":2, "palm":"side"},
    "MONEY":     {"ext":{"thumb":0.4,"index":0.6,"middle":0.6,"ring":0.5,"pinky":0.3},      "arm":"low",   "hands":1, "palm":"in"},
    "TIME":      {"ext":{"thumb":0.0,"index":0.7,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"mid",   "hands":1, "palm":"down"},
    "TODAY":     {"ext":{"thumb":0.0,"index":0.6,"middle":0.6,"ring":0.0,"pinky":0.0},      "arm":"low",   "hands":2, "palm":"down"},
    "TOMORROW":  {"ext":{"thumb":0.0,"index":1.0,"middle":0.0,"ring":0.0,"pinky":0.0},      "arm":"high",  "hands":1, "palm":"side"},
}

# Build KB — try loading saved JSON first, then fall back to generated
KB_SIGNS = {}
if Path("sasl_kb.json").exists():
    with open("sasl_kb.json") as f:
        KB_SIGNS = json.load(f)
    print(f"Loaded KB from sasl_kb.json: {len(KB_SIGNS)} signs")
else:
    for word, sdata in SIGN_DATA.items():
        peak = sdata["ext"]
        approach = blend(REST, peak, 0.4)
        arm_info = {"height": sdata.get("arm","mid"), "hands": sdata.get("hands",2), "palm": sdata.get("palm","out")}
        KB_SIGNS[word] = {
            "label": word,
            "keyframes": [
                {"landmarks": make_landmarks(approach), "ext": approach},
                {"landmarks": make_landmarks(peak),     "ext": peak},
                {"landmarks": make_landmarks(approach), "ext": approach},
            ],
            "arm": arm_info,
            "duration_ms": 900
        }
    print(f"Built KB from defaults: {len(KB_SIGNS)} signs")

FINGERSPELL = {
    ch: {"label": ch,
         "keyframes": [
             {"landmarks": make_landmarks(REST),  "ext": REST},
             {"landmarks": make_landmarks(ALPHA := {"thumb":0.0,"index":0.8,"middle":0.0,"ring":0.0,"pinky":0.0}), "ext": ALPHA},
         ],
         "arm": {"height": "mid", "hands": 1, "palm": "out"},
         "duration_ms": 280}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
}


# ─────────────────────────────────────────────────────────────
# FAISS Index
# ─────────────────────────────────────────────────────────────
def build_index(kb):
    w = list(kb.keys())
    e = EMBED.encode(w, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(e)
    idx = faiss.IndexFlatIP(e.shape[1])
    idx.add(e)
    return w, e, idx

WORDS, EMBEDDINGS, FAISS_INDEX = build_index(KB_SIGNS)
SIMILARITY_THRESHOLD = 0.45

def lookup_sign(token):
    upper = token.upper()
    if upper in KB_SIGNS:
        return KB_SIGNS[upper], 1.0
    q = EMBED.encode([token], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    D, I = FAISS_INDEX.search(q, 1)
    score = float(D[0][0])
    if score >= SIMILARITY_THRESHOLD:
        return KB_SIGNS[WORDS[I[0][0]]], round(score, 3)
    return None, 0.0

def resolve_sequence(tokens):
    seq = []
    for token in tokens:
        entry, conf = lookup_sign(token)
        if entry:
            seq.append({**entry, "confidence": conf, "source": token})
        else:
            for ch in token.upper():
                if ch in FINGERSPELL:
                    seq.append({**FINGERSPELL[ch], "confidence": 0.5, "source": f"[{ch}]"})
    return seq


# ─────────────────────────────────────────────────────────────
# Whisper — run in thread to keep Flask responsive
# ─────────────────────────────────────────────────────────────
_transcribe_result = {}
_transcribe_lock   = threading.Lock()

def _transcribe_worker(path, job_id):
    try:
        result = ASR.transcribe(path, task="transcribe", verbose=False)
        with _transcribe_lock:
            _transcribe_result[job_id] = {"status": "done", "text": result["text"], "lang": result.get("language","en")}
    except Exception as e:
        with _transcribe_lock:
            _transcribe_result[job_id] = {"status": "error", "message": str(e)}

def run_pipeline_from_text(text):
    doc   = NLP(text.lower())
    clean = " ".join(t.text for t in doc if not t.is_punct and not t.is_space)
    tokens = reorder_to_sasl(clean)
    sequence = resolve_sequence(tokens)
    return {
        "raw_text": text,
        "clean": clean,
        "sasl_tokens": tokens,
        "sequence": sequence,
        "sign_labels": [s["label"] for s in sequence],
    }


# ─────────────────────────────────────────────────────────────
# Flask Routes
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    fbx_available = FBX_PATH.exists()
    return render_template("index.html",
                           fbx_available=fbx_available,
                           sign_count=len(KB_SIGNS),
                           has_mic=HAS_MIC)


@app.route("/api/text", methods=["POST"])
def api_text():
    """Process typed or pasted text directly."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400
    try:
        result = run_pipeline_from_text(data["text"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload an audio file, start async transcription, return job_id."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    ext = Path(f.filename).suffix or ".wav"
    tmp = UPLOAD_DIR / f"upload_{int(time.time())}{ext}"
    f.save(tmp)

    job_id = f"job_{int(time.time()*1000)}"
    with _transcribe_lock:
        _transcribe_result[job_id] = {"status": "processing"}

    t = threading.Thread(target=_transcribe_worker, args=(str(tmp), job_id), daemon=True)
    t.start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def api_status(job_id):
    """Poll transcription job status. When done, run pipeline and return sequence."""
    with _transcribe_lock:
        result = _transcribe_result.get(job_id)
    if result is None:
        return jsonify({"status": "not_found"}), 404
    if result["status"] != "done":
        return jsonify(result)
    # Run pipeline on completed transcription
    pipeline = run_pipeline_from_text(result["text"])
    pipeline["lang"] = result.get("lang","en")
    pipeline["status"] = "done"
    return jsonify(pipeline)


@app.route("/api/mic", methods=["POST"])
def api_mic():
    """Record from server microphone (only useful when running locally)."""
    if not HAS_MIC:
        return jsonify({"error": "Microphone not available on this server"}), 400
    data = request.get_json() or {}
    duration = min(int(data.get("duration", 5)), 30)
    sample_rate = 16000
    try:
        audio = sd.rec(int(duration * sample_rate),
                       samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_io.write(tmp.name, sample_rate, audio)
            result = ASR.transcribe(tmp.name, task="transcribe", verbose=False)
            os.unlink(tmp.name)
        pipeline = run_pipeline_from_text(result["text"])
        pipeline["lang"] = result.get("language","en")
        return jsonify(pipeline)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/fbx")
def api_fbx():
    """Serve FBX file to Three.js FBXLoader."""
    if not FBX_PATH.exists():
        return jsonify({"error": "FBX not found"}), 404
    return send_from_directory(FBX_PATH.parent, FBX_PATH.name,
                               mimetype="application/octet-stream")


@app.route("/api/kb")
def api_kb():
    """Return the full knowledge base as JSON."""
    return jsonify(KB_SIGNS)


@app.route("/api/kb/add", methods=["POST"])
def api_kb_add():
    """Add a new sign to the KB (from recorded landmarks)."""
    global KB_SIGNS, WORDS, EMBEDDINGS, FAISS_INDEX
    data = request.get_json()
    if not data or "label" not in data or "keyframes" not in data:
        return jsonify({"error": "Need label and keyframes"}), 400
    word = data["label"].upper()
    KB_SIGNS[word] = {
        "label": word,
        "keyframes": data["keyframes"],
        "duration_ms": data.get("duration_ms", 700)
    }
    WORDS, EMBEDDINGS, FAISS_INDEX = build_index(KB_SIGNS)
    with open("sasl_kb.json","w") as f:
        json.dump(KB_SIGNS, f, indent=2)
    return jsonify({"status": "added", "word": word, "total": len(KB_SIGNS)})



if __name__ == "__main__":
    print("\n" + "="*50)
    print("SASL Avatar Flask App")
    print(f"KB: {len(KB_SIGNS)} signs loaded")
    print(f"FBX avatar: {'YES — ' + str(FBX_PATH) if FBX_PATH.exists() else 'NO — landmark skeleton mode'}")
    print(f"Microphone: {'available' if HAS_MIC else 'not available'}")
    print("Open: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)