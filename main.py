"""
DefectVision AI — FastAPI Backend
Uses separately saved encoder.h5 and decoder.h5
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import tensorflow as tf
import cv2
import json, io, os, uuid, datetime
from skimage.metrics import structural_similarity as ssim
from typing import List
import sqlite3
import base64
import matplotlib.cm as cm

app = FastAPI(title="DefectVision AI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ENCODER_PATH   = "_Models/encoder.h5"
DECODER_PATH   = "_Models/decoder.h5"
THRESHOLD_PATH = "_Models/threshold.json"
DB_PATH        = "_Models/inspections.db"
IMG_SIZE       = 128

# ── Database ──────────────────────────────────────────────────────────────
def init_db():
    os.makedirs("_Models", exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY, timestamp TEXT, filename TEXT,
            severity REAL, mean_error REAL, ssim_score REAL,
            verdict TEXT, threshold REAL, defect_count INTEGER
        )
    """)
    con.commit(); con.close()

init_db()

def insert_record(data):
    con = sqlite3.connect(DB_PATH)
    con.execute("INSERT INTO inspections VALUES (:id,:timestamp,:filename,:severity,:mean_error,:ssim_score,:verdict,:threshold,:defect_count)", data)
    con.commit(); con.close()

def fetch_all():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT * FROM inspections ORDER BY timestamp DESC LIMIT 200").fetchall()
    cols = ["id","timestamp","filename","severity","mean_error","ssim_score","verdict","threshold","defect_count"]
    con.close()
    return [dict(zip(cols, r)) for r in rows]

def clear_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM inspections")
    con.commit(); con.close()

# ── Model ─────────────────────────────────────────────────────────────────
_encoder = _decoder = None
_threshold = 0.05

#-------
def sample(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon
#--------

def get_model():
    global _encoder, _decoder, _threshold
    if _encoder is None:
        if not os.path.exists(ENCODER_PATH):
            raise HTTPException(500, "encoder.h5 not found! Run fix_model.py first.")
        if not os.path.exists(DECODER_PATH):
            raise HTTPException(500, "decoder.h5 not found! Run fix_model.py first.")
        print("Loading encoder and decoder...")
        _encoder = tf.keras.models.load_model(ENCODER_PATH, compile=False, custom_objects={"sample": sample})
        _decoder = tf.keras.models.load_model(DECODER_PATH, compile=False)
        print("✅ Models loaded!")
        if os.path.exists(THRESHOLD_PATH):
            with open(THRESHOLD_PATH) as f:
                _threshold = json.load(f).get("threshold", 0.05)
    return _encoder, _decoder, _threshold

# ── Inference ─────────────────────────────────────────────────────────────
# def run_inference(pil_img, sensitivity=1.0):
#     encoder, decoder, base_thr = get_model()
#     threshold = base_thr * sensitivity

#     img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
#     arr = np.array(img, dtype=np.float32) / 255.0

#     # z_mean, _, _ = encoder.predict(arr[np.newaxis], verbose=0)
#     z_mean = encoder.predict(arr[np.newaxis], verbose=0)
    
#     recon        = decoder.predict(z_mean, verbose=0)[0]
    

# #   if isinstance(output, list) or isinstance(output, tuple):
# #     z_mean = output[0]
# # else:
# #     z_mean = output



#     pixel_err    = np.abs(arr - recon)
#     mean_err_map = pixel_err.mean(axis=-1)

#     gray_o = cv2.cvtColor((arr   * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
#     gray_r = cv2.cvtColor((recon * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
#     ssim_val, ssim_map = ssim(gray_o, gray_r, full=True)
#     ssim_err = 1 - ssim_map

#     defect_mask = mean_err_map > threshold
#     severity    = float(defect_mask.sum() / defect_mask.size * 100)

#     mask8   = (defect_mask * 255).astype(np.uint8)
#     cnts, _ = cv2.findContours(mask8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     regions = [{"x":int(x),"y":int(y),"w":int(w),"h":int(h),"area":float(cv2.contourArea(c))}
#                for c in cnts for x,y,w,h in [cv2.boundingRect(c)] if cv2.contourArea(c) > 20]

#     norm     = (mean_err_map - mean_err_map.min()) / (mean_err_map.max() - mean_err_map.min() + 1e-8)
#     heat_rgb = (cm.plasma(norm)[..., :3] * 255).astype(np.uint8)
#     blend    = (0.55 * heat_rgb + 0.45 * (arr * 255).astype(np.uint8)).astype(np.uint8)

#     def to_b64(a):
#         p = Image.fromarray(a.astype(np.uint8), mode="L" if a.ndim==2 else "RGB")
#         buf = io.BytesIO(); p.save(buf, format="JPEG", quality=85)
#         return base64.b64encode(buf.getvalue()).decode()

#     hist, edges = np.histogram(mean_err_map.flatten(), bins=50, range=(0,0.5))

#     return {
#         "severity": round(severity,3), "mean_error": round(float(mean_err_map.mean()),5),
#         "ssim_score": round(float(ssim_val),4), "threshold": round(float(threshold),5),
#         "verdict": "DEFECTIVE" if severity >= 2.0 else "NORMAL",
#         "defect_count": len(regions), "defect_regions": regions,
#         "images": {
#             "original":      to_b64((arr*255).astype(np.uint8)),
#             "reconstructed": to_b64((recon*255).astype(np.uint8)),
#             "error_map":     to_b64((mean_err_map*255).astype(np.uint8)),
#             "heatmap_blend": to_b64(blend),
#             "ssim_map":      to_b64((ssim_err*255).astype(np.uint8)),
#         },
#         "histogram": {"counts": hist.tolist(), "edges": [round(float(e),4) for e in edges.tolist()]}
#     }


def run_inference(pil_img, sensitivity=1.0):
    encoder, decoder, base_thr = get_model()
    threshold = base_thr * sensitivity

    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0

    #  SAFE encoder output handling
    output = encoder.predict(arr[np.newaxis], verbose=0)

    if isinstance(output, (list, tuple)):
        z_mean = output[0]
    else:
        z_mean = output

    #  SAFE decoder input
    z_mean = np.array(z_mean)

    recon = decoder.predict(z_mean, verbose=0)[0]

    pixel_err    = np.abs(arr - recon)
    mean_err_map = pixel_err.mean(axis=-1)

    gray_o = cv2.cvtColor((arr   * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor((recon * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ssim_val, ssim_map = ssim(gray_o, gray_r, full=True)
    ssim_err = 1 - ssim_map

    defect_mask = mean_err_map > threshold
    severity    = float(defect_mask.sum() / defect_mask.size * 100)

    mask8   = (defect_mask * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = [
        {"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": float(cv2.contourArea(c))}
        for c in cnts
        for x, y, w, h in [cv2.boundingRect(c)]
        if cv2.contourArea(c) > 20
    ]

    norm     = (mean_err_map - mean_err_map.min()) / (mean_err_map.max() - mean_err_map.min() + 1e-8)
    heat_rgb = (cm.plasma(norm)[..., :3] * 255).astype(np.uint8)
    blend    = (0.55 * heat_rgb + 0.45 * (arr * 255).astype(np.uint8)).astype(np.uint8)

    def to_b64(a):
        p = Image.fromarray(a.astype(np.uint8), mode="L" if a.ndim == 2 else "RGB")
        buf = io.BytesIO()
        p.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode()

    hist, edges = np.histogram(mean_err_map.flatten(), bins=50, range=(0, 0.5))

    return {
        "severity": round(severity, 3),
        "mean_error": round(float(mean_err_map.mean()), 5),
        "ssim_score": round(float(ssim_val), 4),
        "threshold": round(float(threshold), 5),
        "verdict": "DEFECTIVE" if severity >= 2.0 else "NORMAL",
        "defect_count": len(regions),
        "defect_regions": regions,
        "images": {
            "original":      to_b64((arr * 255).astype(np.uint8)),
            "reconstructed": to_b64((recon * 255).astype(np.uint8)),
            "error_map":     to_b64((mean_err_map * 255).astype(np.uint8)),
            "heatmap_blend": to_b64(blend),
            "ssim_map":      to_b64((ssim_err * 255).astype(np.uint8)),
        },
        "histogram": {
            "counts": hist.tolist(),
            "edges": [round(float(e), 4) for e in edges.tolist()]
        }
    }


# ── Routes ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _encoder is not None}






@app.get("/api/model/info")
def model_info():
    _,__,thr = get_model()
    return {"encoder_path": ENCODER_PATH, "decoder_path": DECODER_PATH,
            "img_size": IMG_SIZE, "base_threshold": round(thr,5),
            "architecture": "Convolutional VAE (RGB)", "version": "2.0.0"}

@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...), sensitivity: float = 1.0):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    data = await file.read()
    pil  = Image.open(io.BytesIO(data))
    result = run_inference(pil, sensitivity)
    record = {"id": str(uuid.uuid4()), "timestamp": datetime.datetime.now().isoformat(),
              "filename": file.filename, "severity": result["severity"],
              "mean_error": result["mean_error"], "ssim_score": result["ssim_score"],
              "verdict": result["verdict"], "threshold": result["threshold"],
              "defect_count": result["defect_count"]}
    insert_record(record)
    result.update({"id": record["id"], "timestamp": record["timestamp"], "filename": file.filename})
    return result

@app.post("/api/inspect/batch")
async def inspect_batch(files: List[UploadFile] = File(...), sensitivity: float = 1.0):
    results = []
    for f in files:
        if not f.content_type.startswith("image/"): continue
        data = await f.read()
        r = run_inference(Image.open(io.BytesIO(data)), sensitivity)
        record = {"id": str(uuid.uuid4()), "timestamp": datetime.datetime.now().isoformat(),
                  "filename": f.filename, "severity": r["severity"], "mean_error": r["mean_error"],
                  "ssim_score": r["ssim_score"], "verdict": r["verdict"],
                  "threshold": r["threshold"], "defect_count": r["defect_count"]}
        insert_record(record)
        r.update({"id": record["id"], "timestamp": record["timestamp"], "filename": f.filename})
        results.append(r)
    total = len(results); defective = sum(1 for r in results if r["verdict"]=="DEFECTIVE")
    return {"total": total, "defective": defective, "normal": total-defective, "results": results}

@app.get("/api/history")
def history(): return fetch_all()

@app.delete("/api/history")
def delete_history(): clear_db(); return {"message": "History cleared"}

@app.get("/api/stats")
def stats():
    rows = fetch_all()
    if not rows: return {"total":0,"defective":0,"normal":0,"defect_rate":0,"avg_severity":0,"avg_ssim":0,"recent":[]}
    total = len(rows); defective = sum(1 for r in rows if r["verdict"]=="DEFECTIVE")
    return {"total": total, "defective": defective, "normal": total-defective,
            "defect_rate": round(defective/total*100,1),
            "avg_severity": round(sum(r["severity"] for r in rows)/total,2),
            "avg_ssim": round(sum(r["ssim_score"] for r in rows)/total,4),
            "recent": rows[:5]}