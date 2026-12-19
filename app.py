"""
#01 大客流风险识别与预警 — 完整系统
YOLO11 人数检测 + 热力图 + 四级预警 + 10分钟趋势预测。
模拟生成图片自带位置真值，真实照片走 YOLO。
"""
import io, os, time, json, threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
from flask import Flask, render_template, request, jsonify, send_file

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False

app = Flask(__name__)
BASE = Path(__file__).parent
STATIC = BASE / "static"

# ---- 缓存：生成图片文件名 → [(x,y), ...] ----
generated_positions = {}   # key: 纯文件名  value: [(cx,cy), ...]

# ---- 全局状态 ----
state = {
    "total_people": 0,
    "zones": {},
    "zone_polygons": {},
    "centers": [],
    "entry_exit_counts": {"entry": 0, "exit": 0},
    "entry_zone": None,
    "exit_zone": None,
    "crowd_history": deque(maxlen=60),
    "trend_history": deque(maxlen=600),
    "heatmap_accum": None,
    "alerts": [],
    "thresholds": {"blue": 10, "yellow": 25, "orange": 50, "red": 80},
    "current_level": "blue",
    "model": None,
    "frame_index": 0,
    "frame": None,
    "raw_frame": None,
    "current_image_name": "",
}
lock = threading.Lock()

# ==================== 工具函数 ====================

def load_model():
    if not HAS_YOLO or not (BASE / 'yolo11n.pt').is_file():
        return None
    try:
        model = YOLO(str(BASE / "yolo11n.pt"))
        print("[MODEL] yolo11n loaded")
        return model
    except Exception as e:
        print(f"[MODEL] yolo11n failed: {e}")
        return None

def detect_people(frame_bgr, model, image_key=""):
    """返回 (人数, [(cx,cy),...], 带标注帧)
    image_key: 纯文件名。先查缓存位置，没有再走 YOLO。
    """
    h, w = frame_bgr.shape[:2]
    annotated = frame_bgr.copy()
    centers = []

    # 优先使用生成时记录的位置
    cached = generated_positions.get(image_key)
    if cached:
        for cx, cy in cached:
            centers.append((cx, cy))
            cv2.circle(annotated, (cx, cy), 7, (0, 255, 255), 2)
            cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), -1)
        return len(centers), centers, annotated

    # YOLO 检测
    if model is not None:
        results = model(frame_bgr, classes=[0], verbose=False)
        if results and results[0].boxes:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                centers.append((cx, cy))
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

    return len(centers), centers, annotated

def point_in_polygon(px, py, poly):
    n = len(poly)
    inside, j = False, n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside

def count_zone_people(centers, poly):
    if not poly or len(poly) < 3:
        return 0
    return sum(1 for cx, cy in centers if point_in_polygon(cx, cy, poly))

def refresh_counts():
    """Use the same relative coordinates for the displayed image and every region."""
    points = state["centers"]
    state["zones"] = {n: count_zone_people(points, poly)
                      for n, poly in state["zone_polygons"].items()}
    state["entry_exit_counts"] = {
        side: count_zone_people(points, state[side + "_zone"])
        for side in ("entry", "exit")
    }

def region_overlay(frame):
    view = frame.copy()
    h, w = frame.shape[:2]
    regions = [(p, (255, 178, 35)) for p in state["zone_polygons"].values()]
    regions.extend([(state["entry_zone"], (30, 155, 255)), (state["exit_zone"], (50, 210, 80))])
    for polygon, color in regions:
        if polygon and len(polygon) >= 3:
            pts = np.asarray([[round(x * w), round(y * h)] for x, y in polygon], np.int32)
            cv2.polylines(view, [pts], True, (38, 37, 33), 5, cv2.LINE_AA)
            cv2.polylines(view, [pts], True, color, 3, cv2.LINE_AA)
    return view

def update_heatmap(centers, h, w, accum, alpha=0.7):
    single = np.zeros((h, w), dtype=np.float32)
    sigma = 25
    for cx, cy in centers:
        y1 = max(0, cy - 3 * sigma)
        y2 = min(h, cy + 3 * sigma)
        x1 = max(0, cx - 3 * sigma)
        x2 = min(w, cx + 3 * sigma)
        if y2 <= y1 or x2 <= x1:
            continue
        yy, xx = np.ogrid[y1:y2, x1:x2]
        dist = ((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)
        single[y1:y2, x1:x2] += np.exp(-dist)
    if accum is None or accum.shape != single.shape:
        return single.copy()
    return alpha * accum + (1 - alpha) * single

def heatmap_to_image(hm, bg, alpha=0.5):
    hm = np.clip(hm, 0, None)
    if hm.max() > 0:
        hm = hm / hm.max()
    hm_u8 = (hm * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    if bg.shape[:2] != hm.shape[:2]:
        bg = cv2.resize(bg, (hm.shape[1], hm.shape[0]))
    return cv2.addWeighted(bg, 1 - alpha, hm_color, alpha, 0)

def determine_alert_level(count, th):
    if count >= th["red"]:    return "red"
    if count >= th["orange"]: return "orange"
    if count >= th["yellow"]: return "yellow"
    return "blue"

def predict_trend(history):
    if len(history) < 5:
        return {"predicted": 0, "trend": "flat", "slope": 0, "r2": 0}
    xs = np.array(range(len(history)), dtype=np.float64)
    ys = np.array(list(history), dtype=np.float64)
    n = len(xs)
    if n < 2:
        return {"predicted": int(ys[-1]), "trend": "flat", "slope": 0, "r2": 0}
    xm, ym = xs.mean(), ys.mean()
    num = ((xs - xm) * (ys - ym)).sum()
    den = ((xs - xm) ** 2).sum()
    slope = num / den if abs(den) > 1e-9 else 0
    inter = ym - slope * xm
    pred = max(0, int(round(slope * (n + 600) + inter)))
    y_pred = slope * xs + inter
    ss_res = ((ys - y_pred) ** 2).sum()
    ss_tot = ((ys - ym) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    if slope > 0.05:       trend = "rising"
    elif slope < -0.05:    trend = "falling"
    else:                  trend = "flat"
    return {"predicted": pred, "trend": trend, "slope": round(slope, 4), "r2": round(r2, 4)}

# ==================== 单帧处理 ====================

def process_frame(frame_bgr, image_key=""):
    """完整处理一帧。image_key 为纯文件名，用于查缓存。"""
    with lock:
        model = state["model"]
        h, w = frame_bgr.shape[:2]

        count, centers, annotated = detect_people(frame_bgr, model, image_key)

        state["centers"] = [(cx / w, cy / h) for cx, cy in centers]
        refresh_counts()

        hm = update_heatmap(centers, h, w, state["heatmap_accum"])
        level = determine_alert_level(count, state["thresholds"])

        state["crowd_history"].append(count)
        state["trend_history"].append(count)
        trend = predict_trend(state["trend_history"])

        state.update(total_people=count,
                     heatmap_accum=hm, current_level=level,
                     frame=annotated, raw_frame=frame_bgr)
        state["frame_index"] += 1

        if level in ("orange", "red"):
            state["alerts"].append({"time": time.strftime("%H:%M:%S"),
                                     "level": level, "count": count,
                                     "frame": state["frame_index"]})
            if len(state["alerts"]) > 100:
                state["alerts"] = state["alerts"][-100:]

        return count, level, trend

# ==================== 路由 ====================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status")
def api_status():
    with lock:
        d = {k: state.get(k, 0) for k in (
            "total_people", "zones", "entry_exit_counts", "current_level",
            "thresholds", "frame_index", "current_image_name")}
        d["image_name"] = d.pop("current_image_name", "")
        d["alerts"] = list(state.get("alerts", []))[-20:]
        return jsonify(d)

@app.route("/api/thresholds", methods=["GET", "POST"])
def api_thresholds():
    if request.method == "POST":
        data = request.get_json()
        with lock:
            for k in ("blue", "yellow", "orange", "red"):
                if k in data:
                    state["thresholds"][k] = int(data[k])
        return jsonify({"ok": True})
    with lock:
        return jsonify(state["thresholds"])

@app.route("/api/trend")
def api_trend():
    with lock:
        trend = predict_trend(state["trend_history"])
        h = list(state["trend_history"])[-120:]
        return jsonify({"trend": trend, "history": h})

@app.route("/api/heatmap")
def api_heatmap():
    with lock:
        hm, raw = state["heatmap_accum"], state["raw_frame"]
        if hm is None or raw is None:
            return "", 204
        overlay = heatmap_to_image(hm, raw)
        _, buf = cv2.imencode(".png", overlay)
        return send_file(io.BytesIO(buf), mimetype="image/png")

@app.route("/api/frame")
def api_frame():
    with lock:
        f = state["frame"]
        if f is None:
            return "", 204
        _, buf = cv2.imencode(".jpg", region_overlay(f), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return send_file(io.BytesIO(buf), mimetype="image/jpeg")

@app.route("/api/zones", methods=["GET", "POST", "DELETE"])
def api_zones():
    with lock:
        if request.method == "POST":
            d = request.get_json()
            name, poly = d.get("name", ""), d.get("polygon", [])
            if name and poly:
                state["zone_polygons"][name] = poly
                refresh_counts()
            return jsonify({"ok": True, "zones": state["zone_polygons"]})
        if request.method == "DELETE":
            name = request.args.get("name", "")
            if name:
                state["zone_polygons"].pop(name, None)
            else:
                state["zone_polygons"].clear()
            refresh_counts()
            return jsonify({"ok": True, "zones": state["zone_polygons"]})
        return jsonify(state["zone_polygons"])

@app.route("/api/entry_exit", methods=["POST"])
def api_entry_exit():
    d = request.get_json()
    with lock:
        if "entry" in d:
            state["entry_zone"] = d["entry"]
        if "exit" in d:
            state["exit_zone"] = d["exit"]
        refresh_counts()
        return jsonify({"ok": True})

def _resolve_path(fname):
    base = fname.replace("\\", "/")
    for prefix in ("generated/", "uploads/"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    for sub in ("uploads", "generated"):
        p = STATIC / sub / base
        if p.exists():
            return p
    return None

def _image_key(fname_or_path):
    """提取纯文件名作为缓存key"""
    return Path(fname_or_path.replace("\\", "/")).name

@app.route("/api/upload", methods=["POST"])
def api_upload():
    files = request.files.getlist("images")
    saved = []
    (STATIC / "uploads").mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.filename:
            fn = f"uploaded_{int(time.time()*1000)}_{f.filename}"
            f.save(str(STATIC / "uploads" / fn))
            saved.append(fn)
    return jsonify({"ok": True, "files": saved})

@app.route("/api/process_image", methods=["POST"])
def api_process_image():
    data = request.get_json()
    fname = data.get("filename", "")
    fpath = _resolve_path(fname)
    if fpath is None:
        return jsonify({"ok": False, "error": "not found"}), 404
    frame_bgr = cv2.imread(str(fpath))
    if frame_bgr is None:
        return jsonify({"ok": False, "error": "bad image"}), 400
    with lock:
        state["current_image_name"] = fname
        if state["model"] is None:
            state["model"] = load_model()
    key = _image_key(fname)
    if key not in generated_positions and state["model"] is None:
        return jsonify({"ok": False,"error": "请先按 README 配置 YOLO11n 或选择模拟场景。"}), 503
    count, level, trend = process_frame(frame_bgr, key)
    return jsonify({"ok": True, "count": count, "level": level, "trend": trend})

@app.route("/api/process_sequence", methods=["POST"])
def api_process_sequence():
    data = request.get_json()
    filenames = data.get("filenames", [])
    if not filenames:
        return jsonify({"ok": False, "error": "empty"}), 400
    with lock:
        state["crowd_history"].clear()
        state["trend_history"].clear()
        state["alerts"].clear()
        state["heatmap_accum"] = None
        state["frame_index"] = 0
        state["frame"] = None
        state["centers"] = []
        refresh_counts()
        state["raw_frame"] = None
        if state["model"] is None:
            state["model"] = load_model()
    if state["model"] is None and any(_image_key(fn) not in generated_positions for fn in filenames):
        return jsonify({"ok": False, "error": "请先按 README 配置 YOLO11n 或选择模拟场景。"}), 503
    results = []
    for fn in filenames:
        fp = _resolve_path(fn)
        if fp is None:
            continue
        f = cv2.imread(str(fp))
        if f is None:
            continue
        count, level, trend = process_frame(f, _image_key(fn))
        results.append({"filename": fn, "count": count, "level": level, "trend": trend})
    return jsonify({"ok": True, "results": results, "total": len(results)})

@app.route("/api/reset", methods=["POST"])
def api_reset():
    with lock:
        state["crowd_history"].clear()
        state["trend_history"].clear()
        state["alerts"].clear()
        state["heatmap_accum"] = None
        state.update(total_people=0, zones={},
                     entry_exit_counts={"entry": 0, "exit": 0},
                     current_level="blue", frame_index=0,
                     frame=None, raw_frame=None,
                     current_image_name="",
                     centers=[])
        if request.args.get("keep_regions") != "1":
            state.update(zone_polygons={}, entry_zone=None, exit_zone=None)
        refresh_counts()
    return jsonify({"ok": True})

# ==================== 生成模拟图片 ====================

@app.route("/api/generate_sample", methods=["POST"])
def api_generate_sample():
    data = request.get_json()
    n = int(data.get("n_people", 30))
    W = int(data.get("width", 1280))
    H = int(data.get("height", 720))
    scenario = data.get("scenario", "street")

    # 绘制背景
    bg = np.full((H, W, 3), (120, 120, 120), dtype=np.uint8)
    if scenario == "street":
        cv2.rectangle(bg, (0, H // 3), (W, 2 * H // 3), (80, 80, 80), -1)
        for i in range(4):
            bx = i * W // 4
            cv2.rectangle(bg, (bx + 20, 10), (bx + W // 4 - 20, H // 3 - 10), (70, 100, 140), -1)
    elif scenario == "plaza":
        bg[:] = (160, 180, 170)
        cv2.rectangle(bg, (100, 100), (W - 100, H - 100), (180, 195, 185), -1)
    else:  # entrance
        bg[:] = (100, 110, 120)
        cv2.rectangle(bg, (W // 2 - 80, H // 2 - 100), (W // 2 + 80, H // 2 + 100), (50, 50, 50), -1)
        cv2.rectangle(bg, (W // 2 - 60, H // 2 - 80), (W // 2 + 60, H // 2 + 80), (180, 200, 220), -1)

    # 画小人并记录位置
    positions = []
    np.random.seed(int(time.time() * 1000) % (2**31))
    for _ in range(n):
        cx = np.random.randint(50, W - 50)
        cy = np.random.randint(50, H - 50)
        color = tuple(int(c) for c in np.random.randint(30, 255, 3).tolist())
        cv2.circle(bg, (cx, cy - 10), 10, color, -1)   # 头
        cv2.line(bg, (cx, cy), (cx, cy + 18), color, 2) # 身体
        cv2.line(bg, (cx, cy + 18), (cx - 8, cy + 30), color, 2)
        cv2.line(bg, (cx, cy + 18), (cx + 8, cy + 30), color, 2)
        positions.append((cx, cy))  # 身体中心作为检测点

    (STATIC / "generated").mkdir(parents=True, exist_ok=True)
    fname = f"sample_{n}p_{scenario}.png"
    cv2.imwrite(str(STATIC / "generated" / fname), bg)

    # 缓存位置
    generated_positions[fname] = positions

    return jsonify({"ok": True, "filename": f"generated/{fname}", "n_people": n})

# ==================== 启动 ====================

def init():
    (STATIC / "uploads").mkdir(parents=True, exist_ok=True)
    (STATIC / "generated").mkdir(parents=True, exist_ok=True)
    state["model"] = load_model()
    print(f"[INIT] {'YOLO ready' if state['model'] else 'No YOLO weights - simulation only'}")

if __name__ == "__main__":
    init()
    print("[SERVER] http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
