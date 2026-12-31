from datetime import datetime
from pathlib import Path
import cv2
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "trpakov/vit-face-expression"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

HISTORY_ROWS = []


def classify_face_emotion(rgb_crop: np.ndarray):
    pil_img = Image.fromarray(rgb_crop)
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    scores = {
        model.config.id2label[i]: float(probs[i])
        for i in range(len(probs))
    }
    dominant = max(scores, key=scores.get)
    return dominant, scores


def make_bar_chart(avg_scores: dict, title: str = "Average Emotion Probabilities"):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    labels = list(avg_scores.keys())
    vals = [avg_scores[k] * 100.0 for k in labels]
    ax.barh(labels, vals)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)")
    ax.set_title(title)
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def analyze_frame(rgb_image: np.ndarray, source_mode: str = "upload", log_history: bool = True):
    if rgb_image is None:
        empty_df = pd.DataFrame(columns=["Time", "Mode", "Face", "Emotion", "Confidence (%)"])
        return None, "Koi image nahi mili.", None, empty_df

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        empty_df = pd.DataFrame(columns=["Time", "Mode", "Face", "Emotion", "Confidence (%)"])
        return rgb_image, "Koi face detect nahi hua. Clear, front-facing light wali photo use karein.", None, empty_df

    annotated = rgb_image.copy()
    all_scores = []
    summary_lines = []
    now_str = datetime.now().strftime("%H:%M:%S")

    # Sort faces left-to-right for consistent numbering
    faces = sorted(faces, key=lambda f: f[0])

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        crop = rgb_image[y : y + h, x : x + w]
        emotion, scores = classify_face_emotion(crop)
        conf = scores[emotion] * 100.0
        all_scores.append(scores)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 0), 2)
        label = f"F{idx}: {emotion} ({conf:.1f}%)"
        cv2.putText(
            annotated,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 0),
            2,
        )
        summary_lines.append(f"- **Face {idx}:** {emotion} ({conf:.1f}%)")

        if log_history:
            HISTORY_ROWS.append({
                "Time": now_str,
                "Mode": source_mode,
                "Face": f"Face {idx}",
                "Emotion": emotion,
                "Confidence (%)": round(conf, 2),
            })

    # Average scores across all detected faces
    keys = all_scores[0].keys()
    avg_scores = {k: float(np.mean([s[k] for s in all_scores])) for k in keys}
    chart = make_bar_chart(avg_scores, f"Detected Faces ({len(faces)}) - Emotion Breakdown")

    hist_df = pd.DataFrame(HISTORY_ROWS[-200:]) if HISTORY_ROWS else pd.DataFrame(
        columns=["Time", "Mode", "Face", "Emotion", "Confidence (%)"]
    )
    summary_md = f"**Total Faces:** {len(faces)}\n" + "\n".join(summary_lines)
    return annotated, summary_md, chart, hist_df


def export_csv():
    if not HISTORY_ROWS:
        return None
    out_path = Path("emotion_session_log.csv")
    pd.DataFrame(HISTORY_ROWS).to_csv(out_path, index=False)
    return str(out_path)


def clear_history():
    HISTORY_ROWS.clear()
    empty_df = pd.DataFrame(columns=["Time", "Mode", "Face", "Emotion", "Confidence (%)"])
    return empty_df, "History clear ho gayi."


with gr.Blocks(title="Pro Facial Emotion Dashboard") as demo:
    gr.Markdown("# Pro Facial Emotion Detection Dashboard")
    gr.Markdown(f"Model: `{MODEL_NAME}` | Device: `{DEVICE.upper()}`")

    with gr.Tabs():
        with gr.Tab("Upload Image"):
            with gr.Row():
                up_in = gr.Image(type="numpy", label="Upload Photo")
                up_out_img = gr.Image(label="Annotated Result")
            up_btn = gr.Button("Detect Emotions", variant="primary")
            with gr.Row():
                up_summary = gr.Markdown()
                up_chart = gr.Plot(label="Emotion Chart")

        with gr.Tab("Webcam Snapshot"):
            with gr.Row():
                snap_in = gr.Image(sources=["webcam"], type="numpy", label="Capture Photo")
                snap_out_img = gr.Image(label="Annotated Result")
            snap_btn = gr.Button("Analyze Snapshot", variant="primary")
            with gr.Row():
                snap_summary = gr.Markdown()
                snap_chart = gr.Plot(label="Emotion Chart")

        with gr.Tab("Live Stream"):
            gr.Markdown("Webcam stream on karein (real-time frame analysis).")
            with gr.Row():
                stream_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Webcam")
                stream_out_img = gr.Image(label="Live Annotated Stream")
            stream_summary = gr.Markdown()
            stream_chart = gr.Plot(label="Live Emotion Chart")

        with gr.Tab("Session Analytics & Export"):
            hist_table = gr.Dataframe(interactive=False, label="Recent Detections")
            with gr.Row():
                export_btn = gr.Button("Download CSV Report")
                clear_btn = gr.Button("Clear History")
            csv_file = gr.File(label="CSV File")
            status_txt = gr.Markdown()

    # Shared history table reference
    up_btn.click(
        lambda img: analyze_frame(img, "upload", True),
        inputs=up_in,
        outputs=[up_out_img, up_summary, up_chart, hist_table],
    )
    snap_btn.click(
        lambda img: analyze_frame(img, "snapshot", True),
        inputs=snap_in,
        outputs=[snap_out_img, snap_summary, snap_chart, hist_table],
    )
    stream_in.stream(
        lambda img: analyze_frame(img, "live_stream", True),
        inputs=stream_in,
        outputs=[stream_out_img, stream_summary, stream_chart, hist_table],
    )
    export_btn.click(export_csv, outputs=csv_file)
    clear_btn.click(clear_history, outputs=[hist_table, status_txt])

if __name__ == "__main__":
    demo.launch(inbrowser=True)