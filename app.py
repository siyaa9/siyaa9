import os
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from collections import Counter
from datetime import datetime

# Load trained YOLOv8 model
model = YOLO("best.pt")

history = []

def detect_objects(image):

    if image is None:
        return None, "Upload an image first", None, None, None

    results = model.predict(image, conf=0.25)
    result = results[0]

    # Annotated image
    annotated = result.plot()[:, :, ::-1]

    # Extract object information
    records = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        records.append({
            "Object": model.names[class_id],
            "Confidence (%)": round(confidence * 100, 2)
        })

    df = pd.DataFrame(
        records,
        columns=["Object", "Confidence (%)"]
    )

    # Object counting
    counts = Counter(df["Object"]) if not df.empty else Counter()

    summary = "\n".join(
        f"{name}: {count}"
        for name, count in counts.items()
    )

    summary += f"\n\nTotal Objects: {len(records)}"

    # Detection history
    for item in records:
        history.append({
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **item
        })

    history_df = pd.DataFrame(history)

    # Statistics chart
    fig, ax = plt.subplots(figsize=(8, 4))

    if counts:
        ax.bar(counts.keys(), counts.values())
        ax.set_title("Object Detection Statistics")
        ax.set_xlabel("Object Categories")
        ax.set_ylabel("Number of Objects")
        plt.xticks(rotation=45)
    else:
        ax.text(0.5, 0.5, "No objects detected",
                ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()

    return annotated, summary, df, fig, history_df


# Gradio interface
with gr.Blocks(title="YOLOv8 Object Detection") as demo:

    gr.Markdown("# YOLOv8 Object Detection System")
    gr.Markdown("Upload an image to detect and analyse objects.")

    with gr.Row():
        input_image = gr.Image(
            type="pil",
            label="Upload Image"
        )

        output_image = gr.Image(
            label="Detection Result"
        )

    detect_btn = gr.Button(
        "Detect Objects",
        variant="primary"
    )

    summary = gr.Textbox(label="Detection Summary")
    table = gr.Dataframe(label="Confidence Scores")
    chart = gr.Plot(label="Detection Statistics")
    history_table = gr.Dataframe(label="Detection History")

    detect_btn.click(
        detect_objects,
        inputs=input_image,
        outputs=[
            output_image,
            summary,
            table,
            chart,
            history_table
        ]
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
