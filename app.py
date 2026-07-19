from fastai.vision.all import *
import gradio as gr
import traceback

print("Loading learner...")
learn = load_learner("export.pkl")
print("Learner loaded successfully!")

def predict(img):
    try:
        pred, pred_idx, probs = learn.predict(img)
        return str(pred), f"{probs[pred_idx]:.2%}"
    except Exception:
        return traceback.format_exc(), ""

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Confidence")
    ],
    title="🐻 Bear Classifier",
    description="Upload an image of a bear."
)

if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    ssr_mode=False
)