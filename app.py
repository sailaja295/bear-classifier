from fastai.vision.all import *
import gradio as gr
import traceback
import logging
import warnings
import spaces

# Force python to ignore the harmless asyncio cleanup warnings
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", category=UserWarning, module="fastai")


# Mandatory helper function from Fastbook Chapter 2
def is_bear(x): 
    return x

print("Loading learner...")
learn = load_learner("export.pkl")
print("Learner loaded successfully!")

categories = learn.dls.vocab

@spaces.GPU 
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
    description="Upload an image of a bear and the model will predict its species."
)

if __name__ == "__main__":
    # CRITICAL FIX: Turn off SSR to stop the asyncio event loop cleanup error
    demo.launch(ssr_mode=False)
