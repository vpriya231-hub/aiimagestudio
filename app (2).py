import os
import gradio as gr
from huggingface_hub import InferenceClient

# സെറ്റിങ്സിൽ കൊടുക്കുന്ന ടോക്കൺ സിസ്റ്റം തനിയെ ഇവിടെ എടുത്തോളും
HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient("black-forest-labs/FLUX.1-schnell", token=HF_TOKEN)

def generate_image(prompt):
    try:
        if not prompt:
            return None
        image = client.text_to_image(prompt)
        return image
    except Exception as e:
        print(f"Error: {e}")
        return None

# ഇംഗ്ലീഷ് ഇന്റർഫേസ്
demo = gr.Interface(
    fn=generate_image,
    inputs=gr.Textbox(label="Enter your prompt here"),
    outputs=gr.Image(label="AI Generated Image"),
    title="V-Astra AI Image Generator"
)

if __name__ == "__main__":
    demo.launch()
