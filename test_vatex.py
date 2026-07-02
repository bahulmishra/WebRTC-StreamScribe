import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import numpy as np
from PIL import Image

def test():
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained("microsoft/git-base-vatex")
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-vatex")
    
    frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * 6
    pil_images = [Image.fromarray(f) for f in frames]
    
    print("Processing images...")
    inputs = processor(images=pil_images, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    print("Shape from processor:", pixel_values.shape)
    
    if pixel_values.ndim == 4:
        pixel_values = pixel_values.unsqueeze(0)
    print("Shape after unsqueeze:", pixel_values.shape)
    
    print("Testing image_encoder...")
    try:
        out = model.git.image_encoder(pixel_values)
        print("image_encoder success!", out.last_hidden_state.shape)
    except Exception as e:
        print("image_encoder FAILED:", e)
        
    print("Testing generate()...")
    try:
        out_ids = model.generate(pixel_values=pixel_values, max_new_tokens=10)
        print("generate() success!")
    except Exception as e:
        print("generate() FAILED:", e)

if __name__ == "__main__":
    test()
