from diffusers import StableDiffusionPipeline
import torch

# Use CPU
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
).to("cpu")

prompt = "a cyberpunk city skyline at night, ultra detailed"
image = pipe(prompt).images[0]
image.save("output.png")

print("Image saved as output.png")
