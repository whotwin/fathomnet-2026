
import requests
import PIL
import timm
import torch

device = "cuda"
model_name = "resnet50_clip.openai"

# Load the model
model = timm.create_model(model_name, pretrained=True)
model.eval()
model.to(device)

# Load the processor
data_config = timm.data.resolve_model_data_config(model)
processor = timm.data.create_transform(**data_config, is_training=False)

# Example Image
url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
image = PIL.Image.open(requests.get(url, stream=True).raw)

with torch.no_grad():
    input_tensor = processor(image).unsqueeze(0).to(device) # Shape 1 x 3 x 224 x 224
    output_tensor = model(input_tensor) # Shape 1 x 1024
