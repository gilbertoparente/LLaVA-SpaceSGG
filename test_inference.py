import torch
from PIL import Image


from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

# ----------------------------------------------------
# Configuração
# ----------------------------------------------------

MODEL_PATH = "LLaVA-SpaceSGG"
IMAGE_PATH = "test.jpg"

print("A carregar modelo...")

tokenizer, model, image_processor, context_len = load_pretrained_model(
    MODEL_PATH,
    None,
    "llava",
    device="cpu"
)

# ----------------------------------------------------
# Forçar CPU + Float32
# ----------------------------------------------------

model = model.cpu()
model = model.float()

vision_tower = model.get_model().get_vision_tower()
vision_tower = vision_tower.cpu()
vision_tower.float()

model.get_model().mm_projector = (
    model.get_model().mm_projector
    .cpu()
    .float()
)

model.eval()

print("Modelo carregado!")

# ----------------------------------------------------
# Carregar imagem
# ----------------------------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")

image_tensor = process_images(
    [image],
    image_processor,
    model.config
)

image_tensor = image_tensor.to(
    device="cpu",
    dtype=torch.float32
)

# ----------------------------------------------------
# Prompt
# ----------------------------------------------------

question = (
    "Describe the image and explain the spatial relationships "
    "between all visible objects."
)

conv = conv_templates["llava_v1"].copy()

conv.append_message(
    conv.roles[0],
    DEFAULT_IMAGE_TOKEN + "\n" + question
)

conv.append_message(
    conv.roles[1],
    None
)

prompt = conv.get_prompt()

input_ids = tokenizer_image_token(
    prompt,
    tokenizer,
    IMAGE_TOKEN_INDEX,
    return_tensors="pt"
).unsqueeze(0).cpu()

# ----------------------------------------------------
# Diagnóstico
# ----------------------------------------------------

print("\n===== DISPOSITIVOS =====")
print("Modelo:", next(model.parameters()).device)
print("Modelo dtype:", next(model.parameters()).dtype)
print(
    "Vision dtype:",
    next(model.get_model().get_vision_tower().parameters()).dtype
)
print(
    "Projector dtype:",
    next(model.get_model().mm_projector.parameters()).dtype
)
print("Imagem:", image_tensor.device, image_tensor.dtype)
print("Input IDs:", input_ids.device)
print("========================\n")

# ----------------------------------------------------
# Inferência
# ----------------------------------------------------

print("A gerar resposta...")

with torch.inference_mode():

    output_ids = model.generate(
        inputs=input_ids,
        images=image_tensor,
        do_sample=False,
        temperature=0,
        max_new_tokens=64,
        use_cache=False
    )

answer = tokenizer.decode(
    output_ids[0],
    skip_special_tokens=True
)

print("\n===== RESPOSTA =====")
print(answer)