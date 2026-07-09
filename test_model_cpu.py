from llava.model.builder import load_pretrained_model

model_path = "LLaVA-SpaceSGG"

print("A iniciar carregamento...")

tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path,
    None,
    "llava",
    device_map="cpu"
)

print("Modelo carregado!")
print(type(model))