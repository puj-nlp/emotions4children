from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from io import BytesIO
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from models.MultimodalModel import MultimodalModel
import base64
import numpy as np
import matplotlib.pyplot as plt

app = FastAPI(title="Multimodal Emotion Classifier")

# --- Configurar CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# CONFIGURACIÓN
# ============================

num_classes = 6
class_names = ["Alegria", "Tristeza", "Miedo", "Sorpresa", "Enojo", "Calma"]

bert_path = "saved_models/BERT"
swin_path = "saved_models/swin_drawing_model.pth"
multimodal_path = "saved_models/best_multimodal_model.pt"
bert_alert_path = "saved_models/BERT ALERT"
alert_threshold = 0.35

# ============================
# CARGAR BERT
# ============================

tokenizer = AutoTokenizer.from_pretrained(bert_path)

# BERT para extracción de características multimodal
bert_encoder = AutoModel.from_pretrained(bert_path)
text_feature_dim = bert_encoder.config.hidden_size

# BERT unimodal para predicción solo texto
# Usa esto si tu carpeta BERT fue guardada como modelo de clasificación.
bert_text_model = AutoModelForSequenceClassification.from_pretrained(bert_path)
bert_text_model.to(device)
bert_text_model.eval()

# ============================
# CARGAR SWIN
# ============================

swin_encoder = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=False,
    num_classes=num_classes
)

swin_encoder.load_state_dict(torch.load(swin_path, map_location=device))

# Guardamos dimensión antes de quitar la cabeza
image_feature_dim = swin_encoder.head.in_features

# Modelo de imagen unimodal
swin_image_model = swin_encoder
swin_image_model.to(device)
swin_image_model.eval()

# Extractor visual para multimodal
swin_feature_extractor = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=False,
    num_classes=num_classes
)

swin_feature_extractor.load_state_dict(torch.load(swin_path, map_location=device))
swin_feature_extractor.head = torch.nn.Identity()
# ============================
# CARGAR MODELO MULTIMODAL
# ============================

multimodal_model = MultimodalModel(
    bert_encoder=bert_encoder,
    swin_encoder=swin_feature_extractor,
    text_feature_dim=text_feature_dim,
    image_feature_dim=image_feature_dim,
    num_classes=num_classes
)

multimodal_model.load_state_dict(
    torch.load(multimodal_path, map_location=device)
)

multimodal_model.to(device)
multimodal_model.eval()

# ============================
# CARGAR MODELO DE ALERTA EN TEXTO
# ============================

alert_tokenizer = AutoTokenizer.from_pretrained(bert_alert_path)
bert_alert_model = AutoModelForSequenceClassification.from_pretrained(bert_alert_path)
bert_alert_model.to(device)
bert_alert_model.eval()

# ============================
# TRANSFORMACIÓN DE IMAGEN
# ============================

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================
# Funciones Auxiliares
# ============================

FRONTEND_EMOTION_MAP = {
    "Alegria": "felicidad",
    "Tristeza": "tristeza",
    "Miedo": "miedo",
    "Sorpresa": "sorpresa",
    "Enojo": "enojo",
    "Calma": "calma"
}

def tokenize_text(text: str):
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    return {
        "input_ids": encoding["input_ids"].to(device),
        "attention_mask": encoding["attention_mask"].to(device)
    }

def read_image(image_bytes: bytes):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_tensor = image_transform(img).unsqueeze(0).to(device)
    return img_tensor

def image_bytes_to_base64(image_bytes: bytes):
    return base64.b64encode(image_bytes).decode("utf-8")

def generate_occlusion_heatmap(model, image_tensor, pred_idx, grid_size=7):
    model.eval()

    _, _, h, w = image_tensor.shape
    patch_h = h // grid_size
    patch_w = w // grid_size

    with torch.no_grad():
        original_logits = model(image_tensor)
        original_prob = F.softmax(original_logits, dim=1)[0, pred_idx].item()

    heatmap = np.zeros((grid_size, grid_size))

    for i in range(grid_size):
        for j in range(grid_size):
            occluded = image_tensor.clone()

            y1 = i * patch_h
            y2 = (i + 1) * patch_h
            x1 = j * patch_w
            x2 = (j + 1) * patch_w

            occluded[:, :, y1:y2, x1:x2] = 0

            with torch.no_grad():
                logits = model(occluded)
                prob = F.softmax(logits, dim=1)[0, pred_idx].item()

            heatmap[i, j] = original_prob - prob

    heatmap = np.maximum(heatmap, 0)

    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(heatmap, cmap="jet", interpolation="bilinear")
    ax.axis("off")

    buffer = BytesIO()
    plt.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    buffer.seek(0)
    heatmap_base64 = base64.b64encode(buffer.read()).decode("utf-8")

    return heatmap_base64

def predict_alert_from_text(text: str):
    encoding = alert_tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = bert_alert_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        alert_prob = torch.sigmoid(outputs.logits).cpu().numpy()[0][0]

    alert_detected = bool(alert_prob >= alert_threshold)

    return {
        "alert": alert_detected,
        "alert_probability": round(float(alert_prob), 4),
        "alert_threshold": alert_threshold,
        "alert_message": (
            "Se detectó una posible señal de alerta. Se recomienda que el docente revise este caso con especial atención."
            if alert_detected
            else "No se detectó una señal de alerta significativa en el texto."
        )
    }

def format_probs_for_frontend(probs):
    """
    Mantiene compatibilidad con el frontend.
    Devuelve las emociones con nombres en minúscula.
    """
    return {
        FRONTEND_EMOTION_MAP[class_names[i]]: round(float(probs[i]), 4)
        for i in range(num_classes)
    }


def get_confidence_label(prob):
    if prob >= 0.70:
        return "alta"
    elif prob >= 0.45:
        return "moderada"
    else:
        return "baja"


import random

def generate_explanation(emotion, probabilities, mode, top_words=None, modality_weights=None):
    
    sorted_probs = sorted(
        probabilities.items(),
        key=lambda x: x[1],
        reverse=True
    )

    main_emotion, main_prob = sorted_probs[0]
    second_emotion, _ = sorted_probs[1]

    confidence = get_confidence_label(main_prob)

    # ============================
    # FRASES EMPÁTICAS
    # ============================
    emotion_phrases = {
        "felicidad": [
            "parece estar expresando alegría o bienestar.",
            "muestra señales de emoción positiva y energía.",
            "transmite una sensación de felicidad o tranquilidad."
        ],
        "tristeza": [
            "parece reflejar tristeza o melancolía.",
            "se percibe una emoción más apagada o nostálgica.",
            "transmite una sensación de desánimo o sensibilidad emocional."
        ],
        "miedo": [
            "puede reflejar inseguridad o temor.",
            "se percibe cierta tensión o incomodidad emocional."
        ],
        "enojo": [
            "parece expresar frustración o enojo.",
            "se identifican señales de tensión emocional."
        ],
        "sorpresa": [
            "muestra señales de sorpresa o reacción inesperada.",
        ],
        "calma": [
            "transmite tranquilidad o estabilidad emocional.",
        ]
    }

    emotion_sentence = random.choice(
        emotion_phrases.get(main_emotion, ["expresa una emoción clara."])
    )

    # ============================
    # TEXTO (si existe)
    # ============================
    word_part = ""
    if top_words:
        word_part = f"En el texto se destacan palabras como {', '.join(top_words)}, que ayudan a identificar esta emoción. "

    # ============================
    # MODALIDAD
    # ============================
    modality_part = ""

    if modality_weights:
        if modality_weights["text"] > modality_weights["image"]:
            modality_part = "El texto tuvo mayor influencia en la decisión. "
        elif modality_weights["image"] > modality_weights["text"]:
            modality_part = "La imagen fue más determinante en la interpretación. "
        else:
            modality_part = "Ambas modalidades aportaron de forma equilibrada. "
    else:
        if mode == "text":
            modality_part = "La interpretación se basa en el contenido textual. "
        elif mode == "image":
            modality_part = "La interpretación se basa en la información visual. "
        else:
            modality_part = "Se combinaron texto e imagen para obtener el resultado. "

    # ============================
    # CONCLUSIÓN
    # ============================
    conclusion = (
        f"En general, el modelo identifica principalmente {main_emotion} "
        f"con una confianza {confidence}, aunque también aparece {second_emotion} "
        f"como emoción secundaria."
    )

    return f"{word_part}{modality_part}{emotion_sentence} {conclusion}"


def build_response(probs, mode):
    probabilities = format_probs_for_frontend(probs)

    pred_idx = int(probs.argmax())
    pred_emotion_original = class_names[pred_idx]
    pred_emotion = FRONTEND_EMOTION_MAP[pred_emotion_original]

    return {
        "mode": mode,
        "emotion": pred_emotion,
        "probabilities": probabilities,
        "explanation": generate_explanation(
            pred_emotion,
            probabilities,
            mode,
            modality_weights=None
        ),
        "top_emotions": sorted(
            probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]
    }


# ============================
# ENDPOINT TEXTO
# ============================


@app.post("/predict_text/")
async def predict_text(text: str = Form(...)):
    inputs = tokenize_text(text)

    with torch.no_grad():
        outputs = bert_text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        probs = F.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    response = build_response(probs, mode="text")

    response["alert_analysis"] = predict_alert_from_text(text)

    return response


@app.post("/predict_image/")
async def predict_image(image: UploadFile = File(...)):
    image_bytes = await image.read()
    img_tensor = read_image(image_bytes)

    with torch.no_grad():
        logits = swin_image_model(img_tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    response = build_response(probs, mode="image")

    pred_idx = int(probs.argmax())
    response["original_image"] = image_bytes_to_base64(image_bytes)

    response["heatmap_image"] = generate_occlusion_heatmap(
        swin_image_model,
        img_tensor,
        pred_idx
    )

    return response

@app.post("/predict_explained/")
async def predict_explained(
    text: str = Form(...),
    image: UploadFile = File(...)
):
    image_bytes = await image.read()

    inputs = tokenize_text(text)
    img_tensor = read_image(image_bytes)

    with torch.no_grad():
        logits = multimodal_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            images=img_tensor
        )
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    response = build_response(probs, mode="multimodal")

    response["modality_contributions"] = {
        "text": 0.5,
        "image": 0.5
    }

    pred_idx = int(probs.argmax())
    response["original_image"] = image_bytes_to_base64(image_bytes)

    response["heatmap_image"] = generate_occlusion_heatmap(
        swin_image_model,
        img_tensor,
        pred_idx
    )
    response["alert_analysis"] = predict_alert_from_text(text)

    return response

@app.post("/predict_auto/")
async def predict_auto(
    text: str = Form(None),
    image: UploadFile = File(None),
):
    if text and image:
        return await predict_explained(text=text, image=image)
    elif text:
        return await predict_text(text=text)
    elif image:
        return await predict_image(image=image)
    else:
        return {"error": "Debes enviar al menos texto o imagen para analizar."}