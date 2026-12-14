import io
import base64
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

app = Flask(__name__)

# 1. Konfigurasi Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Preprocessing Gambar (Sama persis dengan saat training)
transform_web = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. Load Arsitektur ResNet18 Baru & Bobot model_baru.pth
def load_model(model_path="model_baru.pth"):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 1),
        nn.Sigmoid()
    )
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

model_web = load_model("model_baru.pth")

# Hook untuk menangkap aktivasi & gradien pada layer4 (untuk Grad-CAM)
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

model_web.layer4.register_forward_hook(forward_hook)
model_web.layer4.register_full_backward_hook(backward_hook)

def apply_jet_colormap(cam_2d):
    """Mengubah array 2D [0..1] menjadi RGB Jet Colormap (Biru -> Cyan -> Hijau -> Kuning -> Merah)."""
    r = np.clip(1.5 - np.abs(4.0 * cam_2d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_2d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_2d - 1.0), 0.0, 1.0)
    heatmap = np.stack([r, g, b], axis=-1)
    return (heatmap * 255).astype(np.uint8)

def generate_gradcam_base64(pil_img, input_tensor):
    """Menghasilkan overlay Grad-CAM kontinu dalam format data URI Base64."""
    global activations, gradients
    model_web.zero_grad()

    input_grad = input_tensor.clone().detach().requires_grad_(True)
    output = model_web(input_grad)

    # Hitung gradien terhadap skor kelas dominan
    score = output[0, 0] if output.item() >= 0.5 else (1.0 - output[0, 0])
    score.backward()

    # Global Average Pooling pada gradien (shape: [1, 512, 7, 7] -> [512])
    pooled_grads = torch.mean(gradients, dim=[0, 2, 3])
    act = activations.detach()[0]  # [512, 7, 7]

    for i in range(act.shape[0]):
        act[i, :, :] *= pooled_grads[i]

    # Rata-rata berbobot di seluruh kanal & terapkan ReLU
    heatmap = torch.mean(act, dim=0)
    heatmap = F.relu(heatmap)

    # Normalisasi ke rentang [0, 1]
    if torch.max(heatmap) > 1e-8:
        heatmap /= torch.max(heatmap)

    # Upsampling halus (bicubic) ke ukuran asli gambar yang diunggah
    orig_w, orig_h = pil_img.size
    heatmap_resized = F.interpolate(
        heatmap.unsqueeze(0).unsqueeze(0),
        size=(orig_h, orig_w),
        mode="bicubic",
        align_corners=False
    ).squeeze().cpu().numpy()
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)

    # Terapkan Jet Colormap dan gabungkan (blend) dengan gambar asli
    heatmap_rgb = apply_jet_colormap(heatmap_resized)
    orig_np = np.array(pil_img, dtype=np.float32)
    blended = (0.55 * orig_np + 0.45 * heatmap_rgb.astype(np.float32)).astype(np.uint8)

    # Encode ke PNG Base64
    out_img = Image.fromarray(blended)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}", float(output.item())

# 4. Route Utama
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# 5. Endpoint Prediksi + Grad-CAM
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Field 'image' tidak ditemukan"}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "File gambar kosong"}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        input_tensor = transform_web(img).unsqueeze(0).to(device)

        gradcam_uri, prob_segar = generate_gradcam_base64(img, input_tensor)

        prob_busuk = 1.0 - prob_segar
        spoilage_percent = int(round(prob_busuk * 100))
        freshness_score = 100 - spoilage_percent
        confidence = round(max(prob_segar, prob_busuk) * 100, 1)

        clean_name = file.filename.rsplit(".", 1)[0].replace("-", " ").replace("_", " ").strip()
        item_name = clean_name.capitalize() if clean_name else "Sampel"

        return jsonify({
            "item_name": item_name,
            "spoilage_percent": spoilage_percent,
            "freshness_score": freshness_score,
            "color_score": max(10, min(99, 100 - int(spoilage_percent * 0.90))),
            "texture_score": max(10, min(99, 100 - int(spoilage_percent * 0.85))),
            "spot_percent": min(96, max(2, int(spoilage_percent * 1.12))),
            "confidence": confidence,
            "gradcam_image": gradcam_uri
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)