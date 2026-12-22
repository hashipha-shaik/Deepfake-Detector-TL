
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Hugging Face model
MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"

# Select device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():

    print("Loading deepfake detection model...")

    # Load image processor
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    # Load pretrained classification model
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")
    print("Running on:", DEVICE)

    return processor, model



def predict_image(image_path, processor, model):

    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][predicted_class].item()

    label = model.config.id2label[predicted_class]

    # Get probabilities of both classes
    class_scores = {
    model.config.id2label[i].lower(): probabilities[0][i].item() * 100
    for i in range(probabilities.shape[1])
}
    return label, confidence, class_scores



if __name__ == "__main__":

    processor, model = load_model()

    image_path = "results/face_1.jpg"

    label, confidence = predict_image(
        image_path,
        processor,
        model
    )

    print("\n----- DEEPFAKE DETECTION RESULT -----")
    print("Image:", image_path)
    print("Prediction:", label)
    print("Confidence:", round(confidence * 100, 2), "%")
