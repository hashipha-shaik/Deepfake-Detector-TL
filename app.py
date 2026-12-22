
from pathlib import Path

from detection.face_detection import detect_and_crop_faces
from models.model_loader import load_model, predict_image


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Input image
IMAGE_PATH = BASE_DIR / "sample_data" / "test_face.jpeg"


def main():

    print("\n===== DEEPFAKE DETECTION SYSTEM =====\n")

    # Step 1: Detect and crop faces
    print("Step 1: Detecting faces...")

    face_paths = detect_and_crop_faces(IMAGE_PATH)

    if not face_paths:
        print("No faces found. Cannot perform classification.")
        return

    # Step 2: Load classification model
    print("\nStep 2: Loading deepfake detection model...")

    processor, model = load_model()

    # Step 3: Classify each face
    print("\nStep 3: Classifying detected faces...\n")

    for i, face_path in enumerate(face_paths):

        label, confidence, class_scores = predict_image(
            face_path,
            processor,
            model
)

        print(f"Face {i+1}")
        print("----------------------")
        print("Prediction:", label)
        print("Confidence:", round(confidence * 100, 2), "%")
        print("Real probability:",
              round(class_scores["realism"], 2), "%")

        print("Fake probability:",
              round(class_scores["deepfake"], 2), "%")
        print()

    print("===== DETECTION COMPLETED =====")


if __name__ == "__main__":
    main()
