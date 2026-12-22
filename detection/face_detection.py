
import cv2
import mediapipe as mp
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent


def detect_and_crop_faces(image_path, output_dir=None):

    image_path = Path(image_path)

    if output_dir is None:
        output_dir = BASE_DIR / "results"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    original_image = image.copy()

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Initialize MediaPipe
    mp_face_detection = mp.solutions.face_detection

    cropped_faces = []

    with mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    ) as face_detector:

        results = face_detector.process(rgb_image)

        if results.detections:

            height, width, _ = image.shape

            print("Number of faces detected:",
                  len(results.detections))

            for i, detection in enumerate(results.detections):

                bbox = detection.location_data.relative_bounding_box

                # Calculate bounding box
                x1 = max(0, int(bbox.xmin * width))
                y1 = max(0, int(bbox.ymin * height))

                x2 = min(
                    width,
                    int((bbox.xmin + bbox.width) * width)
                )

                y2 = min(
                    height,
                    int((bbox.ymin + bbox.height) * height)
                )
                

                if x2 <= x1 or y2 <= y1:
                    continue

                # Crop original face
                face = original_image[y1:y2, x1:x2]

                if face.size > 0:

                    face_path = output_dir / f"face_{i+1}.jpg"

                    cv2.imwrite(str(face_path), face)

                    cropped_faces.append(face_path)

                    print(f"Face {i+1} saved: {face_path}")

    if not cropped_faces:
        print("No faces detected!")

    return cropped_faces


# Run independently for testing
if __name__ == "__main__":

    test_image = BASE_DIR / "sample_data" / "test_face.jpeg"

    faces = detect_and_crop_faces(test_image)

    print("\nTotal cropped faces:", len(faces))

