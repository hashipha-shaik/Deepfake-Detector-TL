
import cv2
import mediapipe as mp
import os

# Load the image
image = cv2.imread("sample_data/test_face.jpeg")

if image is None:
    print("Error: Image not found!")
    exit()

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Initialize MediaPipe face detector
mp_face_detection = mp.solutions.face_detection

with mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
) as face_detector:

    # Detect faces
    results = face_detector.process(rgb_image)

    if results.detections:
        print("Number of faces detected:",
              len(results.detections))

        os.makedirs("results", exist_ok=True)

        height, width, _ = image.shape

        for i, detection in enumerate(results.detections):

            # Get face bounding box
            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * width)
            y = int(bbox.ymin * height)
            w = int(bbox.width * width)
            h = int(bbox.height * height)

            # Keep coordinates inside image boundaries
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            # Draw rectangle around face
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Crop the face from original image
            face = image[y1:y2, x1:x2]

            if face.size > 0:
                cv2.imwrite(
                    f"results/face_{i+1}.jpg",
                    face
                )

                print(f"Face {i+1} saved successfully!")

        # Display detected faces
        cv2.imshow("Face Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    else:
        print("No faces detected!")
