import cv2

image = cv2.imread("sampledata/test_face.jpeg")

if image is None:
    print("error")
else:
    print("image found")  

    height, width, channels = image.shape

    print("width:", width)
    print("Height:", height)

    cv2.imshow("My First Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWimdows()


print("Image data type:", image.dtype)
print("Image array shape:", image.shape)
print("First pixel:", image[0, 0])
print("Total pixels:", image.size // 3)