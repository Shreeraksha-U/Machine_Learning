# Text Detection and Extraction using OpenCV and OCR
import cv2
import pytesseract
from matplotlib import pyplot as plt

# 1. CRITICAL WINDOWS FIX: Tell Python where Tesseract lives
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Loading Image
image_path = "D:/projects/Machine_Learning/OCR_Extraction/fonts_sample_ocrb_medium.jpg"
image = cv2.imread(image_path)

# Check if image actually loaded to prevent crashing
if image is None:
    print(f"Error: Could not open or find '{image_path}'. Make sure it's in your project folder!")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Grayscale from Image (FIXED: changed 'img' to 'image')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print("Displaying Grayscale Image...")

# FIXED: Replaced Google Colab's cv2_imshow with matplotlib
plt.figure(figsize=(10, 6))
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis("off")
plt.show()

# Display Original Image
plt.figure(figsize=(10, 6))
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

# Extraction of Text from Image
extracted_text = pytesseract.image_to_string(image_rgb)
print("\n--- Extracted Text ---:\n")
print(extracted_text)

# Get bounding box data
data = pytesseract.image_to_data(image_rgb, output_type=pytesseract.Output.DICT)

# Create a copy of the RGB image so we don't overwrite the original data
image_boxes = image_rgb.copy()

n_boxes = len(data['level'])
for i in range(n_boxes):
    # FIXED: Only draw boxes if Tesseract actually found text (confidence > 0)
    if int(data['conf'][i]) > 0:
        (x, y, w, h) = (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
        # Drawing a green box (0, 255, 0) around detected words
        cv2.rectangle(image_boxes, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Display final bounding boxes
plt.figure(figsize=(10, 6))
plt.imshow(image_boxes)
plt.title("Image with Text Bounding Boxes")
plt.axis("off")
plt.show()
