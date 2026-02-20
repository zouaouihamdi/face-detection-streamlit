import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Face Detection", layout="centered")
st.title("Face Detection (Viola-Jones / Haar Cascade)")

st.markdown("""
### How to use
- Choose an image source: Camera or Upload.
- The app detects faces and draws rectangles around them.
- You can change the rectangle color using the color picker.
""")

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

source = st.radio("Choose image source:", ["Camera", "Upload"], horizontal=True)

image_bgr = None

if source == "Camera":
    cam_photo = st.camera_input("Take a photo")
    if cam_photo is not None:
        file_bytes = np.asarray(bytearray(cam_photo.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
else:
    uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if image_bgr is None:
    st.info("Choose Camera and take a photo, or upload an image to start.")
    st.stop()

color_hex = st.color_picker("Rectangle color", "#00ff00")
color_hex = color_hex.lstrip("#")
r = int(color_hex[0:2], 16)
g = int(color_hex[2:4], 16)
b = int(color_hex[4:6], 16)
rectangle_color = (b, g, r)

gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
min_neighbors = st.slider("minNeighbors", min_value=1, max_value=15, value=5)
scale_factor = st.slider("scaleFactor", min_value=1.01, max_value=1.5, value=1.1, step=0.01)
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=scale_factor,
    minNeighbors=min_neighbors,
    minSize=(30, 30)
)

output = image_bgr.copy()
for (x, y, w, h) in faces:
    cv2.rectangle(output, (x, y), (x + w, y + h), rectangle_color, 2)

output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

st.subheader("Result")
st.image(output_rgb, caption=f"Faces detected: {len(faces)}", use_container_width=True)
_, buffer = cv2.imencode(".jpg", output)
image_bytes = buffer.tobytes()

st.download_button(
    label="Download image",
    data=image_bytes,
    file_name="detected_faces.jpg",
    mime="image/jpeg"
)