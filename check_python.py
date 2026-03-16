import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import cv2

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Underwater Object Detection",
    page_icon="🌊",
    layout="wide"
)

# ---------------- MODERN UI STYLE ----------------
st.markdown("""
<style>

/* Remove white header space */
header {visibility: hidden;}
.block-container {padding-top: 1rem;}

/* Main background */
.stApp{
    background: linear-gradient(135deg,#020617,#0f172a);
    color:white;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#020617;
}

section[data-testid="stSidebar"] *{
    color:white;
}

/* Title */
.title{
    font-size:48px;
    font-weight:700;
    text-align:center;
    background:linear-gradient(90deg,#22d3ee,#3b82f6,#6366f1);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

/* Cards */
.card{
    background:rgba(255,255,255,0.05);
    padding:20px;
    border-radius:12px;
    text-align:center;
    border:1px solid rgba(255,255,255,0.1);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg,#3b82f6,#6366f1);
    color:white;
    border:none;
    border-radius:8px;
    padding:10px 20px;
    font-weight:600;
}

/* Button hover */
.stButton > button:hover{
    background: linear-gradient(90deg,#2563eb,#4f46e5);
}

/* Download button */
.stDownloadButton > button{
    background: linear-gradient(90deg,#22c55e,#16a34a);
    color:white;
    border:none;
    border-radius:8px;
    padding:10px 20px;
    font-weight:600;
}

.stDownloadButton > button:hover{
    background: linear-gradient(90deg,#16a34a,#15803d);
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("<div class='title'>🌊 Underwater Object Detection AI</div>", unsafe_allow_html=True)
st.write("Deep Learning system for detecting marine species using YOLOv8")

st.divider()

# ---------------- LOAD MODEL ----------------
model = YOLO("runs/detect/train7/weights/best.pt")

# ---------------- CONFIDENCE SLIDER ----------------
conf = st.slider("Detection Confidence",0.1,1.0,0.25)

# ---------------- HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload Underwater Image",
    type=["jpg","jpeg","png"]
)

# ---------------- DETECTION ----------------
if uploaded_file:

    image = Image.open(uploaded_file)
    img_array = np.array(image)

    col1,col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image,use_column_width=True)

    results = model.predict(img_array,conf=conf)

    result_img = results[0].plot()

    with col2:
        st.subheader("Detection Result")
        st.image(result_img,use_column_width=True)

    boxes = results[0].boxes
    names = model.names

    objects=[]
    confidence=[]

    for box in boxes:
        cls=int(box.cls[0])
        conf_val=float(box.conf[0])

        objects.append(names[cls])
        confidence.append(conf_val)

    if objects:

        df=pd.DataFrame({
            "Object":objects,
            "Confidence":confidence
        })

        # ---------------- TABLE ----------------
        st.subheader("Detected Objects")
        st.dataframe(df,use_container_width=True)

        counts=df["Object"].value_counts()

        # ---------------- SUMMARY CARDS ----------------
        st.subheader("Detection Summary")

        cols=st.columns(len(counts))

        for i,(obj,count) in enumerate(counts.items()):
            cols[i].markdown(f"""
            <div class="card">
            <h3>{obj}</h3>
            <h1>{count}</h1>
            </div>
            """,unsafe_allow_html=True)

        # ---------------- STATISTICS ----------------
        st.subheader("Object Statistics")
        st.bar_chart(counts,use_container_width=True)

        # ---------------- DOWNLOAD ----------------
        st.subheader("Download Result")

        st.download_button(
            label="Download Detection Image",
            data=cv2.imencode(".jpg",result_img)[1].tobytes(),
            file_name="detection_result.jpg",
            mime="image/jpg"
        )

        # ---------------- SAVE HISTORY ----------------
        st.session_state.history.append(counts.to_dict())

# ---------------- SIDEBAR HISTORY ----------------
st.sidebar.title("Detection History")

if st.session_state.history:

    for i,h in enumerate(st.session_state.history):
        st.sidebar.markdown(f"### Detection {i+1}")

        for k,v in h.items():
            st.sidebar.write(f"{k} : {v}")

else:
    st.sidebar.write("No detections yet")