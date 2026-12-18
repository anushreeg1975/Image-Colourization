import streamlit as st
import numpy as np
import tempfile
import os
from PIL import Image
from classical_CV import ProgressiveColorFiller  # your model file

st.set_page_config(page_title="Image Colorization", layout="wide")
st.title("🎨 Image Colorization using Classical Computer Vision")

# Sidebar: Select approach
st.sidebar.header("📄 Select Approach")
page = st.sidebar.radio("Choose a colorization method:", ["Approach 1: Classical CV", "Approach 2", "Approach 3"])

# -------------------- APPROACH 1: Classical CV ------------------- #

if page == "Approach 1: Classical CV":
    st.markdown("""    
    You can upload your own image pair or try it using our samples:
    """)

    sample_gray_path = "data1/original/gray_0016.png"
    sample_hint_path = "data1/visual-clues/clue_0016.png"

    st.subheader("🎓 Try with Sample Images")
    col1, col2 = st.columns(2)
    with col1:
        st.image(sample_gray_path, caption="Sample Grayscale Image", use_container_width=True)
        with open(sample_gray_path, "rb") as f:
            st.download_button("⬇️ Download Grayscale Image", f, file_name="gray_sample.png", mime="image/png")
    with col2:
        st.image(sample_hint_path, caption="Sample Clue Image", use_container_width=True)
        with open(sample_hint_path, "rb") as f:
            st.download_button("⬇️ Download Clue Image", f, file_name="hint_sample.png", mime="image/png")

    st.divider()

    st.subheader("📤 Upload Your Own Images")
    col1, col2 = st.columns(2)
    with col1:
        gray_file = st.file_uploader("Upload Grayscale Image", type=["png", "jpg", "jpeg"], key="gray1")
    with col2:
        hint_file = st.file_uploader("Upload Color Hint Image", type=["png", "jpg", "jpeg"], key="hint1")

    if gray_file and hint_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp1, \
             tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp2:
            tmp1.write(gray_file.read())
            tmp2.write(hint_file.read())

            colorizer = ProgressiveColorFiller(gray_image_path=tmp1.name, hint_image_path=tmp2.name)

            if st.button("🚀 Start Colorization"):
                with st.spinner("Running Jacobi iterations..."):
                    colorizer.colorize(max_iterations=500, save_interval=100)
                st.success("✅ Colorization complete!")

                st.image(colorizer.intermediate_outputs[-1], caption="🎨 Final Colorized Result", use_container_width=True)

                with st.expander("📉 Show Intermediate Iterations"):
                    for i, img in enumerate(colorizer.intermediate_outputs[:-1]):
                        st.image(img, caption=f"Iteration {100 * (i + 1)}", use_container_width=True)

                final = (colorizer.intermediate_outputs[-1] * 255).astype(np.uint8)
                final_img = Image.fromarray(final)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_out:
                    final_img.save(tmp_out.name)
                    with open(tmp_out.name, "rb") as f:
                        st.download_button("📥 Download Final Result", f, file_name="colorized_result.png", mime="image/png")

        os.remove(tmp1.name)
        os.remove(tmp2.name)

# --------------------- APPROACH 2 ------------------ #

elif page == "Approach 2":
    st.subheader("Approach 2")
    st.info("... ")

# --------------------- APPROACH 3------------------ #

elif page == "Approach 3":
    st.subheader("Approach 3")
    st.info("...")
