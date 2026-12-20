import streamlit as st
from streamlit_drawable_canvas import st_canvas

st.set_page_config(layout="wide")

st.title("Canvas Test")

canvas_result = st_canvas(
    drawing_mode="rect",
    stroke_width=3,
    stroke_color="#00FF00",
    fill_color="rgba(0, 255, 0, 0.2)",
    height=400,
    width=700,
    key="canvas"
)

st.write("Draw a rectangle to test the canvas.")