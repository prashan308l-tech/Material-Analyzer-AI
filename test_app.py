
import streamlit as st

st.set_page_config(
    page_title="Dashboard Test",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Material Carbon Analyzer")
st.success("Streamlit is working!")

st.subheader("Dashboard Test")

grade = st.text_input("Enter steel grade", "AISI 4140")

if st.button("Analyze"):
    st.write("Selected material:", grade)

st.metric("Test Energy", "9.84 GJ/t")
st.metric("Test Status", "Running")
