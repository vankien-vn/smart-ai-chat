import streamlit as st

st.title("AI của tôi")

name = st.text_input("Nhập tên:")

if name:
    st.write("Xin chào", name)