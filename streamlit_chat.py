import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="AI Chat",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def load_model():

    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        device="cuda"
    )

pipe = load_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 AI Chat Local")

with st.sidebar:

    st.header("Cài đặt")

    if st.button("Xóa hội thoại"):
        st.session_state.messages=[]

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user = st.chat_input("Nhập tin nhắn...")

if user:

    st.session_state.messages.append(
        {
            "role":"user",
            "content":user
        }
    )

    with st.chat_message("user"):
        st.write(user)

    context=""

    for m in st.session_state.messages:

        role="Người dùng"

        if m["role"]=="assistant":
            role="Trợ lý"

        context+=f"{role}: {m['content']}\n"

    prompt=f"""
Bạn là trợ lý AI.

Luôn trả lời bằng tiếng Việt.

{context}

Trợ lý:
"""

    with st.spinner("Đang suy nghĩ..."):

        output=pipe(
            prompt,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7
        )

    text=output[0]["generated_text"]

    answer=text[len(prompt):].strip()

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )

    with st.chat_message("assistant"):
        st.write(answer)