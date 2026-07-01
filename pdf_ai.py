import gradio as gr
from pypdf import PdfReader
from transformers import pipeline

print("Đang tải AI...")

pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device="cuda"
)

def summarize(file):

    if file is None:
        return "Chưa chọn PDF"

    reader = PdfReader(file)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    text = text[:5000]

    prompt = f"""
Tóm tắt tài liệu sau bằng tiếng Việt.

{text}

Yêu cầu:
- 5 ý chính
- dễ hiểu
"""

    output = pipe(
        prompt,
        max_new_tokens=300
    )

    result = output[0]["generated_text"]

    return result[len(prompt):]

demo = gr.Interface(
    fn=summarize,
    inputs=gr.File(),
    outputs="text",
    title="AI PDF Summary"
)

demo.launch()