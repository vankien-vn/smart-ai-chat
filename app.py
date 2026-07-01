from transformers import pipeline
import gradio as gr

print("Đang tải AI...")

pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device="cuda"
)

def chat(message, history):

    context = ""

    for item in history:
        try:
            user = item["content"]
            context += user + "\n"
        except:
            pass

    prompt = f"""
Bạn là trợ lý AI.
Luôn trả lời bằng tiếng Việt.

{context}

Người dùng:
{message}

Trợ lý:
"""

    output = pipe(
        prompt,
        max_new_tokens=150
    )

    text = output[0]["generated_text"]

    answer = text[len(prompt):]

    return answer

demo = gr.ChatInterface(
    fn=chat,
    title="AI Assistant RTX4050"
)

demo.launch()