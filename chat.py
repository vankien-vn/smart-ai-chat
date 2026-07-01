from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device="cuda"
)

prompt = """
Hãy trả lời bằng tiếng Việt.
Giới thiệu AI trong 5 câu.
"""

result = pipe(
    prompt,
    max_new_tokens=150
)

print(result[0]["generated_text"])