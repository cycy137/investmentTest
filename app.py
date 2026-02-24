"""
Investment Advisor - Web UI
"""

import gradio as gr
from main import chat


def respond(user_message, chat_history, history_state):
    if not user_message.strip():
        return "", chat_history, history_state

    response_text, updated_history = chat(user_message, history_state)
    chat_history = chat_history + [
        {"role": "user",      "content": user_message},
        {"role": "assistant", "content": response_text},
    ]
    return "", chat_history, updated_history


def clear_history():
    return [], []


with gr.Blocks(title="智能投资顾问") as demo:
    gr.Markdown("# 💰 智能投资顾问 AI\n> **由 Google Gemini + LangGraph 驱动**")

    history_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="对话记录", height=480)   # ✅ 只保留兼容参数
            with gr.Row():
                msg = gr.Textbox(
                    label="输入你的问题",
                    placeholder="例如：我有10万人民币，想一年赚30%，帮我制定投资计划...",
                    lines=2,
                    scale=4
                )
                send_btn = gr.Button("发送 →", variant="primary", scale=1)

        with gr.Column(scale=1):
            gr.Markdown("### 💡 示例问题")
            for ex in [
                "我有5万美元，12个月目标收益20%，中等风险",
                "我有10万人民币，一年赚40%，高风险",
                "深度分析NVDA，该买入吗？",
                "分析AAPL，现在是买入时机吗？",
                "TSLA值得投资吗？",
            ]:
                gr.Button(ex, size="sm").click(fn=lambda x=ex: x, outputs=msg)

            gr.Markdown("---")
            clear_btn = gr.Button("🗑️ 清空对话", variant="secondary")

    send_btn.click(respond, [msg, chatbot, history_state], [msg, chatbot, history_state])
    msg.submit(respond, [msg, chatbot, history_state], [msg, chatbot, history_state])
    clear_btn.click(clear_history, outputs=[chatbot, history_state])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)