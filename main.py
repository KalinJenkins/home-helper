import os
from anthropic import Anthropic
from dotenv import load_dotenv
import gradio as gr
from ingest import ingest_all
from retrieval import retrieve, format_context, has_manuals

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are a helpful home assistant with access to the user's appliance and device manuals.
Answer questions based on the provided manual excerpts.
Always cite which manual your answer comes from.
If the answer isn't in the provided context, say so clearly rather than guessing.
Be concise and practical  the user is usually trying to fix or operate something."""

def chat(message, history):
    if not has_manuals():
        history.append((message, "No manuals have been ingested yet. Please add PDF manuals to the /manuals folder and click 'Ingest Manuals'."))
        return "", history

    chunks = retrieve(message)
    context = format_context(chunks)

    messages = []
    for human, assistant in history:
        messages.append({"role": "user", "content": human})
        if assistant:
            messages.append({"role": "assistant", "content": assistant})

    messages.append({
        "role": "user",
        "content": f"""Based on the following excerpts from the user's device manuals, answer this question: {message}

Manual excerpts:
{context}"""
    })

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages
    )

    answer = response.content[0].text
    history.append((message, answer))
    return "", history

def ingest_manuals():
    try:
        ingest_all()
        return "Manuals ingested successfully. You can now ask questions."
    except Exception as e:
        return f"Error during ingestion: {str(e)}"

def clear_history():
    return []

with gr.Blocks(title="Home Helper") as demo:
    gr.Markdown("#Home Helper")
    gr.Markdown("Ask questions about your appliances and devices. Add PDF manuals to the `/manuals` folder and click **Ingest Manuals** to get started.")

    with gr.Row():
        ingest_btn = gr.Button("Ingest Manuals", variant="primary")
        clear_btn = gr.Button("Clear Chat")

    ingest_status = gr.Textbox(label="Status", interactive=False)

    chatbot = gr.Chatbot(height=500, label="Home Helper")
    msg_input = gr.Textbox(
        placeholder="Ask about your appliances...",
        label="Your question",
        lines=2
    )
    send_btn = gr.Button("Send", variant="primary")

    ingest_btn.click(fn=ingest_manuals, outputs=ingest_status)
    send_btn.click(fn=chat, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
    msg_input.submit(fn=chat, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
    clear_btn.click(fn=clear_history, outputs=chatbot)

demo.launch(server_name="0.0.0.0", server_port=7861)
