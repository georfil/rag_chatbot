from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

import gradio as gr
from document_qa_bot.config import get_config
from document_qa_bot.rag_pipeline import RAGPipeline
from document_qa_bot.styles.css import CHATBOT_CSS, DOCUMENT_CARD_CSS

config = get_config()
# ── Singleton Pipeline ─────────────────────────────────────────────────────────
pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    """Return the singleton RAGPipeline, initializing it on first call."""
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline()
    return pipeline

    
class FileView:

    FILE_ICONS = {
        ".pdf":  "<i class='fa-solid fa-file-pdf' style='color:#e2574c;font-size:20px'></i>",
        ".doc":  "<i class='fa-solid fa-file-word' style='color:#2b7cd3;font-size:20px'></i>",
        ".docx": "<i class='fa-solid fa-file-word' style='color:#2b7cd3;font-size:20px'></i>",
        ".xls":  "<i class='fa-solid fa-file-excel' style='color:#1d6f42;font-size:20px'></i>",
        ".xlsx": "<i class='fa-solid fa-file-excel' style='color:#1d6f42;font-size:20px'></i>",
        ".csv":  "<i class='fa-solid fa-file-csv' style='color:#1d6f42;font-size:20px'></i>",
        ".txt":  "<i class='fa-solid fa-file-lines' style='color:#7a7a7a;font-size:20px'></i>",
    }
    DEFAULT_ICON = "<i class='fa-solid fa-file' style='color:#9ca3af;font-size:20px'></i>"
    HTML_TEMPLATE = DOCUMENT_CARD_CSS


    def __init__(self, doc):
        """Wrap a Document ORM object for display in the UI."""
        self.doc = doc
        self.doc_id = doc.doc_id

    @property
    def html(self):
        """Return an HTML card string with icon, filename, size, and chunk count."""
        icon = self.FILE_ICONS.get(self.doc.suffix, self.DEFAULT_ICON)
        return self.HTML_TEMPLATE.format(
            file_icon=icon, file_name=self.doc.name,
            file_size=self.doc.size, chunk_info=self.doc.chunks)

class ChatController:

    def __init__(self):
        """Initialize the controller and load the current document list from the pipeline."""
        self.files: list[FileView] = self._list_files()

    def _list_files(self) -> list[FileView]:
        """Fetch all ingested documents from the pipeline and wrap them as FileView objects."""
        docs = get_pipeline().list_documents()
        return [FileView(doc) for doc in docs]

    def handle_input(self, file_input):
        """Ingest an uploaded file into the pipeline and return the updated file list.

        Returns the current file list unchanged if no file is provided or ingestion fails.
        """
        if file_input is None:
            return self._list_files(), None

        for path in file_input:
            try:
                get_pipeline().ingest(Path(path))
            except ValueError:
                pass

        return self._list_files(), None

    def handle_remove_file(self, doc_id: str):
        """Remove a document by ID from the pipeline and return the updated file list."""
        get_pipeline().remove_document(doc_id)
        return self._list_files()
     
    def set_chunk_size(self, chunk_size: int):
        """Update the chunk size used when splitting documents on the next ingest."""
        config.chunk_size = chunk_size

    def set_chunk_overlap(self, chunk_overlap: int):
        """Update the chunk overlap used when splitting documents on the next ingest."""
        config.chunk_overlap = chunk_overlap

    def set_retrieval_mode(self, value: float):
        """Set the retrieval blend weight (0 = fully dense, 1 = fully sparse/BM25)."""
        get_pipeline().retriever.set_weights([1-value, value])

    def set_temperature(self, value: float):
        """Update LLM temperature."""
        get_pipeline().set_temperature(value)

    def respond(self, question, history):
        """Stream the assistant's reply token by token, then append the retreived documents.

        Args:
            question: The user's input message.
            history: The current chat history as a list of role/content dicts.

        Yields:
            Tuple of (cleared message box value, updated history) for Gradio to render incrementally.
        """
        result = get_pipeline().respond(question, list(history))  # snapshot to before mutation when we apppend messages
        history.append({"role":"user", "content":question})
        history.append({"role":"assistant", "content":""})

        yield "", history
        for token, sources in result:
            if token:
                history[-1]["content"] += token #append token to answer
            
            if sources:
                history.append({"role": "assistant", "content": sources, "metadata": {"title": "📚 Sources",  "is_collapsed": True}})

            yield "", history 


handler = ChatController()


with gr.Blocks(title="📚 Document Q&A Bot — LangChain Edition") as app:

    gr.Markdown("# Document Q&A Bot")

    with gr.Tabs():
        
        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(
                label="",
                elem_id="chatbot",
            )
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask anything about your documents…",
                    show_label=False,
                    elem_id="msg-box",
                    scale=9,
                    lines=1,
                    max_lines=4,
                    submit_btn=True,
                )
            clear = gr.Button("↺ Clear", elem_id="clear-btn", scale=1)

            msg.submit(handler.respond, [msg, chatbot], [msg, chatbot])
            clear.click(lambda: [], outputs=chatbot)

        # -- Document Upload Tab - User uploads documents --
        with gr.Tab("Document Upload"):
            gr.Markdown("## Upload your documents here")
            file_input = gr.File(file_count='multiple', file_types=get_pipeline().get_allowed_documents())
            uploaded_files = gr.State(handler.files)

            file_input.change(
                fn=handler.handle_input,
                inputs=[file_input],
                outputs=[uploaded_files, file_input]
            )

            gr.Markdown("## Uploaded Documents")

            @gr.render(uploaded_files)
            def display_files(files):
                if not files:
                    return

                for file in files:
                    doc_id = gr.State(file.doc_id)
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=8, min_width=0):
                            gr.HTML(file.html)
                        with gr.Column(scale=2, min_width=0):
                            remove_btn = gr.Button(
                                value="Delete",
                                variant="stop",
                            )
                            remove_btn.click(
                                fn=handler.handle_remove_file,
                                inputs=doc_id,
                                outputs=uploaded_files,
                            )

        # -- Settings Tab --
        with gr.Tab("Settings"):
            gr.Markdown("### Text Splitting")

            chunk_size = gr.Slider(
                minimum=100, maximum=2000, value=config.chunk_size, step=50,
                label="Chunk size",
                info="Characters per chunk",
            )
            chunk_overlap = gr.Slider(
                minimum=0, maximum=500, value=config.chunk_overlap, step=10,
                label="Chunk overlap",
                info="How much consecutive chunks share — keep it well below chunk size",
            )

            chunk_size.change(
                fn = handler.set_chunk_size,
                inputs=[chunk_size]
            )

            chunk_overlap.change(
                fn = handler.set_chunk_overlap,
                inputs=[chunk_overlap]
            )

            gr.Markdown("### Retreival")

            retrieval_mode = gr.Slider(
                minimum=0, maximum=1, value=config.bm25_weight, step=0.1,
                label="Retrieval mode",
                info="0 = Dense retrieval  ·  1 = Sparse retrieval",
            )

            retrieval_mode.change(
                fn=handler.set_retrieval_mode,
                inputs=[retrieval_mode]
            )

            gr.Markdown("### LLM")

            temperature_slider = gr.Slider(
                minimum=0, maximum=1, value=config.temperature, step=0.1,
                label="Temperature",
                info="0 = For coding  ·  1 = For more creative tasks",
            )

            temperature_slider.change(
                fn=handler.set_temperature,
                inputs=[temperature_slider]
            )


if __name__ == "__main__":
    #Link to FontAwesome for icons
    fa = "<link rel='stylesheet' href='https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css'>"
    app.launch(share=False, head=fa, css=CHATBOT_CSS, theme=gr.themes.Soft())