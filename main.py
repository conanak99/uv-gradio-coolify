import logging
import os
from html import escape
from pathlib import Path

from dotenv import load_dotenv
import gradio as gr

from clients.nano_gpt import OUTPUT_CACHE_PATH
from history import refresh_history, stored_history_entry_view
from image_utils import is_http_url
from models import EDIT_MODELS, GENERATE_ASPECT_RATIOS, GENERATE_MODELS
from workflows import (
    MAX_EDIT_BATCH_SIZE,
    batch_edit_image_flow,
    edit_image_flow,
    generate_image_flow,
)


load_dotenv()

DEFAULT_EDIT_MODELS = list(EDIT_MODELS)
DEFAULT_GENERATE_MODELS = list(GENERATE_MODELS)
# Gradio defaults to 1 concurrent run per event, which queues requests from
# other tabs/users behind the active one. Allow a few jobs in parallel.
JOB_CONCURRENCY_LIMIT = 5
BROWSER_STATE_SECRET = os.environ.get(
    "BROWSER_STATE_SECRET",
    "image-studio-browser-state-v1",
)
FAVICON_PATH = Path(__file__).resolve().parent / "favicon.svg"


def valid_model_selection(
    saved_selection: object,
    available_models: list[str],
) -> list[str]:
    if not isinstance(saved_selection, list | tuple):
        return list(available_models)

    saved_models = {
        model_name for model_name in saved_selection if isinstance(model_name, str)
    }
    selected_models = [
        model_name for model_name in available_models if model_name in saved_models
    ]
    return selected_models or list(available_models)


def load_model_preferences(
    saved_edit_models: object,
    saved_generate_models: object,
    saved_batch_edit_models: object,
) -> tuple[list[str], list[str], list[str]]:
    return (
        valid_model_selection(saved_edit_models, DEFAULT_EDIT_MODELS),
        valid_model_selection(saved_generate_models, DEFAULT_GENERATE_MODELS),
        valid_model_selection(saved_batch_edit_models, DEFAULT_EDIT_MODELS),
    )


def save_edit_model_preference(selected_models: object) -> list[str]:
    return valid_model_selection(selected_models, DEFAULT_EDIT_MODELS)


def save_generate_model_preference(selected_models: object) -> list[str]:
    return valid_model_selection(selected_models, DEFAULT_GENERATE_MODELS)


def edit_prompt_preference(saved_prompt: object) -> str:
    return saved_prompt if isinstance(saved_prompt, str) else ""


def preview_image_url(image_url: object) -> str:
    if not isinstance(image_url, str) or not image_url.strip():
        return "<p>Enter an image URL to preview it.</p>"

    normalized_url = image_url.strip()
    if not is_http_url(normalized_url):
        return "<p>Enter a valid http(s) image URL.</p>"

    safe_url = escape(normalized_url, quote=True)
    return (
        '<figure style="margin:0">'
        f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">'
        f'<img src="{safe_url}" alt="Input image URL preview" loading="lazy" '
        'style="display:block;width:100%;max-height:38vh;object-fit:contain;'
        'border-radius:8px;background:#f4f4f5">'
        "</a>"
        '<figcaption style="margin-top:0.4rem">URL preview</figcaption>'
        "</figure>"
    )

log_level = getattr(
    logging,
    os.environ.get("LOG_LEVEL", "INFO").upper(),
    logging.INFO,
)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
for logger_name in ("clients.fal", "clients.nano_gpt", "history", "workflows"):
    logging.getLogger(logger_name).setLevel(log_level)

PROMPT_CSS = """
.prompt-input textarea,
.prompt-input input {
    font-size: 16px !important;
}
.history-select input,
.history-select select {
    font-size: 16px !important;
}
.image-url-input textarea,
.image-url-input input {
    font-size: 16px !important;
}
"""


with gr.Blocks(title="Image Studio") as demo:
    gr.Markdown("# Image Studio")
    edit_models_preference = gr.BrowserState(
        DEFAULT_EDIT_MODELS,
        storage_key="image-studio-edit-models",
        secret=BROWSER_STATE_SECRET,
    )
    generate_models_preference = gr.BrowserState(
        DEFAULT_GENERATE_MODELS,
        storage_key="image-studio-generate-models",
        secret=BROWSER_STATE_SECRET,
    )
    edit_prompt_state = gr.BrowserState(
        "",
        storage_key="image-studio-edit-prompt",
        secret=BROWSER_STATE_SECRET,
    )
    batch_edit_models_preference = gr.BrowserState(
        DEFAULT_EDIT_MODELS,
        storage_key="image-studio-batch-edit-models",
        secret=BROWSER_STATE_SECRET,
    )
    batch_edit_prompt_state = gr.BrowserState(
        "",
        storage_key="image-studio-batch-edit-prompt",
        secret=BROWSER_STATE_SECRET,
    )

    with gr.Tabs():
        with gr.Tab("Edit"):
            with gr.Row():
                with gr.Column():
                    with gr.Row():
                        with gr.Column(scale=2):
                            input_image = gr.Image(
                                type="filepath",
                                label="Input Image",
                                height="50vh",
                            )
                        with gr.Column(scale=1):
                            input_image_url = gr.Textbox(
                                label="Input Image URL",
                                placeholder="https://example.com/image.png",
                                elem_classes=["image-url-input"],
                            )
                            input_image_url_preview = gr.HTML(
                                "<p>Enter an image URL to preview it.</p>"
                            )
                    edit_prompt = gr.Textbox(
                        label="Edit Prompt",
                        placeholder="Describe what you want to change...",
                        elem_classes=["prompt-input"],
                    )
                    models = gr.CheckboxGroup(
                        choices=DEFAULT_EDIT_MODELS,
                        value=DEFAULT_EDIT_MODELS,
                        label="Models",
                    )
                    edit_btn = gr.Button("Edit Image", variant="primary")

                with gr.Column():
                    edit_gallery = gr.Gallery(
                        label="Edited Images",
                        columns=2,
                        object_fit="contain",
                    )

        with gr.Tab("Batch Edit"):
            with gr.Row():
                with gr.Column():
                    batch_input_images = gr.Gallery(
                        type="filepath",
                        label=f"Input Images (max {MAX_EDIT_BATCH_SIZE} per batch)",
                        file_types=["image"],
                        interactive=True,
                        columns=2,
                        object_fit="contain",
                        height="50vh",
                    )
                    batch_edit_prompt = gr.Textbox(
                        label="Edit Prompt",
                        placeholder=(
                            "Describe what you want to change in every image..."
                        ),
                        elem_classes=["prompt-input"],
                    )
                    batch_models = gr.CheckboxGroup(
                        choices=DEFAULT_EDIT_MODELS,
                        value=DEFAULT_EDIT_MODELS,
                        label="Models",
                    )
                    batch_edit_btn = gr.Button("Edit Images", variant="primary")

                with gr.Column():
                    batch_edit_gallery = gr.Gallery(
                        label="Edited Images",
                        columns=2,
                        object_fit="contain",
                    )

        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column():
                    gen_prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="Describe the image you want to generate...",
                        elem_classes=["prompt-input"],
                    )
                    gen_models = gr.CheckboxGroup(
                        choices=DEFAULT_GENERATE_MODELS,
                        value=DEFAULT_GENERATE_MODELS,
                        label="Models",
                    )
                    gen_ratio = gr.Radio(
                        choices=GENERATE_ASPECT_RATIOS,
                        value="3:4",
                        label="Aspect Ratio",
                    )
                    gen_num = gr.Radio(
                        choices=["1", "2", "4"],
                        value="2",
                        label="Number of Images",
                    )
                    gen_btn = gr.Button("Generate", variant="primary")

                with gr.Column():
                    gen_gallery = gr.Gallery(
                        label="Generated Images",
                        columns=2,
                        object_fit="contain",
                    )

        with gr.Tab("History"):
            with gr.Row():
                history_selector = gr.Dropdown(
                    choices=[],
                    label="Latest 10 requests",
                    interactive=True,
                    elem_classes=["history-select"],
                    allow_custom_value=True,
                )
                history_refresh = gr.Button("Refresh")

            history_details = gr.Markdown("No history yet.")
            history_prompt = gr.Textbox(
                label="Prompt",
                interactive=False,
            )
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Input Image")
                    history_input = gr.HTML()
                with gr.Column():
                    gr.Markdown("### Outputs")
                    history_gallery = gr.HTML("<p>No outputs yet.</p>")

    history_detail_outputs = [
        history_details,
        history_prompt,
        history_input,
        history_gallery,
    ]
    history_outputs = [history_selector, *history_detail_outputs]
    edit_btn.click(
        fn=edit_image_flow,
        inputs=[input_image, input_image_url, edit_prompt, models],
        outputs=[edit_gallery, edit_btn, *history_outputs],
        concurrency_limit=JOB_CONCURRENCY_LIMIT,
    )
    batch_edit_btn.click(
        fn=batch_edit_image_flow,
        inputs=[batch_input_images, batch_edit_prompt, batch_models],
        outputs=[batch_edit_gallery, batch_edit_btn, *history_outputs],
        concurrency_limit=JOB_CONCURRENCY_LIMIT,
    )
    batch_models.change(
        fn=save_edit_model_preference,
        inputs=[batch_models],
        outputs=[batch_edit_models_preference],
        queue=False,
        show_progress="hidden",
    )
    batch_edit_prompt.change(
        fn=edit_prompt_preference,
        inputs=[batch_edit_prompt],
        outputs=[batch_edit_prompt_state],
        queue=False,
        show_progress="hidden",
    )
    for url_event in (input_image_url.change, input_image_url.submit):
        url_event(
            fn=preview_image_url,
            inputs=[input_image_url],
            outputs=[input_image_url_preview],
            queue=False,
            show_progress="hidden",
        )
    models.change(
        fn=save_edit_model_preference,
        inputs=[models],
        outputs=[edit_models_preference],
        queue=False,
        show_progress="hidden",
    )
    edit_prompt.change(
        fn=edit_prompt_preference,
        inputs=[edit_prompt],
        outputs=[edit_prompt_state],
        queue=False,
        show_progress="hidden",
    )
    gen_btn.click(
        fn=generate_image_flow,
        inputs=[gen_prompt, gen_models, gen_ratio, gen_num],
        outputs=[gen_gallery, gen_btn, *history_outputs],
        concurrency_limit=JOB_CONCURRENCY_LIMIT,
    )
    gen_models.change(
        fn=save_generate_model_preference,
        inputs=[gen_models],
        outputs=[generate_models_preference],
        queue=False,
        show_progress="hidden",
    )
    history_selector.change(
        fn=stored_history_entry_view,
        inputs=[history_selector],
        outputs=history_detail_outputs,
        queue=False,
        show_progress="hidden",
    )
    history_refresh.click(
        fn=refresh_history,
        outputs=history_outputs,
        queue=False,
        show_progress="hidden",
    )
    demo.load(
        fn=refresh_history,
        outputs=history_outputs,
        queue=False,
        show_progress="hidden",
    )
    demo.load(
        fn=load_model_preferences,
        inputs=[
            edit_models_preference,
            generate_models_preference,
            batch_edit_models_preference,
        ],
        outputs=[models, gen_models, batch_models],
        queue=False,
        show_progress="hidden",
    )
    demo.load(
        fn=edit_prompt_preference,
        inputs=[edit_prompt_state],
        outputs=[edit_prompt],
        queue=False,
        show_progress="hidden",
    )
    demo.load(
        fn=edit_prompt_preference,
        inputs=[batch_edit_prompt_state],
        outputs=[batch_edit_prompt],
        queue=False,
        show_progress="hidden",
    )


def launch_app(port: int | None = None):
    return demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        css=PROMPT_CSS,
        allowed_paths=[str(OUTPUT_CACHE_PATH)],
        favicon_path=str(FAVICON_PATH),
    )


if __name__ == "__main__":
    port_env = os.environ.get("PORT")
    port = int(port_env) if port_env else None
    launch_app(port)
