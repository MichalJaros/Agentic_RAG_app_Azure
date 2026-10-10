from __future__ import annotations

import os

from agentic_rag.ui.gradio_app import create_app


def main() -> None:
    app = create_app()

    port = int(
        os.getenv("PORT")
        or os.getenv("WEBSITES_PORT")
        or "7860"
    )

    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        show_error=False,
    )


if __name__ == "__main__":
    main()