"""Serve only a newly generated synthetic workspace through a Docker port mapping."""
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from s1ops.cli import _demo_sheet
from s1ops.web.app import create_app
from s1ops.web.security import SecurityHeaders


def main() -> None:
    with TemporaryDirectory(prefix="s1ops-demo-") as directory:
        root = Path(directory)
        sheet = _demo_sheet(root)
        app = create_app(root, temporary_demo=True, synthetic_review=sheet.read_bytes())
        print("Synthetic Community demo. With the default port mapping open http://127.0.0.1:8765/")
        uvicorn.run(SecurityHeaders(app), host="0.0.0.0", port=8765, proxy_headers=False)


if __name__ == "__main__":
    main()
