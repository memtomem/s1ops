"""Serve only a newly generated synthetic workspace through a Docker port mapping."""
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from s1ops.cli import _demo_sheet
from s1ops.web.app import create_app
from s1ops.web.security import LocalAuthority, SecurityHeaders


def main() -> None:
    with TemporaryDirectory(prefix="s1ops-demo-") as directory:
        root = Path(directory)
        sheet = _demo_sheet(root)
        app = create_app(root, temporary_demo=True, synthetic_review=sheet.read_bytes())
        print("Synthetic Community demo. Open http://127.0.0.1:<host port>/ with the host port you published "
              "(28765 in the README); the 8765 in the next lines is the port inside the container.")
        uvicorn.run(SecurityHeaders(LocalAuthority(app)), host="0.0.0.0", port=8765, proxy_headers=False)


if __name__ == "__main__":
    main()
