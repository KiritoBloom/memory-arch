"""Local OpenAI-compatible /v1/embeddings server.

Backs the Rust `HttpEmbedder` with a local sentence-transformers model so no
network egress or API key is required.

    python scripts/local_embed_server.py --port 7743
    MEMORY_ARCH_EMBED_URL=http://127.0.0.1:7743/v1/embeddings
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_MODEL = 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1'
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'tf_model.h5', 'model.ot')

# Force offline resolution before sentence-transformers/transformers import, so a
# missing cache fails fast instead of hanging on network timeouts.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


def hf_snapshot_dir(repo_id: str) -> Path | None:
    '''Resolve an already-downloaded HuggingFace snapshot without network access.

    Snapshots live at ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<hash>/.
    A cache populated outside the `huggingface_hub` client can lack `refs/main`, which
    breaks `local_files_only=True` resolution even though every file is present. Pointing
    the loader straight at the snapshot directory sidesteps ref resolution entirely.
    '''
    hub = Path.home() / '.cache' / 'huggingface' / 'hub'
    snapshots = hub / f"models--{repo_id.replace('/', '--')}" / 'snapshots'
    if not snapshots.is_dir():
        return None

    matches: list[Path] = []
    for candidate in snapshots.iterdir():
        if not candidate.is_dir() or not (candidate / 'config.json').is_file():
            continue
        if not any((candidate / name).is_file() for name in WEIGHT_FILES):
            continue
        matches.append(candidate)

    if not matches:
        return None
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


def load_model(repo_id: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - depends on local env
        raise SystemExit(
            'sentence-transformers is required: pip install sentence-transformers '
            f'({exc})'
        )

    errors: list[str] = []
    snapshot = hf_snapshot_dir(repo_id)
    if snapshot is not None:
        try:
            model = SentenceTransformer(str(snapshot), device='cpu')
            print(f'[local_embed_server] loaded snapshot {snapshot}', file=sys.stderr)
            return model
        except Exception as exc:  # pragma: no cover
            errors.append(f'snapshot {snapshot}: {exc}')

    try:
        model = SentenceTransformer(repo_id, device='cpu', local_files_only=True)
        print(f'[local_embed_server] loaded hub cache {repo_id}', file=sys.stderr)
        return model
    except Exception as exc:  # pragma: no cover
        errors.append(f'hub {repo_id}: {exc}')

    raise SystemExit('could not load embedding model: ' + ' | '.join(errors))


def l2_normalize(vector: list[float]) -> list[float]:
    '''Scale to unit length; return all zeros when unusable (mirrors l2_normalize in Rust).'''
    if not vector:
        return []

    squared = 0.0
    for value in vector:
        if not math.isfinite(value):
            return [0.0] * len(vector)
        squared += value * value

    if not math.isfinite(squared) or squared <= 1e-12:
        return [0.0] * len(vector)

    norm = math.sqrt(squared)
    if not math.isfinite(norm) or norm <= 1e-12:
        return [0.0] * len(vector)

    return [value / norm for value in vector]


class EmbeddingBackend:
    '''Thread-safe wrapper around the sentence-transformers model.'''

    def __init__(self, model_id: str, model: Any) -> None:
        self.model_id = model_id
        self._model = model
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        getter = getattr(self._model, 'get_sentence_embedding_dimension', None)
        if callable(getter):
            value = getter()
            if value:
                return int(value)
        return 0

    def encode(self, texts: list[str]) -> list[list[float]]:
        # sentence-transformers models are not re-entrant; serialize the call.
        with self._lock:
            vectors = self._model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        return [l2_normalize([float(x) for x in vector]) for vector in vectors]


def parse_inputs(payload: Any) -> list[str]:
    '''Accept the OpenAI shape: str or list[str]. Raises ValueError when invalid.'''
    if not isinstance(payload, dict):
        raise ValueError('request body must be a JSON object')

    raw = payload.get('input')
    if isinstance(raw, str):
        texts = [raw]
    elif isinstance(raw, list):
        texts = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError("'input' list must contain only strings")
            texts.append(item)
        if not texts:
            raise ValueError("'input' list must not be empty")
    else:
        raise ValueError("'input' must be a string or a list of strings")

    if not all(text.strip() for text in texts):
        raise ValueError("'input' entries must be non-empty strings")

    return texts


class EmbeddingHandler(BaseHTTPRequestHandler):
    server_version = 'local_embed_server/1.0'
    protocol_version = 'HTTP/1.1'

    backend: EmbeddingBackend

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - stdlib signature
        sys.stderr.write(f'[local_embed_server] {self.address_string()} - {fmt % args}\n')

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {'error': {'message': message, 'type': 'invalid_request_error'}})

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        path = self.path.split('?', 1)[0].rstrip('/') or '/'
        if path == '/health':
            self._send_json(
                200,
                {'status': 'ok', 'model': self.backend.model_id, 'dim': self.backend.dim},
            )
            return
        self._send_error_json(404, f'unknown route: {self.path}')

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        path = self.path.split('?', 1)[0].rstrip('/') or '/'
        if path != '/v1/embeddings':
            self._send_error_json(404, f'unknown route: {self.path}')
            return

        length_header = self.headers.get('Content-Length')
        try:
            length = int(length_header) if length_header is not None else 0
        except ValueError:
            self._send_error_json(400, 'invalid Content-Length header')
            return

        raw_body = self.rfile.read(length) if length > 0 else b''
        if not raw_body:
            self._send_error_json(400, 'request body is empty')
            return

        try:
            payload = json.loads(raw_body.decode('utf-8'))
            texts = parse_inputs(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_error_json(400, f'invalid JSON body: {exc}')
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        model = payload.get('model') if isinstance(payload, dict) else None
        model_name = model if isinstance(model, str) and model else self.backend.model_id

        try:
            vectors = self.backend.encode(texts)
        except Exception as exc:  # pragma: no cover - model failure surfaces as 500
            self._send_error_json(500, f'encoding failed: {exc}')
            return

        data = [
            {'object': 'embedding', 'index': index, 'embedding': vector}
            for index, vector in enumerate(vectors)
        ]
        self._send_json(200, {'object': 'list', 'model': model_name, 'data': data})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--host', default='127.0.0.1', help='bind address (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=7743, help='bind port (default: 7743)')
    parser.add_argument('--model', default=DEFAULT_MODEL, help=f'model id (default: {DEFAULT_MODEL})')
    args = parser.parse_args(argv)

    model = load_model(args.model)
    EmbeddingHandler.backend = EmbeddingBackend(args.model, model)

    server = ThreadingHTTPServer((args.host, args.port), EmbeddingHandler)
    server.daemon_threads = True
    print(
        f'[local_embed_server] serving {args.model} on http://{args.host}:{args.port}'
        f' (dim={EmbeddingHandler.backend.dim})',
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
