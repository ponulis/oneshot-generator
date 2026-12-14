from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import json
import threading

import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "runs" / "kick_wgan"
PRETRAINED_CHECKPOINT = ROOT / "pretrained" / "kick_generator.pt"
INDEX_FILE = ROOT / "index.html"
SAMPLE_RATE = 16000
Z_DIM = 100
D = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_LOCK = threading.Lock()


class Generator(nn.Module):
    def __init__(self, z_dim=Z_DIM, d=D):
        super().__init__()
        self.d = d
        self.fc = nn.Linear(z_dim, 16 * 16 * d)

        def up(c_in, c_out):
            return nn.Sequential(
                nn.ConvTranspose1d(
                    c_in,
                    c_out,
                    kernel_size=25,
                    stride=4,
                    padding=11,
                    output_padding=1,
                ),
                nn.ReLU(),
            )

        self.net = nn.Sequential(
            up(16 * d, 8 * d),
            up(8 * d, 4 * d),
            up(4 * d, 2 * d),
            up(2 * d, d),
            nn.ConvTranspose1d(
                d, 1, kernel_size=25, stride=4, padding=11, output_padding=1
            ),
            nn.Tanh(),
        )

    def forward(self, z):
        x = F.relu(self.fc(z)).view(-1, 16 * self.d, 16)
        return self.net(x)


def latest_checkpoint():
    checkpoints = list(CHECKPOINT_DIR.glob("ckpt_*.pt"))
    if checkpoints:
        return max(checkpoints, key=lambda path: path.stat().st_mtime)
    if PRETRAINED_CHECKPOINT.is_file():
        return PRETRAINED_CHECKPOINT
    raise FileNotFoundError(
        f"No training checkpoints found in {CHECKPOINT_DIR} and no pretrained "
        f"weights found at {PRETRAINED_CHECKPOINT}."
    )


def load_generator():
    checkpoint_path = latest_checkpoint()
    checkpoint = torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=True
    )
    generator_state = checkpoint["G"]
    width = generator_state["fc.weight"].shape[0] // (16 * 16)
    if width * 16 * 16 != generator_state["fc.weight"].shape[0]:
        raise ValueError(f"Invalid generator width in checkpoint: {checkpoint_path}")
    generator = Generator(d=width).to(DEVICE)
    generator.load_state_dict(generator_state)
    generator.eval()
    return generator, checkpoint_path


GENERATOR, CHECKPOINT_PATH = load_generator()


class KickRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        try:
            page = INDEX_FILE.read_bytes()
        except OSError as error:
            self.send_error(500, f"Could not read the app page: {error}")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        try:
            with MODEL_LOCK, torch.inference_mode():
                z = torch.rand(1, Z_DIM, device=DEVICE) * 2 - 1
                waveform = GENERATOR(z)[0, 0].cpu().numpy()
            wav_buffer = BytesIO()
            sf.write(wav_buffer, waveform, SAMPLE_RATE, format="WAV")
            wav = wav_buffer.getvalue()
        except Exception as error:
            self.send_json(500, {"error": f"Could not generate audio: {error}"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(wav)

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        print(f"{self.address_string()} - {format_string % args}")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), KickRequestHandler)
    print(f"loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"using device: {DEVICE}")
    print("open http://127.0.0.1:8000 in your browser (ctrl+c to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping kick generator")
    finally:
        server.server_close()
