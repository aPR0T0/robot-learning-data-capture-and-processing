#!/usr/bin/env bash
# Run in this folder on a Linux machine with an NVIDIA GPU (24 GB or more) and ffmpeg. Installs into ./.venv and fetches the models
# into ./models, about 3.5 GB of downloads. The phone / QR / card detector is already in models/items.
set -euo pipefail
unset LD_LIBRARY_PATH; cd "$(dirname "$0")"; mkdir -p models
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
uv venv -q --allow-existing --python 3.11 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -q torch==2.16.0 torchvision transformers==5.27.1 tensorrt==11.5.0.63 PyNvVideoCodec==3.0.0 onnx==1.24.0 onnxruntime-gpu onnxconverter-common opencv-python-headless numpy scipy accelerate pyyaml qrcode pillow
get() { [ -s "$1" ] || { curl -fsSL --retry 3 "$2" -o "$1.part" && mv "$1.part" "$1"; }; }
zoo() { [ -s "$1" ] || { curl -fsSL --retry 3 "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/$2/resources.tar.gz" | tar xzO "$3" >"$1.part" && mv "$1.part" "$1"; }; }
hf=https://huggingface.co/PaddlePaddle; P=()
zoo models/whole34x.onnx 472_DEIMv2-Wholebody34 deimv2_dinov3_x_wholebody34_1750query_n_batch_640x640_nopre.onnx & P+=($!)
zoo models/whole49x.onnx 488_DEIMv2-Wholebody49 deimv2_dinov3_x_wholebody49_ins_s08_maskhead256x3_center_1240query_n_batch.onnx & P+=($!)
get models/text_v5m.onnx $hf/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx & P+=($!)
get models/read_en.onnx $hf/en_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx & P+=($!)
get models/read_en.yml $hf/en_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.yml & P+=($!)
get models/plate_t640.onnx https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx & P+=($!)
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('facebook/sam2.1-hiera-tiny', allow_patterns=['*.json', '*.safetensors'])" >/dev/null & P+=($!)
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('google/owlv2-base-patch16-ensemble', allow_patterns=['*.json', '*.safetensors'])" >/dev/null & P+=($!)
if [ "${WIDE:-0}" = 1 ]; then      # only for the older, coarser --mode wide
  get models/yunet.onnx https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx & P+=($!)
  (D=$(mktemp -d); curl -fsSL --retry 3 https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip -o "$D/r.zip" && python3 -m zipfile -e "$D/r.zip" "$D/x" && cp "$(find "$D/x" -name '*.onnx' | head -1)" models/rtmo-m.onnx) & P+=($!)
fi
for p in "${P[@]}"; do wait "$p"; done
.venv/bin/python -c "
import yaml; c = yaml.safe_load(open('models/read_en.yml'))['PostProcess']['character_dict']; open('models/read_en.txt', 'w', encoding='utf8').write('\n'.join(map(str, c)) + '\n'); print(len(c), 'characters')"
echo "ready: .venv/bin/python anonymize.py in.mp4 out.mp4"
