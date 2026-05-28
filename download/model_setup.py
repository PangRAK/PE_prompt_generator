import os
import sys
import gdown

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))               # .../perception_models/download
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))           # .../perception_models
sys.path.append(ROOT_DIR)
from utils.trt_export import export_trt_engine

PERCEPTION_ENCODER_TRT_PATH = "./model/PE-Core-L14-336.engine"
PERCEPTION_ENCODER_ONNX_PATH = "./model/PE-Core-L14-336.onnx"
IMG_SIZE = (336, 336)  # (height, width)
INPUT_SIZE = (3, *IMG_SIZE)
PERCEPTION_ENCODER_ONNX_GDOWN_URL = "https://drive.google.com/uc?id=10tSVQ_IH8auWjDYLQYeLgvCZOGXvg5qS"

def setup_model_and_engine():
    """
    이미 파일이 있으면 다운로드/엔진 생성은 건너뜀.
    """

    onnx_file_save_path = PERCEPTION_ENCODER_ONNX_PATH
    onnx_url = PERCEPTION_ENCODER_ONNX_GDOWN_URL

    # onnx 다운로드 (이미 있으면 스킵)
    if not os.path.isfile(onnx_file_save_path):
        os.makedirs(os.path.dirname(onnx_file_save_path), exist_ok=True)
        try:
            gdown.download(onnx_url, onnx_file_save_path, quiet=False)
        except Exception as e:
            raise RuntimeError(f"ONNX model 다운로드를 실패했습니다: {e}")
    else:
        print(f"> ONNX 파일 이미 존재: {onnx_file_save_path}")

    # TRT engine 생성 (이미 있으면 스킵)
    if not os.path.isfile(PERCEPTION_ENCODER_TRT_PATH):
        export_trt_engine(
            onnx_file=onnx_file_save_path,
            save_file_path=PERCEPTION_ENCODER_TRT_PATH,
            min_batch_size=1,
            opt_batch_size=1,
            max_batch_size=8,
            input_size=INPUT_SIZE,
        )
        print(f"> TRT engine 생성 완료: {PERCEPTION_ENCODER_TRT_PATH}")
    else:
        print(f"> TRT engine 이미 존재: {PERCEPTION_ENCODER_TRT_PATH}")

    return PERCEPTION_ENCODER_TRT_PATH


if __name__ == "__main__":
    setup_model_and_engine()