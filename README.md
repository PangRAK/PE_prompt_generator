## Environment

- **Python Version**: 3.11.13  
- **PyTorch Version**: 2.5.1  
- **Platform**: Linux 5.15.0-122-generic (64-bit)  
- **CUDA Available**: Yes  
- **CUDA Version**: 12.1  
- **cuDNN Version**: 90100  
- **GPU**:  
  - Number of GPUs: 1  
  - GPU 0: NVIDIA RTX A5000 (Driver: 535.183.01, Memory: 24,564 MB)  
- **CPU Available**: Yes  


## Installation


First, clone the required dependency repository:
```bash
git clone https://github.com/TeamPIA/Package-Common-AI-pia_ai_package.git
cd pia_ai_package
pip install -e .
cd ..
```

Second, install the requirements
```bash
cd perception_models
pip install -r requirements.txt
```

## Usage Example

To run the inference script using a bash command, use the following example:

```bash
python coupang_inference.py \
--video_path <path of video folder> \
--output_path <path of output folder> \
--topk 7 \
--queue_size 4 \
--alarm_duration_threshold 2 \
--input_fps 2 \
--category <first_file_name> \
--detail <second_file_name> \
--save_video
```

Example:
```bash
python coupang_inference.py \
--video_path /workspace/nas_192/Coupang/demo_ktt/smoking \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 7 \
--queue_size 4 \
--alarm_duration_threshold 2 \
--input_fps 2 \
--category Falldown \
--detail prompt_v1 \
--save_video
```