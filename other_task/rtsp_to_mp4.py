import cv2
import time
import os

def save_rtsp_stream(rtsp_url: str,
                     output_file: str,
                     interval: float = 0.5,
                     max_duration: int = None):
    """
    rtsp 스트리밍 영상을 interval마다 한 프레임씩, fps=2로 mp4 파일로 저장

    Args:
        rtsp_url (str): RTSP 스트림 URL
        output_file (str): 저장할 mp4 파일 경로
        interval (float): 프레임 저장 간격(초). 기본 0.5초
        max_duration (int, optional): 저장할 최대 시간(초). None이면 무한 저장
    """
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print(f"[ERROR] 스트림 열기 실패: {rtsp_url}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    save_fps = 2.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, save_fps, (width, height))

    start_time = time.time()
    last_save_time = start_time

    print(f"[START] {rtsp_url} → {output_file}")
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[END] 프레임 읽기 실패, {output_file} 녹화 종료")
            break

        now = time.time()
        if now - last_save_time >= interval:
            out.write(frame)
            last_save_time = now

        if max_duration and (now - start_time) > max_duration:
            print(f"[END] 최대 녹화 시간({max_duration}s) 도달, {output_file} 녹화 종료")
            break

    cap.release()
    out.release()
    print(f"[DONE] 녹화 완료: {output_file}\n")
    

if __name__ == "__main__":
    # 저장할 RTSP 스트림 URL 리스트
    rtsp_list = [
        "rtsp://172.168.47.35:8555/ktt_falldown_1",
        "rtsp://172.168.47.35:8555/ktt_falldown_2",
        "rtsp://172.168.47.35:8555/ktt_falldown_3",
        "rtsp://172.168.47.35:8555/ktt_falldown_4",
        "rtsp://172.168.47.35:8555/ktt_falldown_5",
        "rtsp://172.168.47.35:8555/ktt_falldown_6",
        "rtsp://172.168.47.35:8555/ktt_fire_1",
        "rtsp://172.168.47.35:8555/ktt_fire_2",
        "rtsp://172.168.47.35:8555/ktt_fire_3",
        "rtsp://172.168.47.35:8555/ktt_fire_4",
        "rtsp://172.168.47.35:8555/ktt_fire_5",
        "rtsp://172.168.47.35:8555/ktt_fire_6",
        "rtsp://172.168.47.35:8555/ktt_smoke_1",
        "rtsp://172.168.47.35:8555/ktt_smoke_2",
        "rtsp://172.168.47.35:8555/ktt_smoke_3",
        "rtsp://172.168.47.35:8555/ktt_smoke_4",
        "rtsp://172.168.47.35:8555/ktt_smoke_5",
        "rtsp://172.168.47.35:8555/ktt_smoke_6",
        "rtsp://172.168.47.35:8555/ktt_smoking_1",
        "rtsp://172.168.47.35:8555/ktt_smoking_2",
        "rtsp://172.168.47.35:8555/ktt_smoking_3",
        "rtsp://172.168.47.35:8555/ktt_smoking_4",
        "rtsp://172.168.47.35:8555/ktt_smoking_5",
        "rtsp://172.168.47.35:8555/ktt_smoking_6",
    ]

    # 저장 폴더
    save_dir = "/workspace/nas_192/Coupang/results/RTSP"
    os.makedirs(save_dir, exist_ok=True)

    for url in rtsp_list:
        # URL 마지막 부분을 파일명으로 사용
        stream_name = url.rstrip("/").split("/")[-1]
        output_path = os.path.join(save_dir, f"{stream_name}.mp4")
        # interval=0.5초, max_duration=None(무한)
        save_rtsp_stream(url, output_path, interval=0.5, max_duration=60)