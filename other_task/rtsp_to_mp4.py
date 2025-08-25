import cv2
import time
import os
import argparse
import datetime

def continuous_save_rtsp_stream(rtsp_url: str,
                                save_dir: str,
                                interval: float = 0.5,
                                max_duration: int = None):
    """
    rtsp 스트리밍을 받아서
    - max_duration이 주어지면 그 시간마다 세그먼트 파일을 새로 만들어 저장 (예: stream_20250731_113107_000.mp4)
    - max_duration이 None이면 하나의 파일에 ctrl+c가 들어올 때까지 계속 기록
    프레임은 interval마다 한 장씩 저장하며, 출력 fps는 2로 설정됨.
    """
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print(f"[ERROR] 스트림 열기 실패: {rtsp_url}")
        return

    stream_name = rtsp_url.rstrip("/").split("/")[-1]
    save_fps = 1//interval
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    segment_idx = 0
    try:
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception:
        width, height = 640, 480  # fallback

    print(f"[START STREAM] {rtsp_url} → {save_dir}")

    try:
        while True:
            # prepare segment filename
            if max_duration:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{stream_name}_{timestamp}_{segment_idx:03d}.mp4"
            else:
                filename = f"{stream_name}_continuous.mp4"
            output_path = os.path.join(save_dir, filename)
            out = cv2.VideoWriter(output_path, fourcc, save_fps, (width, height))

            print(f"[SEGMENT START] recording to {output_path}")
            start_time = time.time()
            last_save_time = start_time

            while True:
                ret, frame = cap.read()
                if not ret:
                    print(f"[WARNING] 프레임 읽기 실패, 스트림 재시도 중...") 
                    time.sleep(1)
                    continue  # 시도 계속 (원하면 재연결 로직 추가 가능)

                now = time.time()
                if now - last_save_time >= interval:
                    out.write(frame)
                    last_save_time = now

                if max_duration and (now - start_time) >= max_duration:
                    print(f"[SEGMENT END] duration {max_duration}s 도달: {output_path}")
                    break

            out.release()
            segment_idx += 1

            if not max_duration:
                # 하나의 파일만 쓸 경우, ctrl+c로 빠져나가기 전까지 계속 이어쓰기니까 break
                break

    except KeyboardInterrupt:
        print("[INTERRUPT] 사용자 요청으로 종료합니다.")
    finally:
        cap.release()
        # ensure last writer is released (if still open)
        try:
            out.release()
        except Exception:
            pass
        print(f"[CLEANUP] 스트림 정리 완료: {rtsp_url}")


def parse_args():
    parser = argparse.ArgumentParser(description="RTSP 스트림을 세그먼트로 계속 저장하는 스크립트")
    parser.add_argument(
        '--rtsp-list', '-r',
        nargs='+',
        required=True,
        help="녹화할 RTSP URL 목록 (공백으로 구분)"
    )
    parser.add_argument(
        '--save-dir', '-d',
        required=True,
        help="녹화된 파일을 저장할 디렉토리 경로"
    )
    parser.add_argument(
        '--interval', '-i',
        type=float,
        default=0.5,
        help="프레임 저장 간격(초). 기본값 0.5"
    )
    parser.add_argument(
        '--max-duration', '-m',
        type=int,
        default=60,
        help="각 세그먼트의 최대 녹화 시간(초). 지정하지 않으면 하나의 continuous 파일로 저장"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    rtsp_list = args.rtsp_list
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    try:
        for url in rtsp_list:
            continuous_save_rtsp_stream(
                rtsp_url=url,
                save_dir=save_dir,
                interval=args.interval,
                max_duration=args.max_duration
            )
    except KeyboardInterrupt:
        print("[MAIN INTERRUPT] 전체 종료 요청 감지됨.")
