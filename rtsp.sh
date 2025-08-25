ffmpeg -rtsp_transport tcp -i "rtsp://172.168.47.34:8555/falldown_1" \
-c copy \
-f segment \
-segment_time 600 \
-reset_timestamps 1 \
-an \
output_%03d.mp4