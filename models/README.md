# models/

Weights are not committed (see `.gitignore`: `*.pt`, `*.safetensors`).

| Use | File | Where |
| --- | --- | --- |
| Hand / no-hand gate | `yolov8s-worldv2.pt` | `/home/jl_fs/hf/yolo/` (auto-downloaded). Coach/filter call it as a one-image JSON API (`LocalYoloHandClient` or `--yolo-url`). |
| Coach component boxes | `Qwen/Qwen3-VL-32B-Instruct` | `/home/jl_fs/hf` (`HF_HOME`). Coach calls it as a one-image JSON API (`LocalQwenDetectClient` or `--qwen-url`). |
