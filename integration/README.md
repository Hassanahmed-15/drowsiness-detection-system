# Integration

The complete integrated system is in **[`deploy_jetson/`](../deploy_jetson/)**. It runs all
sub-group modules in one Python process:

```
camera thread -> SG-1 landmarks -> SG-2 eye state + SG-3 yawn/pose -> SG-4 window -> SG-5 decision
              -> head-down / head-tilt monitors -> GPIO alarm (LED + buzzer)   |   display thread: banner, overlay
```

| Path | Contents |
|---|---|
| [`run.py`](../deploy_jetson/run.py) | entry point (`--help`), live camera, video file or `--replay` of recorded landmarks |
| [`drowsy/`](../deploy_jetson/drowsy/) | integration code: camera, shared landmark stage, adapters between the modules, pipeline, head-down / head-tilt, recovery countdown, display, GPIO |
| [`vendor/`](../deploy_jetson/vendor/) | sub-group module code used by the pipeline, copied unchanged from the module branches ([VENDORED.md](../deploy_jetson/vendor/VENDORED.md)) |
| [`configs/jetson.yaml`](../deploy_jetson/configs/jetson.yaml) | camera, models, thresholds, GPIO |
| [`scripts/`](../deploy_jetson/scripts/) | install, run, model download, checks, GPIO test |
| [`tests/`](../deploy_jetson/tests/) | integration tests (47 pass) with recorded landmark streams |

How to run it: [root README](../README.md#run-the-integrated-system) and
[`JETSON_DEPLOYMENT.md`](../deploy_jetson/JETSON_DEPLOYMENT.md).
