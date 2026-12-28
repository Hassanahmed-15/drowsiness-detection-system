# Integration

The complete integrated system is in **[`embedded_sg6/`](../embedded_sg6/)**. It runs all
sub-group modules in one Python process:

```
camera thread -> SG-1 landmarks -> SG-2 eye state + SG-3 yawn/pose -> SG-4 window -> SG-5 decision
              -> head-down / head-tilt monitors -> GPIO alarm (LED + buzzer)   |   display thread: banner, overlay
```

| Path | Contents |
|---|---|
| [`run.py`](../embedded_sg6/run.py) | entry point (`--help`), live camera, video file or `--replay` of recorded landmarks |
| [`drowsy/`](../embedded_sg6/drowsy/) | integration code: camera, shared landmark stage, adapters between the modules, pipeline, head-down / head-tilt, recovery countdown, display, GPIO |
| [`vendor/`](../embedded_sg6/vendor/) | sub-group module code used by the pipeline, copied unchanged from the module branches ([VENDORED.md](../embedded_sg6/vendor/VENDORED.md)) |
| [`configs/jetson.yaml`](../embedded_sg6/configs/jetson.yaml) | camera, models, thresholds, GPIO |
| [`scripts/`](../embedded_sg6/scripts/) | install, run, model download, checks, GPIO test |
| [`tests/`](../embedded_sg6/tests/) | integration tests (47 pass) with recorded landmark streams |

How to run it: [root README](../README.md#run-the-integrated-system) and
[`JETSON_DEPLOYMENT.md`](../embedded_sg6/JETSON_DEPLOYMENT.md).
