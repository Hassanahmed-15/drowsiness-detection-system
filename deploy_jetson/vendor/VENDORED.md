# Vendored subgroup code

Copied **unchanged** from each module branch so the Jetson build is self-contained and every module branch stays untouched.
Do not edit these files here: change the module on its own branch, then re-copy it and update this table
(`tests/test_integration.py::test_vendor_modules_are_unchanged_copies` checks the hashes).

| Module | Branch | Commit | Copied from |
|---|---|---|---|
| SG1 | `module_sg1` | `f99a2fd` | `Sg1_Pipeline.py (repo root)` |
| SG2 | `module_sg2` | `acb81fe` | `module_sg2/` |
| SG3 | `module_sg3` | `9672c38` | `module_sg3/` |
| SG4 | `module_sg4` | `c5bd34d` | `repo root` |
| SG5 | `module_sg5` | `ac7df4b` | `module_sg5/midterm/code/` |

| File | Module | SHA-256 (first 16) |
|---|---|---|
| `sg1/Sg1_Pipeline.py` | SG1 | `d05a897b090bcc42` |
| `sg1/__pycache__/Sg1_Pipeline.cpython-313.pyc` | SG1 | `2a72684eed8d38b6` |
| `sg2/configs/backup.yaml` | SG2 | `a70fa4848edddccd` |
| `sg2/configs/baseline_w4_ear_fixed.yaml` | SG2 | `a2f65033b3f3ec9a` |
| `sg2/configs/midterm_D2_cnn_v2.yaml` | SG2 | `9d5f40ea253f18d6` |
| `sg2/configs/midterm_F_ear_blendshape_fusion.yaml` | SG2 | `dd5127add4cdb8bc` |
| `sg2/configs/midterm_G_ear_adaptive_cnn_check.yaml` | SG2 | `16aec2988364e9aa` |
| `sg2/configs/primary.yaml` | SG2 | `71df8a50c548fbad` |
| `sg2/configs/w5_B_ear_fixed_tuned.yaml` | SG2 | `b36da48a07562963` |
| `sg2/configs/w5_C_ear_adaptive.yaml` | SG2 | `a31345f70e391db6` |
| `sg2/configs/w5_D_cnn.yaml` | SG2 | `6feebba06fde014f` |
| `sg2/configs/w5_E_blendshape.yaml` | SG2 | `0b7635c51b1b358b` |
| `sg2/configs/w6_selected.yaml` | SG2 | `24bcd727a8337463` |
| `sg2/sg2_eye/__init__.py` | SG2 | `c56e8c5bc2276621` |
| `sg2/sg2_eye/__pycache__/__init__.cpython-313.pyc` | SG2 | `a0883544a732cbd4` |
| `sg2/sg2_eye/__pycache__/blink.cpython-313.pyc` | SG2 | `ea5bf1c728582607` |
| `sg2/sg2_eye/__pycache__/classifiers.cpython-313.pyc` | SG2 | `138989420a984f5a` |
| `sg2/sg2_eye/__pycache__/geometry.cpython-313.pyc` | SG2 | `faec0cbe7e74eb5c` |
| `sg2/sg2_eye/__pycache__/module.cpython-313.pyc` | SG2 | `11bb7b16bbfcce7b` |
| `sg2/sg2_eye/blink.py` | SG2 | `66f29e279ad3b39e` |
| `sg2/sg2_eye/classifiers.py` | SG2 | `e0fa6c66df3280ad` |
| `sg2/sg2_eye/geometry.py` | SG2 | `d1c7820f932e3679` |
| `sg2/sg2_eye/module.py` | SG2 | `1726274689e51a69` |
| `sg3/sg3/__init__.py` | SG3 | `cccf58ea04052da4` |
| `sg3/sg3/__pycache__/__init__.cpython-313.pyc` | SG3 | `035fbc9e643e7b3f` |
| `sg3/sg3/__pycache__/config.cpython-313.pyc` | SG3 | `264fe8a667b179b1` |
| `sg3/sg3/__pycache__/head_cues.cpython-313.pyc` | SG3 | `4020fab1ce10d45d` |
| `sg3/sg3/__pycache__/module.cpython-313.pyc` | SG3 | `7ef904733881e448` |
| `sg3/sg3/__pycache__/types.cpython-313.pyc` | SG3 | `1b6960e8f4a23716` |
| `sg3/sg3/__pycache__/yawn.cpython-313.pyc` | SG3 | `ca27dfcd45f055d5` |
| `sg3/sg3/config.py` | SG3 | `e7a832183c822739` |
| `sg3/sg3/head_cues.py` | SG3 | `fc5f1db833361db5` |
| `sg3/sg3/module.py` | SG3 | `2d18babf82b35843` |
| `sg3/sg3/types.py` | SG3 | `8679fbfe266e5bfe` |
| `sg3/sg3/upstream_mediapipe.py` | SG3 | `1237af5b42b34b7d` |
| `sg3/sg3/yawn.py` | SG3 | `26e92458844aef1c` |
| `sg4/config/sg4_default.json` | SG4 | `383d583d03537b33` |
| `sg4/sg4/__init__.py` | SG4 | `1defac4587caff7a` |
| `sg4/sg4/__pycache__/__init__.cpython-313.pyc` | SG4 | `f304e391cf5be731` |
| `sg4/sg4/__pycache__/analyzer.cpython-313.pyc` | SG4 | `47ada2d8cdb72a5b` |
| `sg4/sg4/__pycache__/closure.cpython-313.pyc` | SG4 | `a001c0b5912d0f49` |
| `sg4/sg4/__pycache__/config.cpython-313.pyc` | SG4 | `c84b1ad70374fc9c` |
| `sg4/sg4/__pycache__/io_utils.cpython-313.pyc` | SG4 | `bab94339a5ad6ddb` |
| `sg4/sg4/__pycache__/yawn.cpython-313.pyc` | SG4 | `d64a35df44459af2` |
| `sg4/sg4/analyzer.py` | SG4 | `00120508948231d8` |
| `sg4/sg4/closure.py` | SG4 | `346a0330e9af2f50` |
| `sg4/sg4/config.py` | SG4 | `265ddeca32cd9531` |
| `sg4/sg4/io_utils.py` | SG4 | `e1378552fe7b929d` |
| `sg4/sg4/yawn.py` | SG4 | `5a91fab04744dfea` |
| `sg5/__pycache__/decision_rules.cpython-313.pyc` | SG5 | `1aabbf7213eca7fc` |
| `sg5/__pycache__/hybrid_fusion.cpython-313.pyc` | SG5 | `d47dd823e98f200d` |
| `sg5/decision_rules.py` | SG5 | `4c01f1c41f39039d` |
| `sg5/hybrid_fusion.py` | SG5 | `2373dbcde908acfc` |
