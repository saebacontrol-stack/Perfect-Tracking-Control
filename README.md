# Multi-rate Perfect Tracking Control for 2-Mass System Demo

Python（NumPy, SciPy, Matplotlib）を用いて、2慣性系モータモデルに対するマルチレート完全追従制御（PTC）の動作確認を行うシミュレーションスクリプトです。

## 概要 (Overview)
モータと負荷がバネ（減速機剛性）で結合された2慣性系モデルを対象に、マルチレートPTCを適用したときのリンク位置波形、位置偏差、およびモータトルク波形を描画します。

---

## 実行方法 (Usage)

### 必要なライブラリ
```bash
pip install numpy matplotlib scipy
```
### 実行手順
```bash
python sample_PerfectTrackingControl.py
```
