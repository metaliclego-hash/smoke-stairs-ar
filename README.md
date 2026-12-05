# smoke-stairs-ar

階段室を上る煙の速さを、人が階段を上る速さと比べて体感する AR。上部のボタンで「原寸」と「模型 1/20」を切り替えます。

- 折り返し階段 4層分（1F〜4F、各階 3m、高さ 9m）。1F で火災が起き、煙は1Fから・人は3Fから同時にスタート（約14秒でループ）
- 煙: 毎秒 3m で上へ（階段での目安 毎秒3〜5m の遅い側）。濃い煙の先端が上っていき、届いた高さまで煙が満ちていく
- 人: 3F→4F。階段で高さ方向に毎秒 0.5m、踊り場は毎秒 1m で歩く（1Fスタートだとすぐ追い越されて分かりにくいため3Fから）
- 各階の表示板に到着時間（経路から計算）: 2F 煙1秒、3F 煙2秒（人スタート）、4F 煙3秒／人9秒
- 模型は時間を実物と同じにしてあるので、動きの「速さの比」はそのまま。表示板は読めるよう3倍に拡大
- 拡大・縮小はできません（`ar-scale="fixed"`）

- `index.html` … ARページ。iPhone/iPad は AR Quick Look（USDZ）、Android は Scene Viewer / WebXR（GLB）
- `out/stairs.*`（原寸）/ `out/stairs_mini.*`（1/20）… 3Dモデル
- `tools/build_models.py` … 階段・煙・人・炎の組み立て（速さや寸法は先頭の定数）
- `tools/artools.py` … テクスチャ描画と GLB / USDZ 書き出しの共通部品（fire-smoke-ar から切り出し）

```
py tools/build_models.py
```

モデルを作り直したら `index.html` の `V` を上げてください（スマホのキャッシュ対策）。
必要なもの: Python 3, numpy, pillow, usd-core
