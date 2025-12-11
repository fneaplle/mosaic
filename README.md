# Mosaic

yolox & bytetracker를 활용한 영상 얼굴 모자이크 서비스. Pytorch를 이용해 학습시킨 모델을 onnx로 변경한 후
onnxruntime 환경(CPU)에서 동작하도록 함. python multiprocessing을 이용해 gstreamer와 비슷한 파이프라인을 구성하도록 함.

## Demo

<img src="images/mosaic_short.gif">

## Installation
```
git clone <repo url> 
cd Mosaic
pip install -r requirements.txt
```

## How to Use
```
python mosaic/run.py <--path video path> <--onnx_path mosaic/weights/yolox.onnx> [--buf_size 100] [--save_result]
```

## Onnx weight Performance
|Model|size|mAP<sup>0.5:0.95|mAR<sup>0.5:0.95|Speed A5000<br>ms|Params|GFLOPs|
|:-----:|:-----:|:-----:|:-----:|:--------:|:-----:|:-----:|
|yolox-s|640|71.6|80.2|4.57|9.83M|31.7|

## Custom onnxweight
프로젝트에서 사용된 onnx model 출력 포맷은 bbox(tlbr), score 입니다. yolox에서 출력된 bbox의 포맷은 tlwh이므로 onnx 변환과정에서 별도의 레이어를 추가해, 포맷 변환과정을 추가해주셔야합니다(https://github.com/marcoslucianops/DeepStream-Yolo). yolox 출력 score는 2가지가 있습니다. obj_conf와 class conf인데, 프로젝트에서는 두 값을 곱하여 사용했습니다. 따라서 이 과정도 추가하여 변환해야합니다.

## TODO
1. Infer module multiprocessing 구현
2. 모델 정확도 높히기
3. tracker 최적화를 통한 중간 얼굴 찾기 최적화
4. TensorRT inference time 추가

## Reference
1. https://github.com/Megvii-BaseDetection/YOLOX
2. https://github.com/marcoslucianops/DeepStream-Yolo
3. https://github.com/FoundationVision/ByteTrack