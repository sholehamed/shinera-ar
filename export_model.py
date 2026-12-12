"""Convert a trusted local YOLOv8 segmentation checkpoint to ONNX on CPU.
WARNING: PyTorch .pt pickle can execute arbitrary code. Only load checkpoints you
trust, preferably in a disposable isolated environment without credentials.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('checkpoint', type=Path)
p.add_argument('--size',type=int,choices=[320,416,640],default=320)
p.add_argument('--trusted-checkpoint',action='store_true',help='Confirm you assessed the checkpoint security risk')
a=p.parse_args()
if not a.trusted_checkpoint: p.error('Checkpoint is a pickle. Assess its origin and use an isolated environment; explicit trust flag required.')
from ultralytics import YOLO
model=YOLO(str(a.checkpoint),task='segment')
print(model.export(format='onnx',imgsz=a.size,device='cpu',batch=1,dynamic=False,half=False,simplify=False,nms=False,opset=17))
