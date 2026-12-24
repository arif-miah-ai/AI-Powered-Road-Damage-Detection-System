"""Real local checkpoint inference, not a mocked contract test."""
import argparse
from pathlib import Path
from src.inference import Detector, decode_image, annotate

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("--output",type=Path,default=Path("smoke_prediction.jpg"))
    args=parser.parse_args()
    image=decode_image(args.image.read_bytes())
    result=Detector().predict(image)
    annotate(image,result["detections"]).save(args.output)
    print(result)
