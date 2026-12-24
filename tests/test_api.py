import base64
import io
import unittest
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from api.main import app
from src.inference import decode_image, annotate

def image_bytes():
    buf = io.BytesIO()
    Image.new("RGB",(100,80),"gray").save(buf,"PNG")
    return buf.getvalue()

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_root(self):
        self.assertEqual(self.client.get("/").status_code,200)

    def test_health(self):
        self.assertEqual(self.client.get("/health").status_code,200)

    def test_model_info(self):
        body = self.client.get("/model").json()
        self.assertEqual(body["validation"]["scope"],"validation")
        self.assertEqual(body["test"]["scope"],"test")
        self.assertEqual(body["model"], "YOLO11s")
        self.assertEqual(body["test"]["status"], "pending")
        self.assertEqual(body["test"]["test_images"], 0)
        self.assertIsNone(body["test"]["mAP50"])

    def test_invalid_file(self):
        with patch("api.main.API_KEY",""):
            response=self.client.post("/predict",files={"file":("x.png",b"invalid","image/png")})
        self.assertEqual(response.status_code,400)

    def test_oversize(self):
        with patch("api.main.API_KEY",""), patch("api.main.MAX_UPLOAD",8):
            response=self.client.post("/predict",files={"file":("x.png",b"x"*9,"image/png")})
        self.assertEqual(response.status_code,413)

    def test_invalid_type(self):
        with patch("api.main.API_KEY",""):
            response=self.client.post("/predict",files={"file":("x.txt",b"hello","text/plain")})
        self.assertEqual(response.status_code,415)

    def test_bad_confidence(self):
        response=self.client.post("/predict",files={"file":("x.png",image_bytes(),"image/png")},data={"confidence":2})
        self.assertEqual(response.status_code,422)

    def test_auth(self):
        with patch("api.main.API_KEY","secret"):
            response=self.client.post("/predict",files={"file":("x.png",image_bytes(),"image/png")})
        self.assertEqual(response.status_code,401)

    def test_prediction_contract(self):
        fake={"width":100,"height":80,"total":1,"detections":[{"class_id":3,"label":"pothole","bbox":[4,10,70,60],"confidence":0.8}],"counts":{"pothole":1},"inference_ms":20}
        with patch("api.main.API_KEY",""),patch("api.main.detector.predict",return_value=fake):
            response=self.client.post("/predict",files={"file":("x.png",image_bytes(),"image/png")})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["total"],1)
        self.assertTrue(base64.b64decode(response.json()["annotated_image_base64"]).startswith(b"\xff\xd8"))

    def test_decode(self):
        self.assertEqual(decode_image(image_bytes()).size,(100,80))

    def test_annotate(self):
        img=decode_image(image_bytes())
        self.assertEqual(annotate(img,[]).size,img.size)

if __name__=="__main__":
    unittest.main()
