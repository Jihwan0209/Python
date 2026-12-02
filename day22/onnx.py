import ast, io, os
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, UploadFile
from PIL import Image

app = FastAPI()

BASE = os.path.dirname(os.path.abspath(__file__))
session = ort.InferenceSession(os.path.join(BASE, "best.onnx"))
model_name = session.get_inputs()[0].name

SIZE = 640        # 내보낼 때 imgsz=640
CONF = 0.5        # 수업 predict와 같은 임계값
# ONNX 파일 안에 저장된 클래스 이름표에서 'helmet' 번호 찾기 (수업의 model.names와 같은 정보)
names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
helmet_ids = [i for i, n in names.items() if n == "helmet"]

@app.post("/onnx")
async def onnx(file: UploadFile):
    # 1) 업로드 이미지 바이트로 읽기
    image_byte = await file.read()
    # 2) RGB 변환 + 640x640 맞추기
    img = Image.open(io.BytesIO(image_byte)).convert("RGB").resize((SIZE, SIZE))
    # 3) 0~1 정규화 후 (1, 3, 640, 640)으로 변환
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    tensor = np.expand_dims(img, axis=0)
    # 4) ONNX 추론
    pred = session.run(None, {model_name: tensor})[0]
    rows = pred[0]                                   # (300, 6)
    if rows.ndim != 2 or rows.shape[1] != 6:         # 예상과 다른 출력이면 알려 주기
        return {"error": f"출력 모양이 예상과 달라요: {pred.shape}"}
    # 5) 헬멧 클래스이고 확률 이상인 박스만 세기
    scores = rows[:, 4]
    class_ids = rows[:, 5].astype(int)
    mask = (scores >= CONF) & np.isin(class_ids, helmet_ids)
    return {"helmet_count": int(mask.sum())}

if __name__ == "__main__":
    uvicorn.run("practice:app", host="127.0.0.1", port=8000, reload=True)