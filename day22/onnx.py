# 코랩에서 학습한 best.onnx( YOLO 탐지 모델 ) 로 사진 속 헬멧 개수를 반환하는 FASTAPI 서버
# 1) 필요한 설치: pip install fastapi uvicorn python-multipart onnxruntime pillow numpy
# 2) 인터프리터: Python 3.12 ( ctrl+shift+p -> Python: Select Interpreter )
# 3) cloudflare 터널이 localhost:8080 을 가리키므로 서버 포트도 8080 으로 맞춘다.
import onnxruntime as ort

import os
import uvicorn
from fastapi import FastAPI, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
import io
import numpy as np

# 1) 서버 실행
app = FastAPI()
if __name__ == "__main__":
    # 포트 8000 -> 8080 ( cloudflared tunnel --url http://localhost:8080 과 동일 )
    uvicorn.run( 'onnx:app', host="127.0.0.1", port=8080, reload=True )

# 2) (서버 실행시 1번) ONNX 파일 가져오기
# 터미널이 열려있는 폴더가 달라도 찾을 수 있도록 이 파이썬 파일이 있는 폴더 기준으로 경로를 만든다.
model_path = os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), "best.onnx" )
session = ort.InferenceSession( model_path )
model_name = session.get_inputs()[0].name # 입력 텐서 이름 ( 이 모델은 'images' )

# 사진 선택 화면( 프론트 ) : 브라우저에서 http://127.0.0.1:8080/ 로 접속하면 이 HTML 이 열린다.
# 같은 서버에서 화면을 주기 때문에 아래 fetch('/onnx') 는 주소를 따로 안 써도 되고 cloudflare 주소에서도 그대로 동작한다.
html_page = """
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>헬멧 개수 세기</title>
  <style>
    body { font-family: sans-serif; max-width: 480px; margin: 40px auto; padding: 0 16px; text-align: center; }
    #preview { max-width: 100%; margin-top: 16px; border-radius: 8px; display: none; }
    button { margin-top: 16px; padding: 10px 24px; font-size: 16px; cursor: pointer; }
    #result { margin-top: 20px; font-size: 28px; font-weight: bold; }
  </style>
</head>
<body>
  <h2>헬멧 개수 세기</h2>
  <input type="file" id="fileInput" accept="image/*">
  <br>
  <img id="preview">
  <br>
  <button id="sendBtn">헬멧 수 확인</button>
  <div id="result"></div>
  <script>
    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('preview');
    const result = document.getElementById('result');

    // 파일을 고르면 미리보기 표시
    fileInput.addEventListener('change', () => {
      const file = fileInput.files[0];
      if (!file) return;
      preview.src = URL.createObjectURL(file);
      preview.style.display = 'block';
      result.textContent = '';
    });

    // 버튼을 누르면 서버( /onnx )로 사진을 보내고 헬멧 수를 받아서 표시
    document.getElementById('sendBtn').addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) { result.textContent = '사진을 먼저 선택하세요'; return; }
      const form = new FormData();
      form.append('file', file);   // 서버 함수의 file: UploadFile 과 이름이 같아야 한다.
      result.textContent = '분석 중...';
      try {
        const res = await fetch('/onnx', { method: 'POST', body: form });
        const data = await res.json();
        result.textContent = '헬멧 ' + data['헬멧수'] + '개';
      } catch (e) {
        result.textContent = '오류가 발생했습니다';
      }
    });
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def main_page() :
    return html_page

HELMET_CLASS = 0   # 학습한 클래스 번호: 0=helmet , 6=no_helmet ( 모델 안에 저장된 names 기준 )
CONF_LIMIT = 0.5   # 이 점수( 0 ~ 1 ) 이상인 상자만 헬멧으로 인정

# 3) 업로드 파일 REST
@app.post("/onnx")
async def onnx( file: UploadFile ) :
    # 1) 업로드된 이미지 바이트로 가져오기
    image_bytes = await file.read()
    # 2) RGB 변환 + 모델 입력 크기( 640 x 640 )로 리사이징 ( 기존 32x32 -> 640x640 )
    img = Image.open( io.BytesIO( image_bytes ) ).convert('RGB').resize( (640,640) )
    # 3) ( 1, 3, 640, 640 ) 형태로 정규화
    img = np.array( img, dtype=np.float32 ) / 255.0   # ( H, W, C ) 0~255 -> 0~1
    img = np.transpose( img , ( 2, 0, 1 ) )           # ( C, H, W )
    tensor = np.expand_dims( img , axis=0 )           # ( N, C, H, W ) = ( 1, 3, 640, 640 )
    # 4) ONNX 추론
    # 결과 모양 ( 1, 300, 6 ) : 사진 1장, 후보 상자 300개, 상자 1개 = [ x1, y1, x2, y2, 점수, 클래스번호 ]
    # 겹치는 상자 정리( NMS )는 모델 안에서 이미 끝났고, 후보가 모자란 칸은 전부 0 으로 채워져 있다.
    pred = session.run( None, { model_name:tensor } )[0]
    boxes = pred[0]   # 첫번째 사진의 상자 300개 -> ( 300, 6 )
    # 5) 헬멧 개수 세기
    helmet_count = 0
    for box in boxes :
        score = float( box[4] )      # 5번째 값: 확신 정도
        class_id = int( box[5] )     # 6번째 값: 클래스 번호
        if score >= CONF_LIMIT and class_id == HELMET_CLASS :
            helmet_count += 1
    # 6) 반환
    return { '헬멧수' : helmet_count }
