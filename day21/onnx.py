# 코랩에서 학습한 ONNX 파일 추론하는 FASTAPI 서버 
# 1) 첨부파일 의존성 설치: pip install python-multipart
# 2) 현재 파이썬 버전 확인: py -0
# 3) ONNX 호환용 py3.12 설치: winget install "Python 3.12" 또는 공식홈페이지에서 다운로드
# 4) ctrl+shift+p 에서 Python: select Interpreter 입력후 3.12 변경 
# 5) ONNX 런타임 의존성 설치: pip install onnxruntime
import onnxruntime as ort 

import uvicorn
from fastapi import FastAPI, UploadFile
from PIL import Image
import io
import numpy as np 
# 1) 서버 실행 
app = FastAPI()
if __name__ == "__main__":
    uvicorn.run( 'onnx:app',host="127.0.0.1",port=8000,reload=True )

# 3) (서버 실행시 1번) ONNX 파일 가져오기 . 
# session = ort.InferenceSession("코랩에서 생성한 onnx파일명")
session = ort.InferenceSession("convnext_custom.onnx")
model_name = session.get_inputs()[0].name # ONNX 런타임 입력 텐서 이름 추출한다.

# 2) 업로드 파일 REST 
@app.post("/onnx") # 자바: 타입 변수명 , #파이썬 변수명: 타입명 
async def onnx( file: UploadFile ) : # UploadFile 타입의 객체로 비동기 
    # 1) 업로드된 이미지 바이트로 가져오기
    image_bytes = await file.read() 
    # 2) RGB 변환 또는 리사이징 # from PIL import Image # import io
    img = Image.open( io.BytesIO( image_bytes) ).convert('RGB').resize( (32,32) )
    # 3) 텐서 타입과 동일한 차원으로 정규화 = ( 1,3,32,32 ) # import numpy as np 
    # 코랩에서 TF.to_tensor 대신에 넘파이 이용하여 정규화 # 운영서버에 파이토치 설치 제약
    img = np.array( img, dtype=np.float32 ) / 255.0  # 이미지 ( H, W, C ) #  0 ~ 255 -> 0 ~ 1  
    img = np.transpose( img , ( 2, 0, 1 ) ) # 이미지 ( C, H, W )    # 텐서 형식으로 변경 
    tensor = np.expand_dims( img , axis=0 ) # 이미지 ( N, C, H, W ) # (배치,채널,높이,가로)
    # ( 1 , 3 , 32 , 32 ) --> ( 1:배치/한장 , 3:칼라 , 32:세로픽셀, 32:가로픽셀 )
    # 4) ONNX추론모드 , 파이토치 대신에 onnx 런타임 사용한다.
    # None : 모든 출력 값을 반환 하겠다는 설정 # [0] 추론 이미지가 1개 이라서 첫번째 결과물 반환 
    pred = session.run( None, { model_name:tensor} )[0]
    pred_class = int( np.argmax( pred ) ) # 가장 큰 확률 가진 인덱스 반환 
    # 5) 반환 
    return { '추론결과' : pred_class }