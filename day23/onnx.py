# 방 사진으로 이삿짐 견적을 계산하는 FASTAPI 서버
# 코랩에서 HomeObjects-3K 로 전이학습한 best.onnx 를 이 파일과 같은 폴더에 넣고 실행한다.
# 1) 필요한 설치: pip install fastapi uvicorn python-multipart onnxruntime pillow numpy
# 2) 인터프리터: Python 3.12 ( ctrl+shift+p -> Python: Select Interpreter )
# 3) 화면은 React( npm run dev ) 에서 이 서버의 /onnx 로 사진을 보낸다.
import onnxruntime as ort

import os
import uvicorn
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import numpy as np

# 1) 서버 실행
app = FastAPI()
# React 개발 서버( 다른 포트 )에서 요청할 수 있도록 허용 ( CORS )
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if __name__ == "__main__":
    uvicorn.run( 'onnx:app', host="127.0.0.1", port=8000, reload=True )

# 2) (서버 실행시 1번) ONNX 파일 가져오기 ( 이 파이썬 파일이 있는 폴더 기준 )
model_path = os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), "best.onnx" )
session = ort.InferenceSession( model_path )
model_name = session.get_inputs()[0].name # 입력 텐서 이름 ( 'images' )

CONF = 0.4   # 이 점수 이상인 상자만 인정 ( 코랩 predict 의 conf=0.5 와 동일 )

# 3) 클래스 번호 -> 이름 ( 코랩의 print(model.names) 결과와 같아야 한다 )
names = { 0:'bed', 1:'sofa', 2:'chair', 3:'table', 4:'lamp', 5:'tv',
          6:'laptop', 7:'wardrobe', 8:'window', 9:'door', 10:'potted plant', 11:'photo frame' }

# 4) 견적 기준표 ( 발표용 가정 값 ) : 한글이름 , 부피(㎥) , 품목 운반비(원)
# 문 / 창문은 옮길 수 없으므로 부피 0 , 단가 0
item_table = {
    'bed'          : [ '침대'   , 1.5  , 50000 ],
    'sofa'         : [ '소파'   , 1.2  , 40000 ],
    'chair'        : [ '의자'   , 0.2  , 5000  ],
    'table'        : [ '테이블' , 0.5  , 20000 ],
    'lamp'         : [ '조명'   , 0.1  , 5000  ],
    'tv'           : [ 'TV'     , 0.2  , 20000 ],
    'laptop'       : [ '노트북' , 0.02 , 3000  ],
    'wardrobe'     : [ '옷장'   , 1.5  , 50000 ],
    'window'       : [ '창문'   , 0    , 0     ],
    'door'         : [ '문'     , 0    , 0     ],
    'potted plant' : [ '화분'   , 0.1  , 5000  ],
    'photo frame'  : [ '액자'   , 0.02 , 3000  ],
}

# 5) 총부피에 따른 기본요금 ( 용달이사 시세 참고 , 발표용 가정 값 )
# 5㎥ 이하 : 1톤 용달이사 평균 약 12만원 수준
# 10㎥ 이하 : 2.5톤은 1톤 대비 약 1.5~2배 → 20만원
# 그 이상 : 대형 차량 → 30만원
def choose_base_price( total_volume ) :
    if total_volume <= 5 :
        return 120000
    elif total_volume <= 10 :
        return 200000
    else :
        return 300000

# 6) 업로드 파일 REST
@app.post("/onnx")
async def onnx( file: UploadFile ) :
    # 1) 업로드된 이미지 바이트로 가져오기
    image_bytes = await file.read()
    # 2) RGB 변환 + 모델 입력 크기( 640 x 640 )로 리사이징
    img = Image.open( io.BytesIO( image_bytes ) ).convert('RGB').resize( (640,640) )
    # 3) ( 1, 3, 640, 640 ) 형태로 정규화
    img = np.array( img, dtype=np.float32 ) / 255.0   # ( H, W, C ) 0~255 -> 0~1
    img = np.transpose( img , ( 2, 0, 1 ) )           # ( C, H, W )
    tensor = np.expand_dims( img , axis=0 )           # ( N, C, H, W )
    # 4) ONNX 추론
    # 결과 ( 1, 300, 6 ) : 사진 1장 , 상자 칸 300개( 코랩 export 때 정해진 최대 탐지 수 ) ,
    # 상자 1개 = [ x1, y1, x2, y2, 점수, 클래스번호 ] , 실제로 찾은 상자 외 나머지 칸은 0 으로 채워짐
    pred = session.run( None, { model_name:tensor } )[0]
    boxes = pred[0]
    # 5) 품목별 개수 세기 ( 코랩의 for box in result.boxes 와 같은 역할 )
    counts = {}
    for box in boxes :
        score = float( box[4] )
        class_id = int( box[5] )
        if score >= CONF :
            name = names[ class_id ]
            if name in counts :
                counts[ name ] += 1
            else :
                counts[ name ] = 1
    # 6) 견적 계산
    items = {}            # 화면에 보여줄 한글 품목
    total_volume = 0
    item_price = 0
    for name in counts :
        kor_name = item_table[ name ][0]
        volume = item_table[ name ][1]
        price = item_table[ name ][2]
        if price == 0 :   # 문 , 창문은 견적에서 제외
            continue
        items[ kor_name ] = counts[ name ]
        total_volume += volume * counts[ name ]
        item_price += price * counts[ name ]
    base_price = choose_base_price( total_volume )
    # 7) 반환
    return {
        '품목' : items ,
        '총부피' : round( total_volume, 2 ) ,
        '차량기본요금' : base_price ,
        '품목운반비' : item_price ,
        '예상견적' : base_price + item_price
    }
